from contextlib import contextmanager
import hashlib
import json
import os
import sqlite3
import uuid
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

from glycobridge.ingest.loaders import _estimate_sampling_interval_min
from glycobridge.schemas import CGMDataset, CGMPoint, FingerstickPoint

DEFAULT_PERSON_ID = "person_default"


def compute_bytes_sha256(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


class PersonArchiveStore:
    """
    Unified 5-table Local-First SQLite Store (Python stdlib sqlite3, zero external deps):
      1. persons             (person_id, display_name, target_profile, created_at)
      2. import_batches      (batch_id, person_id, file_hash, filename, source_type, sampling_interval_min, start_ts, end_ts, n_rows, imported_at)
      3. batch_cgm_points    (batch_id, ts, glucose_mmol, note)  -- PK (batch_id, ts): lossless! Deleting or moving a batch NEVER damages overlapping days in other batches.
      4. person_fingersticks (bgm_id, person_id, ts, bgm_mmol, tag, source, batch_id)
      5. person_meals        (meal_id, person_id, ts, raw_text, meal_type, food_tags_json, staple_category, carb_tier, extractor, source)

    Merged timeline read rule:
      - Groups all batches of a person by `ts`
      - Conflict resolution: latest imported batch wins (`ORDER BY b.imported_at DESC, b.rowid DESC`), preserving non-empty notes.
    Agent chat context is intentionally NOT persisted here.
    """

    def __init__(self, db_path: str):
        self.db_path = db_path
        os.makedirs(os.path.dirname(db_path), exist_ok=True)
        self._init_schema()

    @contextmanager
    def _connect(self):
        conn = sqlite3.connect(self.db_path, timeout=15)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA foreign_keys=ON;")
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS persons (
                    person_id TEXT PRIMARY KEY,
                    display_name TEXT NOT NULL,
                    target_profile TEXT NOT NULL DEFAULT 'adult_standard',
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS import_batches (
                    batch_id TEXT PRIMARY KEY,
                    person_id TEXT NOT NULL,
                    file_hash TEXT NOT NULL DEFAULT '',
                    filename TEXT NOT NULL,
                    source_type TEXT NOT NULL,
                    sampling_interval_min REAL NOT NULL,
                    start_ts TEXT NOT NULL,
                    end_ts TEXT NOT NULL,
                    n_rows INTEGER NOT NULL,
                    imported_at TEXT NOT NULL,
                    FOREIGN KEY (person_id) REFERENCES persons(person_id) ON DELETE CASCADE
                );

                CREATE INDEX IF NOT EXISTS idx_batches_person ON import_batches(person_id, start_ts);
                CREATE INDEX IF NOT EXISTS idx_batches_hash ON import_batches(person_id, file_hash);

                CREATE TABLE IF NOT EXISTS batch_cgm_points (
                    batch_id TEXT NOT NULL,
                    ts TEXT NOT NULL,
                    glucose_mmol REAL NOT NULL,
                    note TEXT NOT NULL DEFAULT '',
                    PRIMARY KEY (batch_id, ts),
                    FOREIGN KEY (batch_id) REFERENCES import_batches(batch_id) ON DELETE CASCADE
                );

                CREATE INDEX IF NOT EXISTS idx_batch_pts_ts ON batch_cgm_points(ts);

                CREATE TABLE IF NOT EXISTS person_fingersticks (
                    bgm_id TEXT PRIMARY KEY,
                    person_id TEXT NOT NULL,
                    ts TEXT NOT NULL,
                    bgm_mmol REAL NOT NULL,
                    tag TEXT NOT NULL DEFAULT '随机',
                    source TEXT NOT NULL DEFAULT 'manual_local',
                    batch_id TEXT,
                    FOREIGN KEY (person_id) REFERENCES persons(person_id) ON DELETE CASCADE,
                    FOREIGN KEY (batch_id) REFERENCES import_batches(batch_id) ON DELETE CASCADE
                );

                CREATE INDEX IF NOT EXISTS idx_fs_person ON person_fingersticks(person_id, ts);

                CREATE TABLE IF NOT EXISTS person_meals (
                    meal_id TEXT PRIMARY KEY,
                    person_id TEXT NOT NULL,
                    ts TEXT NOT NULL,
                    raw_text TEXT NOT NULL,
                    meal_type TEXT NOT NULL,
                    food_tags_json TEXT NOT NULL DEFAULT '[]',
                    staple_category TEXT NOT NULL,
                    carb_tier TEXT NOT NULL,
                    extractor TEXT NOT NULL DEFAULT 'deterministic_lexicon',
                    source TEXT NOT NULL DEFAULT 'manual_5s',
                    FOREIGN KEY (person_id) REFERENCES persons(person_id) ON DELETE CASCADE
                );

                CREATE INDEX IF NOT EXISTS idx_meals_person ON person_meals(person_id, ts);

                CREATE TABLE IF NOT EXISTS person_notes (
                    note_id TEXT PRIMARY KEY,
                    person_id TEXT NOT NULL,
                    content TEXT NOT NULL,
                    category TEXT NOT NULL DEFAULT '其他',
                    source TEXT NOT NULL DEFAULT 'user',
                    status TEXT NOT NULL DEFAULT 'active',
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL DEFAULT '',
                    FOREIGN KEY (person_id) REFERENCES persons(person_id) ON DELETE CASCADE
                );

                CREATE INDEX IF NOT EXISTS idx_notes_person ON person_notes(person_id, created_at);

                CREATE TABLE IF NOT EXISTS observation_tasks (
                    task_id TEXT PRIMARY KEY,
                    person_id TEXT NOT NULL,
                    slot TEXT NOT NULL DEFAULT '',
                    title TEXT NOT NULL,
                    description TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'active',
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    FOREIGN KEY (person_id) REFERENCES persons(person_id) ON DELETE CASCADE
                );

                CREATE INDEX IF NOT EXISTS idx_obs_person ON observation_tasks(person_id, status);

                CREATE TABLE IF NOT EXISTS doctor_visits (
                    visit_id TEXT PRIMARY KEY,
                    person_id TEXT NOT NULL,
                    visit_date TEXT NOT NULL,
                    questions_json TEXT NOT NULL DEFAULT '[]',
                    doctor_feedback TEXT NOT NULL DEFAULT '',
                    next_focus TEXT NOT NULL DEFAULT '',
                    created_at TEXT NOT NULL,
                    FOREIGN KEY (person_id) REFERENCES persons(person_id) ON DELETE CASCADE
                );

                CREATE INDEX IF NOT EXISTS idx_visits_person ON doctor_visits(person_id, visit_date);

                CREATE TABLE IF NOT EXISTS care_knowledge (
                    tip_id TEXT PRIMARY KEY,
                    trigger_key TEXT NOT NULL,
                    title TEXT NOT NULL,
                    content TEXT NOT NULL,
                    source TEXT NOT NULL DEFAULT ''
                );

                CREATE INDEX IF NOT EXISTS idx_care_trigger ON care_knowledge(trigger_key);
                """
            )
            self._migrate_columns(conn)
            self._seed_care_knowledge(conn)

    def _migrate_columns(self, conn: sqlite3.Connection) -> None:
        """Backward-compatible in-place migration for existing V1 databases."""
        note_cols = {r[1] for r in conn.execute("PRAGMA table_info(person_notes)").fetchall()}
        for col, ddl in (
            ("category", "TEXT NOT NULL DEFAULT '其他'"),
            ("source", "TEXT NOT NULL DEFAULT 'user'"),
            ("status", "TEXT NOT NULL DEFAULT 'active'"),
            ("updated_at", "TEXT NOT NULL DEFAULT ''"),
        ):
            if col not in note_cols:
                conn.execute(f"ALTER TABLE person_notes ADD COLUMN {col} {ddl}")

        meal_cols = {r[1] for r in conn.execute("PRAGMA table_info(person_meals)").fetchall()}
        for col, ddl in (
            ("exercise", "TEXT NOT NULL DEFAULT ''"),
            ("sleep_note", "TEXT NOT NULL DEFAULT ''"),
            ("special_event", "TEXT NOT NULL DEFAULT ''"),
        ):
            if col not in meal_cols:
                conn.execute(f"ALTER TABLE person_meals ADD COLUMN {col} {ddl}")

    def _seed_care_knowledge(self, conn: sqlite3.Connection) -> None:
        seeds = [
            (
                "tip_true_hypo",
                "true_hypo",
                "真低血糖应对边界",
                "扎指尖血确认偏低或出现心慌、手抖、出冷汗时，按医生交代及时补充含糖食物并在片刻后复测；若反复出现需尽快复诊评估方案，切勿自行停药或减药。",
                "居家血糖照护通用原则",
            ),
            (
                "tip_night_compression",
                "night_compression",
                "夜间压迫探头误报",
                "半夜短时骤降又很快弹回常与侧睡压到探头有关，报警时先扎指尖血确认，不要一响就盲目加餐。",
                "居家动态监测常见现象",
            ),
            (
                "tip_steady_hyper",
                "steady_hyper",
                "餐后或阶段性偏高观察",
                "回想对应餐次的主食分量与精制碳水搭配，后续记录饮食并配合饭后适度散步，若连续多天反复偏高需带记录复诊。",
                "居家饮食与血糖管理",
            ),
            (
                "tip_probe_bias",
                "probe_bias",
                "探头与指尖血固定差值",
                "动态监测测的是组织间液，与扎手指存在一定固定差值很常见；看数时心里有个数，拿不准以指尖血为准。",
                "动态监测读数说明",
            ),
            (
                "tip_warmup_24h",
                "warmup_24h",
                "新贴探头首日磨合",
                "刚换新探头的第一天数值容易偏抖，次日起通常会更稳，首日异常先用指尖血复核。",
                "动态监测读数说明",
            ),
            (
                "tip_rebound_chain",
                "rebound_chain",
                "偏低后反跳偏高",
                "处理低血糖时一次补糖过多容易反向冲高，补糖按需适量即可。",
                "居家血糖照护通用原则",
            ),
            (
                "tip_high_variability",
                "high_variability",
                "全天波动偏大观察",
                "全天起伏大时重点留意三餐主食结构、进餐规律和餐后活动情况。",
                "居家饮食与血糖管理",
            ),
            (
                "tip_older_high_risk",
                "older_high_risk",
                "老年或高风险人群侧重点",
                "老年人群首先守住防低血糖底线，宁可目标略宽松，也要避免夜间或空腹发生低血糖。",
                "老年血糖管理参考原则",
            ),
            (
                "tip_general_stable",
                "general_stable",
                "平稳期日常保持",
                "整体平稳时保持现有饮食、作息与常规监测节奏，按原计划复查即可，切勿因短期好看自行停药。",
                "居家血糖照护通用原则",
            ),
        ]
        conn.executemany(
            """
            INSERT OR IGNORE INTO care_knowledge (tip_id, trigger_key, title, content, source)
            VALUES (?, ?, ?, ?, ?)
            """,
            seeds,
        )

    # ------------------------------------------------------------------
    # Persons CRUD
    # ------------------------------------------------------------------
    def ensure_person(
        self,
        person_id: str,
        display_name: str,
        target_profile: str = "adult_standard",
    ) -> Dict[str, Any]:
        now_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        clean = (display_name or "").strip() or person_id
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR IGNORE INTO persons (person_id, display_name, target_profile, created_at)
                VALUES (?, ?, ?, ?)
                """,
                (person_id, clean, target_profile, now_utc),
            )
            row = conn.execute(
                "SELECT person_id, display_name, target_profile, created_at FROM persons WHERE person_id = ?",
                (person_id,),
            ).fetchone()
            return dict(row)

    def find_person_by_name(self, display_name: str) -> Optional[Dict[str, Any]]:
        clean = (display_name or "").strip()
        if not clean:
            return None
        with self._connect() as conn:
            row = conn.execute(
                "SELECT person_id, display_name, target_profile, created_at FROM persons WHERE display_name = ? LIMIT 1",
                (clean,),
            ).fetchone()
            return dict(row) if row else None

    def get_person(self, person_id: str) -> Optional[Dict[str, Any]]:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT person_id, display_name, target_profile, created_at FROM persons WHERE person_id = ?",
                (person_id,),
            ).fetchone()
            return dict(row) if row else None

    def find_or_create_person_by_name(
        self, display_name: str, target_profile: str = "adult_standard"
    ) -> Dict[str, Any]:
        clean = (display_name or "").strip()
        if not clean:
            raise ValueError("请输入或选择人名")
        existing = self.find_person_by_name(clean)
        if existing:
            existing["created_new"] = False
            return existing
        pid = f"p_{uuid.uuid4().hex[:8]}"
        created = self.ensure_person(pid, clean, target_profile=target_profile)
        created["created_new"] = True
        return created

    def rename_person(self, person_id: str, new_name: str) -> Dict[str, Any]:
        clean = (new_name or "").strip()
        if not clean:
            raise ValueError("人名不能为空")
        other = self.find_person_by_name(clean)
        if other and other["person_id"] != person_id:
            raise ValueError(f"已存在名为「{clean}」的成员")
        with self._connect() as conn:
            cur = conn.execute(
                "UPDATE persons SET display_name = ? WHERE person_id = ?",
                (clean, person_id),
            )
            if cur.rowcount == 0:
                raise ValueError("未找到该成员")
            row = conn.execute(
                "SELECT person_id, display_name, target_profile, created_at FROM persons WHERE person_id = ?",
                (person_id,),
            ).fetchone()
            return dict(row)

    def update_person_target_profile(self, person_id: str, target_profile: str) -> bool:
        if target_profile not in ("adult_standard", "older_high_risk"):
            return False
        with self._connect() as conn:
            cur = conn.execute(
                "UPDATE persons SET target_profile = ? WHERE person_id = ?",
                (target_profile, person_id),
            )
            return cur.rowcount > 0

    def delete_person(self, person_id: str) -> bool:
        with self._connect() as conn:
            cur = conn.execute("DELETE FROM persons WHERE person_id = ?", (person_id,))
            return cur.rowcount > 0

    def list_persons(self) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT p.person_id, p.display_name, p.target_profile, p.created_at,
                       COUNT(DISTINCT b.batch_id) AS batch_count,
                       MIN(b.start_ts) AS start_ts,
                       MAX(b.end_ts) AS end_ts,
                       (
                           SELECT COUNT(DISTINCT cp.ts)
                           FROM batch_cgm_points cp
                           JOIN import_batches ib ON cp.batch_id = ib.batch_id
                           WHERE ib.person_id = p.person_id
                       ) AS unique_points
                FROM persons p
                LEFT JOIN import_batches b ON p.person_id = b.person_id
                GROUP BY p.person_id
                ORDER BY p.created_at ASC, p.rowid ASC
                """
            ).fetchall()
            return [dict(r) for r in rows]

    # ------------------------------------------------------------------
    # Batches: Preview (Dry-Run), Commit, Move Person, Delete (Lossless)
    # ------------------------------------------------------------------
    def list_batches(self, person_id: str) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT batch_id, person_id, file_hash, filename, source_type,
                       sampling_interval_min, start_ts, end_ts, n_rows, imported_at
                FROM import_batches
                WHERE person_id = ?
                ORDER BY start_ts ASC, imported_at ASC
                """,
                (person_id,),
            ).fetchall()
            return [dict(r) for r in rows]

    def preview_import(
        self,
        dataset: CGMDataset,
        filename: str,
        file_hash: str,
        person_name: str,
    ) -> Dict[str, Any]:
        """Dry-run pre-check before committing upload (duplicate hash + exact overlap calculation)."""
        clean_name = (person_name or "").strip()
        if not clean_name:
            raise ValueError("请输入或选择人名")
        if not dataset.points:
            raise ValueError("表格中无有效血糖记录")

        start_ts = dataset.points[0].timestamp.strftime("%Y-%m-%d %H:%M")
        end_ts = dataset.points[-1].timestamp.strftime("%Y-%m-%d %H:%M")
        new_ts_set = {p.timestamp.strftime("%Y-%m-%d %H:%M:%S") for p in dataset.points}

        existing_person = self.find_person_by_name(clean_name)
        if not existing_person:
            return {
                "person_name": clean_name,
                "person_id": None,
                "will_create_person": True,
                "duplicate_file": False,
                "filename": filename,
                "file_hash": file_hash,
                "start_ts": start_ts,
                "end_ts": end_ts,
                "sampling_interval_min": dataset.sampling_interval_min,
                "batch_points": len(new_ts_set),
                "overlapped_points": 0,
                "added_unique_points": len(new_ts_set),
                "existing_batches": 0,
                "existing_unique_points": 0,
            }

        pid = existing_person["person_id"]
        with self._connect() as conn:
            dup_row = (
                conn.execute(
                    "SELECT batch_id, filename, imported_at FROM import_batches WHERE person_id = ? AND file_hash = ? LIMIT 1",
                    (pid, file_hash),
                ).fetchone()
                if file_hash
                else None
            )
            existing_ts = {
                r["ts"]
                for r in conn.execute(
                    """
                    SELECT DISTINCT cp.ts
                    FROM batch_cgm_points cp
                    JOIN import_batches b ON cp.batch_id = b.batch_id
                    WHERE b.person_id = ?
                    """,
                    (pid,),
                ).fetchall()
            }
            batch_cnt = conn.execute(
                "SELECT COUNT(1) FROM import_batches WHERE person_id = ?",
                (pid,),
            ).fetchone()[0]

        overlap_cnt = len(new_ts_set & existing_ts)
        added_cnt = len(new_ts_set) - overlap_cnt
        return {
            "person_name": clean_name,
            "person_id": pid,
            "will_create_person": False,
            "duplicate_file": bool(dup_row),
            "duplicate_filename": dup_row["filename"] if dup_row else None,
            "filename": filename,
            "file_hash": file_hash,
            "start_ts": start_ts,
            "end_ts": end_ts,
            "sampling_interval_min": dataset.sampling_interval_min,
            "batch_points": len(new_ts_set),
            "overlapped_points": overlap_cnt,
            "added_unique_points": added_cnt,
            "existing_batches": int(batch_cnt),
            "existing_unique_points": len(existing_ts),
        }

    def import_dataset(
        self,
        dataset: CGMDataset,
        filename: str,
        person_name: Optional[str] = None,
        person_id: Optional[str] = None,
        file_hash: str = "",
        batch_id: Optional[str] = None,
        allow_duplicate_hash: bool = False,
        target_profile: str = "adult_standard",
    ) -> Dict[str, Any]:
        """Store batch points losslessly under `(batch_id, ts)` and associate with the person."""
        if not dataset.points:
            raise ValueError("导入的数据集没有有效血糖点")

        created_new = False
        if person_id:
            existing = self.get_person(person_id)
            if existing:
                pid = existing["person_id"]
                resolved_name = existing["display_name"]
            else:
                resolved_name = (person_name or person_id).strip()
                self.ensure_person(person_id, resolved_name, target_profile=target_profile)
                pid = person_id
                created_new = True
        else:
            rec = self.find_or_create_person_by_name(person_name or "", target_profile=target_profile)
            pid = rec["person_id"]
            resolved_name = rec["display_name"]
            created_new = bool(rec.get("created_new"))

        if file_hash and not allow_duplicate_hash:
            with self._connect() as conn:
                dup = conn.execute(
                    "SELECT filename FROM import_batches WHERE person_id = ? AND file_hash = ? LIMIT 1",
                    (pid, file_hash),
                ).fetchone()
                if dup:
                    raise ValueError(f"文件与「{resolved_name}」已存记录「{dup['filename']}」完全一致，无需重复导入")

        bid = batch_id or f"b_{uuid.uuid4().hex[:8]}"
        start_ts = dataset.points[0].timestamp.strftime("%Y-%m-%d %H:%M:%S")
        end_ts = dataset.points[-1].timestamp.strftime("%Y-%m-%d %H:%M:%S")
        now_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")

        with self._connect() as conn:
            before_unique = conn.execute(
                """
                SELECT COUNT(DISTINCT cp.ts)
                FROM batch_cgm_points cp
                JOIN import_batches b ON cp.batch_id = b.batch_id
                WHERE b.person_id = ?
                """,
                (pid,),
            ).fetchone()[0]

            conn.execute(
                """
                INSERT INTO import_batches (
                    batch_id, person_id, file_hash, filename, source_type,
                    sampling_interval_min, start_ts, end_ts, n_rows, imported_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    bid,
                    pid,
                    file_hash or "",
                    filename,
                    dataset.source_type,
                    float(dataset.sampling_interval_min),
                    start_ts,
                    end_ts,
                    len(dataset.points),
                    now_utc,
                ),
            )

            point_rows = [
                (
                    bid,
                    p.timestamp.strftime("%Y-%m-%d %H:%M:%S"),
                    round(float(p.glucose_mmol), 2),
                    p.note or "",
                )
                for p in dataset.points
            ]
            conn.executemany(
                """
                INSERT OR REPLACE INTO batch_cgm_points (batch_id, ts, glucose_mmol, note)
                VALUES (?, ?, ?, ?)
                """,
                point_rows,
            )

            if dataset.fingersticks:
                fs_rows = [
                    (
                        fs.bgm_id or f"fs_{uuid.uuid4().hex[:8]}",
                        pid,
                        fs.timestamp.strftime("%Y-%m-%d %H:%M:%S"),
                        round(float(fs.glucose_mmol), 2),
                        fs.tag or "CBG",
                        fs.source or "table_import",
                        bid,
                    )
                    for fs in dataset.fingersticks
                ]
                conn.executemany(
                    """
                    INSERT OR REPLACE INTO person_fingersticks
                        (bgm_id, person_id, ts, bgm_mmol, tag, source, batch_id)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    fs_rows,
                )

            after_unique = conn.execute(
                """
                SELECT COUNT(DISTINCT cp.ts)
                FROM batch_cgm_points cp
                JOIN import_batches b ON cp.batch_id = b.batch_id
                WHERE b.person_id = ?
                """,
                (pid,),
            ).fetchone()[0]

        added_unique = max(0, after_unique - before_unique)
        overlapped = max(0, len(dataset.points) - added_unique)
        return {
            "batch_id": bid,
            "person_id": pid,
            "person_name": resolved_name,
            "created_new_person": created_new,
            "filename": filename,
            "start_ts": start_ts[:16],
            "end_ts": end_ts[:16],
            "batch_points": len(dataset.points),
            "added_unique_points": added_unique,
            "overlapped_points": overlapped,
            "total_unique_points": after_unique,
            "batch_count": len(self.list_batches(pid)),
        }

    def move_batch_to_person(self, batch_id: str, target_person_name: str) -> Dict[str, Any]:
        """Losslessly reassign a mistakenly uploaded batch to another person (auto-creates if new)."""
        target = self.find_or_create_person_by_name(target_person_name)
        target_pid = target["person_id"]
        with self._connect() as conn:
            row = conn.execute(
                "SELECT batch_id, person_id, file_hash, filename FROM import_batches WHERE batch_id = ?",
                (batch_id,),
            ).fetchone()
            if not row:
                raise ValueError("未找到该导入批次")
            old_pid = row["person_id"]
            if old_pid == target_pid:
                return {"moved": False, "old_person_id": old_pid, "new_person_id": target_pid, "new_person_name": target["display_name"]}
            if row["file_hash"]:
                dup = conn.execute(
                    "SELECT filename FROM import_batches WHERE person_id = ? AND file_hash = ? LIMIT 1",
                    (target_pid, row["file_hash"]),
                ).fetchone()
                if dup:
                    raise ValueError(f"目标成员「{target['display_name']}」已存在完全相同的记录「{dup['filename']}」")

            conn.execute(
                "UPDATE import_batches SET person_id = ? WHERE batch_id = ?",
                (target_pid, batch_id),
            )
            conn.execute(
                "UPDATE person_fingersticks SET person_id = ? WHERE batch_id = ?",
                (target_pid, batch_id),
            )
        return {
            "moved": True,
            "batch_id": batch_id,
            "old_person_id": old_pid,
            "new_person_id": target_pid,
            "new_person_name": target["display_name"],
            "created_new_person": bool(target.get("created_new")),
        }

    def delete_batch(self, batch_id: str, person_id: Optional[str] = None) -> bool:
        """Lossless batch deletion: only deletes this batch's rows; overlapping timestamps in other batches survive untouched."""
        with self._connect() as conn:
            if person_id:
                cur = conn.execute(
                    "DELETE FROM import_batches WHERE batch_id = ? AND person_id = ?",
                    (batch_id, person_id),
                )
            else:
                cur = conn.execute("DELETE FROM import_batches WHERE batch_id = ?", (batch_id,))
            return cur.rowcount > 0

    def load_merged_dataset(
        self,
        person_id: str,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
    ) -> Tuple[CGMDataset, List[Dict[str, Any]]]:
        """
        Dynamically merge all batches belonging to `person_id`:
          - Same timestamp conflict -> latest imported batch wins (`imported_at DESC, rowid DESC`)
          - Preserves non-empty notes across overlapping batches
          - Optional `[start_date, end_date]` (`YYYY-MM-DD`) window slicing for synced metrics & events
        """
        batches = self.list_batches(person_id)
        with self._connect() as conn:
            params: List[Any] = [person_id]
            where_clause = "b.person_id = ?"
            if start_date:
                where_clause += " AND cp.ts >= ?"
                params.append(f"{start_date} 00:00:00")
            if end_date:
                where_clause += " AND cp.ts <= ?"
                params.append(f"{end_date} 23:59:59")

            # Order oldest -> newest batch per timestamp so newer batch overwrites glucose while keeping non-empty note
            rows = conn.execute(
                f"""
                SELECT cp.ts, cp.glucose_mmol, cp.note, b.sampling_interval_min, b.batch_id, b.imported_at
                FROM batch_cgm_points cp
                JOIN import_batches b ON cp.batch_id = b.batch_id
                WHERE {where_clause}
                ORDER BY cp.ts ASC, b.imported_at ASC, b.rowid ASC
                """,
                params,
            ).fetchall()

            fs_params: List[Any] = [person_id]
            fs_where = "person_id = ?"
            if start_date:
                fs_where += " AND ts >= ?"
                fs_params.append(f"{start_date} 00:00:00")
            if end_date:
                fs_where += " AND ts <= ?"
                fs_params.append(f"{end_date} 23:59:59")
            fs_rows = conn.execute(
                f"""
                SELECT bgm_id, ts, bgm_mmol, tag, source, batch_id
                FROM person_fingersticks
                WHERE {fs_where}
                ORDER BY ts ASC
                """,
                fs_params,
            ).fetchall()

        merged_map: Dict[str, Dict[str, Any]] = {}
        for r in rows:
            ts = r["ts"]
            prev = merged_map.get(ts)
            note = r["note"] or (prev["note"] if prev else "")
            merged_map[ts] = {
                "ts": ts,
                "glucose_mmol": float(r["glucose_mmol"]),
                "note": note,
                "sampling_interval_min": float(r["sampling_interval_min"]),
            }

        points: List[CGMPoint] = [
            CGMPoint(
                timestamp=datetime.strptime(v["ts"], "%Y-%m-%d %H:%M:%S"),
                glucose_mmol=v["glucose_mmol"],
                note=v["note"],
            )
            for v in merged_map.values()
        ]
        fingersticks: List[FingerstickPoint] = [
            FingerstickPoint(
                timestamp=datetime.strptime(r["ts"], "%Y-%m-%d %H:%M:%S"),
                glucose_mmol=float(r["bgm_mmol"]),
                tag=r["tag"] or "随机",
                bgm_id=r["bgm_id"] or "",
                source=r["source"] or "manual_local",
            )
            for r in fs_rows
        ]
        interval = _estimate_sampling_interval_min(points) if points else (batches[0]["sampling_interval_min"] if batches else 3.0)
        batch_starts = [b["start_ts"][:16] for b in batches]
        ds = CGMDataset(
            dataset_id=person_id,
            source_type="person_archive",
            points=points,
            sampling_interval_min=interval,
            fingersticks=fingersticks,
            deid_applied=True,
            deid_notes=[f"本地 SQLite 成员档案（共 {len(batches)} 段导入，按时间戳动态去重合并）。"],
            ingestion_warnings=[],
            metadata={
                "unit": "mmol/L",
                "batch_count": str(len(batches)),
                "batch_starts_json": json.dumps(batch_starts),
            },
        )
        return ds, batches

    # ------------------------------------------------------------------
    # Unified Person Fingersticks (replaces scattered bgm_*.json)
    # ------------------------------------------------------------------
    def add_manual_fingerstick(
        self,
        person_id: str,
        timestamp_str: str,
        bgm_mmol: float,
        tag: str = "空腹",
        bgm_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        dt = None
        for fmt in ("%Y-%m-%d %H:%M", "%Y-%m-%dT%H:%M", "%Y-%m-%d %H:%M:%S", "%Y/%m/%d %H:%M"):
            try:
                dt = datetime.strptime(timestamp_str.strip(), fmt)
                break
            except ValueError:
                pass
        if dt is None:
            raise ValueError(f"无法解析时间：{timestamp_str}（请使用 YYYY-MM-DD HH:MM）")
        val = round(float(bgm_mmol), 1)
        if not (1.0 <= val <= 33.3):
            raise ValueError(f"指尖血数值 {val} mmol/L 超出合理生理范围（1.0–33.3 mmol/L）")

        clean_tag = (tag or "随机").strip() or "随机"
        bid = bgm_id or f"bgm_{uuid.uuid4().hex[:8]}"
        ts_full = dt.strftime("%Y-%m-%d %H:%M:%S")
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO person_fingersticks
                    (bgm_id, person_id, ts, bgm_mmol, tag, source, batch_id)
                VALUES (?, ?, ?, ?, ?, 'manual_local', NULL)
                """,
                (bid, person_id, ts_full, val, clean_tag),
            )
        return {
            "bgm_id": bid,
            "person_id": person_id,
            "timestamp": dt.strftime("%Y-%m-%d %H:%M"),
            "bgm_mmol": val,
            "tag": clean_tag,
            "source": "manual_local",
        }

    def delete_fingerstick(self, person_id: str, bgm_id: str) -> bool:
        with self._connect() as conn:
            cur = conn.execute(
                "DELETE FROM person_fingersticks WHERE person_id = ? AND bgm_id = ?",
                (person_id, bgm_id),
            )
            return cur.rowcount > 0

    def list_fingersticks(self, person_id: str) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT bgm_id, ts, bgm_mmol, tag, source FROM person_fingersticks WHERE person_id = ? ORDER BY ts ASC",
                (person_id,),
            ).fetchall()
            return [
                {
                    "bgm_id": r["bgm_id"],
                    "timestamp": r["ts"][:16],
                    "bgm_mmol": float(r["bgm_mmol"]),
                    "tag": r["tag"],
                    "source": r["source"],
                }
                for r in rows
            ]

    # ------------------------------------------------------------------
    # Unified Person Meals (replaces scattered meals_*.json)
    # ------------------------------------------------------------------
    def list_meals(self, person_id: str) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT meal_id, ts, raw_text, meal_type, food_tags_json,
                       staple_category, carb_tier, extractor, source,
                       exercise, sleep_note, special_event
                FROM person_meals
                WHERE person_id = ?
                ORDER BY ts ASC
                """,
                (person_id,),
            ).fetchall()
            out = []
            for r in rows:
                try:
                    tags = json.loads(r["food_tags_json"] or "[]")
                except Exception:
                    tags = []
                out.append(
                    {
                        "meal_id": r["meal_id"],
                        "timestamp": r["ts"][:16],
                        "raw_text": r["raw_text"],
                        "meal_type": r["meal_type"],
                        "food_tags": tags,
                        "staple_category": r["staple_category"],
                        "carb_tier": r["carb_tier"],
                        "extractor": r["extractor"],
                        "source": r["source"],
                        "exercise": r["exercise"] or "",
                        "sleep_note": r["sleep_note"] or "",
                        "special_event": r["special_event"] or "",
                    }
                )
            return out

    def save_meal(self, person_id: str, rec: Dict[str, Any]) -> Dict[str, Any]:
        ts_str = rec["timestamp"]
        ts_full = ts_str if len(ts_str) == 19 else f"{ts_str}:00"
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO person_meals (
                    meal_id, person_id, ts, raw_text, meal_type,
                    food_tags_json, staple_category, carb_tier, extractor, source,
                    exercise, sleep_note, special_event
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    rec["meal_id"],
                    person_id,
                    ts_full,
                    rec["raw_text"],
                    rec["meal_type"],
                    json.dumps(rec.get("food_tags") or [], ensure_ascii=False),
                    rec["staple_category"],
                    rec["carb_tier"],
                    rec.get("extractor") or "deterministic_lexicon",
                    rec.get("source") or "manual_5s",
                    str(rec.get("exercise") or ""),
                    str(rec.get("sleep_note") or ""),
                    str(rec.get("special_event") or ""),
                ),
            )
        return rec

    def delete_meal(self, person_id: str, meal_id: str) -> bool:
        with self._connect() as conn:
            cur = conn.execute(
                "DELETE FROM person_meals WHERE person_id = ? AND meal_id = ?",
                (person_id, meal_id),
            )
            return cur.rowcount > 0

    # ------------------------------------------------------------------
    # Structured Health Memories (backward-compatible person_notes)
    # ------------------------------------------------------------------
    def list_person_notes(self, person_id: str, include_archived: bool = True) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            if include_archived:
                rows = conn.execute(
                    """
                    SELECT note_id, content, category, source, status, created_at, updated_at
                    FROM person_notes
                    WHERE person_id = ?
                    ORDER BY CASE status WHEN 'active' THEN 0 WHEN 'temporary' THEN 1 ELSE 2 END,
                             created_at ASC
                    """,
                    (person_id,),
                ).fetchall()
            else:
                rows = conn.execute(
                    """
                    SELECT note_id, content, category, source, status, created_at, updated_at
                    FROM person_notes
                    WHERE person_id = ? AND status != 'archived'
                    ORDER BY CASE status WHEN 'active' THEN 0 ELSE 1 END,
                             created_at ASC
                    """,
                    (person_id,),
                ).fetchall()
            return [
                {
                    "note_id": r["note_id"],
                    "content": r["content"],
                    "category": r["category"] or "其他",
                    "source": r["source"] or "user",
                    "status": r["status"] or "active",
                    "created_at": r["created_at"],
                    "updated_at": r["updated_at"] or r["created_at"],
                }
                for r in rows
            ]

    def add_person_note(
        self,
        person_id: str,
        content: str,
        category: str = "其他",
        source: str = "user",
        status: str = "active",
        replace_note_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        clean = str(content or "").strip()[:200]
        if not clean:
            raise ValueError("备注内容不能为空")
        clean_cat = str(category or "其他").strip() or "其他"
        clean_src = str(source or "user").strip() if source in ("user", "doctor", "device") else "user"
        clean_status = str(status or "active").strip() if status in ("active", "temporary", "archived") else "active"
        if clean_cat == "临时变化" and status == "active":
            clean_status = "temporary"
        note_id = f"note_{uuid.uuid4().hex[:10]}"
        now_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        with self._connect() as conn:
            if replace_note_id:
                conn.execute(
                    """
                    UPDATE person_notes SET status = 'archived', updated_at = ?
                    WHERE person_id = ? AND note_id = ?
                    """,
                    (now_utc, person_id, replace_note_id),
                )
            conn.execute(
                """
                INSERT INTO person_notes (note_id, person_id, content, category, source, status, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (note_id, person_id, clean, clean_cat, clean_src, clean_status, now_utc, now_utc),
            )
        return {
            "note_id": note_id,
            "content": clean,
            "category": clean_cat,
            "source": clean_src,
            "status": clean_status,
            "created_at": now_utc,
            "updated_at": now_utc,
        }

    def update_person_note_status(self, person_id: str, note_id: str, status: str) -> bool:
        if status not in ("active", "temporary", "archived"):
            raise ValueError("无效的记忆状态")
        now_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        with self._connect() as conn:
            cur = conn.execute(
                """
                UPDATE person_notes SET status = ?, updated_at = ?
                WHERE person_id = ? AND note_id = ?
                """,
                (status, now_utc, person_id, note_id),
            )
            return cur.rowcount > 0

    def delete_person_note(self, person_id: str, note_id: str) -> bool:
        with self._connect() as conn:
            cur = conn.execute(
                "DELETE FROM person_notes WHERE person_id = ? AND note_id = ?",
                (person_id, note_id),
            )
            return cur.rowcount > 0

    # ------------------------------------------------------------------
    # Lightweight Observation Tasks (V2.0)
    # ------------------------------------------------------------------
    def list_observation_tasks(self, person_id: str) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT task_id, slot, title, description, status, created_at, updated_at
                FROM observation_tasks
                WHERE person_id = ?
                ORDER BY CASE status WHEN 'active' THEN 0 WHEN 'done' THEN 1 ELSE 2 END,
                         created_at DESC
                """,
                (person_id,),
            ).fetchall()
            return [dict(r) for r in rows]

    def add_observation_task(
        self,
        person_id: str,
        title: str,
        description: str,
        slot: str = "",
        status: str = "active",
    ) -> Dict[str, Any]:
        clean_title = str(title or "").strip()[:80]
        clean_desc = str(description or "").strip()[:240]
        if not clean_title:
            raise ValueError("观察项标题不能为空")
        clean_slot = str(slot or "").strip()[:40]
        clean_status = status if status in ("active", "done", "dismissed") else "active"
        now_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        task_id = f"obs_{uuid.uuid4().hex[:10]}"
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO observation_tasks (task_id, person_id, slot, title, description, status, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (task_id, person_id, clean_slot, clean_title, clean_desc, clean_status, now_utc, now_utc),
            )
        return {
            "task_id": task_id,
            "slot": clean_slot,
            "title": clean_title,
            "description": clean_desc,
            "status": clean_status,
            "created_at": now_utc,
            "updated_at": now_utc,
        }

    def update_observation_task_status(self, person_id: str, task_id: str, status: str) -> bool:
        if status not in ("active", "done", "dismissed"):
            raise ValueError("无效的观察项状态")
        now_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        with self._connect() as conn:
            cur = conn.execute(
                """
                UPDATE observation_tasks SET status = ?, updated_at = ?
                WHERE person_id = ? AND task_id = ?
                """,
                (status, now_utc, person_id, task_id),
            )
            return cur.rowcount > 0

    def delete_observation_task(self, person_id: str, task_id: str) -> bool:
        with self._connect() as conn:
            cur = conn.execute(
                "DELETE FROM observation_tasks WHERE person_id = ? AND task_id = ?",
                (person_id, task_id),
            )
            return cur.rowcount > 0

    # ------------------------------------------------------------------
    # Doctor Visit Feedback Records (V2.0)
    # ------------------------------------------------------------------
    def list_doctor_visits(self, person_id: str) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT visit_id, visit_date, questions_json, doctor_feedback, next_focus, created_at
                FROM doctor_visits
                WHERE person_id = ?
                ORDER BY visit_date DESC, created_at DESC
                """,
                (person_id,),
            ).fetchall()
            out = []
            for r in rows:
                try:
                    qs = json.loads(r["questions_json"] or "[]")
                except Exception:
                    qs = []
                out.append(
                    {
                        "visit_id": r["visit_id"],
                        "visit_date": r["visit_date"],
                        "questions": qs if isinstance(qs, list) else [],
                        "doctor_feedback": r["doctor_feedback"],
                        "next_focus": r["next_focus"],
                        "source": "doctor",
                        "created_at": r["created_at"],
                    }
                )
            return out

    def add_doctor_visit(
        self,
        person_id: str,
        visit_date: str,
        doctor_feedback: str,
        questions: Optional[List[str]] = None,
        next_focus: str = "",
    ) -> Dict[str, Any]:
        clean_date = str(visit_date or "").strip()[:10]
        clean_fb = str(doctor_feedback or "").strip()[:600]
        clean_focus = str(next_focus or "").strip()[:200]
        if not clean_date or not clean_fb:
            raise ValueError("请填写复诊日期和医生原话反馈")
        clean_qs = [str(q).strip()[:200] for q in (questions or []) if str(q).strip()][:5]
        visit_id = f"visit_{uuid.uuid4().hex[:10]}"
        now_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO doctor_visits (visit_id, person_id, visit_date, questions_json, doctor_feedback, next_focus, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    visit_id,
                    person_id,
                    clean_date,
                    json.dumps(clean_qs, ensure_ascii=False),
                    clean_fb,
                    clean_focus,
                    now_utc,
                ),
            )
        return {
            "visit_id": visit_id,
            "visit_date": clean_date,
            "questions": clean_qs,
            "doctor_feedback": clean_fb,
            "next_focus": clean_focus,
            "source": "doctor",
            "created_at": now_utc,
        }

    def delete_doctor_visit(self, person_id: str, visit_id: str) -> bool:
        with self._connect() as conn:
            cur = conn.execute(
                "DELETE FROM doctor_visits WHERE person_id = ? AND visit_id = ?",
                (person_id, visit_id),
            )
            return cur.rowcount > 0

    def get_care_tips_by_triggers(self, trigger_keys: List[str]) -> List[Dict[str, Any]]:
        if not trigger_keys:
            return []
        ordered_keys = []
        for k in trigger_keys:
            if k and k not in ordered_keys:
                ordered_keys.append(k)
        if not ordered_keys:
            return []
        placeholders = ",".join("?" for _ in ordered_keys)
        with self._connect() as conn:
            rows = conn.execute(
                f"""
                SELECT tip_id, trigger_key, title, content, source
                FROM care_knowledge
                WHERE trigger_key IN ({placeholders})
                """,
                tuple(ordered_keys),
            ).fetchall()
        by_key: Dict[str, List[Dict[str, Any]]] = {}
        for r in rows:
            by_key.setdefault(r["trigger_key"], []).append(dict(r))
        seen_ids = set()
        out: List[Dict[str, Any]] = []
        for k in ordered_keys:
            for item in by_key.get(k, []):
                if item["tip_id"] not in seen_ids:
                    seen_ids.add(item["tip_id"])
                    out.append(item)
        return out


def match_care_triggers(analysis: Dict[str, Any]) -> List[str]:
    """Deterministically match home-care knowledge triggers from an analysis bundle."""
    rm = analysis.get("raw_metrics") or {}
    ep = analysis.get("episodes") or {}
    qc = analysis.get("qc_report") or {}
    fs = qc.get("fingersticks") or {}
    warmup = qc.get("warmup_24h") or {}

    triggers: List[str] = []
    if ep.get("confirmed_clinical_hypo_count", 0) > 0 or rm.get("tbr2_pct", 0) > 0:
        triggers.append("true_hypo")
    if ep.get("likely_compression_count", 0) > 0:
        triggers.append("night_compression")
    if ep.get("steady_hyper_count", 0) > 0 or rm.get("tar_total_pct", 0) > 25.0:
        triggers.append("steady_hyper")
    bias = fs.get("steady_bias_bgm_minus_cgm_mmol")
    if bias is not None and abs(float(bias)) >= 0.5:
        triggers.append("probe_bias")
    if warmup.get("has_warmup_bias") or ep.get("warmup_artifact_high_count", 0) > 0:
        triggers.append("warmup_24h")
    if len(ep.get("rebound_after_low_chains") or []) > 0:
        triggers.append("rebound_chain")
    if float(rm.get("cv_pct", 0.0) or 0.0) > 36.0:
        triggers.append("high_variability")
    if rm.get("target_profile") == "older_high_risk":
        triggers.append("older_high_risk")

    issue_triggers = [t for t in triggers if t != "older_high_risk"]
    if not issue_triggers:
        triggers.append("general_stable")
    return triggers[:4]


# Backward-compatible alias
LongitudinalArchiveStore = PersonArchiveStore
DEFAULT_ARCHIVE_PROFILE = DEFAULT_PERSON_ID
