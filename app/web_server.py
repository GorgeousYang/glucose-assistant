from email.parser import BytesParser
from email.policy import default as email_default
import json
import mimetypes
import os
import re
import sys
import tempfile
import threading
import uuid
from datetime import datetime, timedelta
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

IS_FROZEN = getattr(sys, "frozen", False)
_SOURCE_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BUNDLE_DIR = getattr(sys, "_MEIPASS", _SOURCE_ROOT)
APP_HOME_DIR = os.path.dirname(sys.executable) if IS_FROZEN else _SOURCE_ROOT
ROOT_DIR = APP_HOME_DIR
if not IS_FROZEN and _SOURCE_ROOT not in sys.path:
    sys.path.insert(0, _SOURCE_ROOT)

from glycobridge.agent.brief import generate_previsit_brief
from glycobridge.agent.llm_client import LLMConfig
from glycobridge.agent.qa_agent import (
    answer_user_query,
    build_dynamic_starter_prompts,
)
from glycobridge.engine.archive_store import (
    PersonArchiveStore,
    compute_bytes_sha256,
    match_care_triggers,
)
from glycobridge.engine.investigations import run_pattern_investigations
from glycobridge.engine.meals import extract_meal_structure
from glycobridge.engine.metrics import (
    TARGET_PROFILES,
    build_daily_overview,
    detect_wear_segments,
)
from glycobridge.engine.pipeline import analyze_dataset
from glycobridge.engine.v2_features import (
    MEMORY_CATEGORIES,
    build_candidate_visit_questions,
    build_cross_period_review,
    detect_memory_conflict,
    generate_observation_candidates,
)
from glycobridge.ingest.loaders import auto_load_file
from glycobridge.telemetry import log_telemetry_event

STATIC_DIR = os.path.join(BUNDLE_DIR, "app", "static")
DATA_DIR = os.environ.get("GLYCOBRIDGE_DATA_DIR") or os.path.join(APP_HOME_DIR, "data")
DEFAULT_REAL_CSV = os.path.join(DATA_DIR, "real_t2d_3min_deid.csv")
SHANGHAI_DIR = os.path.join(DATA_DIR, "shanghai_t2dm")
ARCHIVE_DB_PATH = os.path.join(DATA_DIR, "patient_archive.db")

os.makedirs(DATA_DIR, exist_ok=True)
STORE = PersonArchiveStore(ARCHIVE_DB_PATH)


def _natural_sort_key(s: str):
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", s)]


def _file_sha256(path: str) -> str:
    with open(path, "rb") as f:
        return compute_bytes_sha256(f.read())


def _bootstrap_initial_persons() -> None:
    """
    Seed database once when empty:
      - Primary demo member `示例成员` (pure synthetic 3-min demo trace + synthetic fingersticks & meals)
      - Public cohort `P1`–`P19` imported as normal first-class persons (batches tagged `source_type='shanghai_t2dm'`
        so they can be batch-deleted from SQLite in one statement after debugging).
    """
    if STORE.list_persons():
        return

    # 1. Seed 示例成员
    if os.path.exists(DEFAULT_REAL_CSV):
        ds = auto_load_file(DEFAULT_REAL_CSV, pdf_path=None, dataset_id="person_baba")
        STORE.import_dataset(
            ds,
            filename="合成演示数据 · 2026-11-15 至 2026-11-30",
            person_id="person_baba",
            person_name="示例成员",
            file_hash=_file_sha256(DEFAULT_REAL_CSV),
            batch_id="seed_baba_1115_1130",
        )
        # Import any existing seeded manual fingersticks into SQLite person_fingersticks
        for fname in ("bgm_personal_archive.json", "bgm_real_t2d_3min_deid.json"):
            fpath = os.path.join(DATA_DIR, fname)
            if os.path.exists(fpath):
                try:
                    with open(fpath, "r", encoding="utf-8") as f:
                        rows = json.load(f)
                    for r in rows:
                        STORE.add_manual_fingerstick(
                            "person_baba",
                            r["timestamp"],
                            float(r["bgm_mmol"]),
                            tag=r.get("tag", "随机"),
                            bgm_id=r.get("bgm_id"),
                        )
                    break
                except Exception:
                    pass
        # Import any existing saved meals into SQLite person_meals
        for fname in ("meals_personal_archive.json", "meals_real_t2d_3min_deid.json"):
            fpath = os.path.join(DATA_DIR, fname)
            if os.path.exists(fpath):
                try:
                    with open(fpath, "r", encoding="utf-8") as f:
                        rows = json.load(f)
                    for r in rows:
                        STORE.save_meal("person_baba", r)
                    break
                except Exception:
                    pass

    # 2. Seed P1-P19 as normal persons
    if os.path.isdir(SHANGHAI_DIR):
        for fname in sorted(os.listdir(SHANGHAI_DIR), key=_natural_sort_key):
            if fname.startswith("_") or not fname.lower().endswith((".csv", ".xlsx")):
                continue
            fpath = os.path.join(SHANGHAI_DIR, fname)
            pid_short = os.path.splitext(fname)[0]
            person_id = f"person_{pid_short.lower()}"
            try:
                ds = auto_load_file(fpath, pdf_path=None, dataset_id=person_id)
                if len(ds.points) < 10:
                    continue
                STORE.import_dataset(
                    ds,
                    filename=fname,
                    person_id=person_id,
                    person_name=pid_short,
                    file_hash=_file_sha256(fpath),
                    batch_id=f"seed_{pid_short.lower()}",
                )
            except Exception:
                continue


_bootstrap_initial_persons()

# In-memory cache keyed by (person_id, target_profile, start_date, end_date)
_ANALYSIS_CACHE = {}
_FULL_META_CACHE = {}


def _invalidate_person_cache(person_id: str) -> None:
    for k in list(_ANALYSIS_CACHE.keys()):
        if k[0] == person_id:
            del _ANALYSIS_CACHE[k]
    for k in list(_FULL_META_CACHE.keys()):
        if k[0] == person_id:
            del _FULL_META_CACHE[k]


def _get_full_meta(real_id: str, eff_profile: str, full_ds, saved_meals):
    mkey = (real_id, eff_profile)
    if mkey in _FULL_META_CACHE:
        return _FULL_META_CACHE[mkey]

    cached_full = _ANALYSIS_CACHE.get((real_id, eff_profile, "", ""))
    if cached_full and cached_full.get("analysis"):
        full_ana = cached_full["analysis"]
    else:
        full_ana = analyze_dataset(
            full_ds,
            target_profile=eff_profile,
            saved_meals=saved_meals,
            manual_fingersticks=None,
        )

    day_acc = {}
    for p in full_ds.points:
        dstr = p.timestamp.strftime("%Y-%m-%d")
        day_acc.setdefault(dstr, []).append(p.glucose_mmol)
    all_days = [
        {"date": d, "mg_mmol": round(sum(vs) / len(vs), 1)}
        for d, vs in sorted(day_acc.items())
    ]
    segments = detect_wear_segments(full_ds.points, gap_hours=24.0)
    art_ts_set = set((full_ana.get("qc_report") or {}).get("artifact_timestamps") or [])
    full_art_indices = {
        idx
        for idx, p in enumerate(full_ds.points)
        if p.timestamp.strftime("%Y-%m-%d %H:%M") in art_ts_set
    }
    daily_overview = build_daily_overview(
        full_ds.points, exclude_indices=full_art_indices, bin_minutes=20
    )
    baseline_agp_p50 = [
        {"label": r["label"], "p50": r["p50"]} for r in (full_ana.get("agp_profile") or [])
    ]
    baseline_agp_p50_qc = [
        {"label": r["label"], "p50": r["p50"]}
        for r in (full_ana.get("qc_filtered_agp_profile") or [])
    ]

    full_date_range = {
        "min_date": full_ds.points[0].timestamp.strftime("%Y-%m-%d"),
        "max_date": full_ds.points[-1].timestamp.strftime("%Y-%m-%d"),
        "all_days": all_days,
        "segments": segments,
        "daily_overview": daily_overview,
        "baseline_agp_p50": baseline_agp_p50,
        "baseline_agp_p50_qc": baseline_agp_p50_qc,
    }
    _FULL_META_CACHE[mkey] = (full_date_range, full_ana)
    return full_date_range, full_ana


def _list_person_items():
    items = []
    for p in STORE.list_persons():
        if p["batch_count"] and p["start_ts"] and p["end_ts"]:
            span = f"{p['start_ts'][5:10]}–{p['end_ts'][5:10]}"
            lbl = f"{p['display_name']}（{p['batch_count']} 份 · {span}）"
        else:
            lbl = f"{p['display_name']}（空）"
        items.append(
            {
                "id": p["person_id"],
                "display_name": p["display_name"],
                "target_profile": p["target_profile"],
                "label": lbl,
                "batch_count": p["batch_count"],
                "unique_points": p["unique_points"],
            }
        )
    return items


def _default_person_id() -> str:
    items = _list_person_items()
    return items[0]["id"] if items else ""


def _resolve_person(person_id: str):
    items = _list_person_items()
    if not items:
        return None
    if person_id in ("real_t2d_3min_deid", "personal_archive"):
        for it in items:
            if it["id"] == "person_baba":
                return it
    for it in items:
        if it["id"] == person_id:
            return it
    return items[0]


def _get_analysis_bundle(
    person_id: str,
    target_profile: str = "",
    start_date: str = "",
    end_date: str = "",
    default_window: str = "",
):
    meta = _resolve_person(person_id)
    if not meta:
        return {"empty": True, "no_persons": True, "points": [], "analysis": None, "_raw_points": []}

    real_id = meta["id"]
    eff_profile = target_profile if target_profile in ("adult_standard", "older_high_risk") else meta["target_profile"]
    sd = (start_date or "").strip()
    ed = (end_date or "").strip()

    # Fast path if already cached under exact manual dates
    if not (not sd and not ed and default_window == "auto"):
        key = (real_id, eff_profile, sd, ed)
        if key in _ANALYSIS_CACHE:
            return _ANALYSIS_CACHE[key]

    # Load full timeline metadata first so curve date controls always know all available dates/segments
    full_ds, batches = STORE.load_merged_dataset(real_id)
    if not full_ds.points:
        return {
            "empty": True,
            "no_persons": False,
            "person_id": real_id,
            "display_name": meta["display_name"],
            "target_profile": eff_profile,
            "archive_batches": batches,
            "points": [],
            "analysis": None,
            "_raw_points": [],
        }

    saved_meals = STORE.list_meals(real_id)
    full_date_range, full_ana = _get_full_meta(real_id, eff_profile, full_ds, saved_meals)

    preset = "all" if (not sd and not ed) else "custom"
    if not sd and not ed and default_window == "auto":
        segments = full_date_range.get("segments") or []
        latest_seg = segments[-1] if segments else None
        if latest_seg:
            seg_s = datetime.strptime(latest_seg["start_date"], "%Y-%m-%d")
            seg_e = datetime.strptime(latest_seg["end_date"], "%Y-%m-%d")
            span_cal = (seg_e - seg_s).days + 1
            if span_cal > 7:
                sd = (seg_e - timedelta(days=6)).strftime("%Y-%m-%d")
                ed = latest_seg["end_date"]
                preset = "7d"
            elif len(segments) >= 2:
                sd = latest_seg["start_date"]
                ed = latest_seg["end_date"]
                preset = "segment"
            else:
                sd = ""
                ed = ""
                preset = "all"

    key = (real_id, eff_profile, sd, ed)
    if key in _ANALYSIS_CACHE:
        cached = _ANALYSIS_CACHE[key]
        if cached.get("active_window"):
            cached["active_window"]["preset"] = preset
        return cached

    if sd or ed:
        ds, _ = STORE.load_merged_dataset(real_id, start_date=sd or None, end_date=ed or None)
        if not ds.points:
            # Selected sub-range has no points: return empty-window marker gracefully
            return {
                "empty_window": True,
                "empty": False,
                "person_id": real_id,
                "display_name": meta["display_name"],
                "target_profile": eff_profile,
                "full_date_range": full_date_range,
                "active_window": {"start_date": sd, "end_date": ed, "is_filtered": True, "preset": preset},
                "points": [],
                "analysis": None,
                "_raw_points": [],
            }
        ana = analyze_dataset(
            ds,
            target_profile=eff_profile,
            saved_meals=saved_meals,
            manual_fingersticks=None,
        )
    else:
        ds = full_ds
        ana = full_ana

    active_win = {"start_date": sd, "end_date": ed, "is_filtered": bool(sd or ed), "preset": preset}
    ana["archive_batches"] = batches
    ana["display_name"] = meta["display_name"]
    ana["full_date_range"] = full_date_range
    ana["active_window"] = active_win

    step = 1 if len(ds.points) <= 30000 else max(1, len(ds.points) // 15000)
    pts = [
        {
            "t": p.timestamp.strftime("%Y-%m-%d %H:%M"),
            "g": p.glucose_mmol,
            "n": p.note,
        }
        for p in ds.points[::step]
    ]
    bundle = {
        "empty": False,
        "empty_window": False,
        "person_id": real_id,
        "display_name": meta["display_name"],
        "target_profile": eff_profile,
        "full_date_range": full_date_range,
        "active_window": active_win,
        "points": pts,
        "analysis": ana,
        "_raw_points": ds.points,
    }
    _ANALYSIS_CACHE[key] = bundle
    return bundle


def _llm_config_from_body(body: dict) -> LLMConfig:
    api_key = (
        (body.get("api_key") or "").strip()
        or os.getenv("GLYCOBRIDGE_API_KEY")
        or os.getenv("DEEPSEEK_API_KEY")
        or os.getenv("OPENAI_API_KEY")
        or None
    )
    base_url = (body.get("base_url") or os.getenv("GLYCOBRIDGE_BASE_URL") or "https://api.deepseek.com/v1").strip()
    model = (body.get("model") or os.getenv("GLYCOBRIDGE_MODEL") or "deepseek-flash").strip()
    return LLMConfig(api_key=api_key, base_url=base_url, model=model)


def _parse_multipart_upload(headers, rfile):
    content_type = headers.get("Content-Type", "")
    if "multipart/form-data" not in content_type:
        raise ValueError("Expected multipart/form-data")
    length = int(headers.get("Content-Length", "0"))
    raw_body = rfile.read(length)
    header_bytes = f"Content-Type: {content_type}\r\nMIME-Version: 1.0\r\n\r\n".encode("utf-8")
    msg = BytesParser(policy=email_default).parsebytes(header_bytes + raw_body)

    data_filename, data_bytes, person_name = None, None, ""
    for part in msg.iter_parts():
        name = part.get_param("name", header="content-disposition")
        fname = part.get_filename()
        if name == "data_file" and fname:
            data_filename = os.path.basename(fname)
            data_bytes = part.get_payload(decode=True)
        elif name == "person_name":
            person_name = (part.get_content() or "").strip()

    if not data_filename or not data_bytes:
        raise ValueError("请选择 .xlsx 或 .csv 表格")
    ext = os.path.splitext(data_filename)[1].lower()
    if ext not in (".xlsx", ".csv"):
        raise ValueError("仅支持 .xlsx 或 .csv 表格")

    safe_name = re.sub(r"[^\w\-. \u4e00-\u9fff]", "_", data_filename)
    file_hash = compute_bytes_sha256(data_bytes)
    with tempfile.NamedTemporaryFile(delete=False, suffix=ext) as tf:
        tf.write(data_bytes)
        tmp_path = tf.name
    try:
        ds = auto_load_file(tmp_path, pdf_path=None, dataset_id="pending")
        if len(ds.points) < 10:
            raise ValueError(f"有效血糖数据仅 {len(ds.points)} 行（需 ≥10 行）")
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)

    return ds, safe_name, file_hash, person_name


class GlycoBridgeHandler(BaseHTTPRequestHandler):
    """Unified Person-Centric Clinical Web Workbench (Evaluation decoupled into eval_suite/)."""

    def log_message(self, format, *args):
        pass

    def _send_json(self, data, status=200):
        raw = json.dumps(data, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(raw)

    def _read_json(self):
        length = int(self.headers.get("Content-Length", "0"))
        if length <= 0:
            return {}
        return json.loads(self.rfile.read(length).decode("utf-8"))

    def do_GET(self):
        parsed = urlparse(self.path)
        path = parsed.path

        if path in ("/api/datasets", "/api/profiles"):
            items = _list_person_items()
            return self._send_json(
                {
                    "datasets": items,
                    "default_dataset_id": items[0]["id"] if items else "",
                    "target_profiles": TARGET_PROFILES,
                }
            )

        if path == "/api/person_notes":
            qs = parse_qs(parsed.query)
            did = qs.get("dataset_id", [_default_person_id()])[0]
            if not did:
                return self._send_json({"notes": [], "categories": list(MEMORY_CATEGORIES)})
            return self._send_json({"notes": STORE.list_person_notes(did), "categories": list(MEMORY_CATEGORIES)})

        if path == "/api/observations":
            qs = parse_qs(parsed.query)
            did = qs.get("dataset_id", [_default_person_id()])[0]
            prof = qs.get("target_profile", [""])[0]
            sd = qs.get("start_date", [""])[0]
            ed = qs.get("end_date", [""])[0]
            if not did:
                return self._send_json({"tasks": [], "candidates": []})
            tasks = STORE.list_observation_tasks(did)
            candidates = []
            try:
                bundle = _get_analysis_bundle(did, prof, start_date=sd, end_date=ed)
                if bundle.get("analysis"):
                    candidates = generate_observation_candidates(bundle["analysis"], tasks)
            except Exception:
                candidates = []
            return self._send_json({"tasks": tasks, "candidates": candidates})

        if path == "/api/visits":
            qs = parse_qs(parsed.query)
            did = qs.get("dataset_id", [_default_person_id()])[0]
            prof = qs.get("target_profile", [""])[0]
            sd = qs.get("start_date", [""])[0]
            ed = qs.get("end_date", [""])[0]
            if not did:
                return self._send_json({"visits": [], "candidate_questions": []})
            visits = STORE.list_doctor_visits(did)
            cand_qs = []
            try:
                bundle = _get_analysis_bundle(did, prof, start_date=sd, end_date=ed)
                if bundle.get("analysis"):
                    tasks = STORE.list_observation_tasks(did)
                    cand_qs = build_candidate_visit_questions(bundle["analysis"], tasks)
            except Exception:
                cand_qs = []
            return self._send_json({"visits": visits, "candidate_questions": cand_qs})

        if path == "/api/qa/starters":
            qs = parse_qs(parsed.query)
            did = qs.get("dataset_id", [_default_person_id()])[0]
            prof = qs.get("target_profile", [""])[0]
            sd = qs.get("start_date", [""])[0]
            ed = qs.get("end_date", [""])[0]
            try:
                bundle = _get_analysis_bundle(did, prof, start_date=sd, end_date=ed)
                if bundle.get("empty") or bundle.get("empty_window") or not bundle.get("analysis"):
                    return self._send_json(
                        {"greeting": "导入血糖数据后，可以直接点选问题或打字提问。", "starters": []}
                    )
                p_notes = [n["content"] for n in STORE.list_person_notes(did)]
                return self._send_json(
                    build_dynamic_starter_prompts(bundle["analysis"], person_notes=p_notes)
                )
            except Exception as e:
                return self._send_json({"error": str(e)}, status=500)

        if path == "/api/analyze":
            qs = parse_qs(parsed.query)
            did = qs.get("dataset_id", [_default_person_id()])[0]
            prof = qs.get("target_profile", [""])[0]
            sd = qs.get("start_date", [""])[0]
            ed = qs.get("end_date", [""])[0]
            dw = qs.get("default_window", [""])[0]
            omit_pts = qs.get("omit_points", ["0"])[0].lower() in ("1", "true", "yes")
            try:
                bundle = _get_analysis_bundle(did, prof, start_date=sd, end_date=ed, default_window=dw)
                return self._send_json(
                    {
                        "empty": bool(bundle.get("empty")),
                        "empty_window": bool(bundle.get("empty_window")),
                        "no_persons": bool(bundle.get("no_persons")),
                        "person_id": bundle.get("person_id", did),
                        "display_name": bundle.get("display_name", ""),
                        "target_profile": bundle.get("target_profile", "adult_standard"),
                        "full_date_range": bundle.get("full_date_range"),
                        "active_window": bundle.get("active_window"),
                        "points": [] if omit_pts else bundle["points"],
                        "analysis": bundle["analysis"],
                    }
                )
            except Exception as e:
                return self._send_json({"error": str(e)}, status=500)

        if path == "/api/compare":
            qs = parse_qs(parsed.query)
            pid = qs.get("person_id", qs.get("base_id", [_default_person_id()]))[0]
            a_start = qs.get("a_start", [""])[0].strip()
            a_end = qs.get("a_end", [""])[0].strip()
            b_start = qs.get("b_start", [""])[0].strip()
            b_end = qs.get("b_end", [""])[0].strip()
            prof = qs.get("target_profile", [""])[0]
            use_qc = qs.get("use_qc_filtered", ["0"])[0].lower() in ("1", "true", "yes")
            if not pid or not a_start or not a_end or not b_start or not b_end:
                return self._send_json({"compared": False})
            try:
                from datetime import datetime as _dt
                import math as _math

                da_s, da_e = _dt.strptime(a_start, "%Y-%m-%d"), _dt.strptime(a_end, "%Y-%m-%d")
                db_s, db_e = _dt.strptime(b_start, "%Y-%m-%d"), _dt.strptime(b_end, "%Y-%m-%d")
                if da_e < da_s or db_e < db_s:
                    return self._send_json({"compared": False, "insufficient": True, "message": "结束日期早于开始日期"})
                req_a_days = (da_e - da_s).days + 1
                req_b_days = (db_e - db_s).days + 1
                if req_a_days != req_b_days:
                    return self._send_json({"compared": False, "insufficient": True, "message": "两段时长不一致，请保持相同天数"})

                cur_bundle = _get_analysis_bundle(pid, prof, start_date=a_start, end_date=a_end)
                prev_bundle = _get_analysis_bundle(pid, prof, start_date=b_start, end_date=b_end)
                if cur_bundle.get("empty") or cur_bundle.get("empty_window") or not cur_bundle.get("analysis"):
                    return self._send_json({"compared": False, "insufficient": True, "message": f"时段 A（{a_start[5:]}~{a_end[5:]}）内无有效数据"})
                if prev_bundle.get("empty") or prev_bundle.get("empty_window") or not prev_bundle.get("analysis"):
                    return self._send_json({"compared": False, "insufficient": True, "message": f"时段 B（{b_start[5:]}~{b_end[5:]}）内无有效数据"})

                cur_b, prev_b = cur_bundle["analysis"], prev_bundle["analysis"]
                a_days_cov = len(cur_b.get("daily_table") or [])
                b_days_cov = len(prev_b.get("daily_table") or [])
                min_req_cov = max(1, _math.ceil(req_a_days * 0.5))
                if a_days_cov < min_req_cov:
                    return self._send_json({
                        "compared": False,
                        "insufficient": True,
                        "message": f"时段 A 有效数据不足（仅覆盖 {a_days_cov}/{req_a_days} 天），请换起始日",
                    })
                if b_days_cov < min_req_cov:
                    return self._send_json({
                        "compared": False,
                        "insufficient": True,
                        "message": f"时段 B 有效数据不足（仅覆盖 {b_days_cov}/{req_b_days} 天），请换起始日",
                    })

                m_key = "qc_filtered_metrics" if use_qc else "raw_metrics"
                agp_key = "qc_filtered_agp_profile" if use_qc else "agp_profile"
                cm, pm = cur_b[m_key], prev_b[m_key]
                cur_bias = cur_b["qc_report"]["fingersticks"].get("steady_bias_bgm_minus_cgm_mmol")
                prev_bias = prev_b["qc_report"]["fingersticks"].get("steady_bias_bgm_minus_cgm_mmol")
                bias_note = ""
                if cur_bias is not None and prev_bias is not None and abs(cur_bias - prev_bias) >= 0.4:
                    bias_note = f"探头偏置变化（{cur_bias:+.1f} vs {prev_bias:+.1f}）"
                elif cur_bias is not None and prev_bias is None:
                    bias_note = f"时段 A 偏置 {cur_bias:+.1f}，时段 B 无指尖血校准"

                active_obs = [t for t in STORE.list_observation_tasks(pid) if t.get("status") == "active"]
                active_mems = [n for n in STORE.list_person_notes(pid, include_archived=False)]
                visits = STORE.list_doctor_visits(pid)
                latest_visit = visits[0] if visits else None
                review = build_cross_period_review(
                    cur_b,
                    prev_b,
                    cur_label=f"{a_start[5:]} ~ {a_end[5:]}",
                    prev_label=f"{b_start[5:]} ~ {b_end[5:]}",
                    active_observations=active_obs,
                    active_memories=active_mems,
                    latest_visit=latest_visit,
                    use_qc_filtered=use_qc,
                )

                return self._send_json(
                    {
                        "compared": True,
                        "days": req_a_days,
                        "a_period": f"{a_start[5:]} ~ {a_end[5:]}",
                        "b_period": f"{b_start[5:]} ~ {b_end[5:]}",
                        "a_days_covered": a_days_cov,
                        "b_days_covered": b_days_cov,
                        "a_metrics": {
                            "tir_pct": cm["tir_pct"],
                            "tbr_total_pct": cm["tbr_total_pct"],
                            "mg_mmol": cm["mg_mmol"],
                            "cv_pct": cm["cv_pct"],
                            "gri": cm["gri"],
                        },
                        "b_metrics": {
                            "tir_pct": pm["tir_pct"],
                            "tbr_total_pct": pm["tbr_total_pct"],
                            "mg_mmol": pm["mg_mmol"],
                            "cv_pct": pm["cv_pct"],
                            "gri": pm["gri"],
                        },
                        "delta_tir_pct": round(cm["tir_pct"] - pm["tir_pct"], 1),
                        "delta_tbr_pct": round(cm["tbr_total_pct"] - pm["tbr_total_pct"], 1),
                        "delta_mg_mmol": round(cm["mg_mmol"] - pm["mg_mmol"], 1),
                        "delta_cv_pct": round(cm["cv_pct"] - pm["cv_pct"], 1),
                        "delta_gri": round(cm["gri"] - pm["gri"], 2),
                        "sensor_bias_note": bias_note,
                        "cross_period_review": review,
                        "a_agp_p50": [
                            {"label": r["label"], "p50": r["p50"]}
                            for r in (cur_b.get(agp_key) or [])
                        ],
                        "b_agp_p50": [
                            {"label": r["label"], "p50": r["p50"]}
                            for r in (prev_b.get(agp_key) or [])
                        ],
                    }
                )
            except Exception as e:
                return self._send_json({"error": str(e)}, status=500)

        # Serve static files
        rel = "index.html" if path in ("/", "") else path.lstrip("/")
        fpath = os.path.normpath(os.path.join(STATIC_DIR, rel))
        if not fpath.startswith(os.path.normpath(STATIC_DIR)) or not os.path.isfile(fpath):
            self.send_response(404)
            self.end_headers()
            return

        ctype, _ = mimetypes.guess_type(fpath)
        if fpath.endswith(".css"):
            ctype = "text/css; charset=utf-8"
        elif fpath.endswith(".js"):
            ctype = "application/javascript; charset=utf-8"
        elif fpath.endswith(".html"):
            ctype = "text/html; charset=utf-8"

        with open(fpath, "rb") as f:
            content = f.read()
        self.send_response(200)
        self.send_header("Content-Type", ctype or "application/octet-stream")
        self.send_header("Content-Length", str(len(content)))
        if rel.replace("\\", "/").startswith("vendor/"):
            self.send_header("Cache-Control", "public, max-age=86400")
        else:
            self.send_header("Cache-Control", "no-store, must-revalidate")
        self.end_headers()
        self.wfile.write(content)

    def do_POST(self):
        parsed = urlparse(self.path)
        path = parsed.path

        if path == "/api/profiles/target":
            body = self._read_json()
            pid = (body.get("person_id") or "").strip()
            tp = (body.get("target_profile") or "").strip()
            ok = STORE.update_person_target_profile(pid, tp)
            _invalidate_person_cache(pid)
            return self._send_json({"ok": ok})

        if path == "/api/profiles/delete":
            body = self._read_json()
            pid = (body.get("person_id") or body.get("profile_id") or "").strip()
            deleted = STORE.delete_person(pid)
            _invalidate_person_cache(pid)
            return self._send_json({"ok": deleted, "next_dataset_id": _default_person_id()})

        if path == "/api/upload/preview":
            try:
                ds, safe_name, file_hash, person_name = _parse_multipart_upload(self.headers, self.rfile)
                if not person_name:
                    return self._send_json({"error": "请输入或选择人名"}, status=400)
                preview = STORE.preview_import(ds, filename=safe_name, file_hash=file_hash, person_name=person_name)
                return self._send_json({"ok": True, "preview": preview})
            except Exception as e:
                return self._send_json({"error": str(e)}, status=400)

        if path == "/api/upload":
            try:
                ds, safe_name, file_hash, person_name = _parse_multipart_upload(self.headers, self.rfile)
                if not person_name:
                    return self._send_json({"error": "请输入或选择人名"}, status=400)
                merge_info = STORE.import_dataset(
                    ds,
                    filename=safe_name,
                    person_name=person_name,
                    file_hash=file_hash,
                )
                pid = merge_info["person_id"]
                _invalidate_person_cache(pid)
                log_telemetry_event(
                    DATA_DIR,
                    "dataset_imported",
                    {
                        "dataset_id": pid,
                        "added_points": merge_info["added_unique_points"],
                        "overlapped_points": merge_info["overlapped_points"],
                        "total_points": merge_info["total_unique_points"],
                    },
                )
                return self._send_json(
                    {
                        "ok": True,
                        "dataset_id": pid,
                        "person_name": merge_info["person_name"],
                        "created_new_person": merge_info["created_new_person"],
                        "merge_summary": merge_info,
                    }
                )
            except Exception as e:
                return self._send_json({"error": str(e)}, status=400)

        if path == "/api/archive/delete_batch":
            body = self._read_json()
            pid = (body.get("person_id") or body.get("profile_id") or "").strip()
            batch_id = (body.get("batch_id") or "").strip()
            deleted = STORE.delete_batch(batch_id, pid or None)
            if pid:
                _invalidate_person_cache(pid)
            return self._send_json({"ok": deleted})

        if path == "/api/person_notes":
            body = self._read_json()
            did = (body.get("dataset_id") or body.get("person_id") or _default_person_id()).strip()
            content = (body.get("content") or "").strip()
            category = (body.get("category") or "其他").strip()
            source = (body.get("source") or "user").strip()
            status = (body.get("status") or "active").strip()
            replace_note_id = (body.get("replace_note_id") or "").strip() or None
            if not did or not content:
                return self._send_json({"error": "请填写记忆内容"}, status=400)
            try:
                rec = STORE.add_person_note(
                    did, content, category=category, source=source, status=status, replace_note_id=replace_note_id
                )
                return self._send_json({"ok": True, "note": rec, "notes": STORE.list_person_notes(did)})
            except Exception as e:
                return self._send_json({"error": str(e)}, status=400)

        if path == "/api/person_notes/status":
            body = self._read_json()
            did = (body.get("dataset_id") or body.get("person_id") or _default_person_id()).strip()
            note_id = (body.get("note_id") or "").strip()
            status = (body.get("status") or "").strip()
            try:
                ok = STORE.update_person_note_status(did, note_id, status) if (did and note_id) else False
                return self._send_json({"ok": ok, "notes": STORE.list_person_notes(did) if did else []})
            except Exception as e:
                return self._send_json({"error": str(e)}, status=400)

        if path == "/api/person_notes/check_conflict":
            body = self._read_json()
            did = (body.get("dataset_id") or body.get("person_id") or _default_person_id()).strip()
            content = (body.get("content") or "").strip()
            category = (body.get("category") or "其他").strip()
            active = [n for n in STORE.list_person_notes(did, include_archived=False) if n.get("status") == "active"]
            conflict = detect_memory_conflict(active, content, category=category)
            return self._send_json({"conflict": conflict})

        if path == "/api/person_notes/delete":
            body = self._read_json()
            did = (body.get("dataset_id") or body.get("person_id") or _default_person_id()).strip()
            note_id = (body.get("note_id") or "").strip()
            deleted = STORE.delete_person_note(did, note_id) if (did and note_id) else False
            return self._send_json({"ok": deleted, "notes": STORE.list_person_notes(did) if did else []})

        if path == "/api/observations":
            body = self._read_json()
            did = (body.get("dataset_id") or body.get("person_id") or _default_person_id()).strip()
            title = (body.get("title") or "").strip()
            description = (body.get("description") or "").strip()
            slot = (body.get("slot") or "").strip()
            status = (body.get("status") or "active").strip()
            try:
                rec = STORE.add_observation_task(did, title=title, description=description, slot=slot, status=status)
                return self._send_json({"ok": True, "task": rec, "tasks": STORE.list_observation_tasks(did)})
            except Exception as e:
                return self._send_json({"error": str(e)}, status=400)

        if path == "/api/observations/status":
            body = self._read_json()
            did = (body.get("dataset_id") or body.get("person_id") or _default_person_id()).strip()
            task_id = (body.get("task_id") or "").strip()
            status = (body.get("status") or "").strip()
            try:
                ok = STORE.update_observation_task_status(did, task_id, status) if (did and task_id) else False
                return self._send_json({"ok": ok, "tasks": STORE.list_observation_tasks(did) if did else []})
            except Exception as e:
                return self._send_json({"error": str(e)}, status=400)

        if path == "/api/visits":
            body = self._read_json()
            did = (body.get("dataset_id") or body.get("person_id") or _default_person_id()).strip()
            visit_date = (body.get("visit_date") or "").strip()
            doctor_feedback = (body.get("doctor_feedback") or "").strip()
            next_focus = (body.get("next_focus") or "").strip()
            questions = body.get("questions") or []
            if isinstance(questions, str):
                questions = [ln.strip() for ln in questions.splitlines() if ln.strip()]
            try:
                rec = STORE.add_doctor_visit(
                    did, visit_date=visit_date, doctor_feedback=doctor_feedback, questions=questions, next_focus=next_focus
                )
                return self._send_json({"ok": True, "visit": rec, "visits": STORE.list_doctor_visits(did)})
            except Exception as e:
                return self._send_json({"error": str(e)}, status=400)

        if path == "/api/visits/delete":
            body = self._read_json()
            did = (body.get("dataset_id") or body.get("person_id") or _default_person_id()).strip()
            visit_id = (body.get("visit_id") or "").strip()
            deleted = STORE.delete_doctor_visit(did, visit_id) if (did and visit_id) else False
            return self._send_json({"ok": deleted, "visits": STORE.list_doctor_visits(did) if did else []})

        if path == "/api/brief":
            body = self._read_json()
            did = body.get("dataset_id", _default_person_id())
            prof = body.get("target_profile", "")
            sd = body.get("start_date", "")
            ed = body.get("end_date", "")
            use_qc = bool(body.get("use_qc_filtered", False))
            view_mode = (body.get("view_mode") or "doctor").strip()
            patient_notes = body.get("patient_notes") or []
            if isinstance(patient_notes, str):
                patient_notes = [ln.strip() for ln in patient_notes.splitlines() if ln.strip()]
            cfg = _llm_config_from_body(body)
            if not cfg.is_live:
                return self._send_json(
                    {"error": "请先在左侧「设置」中填写接口密钥 (API Key)", "api_key_required": True},
                    status=400,
                )
            try:
                bundle = _get_analysis_bundle(did, prof, start_date=sd, end_date=ed)
                if bundle.get("empty") or bundle.get("empty_window") or not bundle.get("analysis"):
                    return self._send_json({"error": "当前时段暂无数据，请先导入或重置日期"}, status=400)
                all_mems = STORE.list_person_notes(did, include_archived=True)
                p_notes = [n["content"] for n in all_mems if n.get("status") in ("active", "temporary")]
                c_tips = STORE.get_care_tips_by_triggers(match_care_triggers(bundle["analysis"]))
                d_visits = STORE.list_doctor_visits(did)
                res = generate_previsit_brief(
                    bundle["analysis"],
                    llm_config=cfg,
                    use_qc_filtered=use_qc,
                    view_mode=view_mode,
                    patient_notes=patient_notes,
                    person_notes=p_notes,
                    care_tips=c_tips,
                    doctor_visits=d_visits,
                )
                log_telemetry_event(
                    DATA_DIR,
                    "brief_generated",
                    {"dataset_id": did, "view_mode": view_mode, "mode": res.get("mode")},
                )
                return self._send_json(res)
            except Exception as e:
                return self._send_json({"error": str(e)}, status=500)

        if path == "/api/qa":
            body = self._read_json()
            did = body.get("dataset_id", _default_person_id())
            prof = body.get("target_profile", "")
            sd = body.get("start_date", "")
            ed = body.get("end_date", "")
            query = (body.get("query") or "").strip()
            resolved_scope = body.get("resolved_scope")
            history = body.get("history") or []
            cfg = _llm_config_from_body(body)
            if not cfg.is_live:
                return self._send_json(
                    {"error": "请先在左侧「设置」中填写接口密钥 (API Key)", "api_key_required": True},
                    status=400,
                )
            try:
                bundle = _get_analysis_bundle(did, prof, start_date=sd, end_date=ed)
                if bundle.get("empty") or bundle.get("empty_window") or not bundle.get("analysis"):
                    return self._send_json({"error": "当前时段暂无数据，请先导入或重置日期"}, status=400)
                all_mems = STORE.list_person_notes(did, include_archived=True)
                p_notes = [n["content"] for n in all_mems if n.get("status") in ("active", "temporary")]
                c_tips = STORE.get_care_tips_by_triggers(match_care_triggers(bundle["analysis"]))
                obs_tasks = STORE.list_observation_tasks(did)
                d_visits = STORE.list_doctor_visits(did)

                def _qa_compare(a_start="", a_end="", b_start="", b_end=""):
                    full_bundle = _get_analysis_bundle(did, prof)
                    fdr = full_bundle.get("full_date_range") or {}
                    if not (a_start and a_end and b_start and b_end):
                        segs = fdr.get("segments") or []
                        if len(segs) >= 2:
                            a_start, a_end = segs[-1]["start_date"], segs[-1]["end_date"]
                            b_start, b_end = segs[-2]["start_date"], segs[-2]["end_date"]
                        else:
                            days = [d["date"] for d in (fdr.get("all_days") or [])]
                            if len(days) < 2:
                                return {"compared": False, "reason": "可用天数不足，暂时无法跨周期比较。"}
                            half = min(7, len(days) // 2)
                            a_start, a_end = days[-half], days[-1]
                            b_start, b_end = days[-2 * half], days[-half - 1]
                    ca = _get_analysis_bundle(did, prof, start_date=a_start, end_date=a_end).get("analysis")
                    pb = _get_analysis_bundle(did, prof, start_date=b_start, end_date=b_end).get("analysis")
                    if not ca or not pb:
                        return {"compared": False, "reason": "指定时段内数据不足。"}
                    return build_cross_period_review(
                        ca,
                        pb,
                        cur_label=f"{a_start[5:]} ~ {a_end[5:]}",
                        prev_label=f"{b_start[5:]} ~ {b_end[5:]}",
                        active_observations=[t for t in obs_tasks if t.get("status") == "active"],
                        active_memories=[m for m in all_mems if m.get("status") in ("active", "temporary")],
                        latest_visit=d_visits[0] if d_visits else None,
                    )

                try:
                    proactive_rounds = max(0, int(body.get("proactive_rounds_used") or 0))
                except (TypeError, ValueError):
                    proactive_rounds = 0
                res = answer_user_query(
                    query,
                    bundle["analysis"],
                    llm_config=cfg,
                    resolved_scope=resolved_scope,
                    history=history,
                    points=bundle["_raw_points"],
                    person_notes=p_notes,
                    care_tips=c_tips,
                    proactive_rounds_used=proactive_rounds,
                    structured_memories=all_mems,
                    observation_tasks=obs_tasks,
                    doctor_visits=d_visits,
                    compare_fn=_qa_compare,
                )
                log_telemetry_event(
                    DATA_DIR,
                    "qa_turn_completed",
                    {"dataset_id": did, "status": res.get("status"), "mode": res.get("mode", "clarification")},
                )
                return self._send_json(res)
            except Exception as e:
                return self._send_json({"error": str(e)}, status=500)

        if path == "/api/investigations/skeptic":
            body = self._read_json()
            did = body.get("dataset_id", _default_person_id())
            prof = body.get("target_profile", "")
            sd = body.get("start_date", "")
            ed = body.get("end_date", "")
            cfg = _llm_config_from_body(body)
            if not cfg.is_live:
                return self._send_json(
                    {"error": "请先在左侧「设置」中填写接口密钥 (API Key)", "api_key_required": True},
                    status=400,
                )
            try:
                bundle = _get_analysis_bundle(did, prof, start_date=sd, end_date=ed)
                if not bundle.get("analysis"):
                    return self._send_json({"error": "当前时段暂无数据"}, status=400)
                ana = bundle["analysis"]
                invs = run_pattern_investigations(
                    points=bundle["_raw_points"],
                    daily_table=ana["daily_table"],
                    hourly_table=ana["hourly_table"],
                    qc_report=ana["qc_report"],
                    episodes=ana["episodes"],
                    meal_analysis=ana["meal_analysis"],
                    llm_config=cfg,
                    numeric_whitelist=ana["numeric_whitelist"],
                )
                return self._send_json(invs)
            except Exception as e:
                return self._send_json({"error": str(e)}, status=500)

        if path == "/api/meals":
            body = self._read_json()
            did = body.get("dataset_id", _default_person_id())
            ts_str = (body.get("timestamp") or "").strip()
            raw_text = (body.get("raw_text") or "").strip()
            if not ts_str or not raw_text:
                return self._send_json({"error": "请填写时间与饮食内容"}, status=400)
            cfg = _llm_config_from_body(body)
            try:
                dt = None
                for fmt in ("%Y-%m-%d %H:%M", "%Y-%m-%dT%H:%M", "%Y-%m-%d %H:%M:%S", "%Y/%m/%d %H:%M"):
                    try:
                        dt = datetime.strptime(ts_str, fmt)
                        break
                    except ValueError:
                        pass
                if dt is None:
                    raise ValueError(f"无法解析时间：{ts_str}（请使用 YYYY-MM-DD HH:MM）")
                struct = extract_meal_structure(raw_text, dt, llm_config=cfg)
                rec = {
                    "meal_id": uuid.uuid4().hex[:8],
                    "timestamp": dt.strftime("%Y-%m-%d %H:%M"),
                    "raw_text": raw_text,
                    "meal_type": struct["meal_type"],
                    "food_tags": struct["food_tags"],
                    "staple_category": struct["staple_category"],
                    "carb_tier": struct["carb_tier"],
                    "exercise": struct.get("exercise") or "",
                    "sleep_note": struct.get("sleep_note") or "",
                    "special_event": struct.get("special_event") or "",
                    "extractor": struct["extractor"],
                    "source": "manual_5s",
                }
                STORE.save_meal(did, rec)
                _invalidate_person_cache(did)
                log_telemetry_event(DATA_DIR, "meal_logged", {"dataset_id": did, "staple_category": rec["staple_category"]})
                return self._send_json({"ok": True, "meal": rec})
            except Exception as e:
                return self._send_json({"error": str(e)}, status=400)

        if path == "/api/meals/delete":
            body = self._read_json()
            did = body.get("dataset_id", _default_person_id())
            meal_id = (body.get("meal_id") or "").strip()
            deleted = STORE.delete_meal(did, meal_id)
            _invalidate_person_cache(did)
            return self._send_json({"ok": deleted})

        if path == "/api/bgm":
            body = self._read_json()
            did = body.get("dataset_id", _default_person_id())
            ts_str = (body.get("timestamp") or "").strip()
            tag = (body.get("tag") or "空腹").strip()
            bgm_val = body.get("bgm_mmol")
            if not ts_str or bgm_val is None or str(bgm_val).strip() == "":
                return self._send_json({"error": "请填写时间与数值"}, status=400)
            try:
                rec = STORE.add_manual_fingerstick(did, ts_str, float(bgm_val), tag=tag)
                _invalidate_person_cache(did)
                return self._send_json({"ok": True, "record": rec})
            except Exception as e:
                return self._send_json({"error": str(e)}, status=400)

        if path == "/api/bgm/delete":
            body = self._read_json()
            did = body.get("dataset_id", _default_person_id())
            bgm_id = (body.get("bgm_id") or "").strip()
            deleted = STORE.delete_fingerstick(did, bgm_id)
            _invalidate_person_cache(did)
            return self._send_json({"ok": deleted})

        if path == "/api/telemetry":
            body = self._read_json()
            ev = (body.get("event") or "").strip()
            props = body.get("props") or {}
            try:
                rec = log_telemetry_event(DATA_DIR, ev, props)
                return self._send_json({"ok": True, "record": rec})
            except Exception as e:
                return self._send_json({"error": str(e)}, status=400)

        self.send_response(404)
        self.end_headers()


def start_background_server(preferred_port: int = 18507):
    try:
        server = ThreadingHTTPServer(("127.0.0.1", preferred_port), GlycoBridgeHandler)
    except OSError:
        server = ThreadingHTTPServer(("127.0.0.1", 0), GlycoBridgeHandler)
    actual_port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, actual_port


def run_server(port: int = 8507):
    server = ThreadingHTTPServer(("127.0.0.1", port), GlycoBridgeHandler)
    print(f"GlycoBridge Web UI running at http://localhost:{port}", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    p = int(sys.argv[1]) if len(sys.argv) > 1 else 8507
    run_server(p)
