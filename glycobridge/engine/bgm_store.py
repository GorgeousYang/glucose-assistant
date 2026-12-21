import json
import os
import re
import uuid
from datetime import datetime
from typing import Any, Dict, List

from glycobridge.schemas import FingerstickPoint

VALID_BGM_TAGS = ("空腹", "餐前", "餐后2h", "睡前", "随机")


def _bgm_store_path(data_dir: str, dataset_id: str) -> str:
    safe_id = re.sub(r"[^a-zA-Z0-9_\-]", "_", dataset_id)
    return os.path.join(data_dir, f"bgm_{safe_id}.json")


def load_manual_fingersticks(data_dir: str, dataset_id: str) -> List[Dict[str, Any]]:
    path = _bgm_store_path(data_dir, dataset_id)
    if not os.path.exists(path):
        return []
    try:
        with open(path, "r", encoding="utf-8") as f:
            rows = json.load(f)
            return rows if isinstance(rows, list) else []
    except Exception:
        return []


def save_manual_fingersticks(
    data_dir: str, dataset_id: str, rows: List[Dict[str, Any]]
) -> None:
    os.makedirs(data_dir, exist_ok=True)
    path = _bgm_store_path(data_dir, dataset_id)
    rows_sorted = sorted(rows, key=lambda x: x.get("timestamp", ""))
    with open(path, "w", encoding="utf-8") as f:
        json.dump(rows_sorted, f, ensure_ascii=False, indent=2)


def add_manual_fingerstick(
    data_dir: str,
    dataset_id: str,
    timestamp_str: str,
    bgm_mmol: float,
    tag: str = "空腹",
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
    rec = {
        "bgm_id": uuid.uuid4().hex[:8],
        "timestamp": dt.strftime("%Y-%m-%d %H:%M"),
        "bgm_mmol": val,
        "tag": clean_tag,
        "source": "manual_local",
    }
    rows = load_manual_fingersticks(data_dir, dataset_id)
    rows.append(rec)
    save_manual_fingersticks(data_dir, dataset_id, rows)
    return rec


def delete_manual_fingerstick(data_dir: str, dataset_id: str, bgm_id: str) -> bool:
    rows = load_manual_fingersticks(data_dir, dataset_id)
    kept = [r for r in rows if r.get("bgm_id") != bgm_id]
    if len(kept) == len(rows):
        return False
    save_manual_fingersticks(data_dir, dataset_id, kept)
    return True


def manual_records_to_points(rows: List[Dict[str, Any]]) -> List[FingerstickPoint]:
    out: List[FingerstickPoint] = []
    for r in rows:
        try:
            dt = datetime.strptime(r["timestamp"], "%Y-%m-%d %H:%M")
            out.append(
                FingerstickPoint(
                    timestamp=dt,
                    glucose_mmol=round(float(r["bgm_mmol"]), 2),
                    tag=str(r.get("tag") or "随机"),
                    bgm_id=str(r.get("bgm_id") or ""),
                    source="manual_local",
                )
            )
        except Exception:
            continue
    return out
