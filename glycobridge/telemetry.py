import json
import os
from datetime import datetime, timezone
from typing import Any, Dict, List

ALLOWED_EVENTS = {
    "dataset_imported",
    "qc_caliber_toggled",
    "waveform_zoom_clicked",
    "brief_generated",
    "brief_exported",
    "qa_turn_completed",
    "meal_logged",
}

# Strict PII / secret field blocklist
_FORBIDDEN_KEYS = {"api_key", "key", "token", "phone", "name", "patient_name", "activation_code", "sn"}


def _sanitize_props(props: Dict[str, Any]) -> Dict[str, Any]:
    clean: Dict[str, Any] = {}
    for k, v in (props or {}).items():
        if str(k).lower() in _FORBIDDEN_KEYS:
            continue
        if isinstance(v, (str, int, float, bool)) or v is None:
            if isinstance(v, str) and v.startswith("sk-"):
                continue
            clean[str(k)] = v
        elif isinstance(v, list):
            clean[str(k)] = v[:10]
    return clean


def log_telemetry_event(
    data_dir: str, event_name: str, props: Dict[str, Any]
) -> Dict[str, Any]:
    """US-012 / FR-17: Record PII-free interaction telemetry into local JSONL."""
    if event_name not in ALLOWED_EVENTS:
        raise ValueError(f"Unsupported telemetry event: {event_name}")
    os.makedirs(data_dir, exist_ok=True)
    record = {
        "ts_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "event": event_name,
        "props": _sanitize_props(props),
    }
    path = os.path.join(data_dir, "telemetry.jsonl")
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")
    return record


def read_telemetry_events(data_dir: str, limit: int = 200) -> List[Dict[str, Any]]:
    path = os.path.join(data_dir, "telemetry.jsonl")
    if not os.path.exists(path):
        return []
    rows: List[Dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except Exception:
                continue
    return rows[-limit:]
