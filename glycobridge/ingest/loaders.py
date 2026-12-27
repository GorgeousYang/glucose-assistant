import csv
import os
import re
from collections import Counter
from datetime import datetime
from typing import List, Optional, Tuple

import openpyxl

from glycobridge.schemas import CGMDataset, CGMPoint, FingerstickPoint

MGDL_TO_MMOL = 18.0182


def _parse_dt(val) -> Optional[datetime]:
    if isinstance(val, datetime):
        return val
    if val is None:
        return None
    s = str(val).strip()
    if not s:
        return None
    for fmt in (
        "%Y-%m-%d %H:%M:%S",
        "%Y-%m-%d %H:%M",
        "%Y/%m/%d %H:%M:%S",
        "%Y/%m/%d %H:%M",
        "%Y-%m-%dT%H:%M:%S",
        "%Y-%m-%dT%H:%M",
    ):
        try:
            return datetime.strptime(s, fmt)
        except ValueError:
            pass
    return None


def _estimate_sampling_interval_min(points: List[CGMPoint]) -> float:
    if len(points) < 2:
        return 3.0
    deltas = []
    for i in range(1, len(points)):
        d_sec = int(round((points[i].timestamp - points[i - 1].timestamp).total_seconds()))
        if 30 <= d_sec <= 3600:
            deltas.append(d_sec)
    if not deltas:
        return 3.0
    most_common_sec = Counter(deltas).most_common(1)[0][0]
    return round(most_common_sec / 60.0, 2)


def _dedup_and_sort(points: List[CGMPoint]) -> Tuple[List[CGMPoint], int]:
    points.sort(key=lambda p: p.timestamp)
    deduped: List[CGMPoint] = []
    dup_count = 0
    for p in points:
        if deduped and deduped[-1].timestamp == p.timestamp:
            dup_count += 1
            if p.note and not deduped[-1].note:
                deduped[-1].note = p.note
            continue
        deduped.append(p)
    return deduped, dup_count


def load_sinocare_xlsx(path: str, dataset_id: str = "sinocare_deid") -> CGMDataset:
    """
    Load Sinocare i6 raw 3-min Excel export with automatic de-identification
    and openpyxl missing-<dimension> XML workaround.
    """
    wb = openpyxl.load_workbook(path, data_only=True, read_only=True)
    ws = wb[wb.sheetnames[0]]
    ws.reset_dimensions()  # Critical fix for Sinocare exports lacking valid <dimension> metadata

    points: List[CGMPoint] = []
    warnings: List[str] = []
    deid_notes = [
        "Stripped workbook sheet name (sensor activation code/SN) during ingestion.",
        "Retained only (timestamp, glucose_mmol, note); zero PII stored.",
    ]

    for row in ws.iter_rows(values_only=True):
        if not row or len(row) < 2:
            continue
        dt = _parse_dt(row[0])
        if dt is None:
            continue
        try:
            g = float(str(row[1]).strip())
        except (ValueError, TypeError):
            continue
        note = str(row[2]).strip() if len(row) > 2 and row[2] is not None else ""
        points.append(CGMPoint(timestamp=dt, glucose_mmol=round(g, 2), note=note))
    wb.close()

    points, dup_count = _dedup_and_sort(points)
    if dup_count > 0:
        warnings.append(f"Deduplicated {dup_count} duplicate timestamp rows.")

    interval = _estimate_sampling_interval_min(points)
    return CGMDataset(
        dataset_id=dataset_id,
        source_type="sinocare_xlsx",
        points=points,
        sampling_interval_min=interval,
        deid_applied=True,
        deid_notes=deid_notes,
        ingestion_warnings=warnings,
        metadata={"unit": "mmol/L", "device_family": "Sinocare CGM (de-identified)"},
    )


def load_standard_csv(path: str, dataset_id: Optional[str] = None) -> CGMDataset:
    """Load GlycoBridge standard de-identified CSV (timestamp, glucose_mmol, note, optional CBG/bgm_mmol)."""
    points: List[CGMPoint] = []
    fingersticks: List[FingerstickPoint] = []
    with open(path, "r", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        for row in reader:
            dt = _parse_dt(row.get("timestamp") or row.get("血糖时间") or row.get("Date"))
            g_raw = row.get("glucose_mmol") or row.get("血糖值 mmol/L") or row.get("CGM")
            if dt is not None and g_raw is not None and str(g_raw).strip() != "":
                try:
                    g = float(str(g_raw).strip())
                    if g > 35.0:
                        g = g / MGDL_TO_MMOL
                    note = (row.get("note") or row.get("说明") or "").strip()
                    points.append(CGMPoint(timestamp=dt, glucose_mmol=round(g, 2), note=note))
                except ValueError:
                    pass
            bgm_raw = row.get("bgm_mmol") or row.get("CBG") or row.get("指尖血")
            if dt is not None and bgm_raw is not None and str(bgm_raw).strip() != "":
                try:
                    b = float(str(bgm_raw).strip())
                    if b > 35.0:
                        b = b / MGDL_TO_MMOL
                    tag = (row.get("bgm_tag") or row.get("指尖血标注") or "CBG").strip() or "CBG"
                    fingersticks.append(FingerstickPoint(timestamp=dt, glucose_mmol=round(b, 2), tag=tag, source="table_csv"))
                except ValueError:
                    pass

    points, dup_count = _dedup_and_sort(points)
    warnings = [f"Deduplicated {dup_count} duplicate rows."] if dup_count else []
    interval = _estimate_sampling_interval_min(points)
    return CGMDataset(
        dataset_id=dataset_id or os.path.splitext(os.path.basename(path))[0],
        source_type="standard_csv",
        points=points,
        sampling_interval_min=interval,
        fingersticks=fingersticks,
        deid_applied=True,
        deid_notes=["Loaded from de-identified standard CSV."],
        ingestion_warnings=warnings,
        metadata={"unit": "mmol/L"},
    )


def load_shanghai_t2dm(path: str, dataset_id: Optional[str] = None) -> CGMDataset:
    """
    Load a ShanghaiT2DM patient file (.xlsx or .csv).
    Supports both mg/dL ('CGM (mg / dl)') and mmol/L columns.
    """
    ext = os.path.splitext(path)[1].lower()
    points: List[CGMPoint] = []
    fingersticks: List[FingerstickPoint] = []
    warnings: List[str] = []
    is_mgdl = False

    if ext in (".xlsx", ".xls"):
        wb = openpyxl.load_workbook(path, data_only=True, read_only=True)
        ws = wb[wb.sheetnames[0]]
        ws.reset_dimensions()
        rows_iter = ws.iter_rows(values_only=True)
        header = [str(c).strip() if c is not None else "" for c in next(rows_iter, [])]
        date_idx = next((i for i, h in enumerate(header) if "date" in h.lower() or "time" in h.lower()), 0)
        cgm_idx = next((i for i, h in enumerate(header) if "cgm" in h.lower()), 1)
        bgm_idx = next((i for i, h in enumerate(header) if "cbg" in h.lower() or "finger" in h.lower()), None)
        diet_idx = next((i for i, h in enumerate(header) if "diet" in h.lower() or "meal" in h.lower()), None)
        if cgm_idx < len(header) and "mg" in header[cgm_idx].lower():
            is_mgdl = True

        for row in rows_iter:
            if not row or len(row) <= cgm_idx:
                continue
            dt = _parse_dt(row[date_idx])
            if dt is None:
                continue
            note = ""
            if diet_idx is not None and diet_idx < len(row) and row[diet_idx] is not None:
                note_s = str(row[diet_idx]).strip()
                if note_s and note_s.lower() != "nan":
                    note = f"饮食:{note_s}"
            if row[cgm_idx] is not None and str(row[cgm_idx]).strip() not in ("", "nan", "NaN"):
                try:
                    g = float(str(row[cgm_idx]).strip())
                    if is_mgdl or g > 35.0:
                        g = g / MGDL_TO_MMOL
                    points.append(CGMPoint(timestamp=dt, glucose_mmol=round(g, 2), note=note))
                except ValueError:
                    pass
            if bgm_idx is not None and bgm_idx < len(row) and row[bgm_idx] is not None:
                try:
                    b = float(str(row[bgm_idx]).strip())
                    if is_mgdl or b > 35.0:
                        b = b / MGDL_TO_MMOL
                    fingersticks.append(FingerstickPoint(timestamp=dt, glucose_mmol=round(b, 2), tag="CBG"))
                except ValueError:
                    pass
        wb.close()
    else:
        with open(path, "r", encoding="utf-8-sig") as f:
            reader = csv.DictReader(f)
            fields = reader.fieldnames or []
            cgm_col = next(
                (c for c in fields if any(k in c.lower() for k in ("cgm", "glucose", "bg_value", "bg"))),
                None,
            )
            date_col = next((c for c in fields if "date" in c.lower() or "time" in c.lower()), None)
            bgm_col = next((c for c in fields if any(k in c.lower() for k in ("cbg", "bgm", "finger"))), None)
            diet_col = next((c for c in fields if "diet" in c.lower() or "meal" in c.lower() or "note" in c.lower()), None)
            if cgm_col and "mg" in cgm_col.lower():
                is_mgdl = True
            for row in reader:
                dt = _parse_dt(row.get(date_col)) if date_col else None
                raw_g = row.get(cgm_col) if cgm_col else None
                if dt is not None and raw_g is not None and str(raw_g).strip() not in ("", "nan", "NaN"):
                    try:
                        g = float(str(raw_g).strip())
                        if is_mgdl or g > 35.0:
                            g = g / MGDL_TO_MMOL
                        note = (row.get(diet_col) or "").strip() if diet_col else ""
                        points.append(CGMPoint(timestamp=dt, glucose_mmol=round(g, 2), note=note))
                    except ValueError:
                        pass
                if dt is not None and bgm_col and row.get(bgm_col) and str(row.get(bgm_col)).strip() not in ("", "nan", "NaN"):
                    try:
                        b = float(str(row.get(bgm_col)).strip())
                        if is_mgdl or b > 35.0:
                            b = b / MGDL_TO_MMOL
                        fingersticks.append(FingerstickPoint(timestamp=dt, glucose_mmol=round(b, 2), tag="CBG", source="table_csv"))
                    except ValueError:
                        pass

    points, dup_count = _dedup_and_sort(points)
    if dup_count:
        warnings.append(f"Deduplicated {dup_count} duplicate rows.")
    interval = _estimate_sampling_interval_min(points)
    if interval >= 10.0:
        warnings.append(
            f"Detected {interval}-min sampling interval (ShanghaiT2DM). "
            "Short 6-9 min nocturnal compression dips cannot be calibrated at >=15-min resolution."
        )

    return CGMDataset(
        dataset_id=dataset_id or os.path.splitext(os.path.basename(path))[0],
        source_type="shanghai_t2dm",
        points=points,
        sampling_interval_min=interval,
        fingersticks=fingersticks,
        deid_applied=True,
        deid_notes=["Public de-identified ShanghaiT2DM dataset (CC BY 4.0)."],
        ingestion_warnings=warnings,
        metadata={"unit": "mmol/L", "cohort": "ShanghaiT2DM"},
    )


def extract_sinocare_pdf_fingersticks(pdf_path: str) -> List[FingerstickPoint]:
    """
    Extract manual fingerstick entries (e.g., '07:53 空腹6.8mmol/L') from Sinocare AGP PDF pages 5-7.
    Never extracts or stores patient PII (name, phone, activation code).
    """
    import fitz

    doc = fitz.open(pdf_path)
    results: List[FingerstickPoint] = []
    bgm_pattern = re.compile(r"(\d{2}:\d{2})\s*([^\d\s]+?)\s*(\d+(?:\.\d+)?)\s*mmol/L")
    # Match only standalone daily date headers (exclude page top '监测日期：YYYY/MM/DD-YYYY/MM/DD')
    date_pattern = re.compile(r"(?m)^(\d{4}/\d{2}/\d{2})\s*$")

    for page_idx in range(4, min(len(doc), 7)):
        text = doc[page_idx].get_text("text") or ""
        dates = date_pattern.findall(text)
        # On Sinocare daily pages, daily summary blocks appear in the same order as dates at the bottom.
        blocks = text.split("平均葡萄糖")
        # blocks[0] is header; blocks[1:] correspond 1-to-1 with dates
        for b_idx, block in enumerate(blocks[1:]):
            if b_idx >= len(dates):
                break
            day_str = dates[b_idx].replace("/", "-")
            for hhmm, tag, val_str in bgm_pattern.findall(block):
                dt = _parse_dt(f"{day_str} {hhmm}")
                if dt:
                    results.append(
                        FingerstickPoint(
                            timestamp=dt,
                            glucose_mmol=round(float(val_str), 2),
                            tag=tag.strip(),
                        )
                    )
    doc.close()
    results.sort(key=lambda x: x.timestamp)
    return results


def auto_load_file(path: str, pdf_path: Optional[str] = None, dataset_id: Optional[str] = None) -> CGMDataset:
    ext = os.path.splitext(path)[1].lower()
    if ext in (".xlsx", ".xls"):
        # Peek header to distinguish Sinocare vs ShanghaiT2DM
        wb = openpyxl.load_workbook(path, data_only=True, read_only=True)
        ws = wb[wb.sheetnames[0]]
        ws.reset_dimensions()
        first_row = next(ws.iter_rows(values_only=True), ())
        wb.close()
        header_text = " ".join(str(c) for c in first_row if c is not None)
        if "血糖时间" in header_text or "血糖值" in header_text:
            ds = load_sinocare_xlsx(path, dataset_id=dataset_id or "sinocare_deid")
        else:
            ds = load_shanghai_t2dm(path, dataset_id=dataset_id)
    else:
        with open(path, "r", encoding="utf-8-sig") as f:
            first_line = f.readline()
        if ("cgm" in first_line.lower() and "mg" in first_line.lower()) or "bg_value" in first_line.lower():
            ds = load_shanghai_t2dm(path, dataset_id=dataset_id)
        else:
            ds = load_standard_csv(path, dataset_id=dataset_id)

    if pdf_path and os.path.exists(pdf_path):
        ds.fingersticks = extract_sinocare_pdf_fingersticks(pdf_path)
    return ds
