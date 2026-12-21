import math
from datetime import timedelta
from typing import Any, Dict, List, Optional, Set

from glycobridge.schemas import CGMPoint

TARGET_PROFILES = {
    "adult_standard": {
        "label_zh": "标准成人 2 型糖尿病（ADA / 中华医学会）",
        "tir_min_pct": 70.0,
        "tbr_max_pct": 4.0,
        "tbr2_max_pct": 1.0,
        "tar_max_pct": 25.0,
        "tar2_max_pct": 5.0,
        "cv_max_pct": 36.0,
        "gmi_max_pct": 7.0,
    },
    "older_high_risk": {
        "label_zh": "老年 / 高风险复杂 2 型糖尿病（ADA Section 13）",
        "tir_min_pct": 50.0,
        "tbr_max_pct": 1.0,
        "tbr2_max_pct": 0.0,
        "tar_max_pct": 50.0,
        "tar2_max_pct": 10.0,
        "cv_max_pct": 36.0,
        "gmi_max_pct": 8.0,
    },
}


def _mean(vals: List[float]) -> float:
    return sum(vals) / len(vals) if vals else 0.0


def _std(vals: List[float], ddof: int = 1) -> float:
    if len(vals) <= ddof:
        return 0.0
    m = _mean(vals)
    return math.sqrt(sum((v - m) ** 2 for v in vals) / (len(vals) - ddof))


def _percentile(sorted_vals: List[float], p: float) -> float:
    if not sorted_vals:
        return 0.0
    k = (len(sorted_vals) - 1) * (p / 100.0)
    f = math.floor(k)
    c = math.ceil(k)
    if f == c:
        return sorted_vals[int(k)]
    return sorted_vals[f] * (c - k) + sorted_vals[c] * (k - f)


def compute_mage(vals: List[float]) -> float:
    if len(vals) < 5:
        return 0.0
    sd = _std(vals, ddof=1)
    if sd == 0:
        return 0.0
    dedup = [vals[0]]
    for v in vals[1:]:
        if v != dedup[-1]:
            dedup.append(v)
    if len(dedup) < 3:
        return 0.0
    extrema = [dedup[0]]
    for i in range(1, len(dedup) - 1):
        if (dedup[i] > dedup[i - 1] and dedup[i] > dedup[i + 1]) or (
            dedup[i] < dedup[i - 1] and dedup[i] < dedup[i + 1]
        ):
            extrema.append(dedup[i])
    extrema.append(dedup[-1])
    excursions = [
        abs(extrema[i + 1] - extrema[i])
        for i in range(len(extrema) - 1)
        if abs(extrema[i + 1] - extrema[i]) > sd
    ]
    return round(_mean(excursions), 2) if excursions else 0.0


def compute_modd(points: List[CGMPoint]) -> Optional[float]:
    lookup = {p.timestamp: p.glucose_mmol for p in points}
    diffs = []
    for p in points:
        prev = p.timestamp - timedelta(hours=24)
        if prev in lookup:
            diffs.append(abs(p.glucose_mmol - lookup[prev]))
    return round(_mean(diffs), 2) if diffs else None


def gri_zone(gri: float) -> str:
    if gri <= 20:
        return "A区（低风险）"
    if gri <= 40:
        return "B区（轻中度风险）"
    if gri <= 60:
        return "C区（中度风险）"
    if gri <= 80:
        return "D区（中高风险）"
    return "E区（极高风险）"


def compute_core_metrics(
    points: List[CGMPoint],
    sampling_interval_min: float,
    target_profile: str = "adult_standard",
    exclude_indices: Optional[Set[int]] = None,
) -> Dict[str, Any]:
    """Deterministic clinical CGM metrics (Battelino 2019, Bergenstal 2018, Klonoff 2023)."""
    filtered = [
        p for idx, p in enumerate(points) if not exclude_indices or idx not in exclude_indices
    ]
    n = len(filtered)
    if n == 0:
        return {"n_points": 0, "error": "No valid points."}

    vals = [p.glucose_mmol for p in filtered]
    mg = _mean(vals)
    sd = _std(vals, ddof=1)
    cv = (sd / mg * 100.0) if mg > 0 else 0.0
    gmi = 3.31 + 0.02392 * (mg * 18.0182)

    tbr2 = sum(1 for v in vals if v < 3.0) / n * 100.0
    tbr1 = sum(1 for v in vals if 3.0 <= v < 3.9) / n * 100.0
    tir = sum(1 for v in vals if 3.9 <= v <= 10.0) / n * 100.0
    titr = sum(1 for v in vals if 3.9 <= v <= 7.8) / n * 100.0
    tar1 = sum(1 for v in vals if 10.0 < v <= 13.9) / n * 100.0
    tar2 = sum(1 for v in vals if v > 13.9) / n * 100.0

    # Klonoff 2023 GRI
    gri_raw = 3.0 * tbr2 + 2.4 * tbr1 + 1.6 * tar2 + 0.8 * tar1
    gri = min(100.0, gri_raw)
    hypo_comp = tbr2 + 0.8 * tbr1
    hyper_comp = tar2 + 0.5 * tar1

    span_hours = (
        (filtered[-1].timestamp - filtered[0].timestamp).total_seconds() / 3600.0
        if n > 1
        else 0.0
    )
    expected_pts = (span_hours * 60.0 / sampling_interval_min) + 1.0 if span_hours > 0 else 1.0
    wear_pct = min(100.0, (n / expected_pts) * 100.0)

    prof = TARGET_PROFILES.get(target_profile, TARGET_PROFILES["adult_standard"])
    tbr_total = tbr1 + tbr2
    tar_total = tar1 + tar2
    target_checks = {
        "tir_met": tir >= prof["tir_min_pct"],
        "tbr_met": tbr_total <= prof["tbr_max_pct"],
        "tbr2_met": tbr2 <= prof["tbr2_max_pct"],
        "tar_met": tar_total <= prof["tar_max_pct"],
        "tar2_met": tar2 <= prof["tar2_max_pct"],
        "cv_met": cv <= prof["cv_max_pct"],
        "gmi_met": gmi <= prof["gmi_max_pct"],
    }

    return {
        "n_points": n,
        "excluded_points": len(exclude_indices) if exclude_indices else 0,
        "start": filtered[0].timestamp.strftime("%Y-%m-%d %H:%M"),
        "end": filtered[-1].timestamp.strftime("%Y-%m-%d %H:%M"),
        "span_hours": round(span_hours, 2),
        "span_days": round(span_hours / 24.0, 2),
        "wear_coverage_pct": round(wear_pct, 1),
        "mg_mmol": round(mg, 2),
        "sd_mmol": round(sd, 2),
        "cv_pct": round(cv, 1),
        "gmi_pct": round(gmi, 1),
        "tir_pct": round(tir, 1),
        "titr_pct": round(titr, 1),
        "tar_total_pct": round(tar_total, 1),
        "tar1_pct": round(tar1, 1),
        "tar2_pct": round(tar2, 1),
        "tbr_total_pct": round(tbr_total, 1),
        "tbr1_pct": round(tbr1, 1),
        "tbr2_pct": round(tbr2, 1),
        "gri": round(gri, 2),
        "gri_zone": gri_zone(gri),
        "gri_hypo_component": round(hypo_comp, 2),
        "gri_hyper_component": round(hyper_comp, 2),
        "min_mmol": round(min(vals), 1),
        "max_mmol": round(max(vals), 1),
        "lage_mmol": round(max(vals) - min(vals), 1),
        "mage_mmol": compute_mage(vals),
        "modd_mmol": compute_modd(filtered),
        "target_profile": target_profile,
        "target_profile_label": prof["label_zh"],
        "target_thresholds": {
            "tir_min_pct": prof["tir_min_pct"],
            "tbr_max_pct": prof["tbr_max_pct"],
            "tbr2_max_pct": prof["tbr2_max_pct"],
            "tar_max_pct": prof["tar_max_pct"],
            "tar2_max_pct": prof["tar2_max_pct"],
            "cv_max_pct": prof["cv_max_pct"],
            "gmi_max_pct": prof["gmi_max_pct"],
        },
        "target_checks": target_checks,
    }


def compute_daily_table(
    points: List[CGMPoint],
    exclude_indices: Optional[Set[int]] = None,
) -> List[Dict[str, Any]]:
    """Compute per-day clinical metrics, optionally excluding flagged artifact indices."""
    filtered = [
        p for idx, p in enumerate(points)
        if not exclude_indices or idx not in exclude_indices
    ]
    by_day: Dict[str, List[CGMPoint]] = {}
    for p in filtered:
        by_day.setdefault(p.timestamp.strftime("%Y-%m-%d"), []).append(p)

    rows = []
    for day, pts in sorted(by_day.items()):
        vals = [p.glucose_mmol for p in pts]
        n = len(vals)
        mg = _mean(vals)
        sd = _std(vals, ddof=1)
        cv = (sd / mg * 100.0) if mg > 0 else 0.0
        rows.append(
            {
                "date": day,
                "n_points": n,
                "mg_mmol": round(mg, 1),
                "sd_mmol": round(sd, 2),
                "cv_pct": round(cv, 1),
                "min_mmol": round(min(vals), 1),
                "max_mmol": round(max(vals), 1),
                "lage_mmol": round(max(vals) - min(vals), 1),
                "tir_pct": round(sum(1 for v in vals if 3.9 <= v <= 10.0) / n * 100.0, 1),
                "tar_pct": round(sum(1 for v in vals if v > 10.0) / n * 100.0, 1),
                "tbr_pct": round(sum(1 for v in vals if v < 3.9) / n * 100.0, 1),
            }
        )
    return rows


def compute_agp_profile(
    points: List[CGMPoint],
    exclude_indices: Optional[Set[int]] = None,
    bin_minutes: int = 30,
) -> List[Dict[str, Any]]:
    """Compute smooth 24-hour AGP percentile profile in fixed minute bins (default 30 min = 48 slots)."""
    if bin_minutes <= 0 or 1440 % bin_minutes != 0:
        bin_minutes = 30
    n_slots = 1440 // bin_minutes
    by_slot_vals: Dict[int, List[float]] = {s: [] for s in range(n_slots)}
    by_slot_days: Dict[int, Set[str]] = {s: set() for s in range(n_slots)}

    for idx, p in enumerate(points):
        if exclude_indices and idx in exclude_indices:
            continue
        mod = p.timestamp.hour * 60 + p.timestamp.minute
        slot = min(n_slots - 1, mod // bin_minutes)
        by_slot_vals[slot].append(p.glucose_mmol)
        by_slot_days[slot].add(p.timestamp.strftime("%Y-%m-%d"))

    rows: List[Dict[str, Any]] = []
    for s in range(n_slots):
        vals = sorted(by_slot_vals[s])
        n = len(vals)
        if n == 0:
            continue
        slot_min = s * bin_minutes
        hh, mm = divmod(slot_min, 60)
        rows.append(
            {
                "slot_min": slot_min,
                "label": f"{hh:02d}:{mm:02d}",
                "n_points": n,
                "n_days": len(by_slot_days[s]),
                "mg_mmol": round(_mean(vals), 2),
                "p05": round(_percentile(vals, 5), 2),
                "p25": round(_percentile(vals, 25), 2),
                "p50": round(_percentile(vals, 50), 2),
                "p75": round(_percentile(vals, 75), 2),
                "p95": round(_percentile(vals, 95), 2),
            }
        )
    return rows


def detect_wear_segments(
    points: List[CGMPoint],
    gap_hours: float = 24.0,
) -> List[Dict[str, Any]]:
    """Split sorted CGM points into contiguous sensor wear segments separated by > gap_hours."""
    if not points:
        return []
    groups: List[List[CGMPoint]] = [[points[0]]]
    for p in points[1:]:
        dt_h = (p.timestamp - groups[-1][-1].timestamp).total_seconds() / 3600.0
        if dt_h > gap_hours:
            groups.append([p])
        else:
            groups[-1].append(p)

    segments: List[Dict[str, Any]] = []
    for idx, seg in enumerate(groups, start=1):
        start_d = seg[0].timestamp.strftime("%Y-%m-%d")
        end_d = seg[-1].timestamp.strftime("%Y-%m-%d")
        day_cnt = len({p.timestamp.strftime("%Y-%m-%d") for p in seg})
        segments.append(
            {
                "index": idx,
                "start_date": start_d,
                "end_date": end_d,
                "days": day_cnt,
                "n_points": len(seg),
                "label": f"第{idx}段 ({start_d[5:]}~{end_d[5:]})",
            }
        )
    return segments


def _summarize_day_spark(day_pts: List[CGMPoint], bin_minutes: int = 20) -> Dict[str, Any]:
    if not day_pts:
        return {
            "n_points": 0,
            "tir_pct": 0.0,
            "tbr_pct": 0.0,
            "tar_pct": 0.0,
            "min_mmol": None,
            "max_mmol": None,
            "mg_mmol": None,
            "pts": [],
        }
    vals = [p.glucose_mmol for p in day_pts]
    n = len(vals)
    buckets: Dict[int, List[CGMPoint]] = {}
    for p in day_pts:
        b = (p.timestamp.hour * 60 + p.timestamp.minute) // bin_minutes
        buckets.setdefault(b, []).append(p)

    spark_pts: List[List[float]] = []
    for b in sorted(buckets.keys()):
        b_pts = buckets[b]
        p_min = min(b_pts, key=lambda x: x.glucose_mmol)
        p_max = max(b_pts, key=lambda x: x.glucose_mmol)
        if p_max.glucose_mmol - p_min.glucose_mmol >= 0.3 and p_min.timestamp != p_max.timestamp:
            pair = sorted([p_min, p_max], key=lambda x: x.timestamp)
            for pt in pair:
                mod = pt.timestamp.hour * 60 + pt.timestamp.minute
                spark_pts.append([mod, round(pt.glucose_mmol, 1)])
        else:
            mid = b_pts[len(b_pts) // 2]
            mod = mid.timestamp.hour * 60 + mid.timestamp.minute
            spark_pts.append([mod, round(mid.glucose_mmol, 1)])

    return {
        "n_points": n,
        "tir_pct": round(sum(1 for v in vals if 3.9 <= v <= 10.0) / n * 100.0, 1),
        "tbr_pct": round(sum(1 for v in vals if v < 3.9) / n * 100.0, 1),
        "tar_pct": round(sum(1 for v in vals if v > 10.0) / n * 100.0, 1),
        "min_mmol": round(min(vals), 1),
        "max_mmol": round(max(vals), 1),
        "mg_mmol": round(_mean(vals), 1),
        "pts": spark_pts,
    }


def build_daily_overview(
    points: List[CGMPoint],
    exclude_indices: Optional[Set[int]] = None,
    bin_minutes: int = 20,
) -> List[Dict[str, Any]]:
    """Build per-day summary + extreme-preserving sparklines for both raw and QC-filtered views."""
    if not points:
        return []
    segments = detect_wear_segments(points, gap_hours=24.0)
    by_day_raw: Dict[str, List[CGMPoint]] = {}
    by_day_qc: Dict[str, List[CGMPoint]] = {}
    for idx, p in enumerate(points):
        dstr = p.timestamp.strftime("%Y-%m-%d")
        by_day_raw.setdefault(dstr, []).append(p)
        if not exclude_indices or idx not in exclude_indices:
            by_day_qc.setdefault(dstr, []).append(p)

    overview: List[Dict[str, Any]] = []
    for day in sorted(by_day_raw.keys()):
        seg_idx = 1
        for seg in segments:
            if seg["start_date"] <= day <= seg["end_date"]:
                seg_idx = seg["index"]
                break
        raw_summary = _summarize_day_spark(by_day_raw[day], bin_minutes=bin_minutes)
        if exclude_indices:
            qc_summary = _summarize_day_spark(by_day_qc.get(day, []), bin_minutes=bin_minutes)
        else:
            qc_summary = raw_summary
        overview.append(
            {
                "date": day,
                "segment_index": seg_idx,
                "raw": raw_summary,
                "qc": qc_summary,
            }
        )
    return overview


def compute_hourly_table(points: List[CGMPoint]) -> List[Dict[str, Any]]:
    by_hr: Dict[int, List[float]] = {h: [] for h in range(24)}
    for p in points:
        by_hr[p.timestamp.hour].append(p.glucose_mmol)

    rows = []
    for h in range(24):
        vals = sorted(by_hr[h])
        n = len(vals)
        if n == 0:
            continue
        rows.append(
            {
                "hour": h,
                "label": f"{h:02d}:00-{h+1:02d}:00",
                "n_points": n,
                "mg_mmol": round(_mean(vals), 2),
                "p05": round(_percentile(vals, 5), 2),
                "p25": round(_percentile(vals, 25), 2),
                "p50": round(_percentile(vals, 50), 2),
                "p75": round(_percentile(vals, 75), 2),
                "p95": round(_percentile(vals, 95), 2),
                "min_mmol": round(vals[0], 1),
                "max_mmol": round(vals[-1], 1),
                "tir_pct": round(sum(1 for v in vals if 3.9 <= v <= 10.0) / n * 100.0, 1),
                "tar_pct": round(sum(1 for v in vals if v > 10.0) / n * 100.0, 1),
                "tbr_pct": round(sum(1 for v in vals if v < 3.9) / n * 100.0, 1),
            }
        )
    return rows


def compute_time_window_stats(
    points: List[CGMPoint],
    start_hour: int = 0,
    end_hour: int = 23,
    last_n_days: Optional[int] = None,
) -> Dict[str, Any]:
    """
    Deterministic custom time-of-day & last-N-days window aggregator.
    Supports cross-midnight windows like start_hour=22, end_hour=6.
    """
    if not points:
        return {"n_points": 0, "error": "No CGM points."}

    sh = max(0, min(23, int(start_hour)))
    eh = max(0, min(23, int(end_hour)))

    scoped = points
    if last_n_days is not None and int(last_n_days) > 0:
        cutoff = points[-1].timestamp - timedelta(days=int(last_n_days))
        scoped = [p for p in points if p.timestamp >= cutoff]

    def _in_hour_window(hr: int) -> bool:
        if sh <= eh:
            return sh <= hr <= eh
        return hr >= sh or hr <= eh

    matched = [p for p in scoped if _in_hour_window(p.timestamp.hour)]
    if not matched:
        return {
            "start_hour": sh,
            "end_hour": eh,
            "last_n_days": last_n_days,
            "n_points": 0,
            "note": "该时间窗口内无有效监测点。",
        }

    vals = [p.glucose_mmol for p in matched]
    n = len(vals)
    mg = _mean(vals)
    sd = _std(vals, ddof=1)
    cv = (sd / mg * 100.0) if mg > 0 else 0.0
    max_pt = max(matched, key=lambda p: p.glucose_mmol)
    min_pt = min(matched, key=lambda p: p.glucose_mmol)
    days_covered = sorted({p.timestamp.strftime("%Y-%m-%d") for p in matched})

    return {
        "window_label": f"{sh:02d}:00–{eh:02d}:59",
        "last_n_days": last_n_days,
        "days_covered": len(days_covered),
        "n_points": n,
        "mg_mmol": round(mg, 2),
        "sd_mmol": round(sd, 2),
        "cv_pct": round(cv, 1),
        "tir_pct": round(sum(1 for v in vals if 3.9 <= v <= 10.0) / n * 100.0, 1),
        "tar_pct": round(sum(1 for v in vals if v > 10.0) / n * 100.0, 1),
        "tbr_pct": round(sum(1 for v in vals if v < 3.9) / n * 100.0, 1),
        "max_mmol": round(max_pt.glucose_mmol, 1),
        "max_time": max_pt.timestamp.strftime("%Y-%m-%d %H:%M"),
        "min_mmol": round(min_pt.glucose_mmol, 1),
        "min_time": min_pt.timestamp.strftime("%Y-%m-%d %H:%M"),
    }
