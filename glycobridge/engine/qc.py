from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

from glycobridge.schemas import CGMPoint, FingerstickPoint

WEAR_SEGMENT_GAP_HOURS = 6.0


def detect_wear_segments(
    points: List[CGMPoint], gap_hours: float = WEAR_SEGMENT_GAP_HOURS
) -> List[Tuple[int, int, datetime]]:
    """
    Split a multi-period merged timeline into independent sensor wear segments
    whenever consecutive points are separated by > 6 hours (new sensor insertion).
    Returns list of (start_idx, end_idx, seg_start_ts).
    """
    if not points:
        return []
    gap_sec = gap_hours * 3600.0
    segments: List[Tuple[int, int, datetime]] = []
    seg_start = 0
    for i in range(1, len(points)):
        if (points[i].timestamp - points[i - 1].timestamp).total_seconds() > gap_sec:
            segments.append((seg_start, i - 1, points[seg_start].timestamp))
            seg_start = i
    segments.append((seg_start, len(points) - 1, points[seg_start].timestamp))
    return segments


def segment_hours_since_insertion(
    ts: datetime, segments: List[Tuple[int, int, datetime]], points: List[CGMPoint]
) -> Tuple[int, float]:
    """Return (segment_index, hours_since_that_segment_start) for a timestamp."""
    if not segments:
        return 0, 0.0
    for idx, (s_i, e_i, s_ts) in enumerate(segments):
        if s_ts <= ts <= points[e_i].timestamp:
            return idx, (ts - s_ts).total_seconds() / 3600.0
    # Nearest segment fallback
    best_idx = min(
        range(len(segments)),
        key=lambda k: min(
            abs((ts - segments[k][2]).total_seconds()),
            abs((ts - points[segments[k][1]].timestamp).total_seconds()),
        ),
    )
    return best_idx, (ts - segments[best_idx][2]).total_seconds() / 3600.0


def estimate_local_interval_min(
    points: List[CGMPoint], center_idx: int, fallback_interval_min: float
) -> float:
    """Estimate local sampling interval around an episode (handles mixed 3-min / 15-min timelines)."""
    n = len(points)
    lo = max(1, center_idx - 12)
    hi = min(n, center_idx + 13)
    deltas = []
    for k in range(lo, hi):
        d_min = (points[k].timestamp - points[k - 1].timestamp).total_seconds() / 60.0
        if 0.5 <= d_min <= 60.0:
            deltas.append(round(d_min, 2))
    if not deltas:
        return fallback_interval_min
    deltas.sort()
    return deltas[len(deltas) // 2]


def detect_gaps(points: List[CGMPoint], sampling_interval_min: float) -> List[Dict[str, Any]]:
    """Detect sensor signal gaps exceeding max(2.5 * local_interval, 15 min)."""
    gaps = []
    for i in range(1, len(points)):
        local_iv = estimate_local_interval_min(points, i, sampling_interval_min)
        gap_threshold_sec = max(local_iv * 2.5, 15.0) * 60.0
        d_sec = (points[i].timestamp - points[i - 1].timestamp).total_seconds()
        if d_sec > gap_threshold_sec:
            gaps.append(
                {
                    "start": points[i - 1].timestamp.strftime("%Y-%m-%d %H:%M"),
                    "end": points[i].timestamp.strftime("%Y-%m-%d %H:%M"),
                    "duration_min": round(d_sec / 60.0, 1),
                }
            )
    return gaps


def audit_first_24h_warmup(
    points: List[CGMPoint], sampling_interval_min: float
) -> Dict[str, Any]:
    """
    Compare first-24h sensor settling volatility against steady-state (>24h),
    independently anchoring the first 24h of EACH sensor wear segment (>6h gap).
    """
    if len(points) < 2:
        return {"has_warmup_instability": False, "wear_segments_count": 0}

    segments = detect_wear_segments(points)
    w24_rocs, post_rocs = [], []
    w24_jumps, post_jumps = [], []

    for s_i, e_i, seg_t0 in segments:
        seg_iv = estimate_local_interval_min(points, (s_i + e_i) // 2, sampling_interval_min)
        max_step_sec = seg_iv * 1.5 * 60.0
        jump_threshold = 1.0 if seg_iv <= 5.0 else 2.0
        for i in range(s_i + 1, e_i + 1):
            dt_sec = (points[i].timestamp - points[i - 1].timestamp).total_seconds()
            if dt_sec <= 0 or dt_sec > max_step_sec:
                continue
            dg = abs(points[i].glucose_mmol - points[i - 1].glucose_mmol)
            roc = dg / (dt_sec / 60.0)
            hrs = (points[i].timestamp - seg_t0).total_seconds() / 3600.0
            if hrs <= 24.0:
                w24_rocs.append(roc)
                w24_jumps.append((dg, jump_threshold))
            else:
                post_rocs.append(roc)
                post_jumps.append((dg, jump_threshold))

    w24_mean_roc = sum(w24_rocs) / len(w24_rocs) if w24_rocs else 0.0
    post_mean_roc = sum(post_rocs) / len(post_rocs) if post_rocs else 0.0
    w24_large = sum(1 for dg, th in w24_jumps if dg >= th)
    post_large = sum(1 for dg, th in post_jumps if dg >= th)

    w24_rate = (w24_large / len(w24_jumps)) if w24_jumps else 0.0
    post_rate = (post_large / len(post_jumps)) if post_jumps else 0.0
    density_ratio = round(w24_rate / post_rate, 1) if post_rate > 0 else (99.0 if w24_rate > 0 else 1.0)
    roc_ratio = round(w24_mean_roc / post_mean_roc, 2) if post_mean_roc > 0 else 1.0
    base_jump_th = 1.0 if sampling_interval_min <= 5.0 else 2.0

    return {
        "wear_segments_count": len(segments),
        "has_warmup_instability": bool(roc_ratio >= 1.5 or density_ratio >= 5.0),
        "jump_threshold_mmol": base_jump_th,
        "first_24h_mean_abs_roc": round(w24_mean_roc, 4),
        "steady_mean_abs_roc": round(post_mean_roc, 4),
        "roc_ratio": roc_ratio,
        "first_24h_large_jumps": w24_large,
        "steady_large_jumps": post_large,
        "first_24h_max_jump": round(max(dg for dg, _ in w24_jumps), 2) if w24_jumps else 0.0,
        "steady_max_jump": round(max(dg for dg, _ in post_jumps), 2) if post_jumps else 0.0,
        "jump_density_ratio": density_ratio,
    }


def evaluate_pisa_compression(
    points: List[CGMPoint],
    start_idx: int,
    end_idx: int,
    nadir_idx: int,
    duration_min: float,
    sampling_interval_min: float,
) -> Dict[str, Any]:
    """
    Offline two-sided monotonic-segment PISA (Pressure-Induced Sensor Attenuation) screener.
    Conservative 4-condition AND gate (asymmetric clinical safety):
      1. Local sampling interval < 10 min (automatically skips 15-min segments in mixed timelines)
      2. Nocturnal (22:00 - 07:00)
      3. Duration < 15 min AND nadir >= 3.0 mmol/L (L2 severe hypo is NEVER downgraded)
      4. Monotonic pre-drop & post-rebound slope >= 0.11 mmol/L/min AND recovery >= 80%
    """
    n = len(points)
    nadir_pt = points[nadir_idx]
    hr = nadir_pt.timestamp.hour
    is_nocturnal = hr >= 22 or hr < 7

    if sampling_interval_min >= 10.0:
        return {
            "likely_compression_artifact": False,
            "reason": f"局部采样间隔 ({sampling_interval_min} 分钟) 过粗，跳过短时夜间压迫伪影筛查。",
            "is_nocturnal": is_nocturnal,
            "drop_rate_mmol_per_min": None,
            "rebound_rate_mmol_per_min": None,
            "recovery_ratio": None,
        }

    pre_idx = nadir_idx
    while pre_idx > 0:
        dt_from_nadir = (nadir_pt.timestamp - points[pre_idx - 1].timestamp).total_seconds() / 60.0
        if dt_from_nadir > 18.0:
            break
        if points[pre_idx - 1].glucose_mmol >= points[pre_idx].glucose_mmol + 0.1:
            pre_idx -= 1
        else:
            break

    post_idx = nadir_idx
    while post_idx + 1 < n and points[post_idx + 1].glucose_mmol <= nadir_pt.glucose_mmol + 0.05:
        if (points[post_idx + 1].timestamp - nadir_pt.timestamp).total_seconds() / 60.0 > 6.0:
            break
        post_idx += 1
    rebound_start_idx = post_idx
    while post_idx + 1 < n:
        dt_from_start = (points[post_idx + 1].timestamp - points[rebound_start_idx].timestamp).total_seconds() / 60.0
        if dt_from_start > 18.0:
            break
        if points[post_idx + 1].glucose_mmol >= points[post_idx].glucose_mmol + 0.1:
            post_idx += 1
        else:
            break

    pre_peak = points[pre_idx]
    post_peak = points[post_idx]
    drop_amp = pre_peak.glucose_mmol - nadir_pt.glucose_mmol
    rebound_amp = post_peak.glucose_mmol - nadir_pt.glucose_mmol
    drop_dt = max((nadir_pt.timestamp - pre_peak.timestamp).total_seconds() / 60.0, 1.0)
    rebound_dt = max((post_peak.timestamp - points[rebound_start_idx].timestamp).total_seconds() / 60.0, 1.0)

    drop_rate = drop_amp / drop_dt
    rebound_rate = rebound_amp / rebound_dt
    recovery_ratio = (rebound_amp / drop_amp) if drop_amp > 0.2 else 0.0

    severe_hypo_lock = nadir_pt.glucose_mmol < 3.0
    meets_pisa = bool(
        (not severe_hypo_lock)
        and is_nocturnal
        and duration_min < 15.0
        and drop_rate >= 0.11
        and rebound_rate >= 0.11
        and recovery_ratio >= 0.80
    )

    if severe_hypo_lock:
        reason = "谷值 <3.0 mmol/L（L2 严重低血糖红线），强制保留为临床关注事件，绝不降级为伪影。"
    elif meets_pisa:
        reason = (
            f"夜间 V 型速降速升（降速 {drop_rate:.2f} / 升速 {rebound_rate:.2f} mmol/L/min，"
            f"回弹率 {recovery_ratio*100:.0f}%，低于 3.9 仅 {duration_min:.0f} 分钟），高度疑似睡眠压迫伪影。"
        )
    else:
        reason = "不满足保守四条件压迫伪影标准，保留为需关注低血糖波动。"

    return {
        "likely_compression_artifact": meets_pisa,
        "reason": reason,
        "is_nocturnal": is_nocturnal,
        "pre_peak_mmol": pre_peak.glucose_mmol,
        "post_peak_mmol": post_peak.glucose_mmol,
        "drop_rate_mmol_per_min": round(drop_rate, 3),
        "rebound_rate_mmol_per_min": round(rebound_rate, 3),
        "recovery_ratio": round(recovery_ratio, 2),
        "recovery_ratio_pct": round(recovery_ratio * 100.0, 1),
    }


def audit_fingersticks(
    points: List[CGMPoint], fingersticks: List[FingerstickPoint]
) -> Dict[str, Any]:
    """
    Audit manual & table fingerstick logs for dirty entries and systematic CGM bias.
    Evaluates each fingerstick against its OWN wear segment (>6h gap) so Sensor 1 bias
    never contaminates Sensor 2.
    """
    if not points or not fingersticks:
        return {
            "total_count": 0,
            "dirty_count": 0,
            "steady_clean_pairs": 0,
            "steady_bias_bgm_minus_cgm_mmol": None,
            "steady_mard_pct": None,
            "segment_biases": [],
            "records": [],
        }

    segments = detect_wear_segments(points)
    records = []
    by_seg_offsets: Dict[int, List[float]] = {}
    by_seg_ards: Dict[int, List[float]] = {}
    dirty_count = 0

    for fs in fingersticks:
        nearest = min(points, key=lambda p: abs((p.timestamp - fs.timestamp).total_seconds()))
        time_diff_min = abs((nearest.timestamp - fs.timestamp).total_seconds()) / 60.0
        offset = round(fs.glucose_mmol - nearest.glucose_mmol, 2)
        ard = round(abs(offset) / fs.glucose_mmol * 100.0, 1) if fs.glucose_mmol > 0 else 0.0
        seg_idx, hrs_since_seg = segment_hours_since_insertion(fs.timestamp, segments, points)
        hr = fs.timestamp.hour

        flags = []
        if "睡前" in fs.tag and (6 <= hr <= 17):
            flags.append(f"时段标签矛盾（{fs.timestamp.strftime('%H:%M')} 标为「{fs.tag}」）")
        if "空腹" in fs.tag and (14 <= hr <= 23):
            flags.append(f"时段标签矛盾（{fs.timestamp.strftime('%H:%M')} 标为「{fs.tag}」）")
        if abs(offset) >= 3.5 and ard >= 40.0:
            flags.append(f"与同期 CGM 偏差过大（差值 {offset:+.1f} mmol/L, ARD {ard}%）")

        is_dirty = len(flags) > 0
        if is_dirty:
            dirty_count += 1
        elif hrs_since_seg > 24.0 and time_diff_min <= 10.0:
            by_seg_offsets.setdefault(seg_idx, []).append(offset)
            by_seg_ards.setdefault(seg_idx, []).append(ard)

        records.append(
            {
                "bgm_id": getattr(fs, "bgm_id", ""),
                "source": getattr(fs, "source", "table_or_embedded"),
                "segment_index": seg_idx,
                "timestamp": fs.timestamp.strftime("%Y-%m-%d %H:%M"),
                "tag": fs.tag,
                "bgm_mmol": fs.glucose_mmol,
                "nearest_cgm_time": nearest.timestamp.strftime("%Y-%m-%d %H:%M"),
                "nearest_cgm_mmol": nearest.glucose_mmol,
                "offset_bgm_minus_cgm": offset,
                "ard_pct": ard,
                "in_first_24h": 0.0 <= hrs_since_seg <= 24.0,
                "is_dirty": is_dirty,
                "qc_flags": flags,
            }
        )

    segment_biases = []
    for s_idx in sorted(by_seg_offsets.keys()):
        offs = by_seg_offsets[s_idx]
        ards = by_seg_ards[s_idx]
        seg_s, seg_e, seg_t0 = segments[s_idx]
        segment_biases.append(
            {
                "segment_index": s_idx,
                "period": f"{seg_t0.strftime('%Y-%m-%d')} 至 {points[seg_e].timestamp.strftime('%Y-%m-%d')}",
                "clean_pairs": len(offs),
                "bias_bgm_minus_cgm_mmol": round(sum(offs) / len(offs), 2),
                "mard_pct": round(sum(ards) / len(ards), 1),
            }
        )

    # Headline steady bias uses the latest calibrated wear segment (avoids averaging two different sensors)
    if segment_biases:
        latest = segment_biases[-1]
        mean_bias = latest["bias_bgm_minus_cgm_mmol"]
        mean_mard = latest["mard_pct"]
        steady_pairs = latest["clean_pairs"]
    else:
        mean_bias = None
        mean_mard = None
        steady_pairs = 0

    return {
        "total_count": len(records),
        "dirty_count": dirty_count,
        "steady_clean_pairs": steady_pairs,
        "steady_bias_bgm_minus_cgm_mmol": mean_bias,
        "steady_mard_pct": mean_mard,
        "segment_biases": segment_biases,
        "records": records,
    }
