from typing import Any, Callable, Dict, List, Set, Tuple

from glycobridge.engine.qc import (
    detect_wear_segments,
    estimate_local_interval_min,
    evaluate_pisa_compression,
    segment_hours_since_insertion,
)
from glycobridge.schemas import CGMPoint


def _group_episodes(
    points: List[CGMPoint],
    condition_fn: Callable[[float], bool],
    sampling_interval_min: float,
) -> List[Tuple[int, int]]:
    """
    Battelino 2019 two-sided 15-min recovery rule:
    - Never bridges across a gap > max(2.5 * interval, 15 min)
    - Episode ends once glucose stays out of range for >= 15 min.
    """
    n = len(points)
    episodes: List[Tuple[int, int]] = []
    i = 0
    while i < n:
        if condition_fn(points[i].glucose_mmol):
            local_iv = estimate_local_interval_min(points, i, sampling_interval_min)
            recovery_pts = max(1, int(round(15.0 / local_iv)))
            max_gap_sec = max(local_iv * 2.5, 15.0) * 60.0
            start = i
            last_in = i
            j = i + 1
            consec_out = 0
            while j < n:
                if (points[j].timestamp - points[j - 1].timestamp).total_seconds() > max_gap_sec:
                    break
                if condition_fn(points[j].glucose_mmol):
                    last_in = j
                    consec_out = 0
                else:
                    consec_out += 1
                    if consec_out >= recovery_pts:
                        break
                j += 1
            episodes.append((start, last_in))
            i = last_in + 1
        else:
            i += 1
    return episodes


def build_episode_graph(
    points: List[CGMPoint],
    sampling_interval_min: float,
    hourly_table: List[Dict[str, Any]],
) -> Dict[str, Any]:
    if not points:
        return {
            "low_episodes": [],
            "high_episodes": [],
            "rebound_after_low_chains": [],
            "cross_day_aggregation_illusion": {"detected": False},
            "artifact_point_indices": set(),
        }

    segments = detect_wear_segments(points)
    n = len(points)
    artifact_indices: Set[int] = set()

    # 1. Low episodes (<3.9 mmol/L)
    raw_lows = _group_episodes(points, lambda v: v < 3.9, sampling_interval_min)
    low_episodes: List[Dict[str, Any]] = []
    for s_idx, e_idx in raw_lows:
        sub = points[s_idx : e_idx + 1]
        nadir_rel = min(range(len(sub)), key=lambda k: sub[k].glucose_mmol)
        nadir_idx = s_idx + nadir_rel
        nadir_pt = points[nadir_idx]
        n_below = sum(1 for p in sub if p.glucose_mmol < 3.9)
        local_iv = estimate_local_interval_min(points, nadir_idx, sampling_interval_min)
        dur_min = round(n_below * local_iv, 1)

        pisa = evaluate_pisa_compression(
            points, s_idx, e_idx, nadir_idx, dur_min, local_iv
        )

        if nadir_pt.glucose_mmol < 3.0:
            category = "confirmed_clinical_hypo_l2"
            category_zh = "L2 严重低血糖（<3.0）"
        elif dur_min >= 15.0:
            category = "confirmed_clinical_hypo_l1"
            category_zh = "L1 临床低血糖（≥15分钟）"
        elif pisa["likely_compression_artifact"]:
            category = "likely_compression_artifact"
            category_zh = "疑似夜间压迫伪影（<15分钟 V型）"
            for k in range(s_idx, e_idx + 1):
                if points[k].glucose_mmol < 3.9:
                    artifact_indices.add(k)
        else:
            category = "transient_borderline_low"
            category_zh = "短暂临界偏低（<15分钟）"

        trace = [
            f"{points[k].timestamp.strftime('%H:%M')}:{points[k].glucose_mmol:.1f}"
            for k in range(max(0, s_idx - 3), min(n, e_idx + 4))
        ]
        low_episodes.append(
            {
                "id": f"LOW_{len(low_episodes)+1}",
                "date": points[s_idx].timestamp.strftime("%Y-%m-%d"),
                "start": points[s_idx].timestamp.strftime("%Y-%m-%d %H:%M"),
                "end": points[e_idx].timestamp.strftime("%Y-%m-%d %H:%M"),
                "duration_min": dur_min,
                "n_points": n_below,
                "nadir_time": nadir_pt.timestamp.strftime("%Y-%m-%d %H:%M"),
                "nadir_mmol": nadir_pt.glucose_mmol,
                "category": category,
                "category_zh": category_zh,
                "pisa_detail": pisa,
                "context_trace": trace,
                "_end_ts": points[e_idx].timestamp,
            }
        )

    # 2. High episodes (>10.0 mmol/L)
    raw_highs = _group_episodes(points, lambda v: v > 10.0, sampling_interval_min)
    high_episodes: List[Dict[str, Any]] = []
    for s_idx, e_idx in raw_highs:
        sub = points[s_idx : e_idx + 1]
        peak_pt = max(sub, key=lambda p: p.glucose_mmol)
        n_above = sum(1 for p in sub if p.glucose_mmol > 10.0)
        local_iv = estimate_local_interval_min(points, s_idx, sampling_interval_min)
        dur_min = round(n_above * local_iv, 1)
        _, seg_hrs = segment_hours_since_insertion(points[s_idx].timestamp, segments, points)
        hrs_since_insert = round(seg_hrs, 1)

        win = points[max(0, s_idx - 4) : min(n, e_idx + 5)]
        local_jumps = [
            abs(win[k].glucose_mmol - win[k - 1].glucose_mmol)
            for k in range(1, len(win))
            if (win[k].timestamp - win[k - 1].timestamp).total_seconds() <= local_iv * 1.5 * 60
        ]
        max_local_jump = round(max(local_jumps), 2) if local_jumps else 0.0
        jump_cut = 1.0 if local_iv <= 5.0 else 2.0

        is_warmup_artifact = bool(
            hrs_since_insert <= 24.0 and max_local_jump >= jump_cut and dur_min < 15.0
        )
        if is_warmup_artifact:
            category = "warmup_artifact"
            category_zh = "首24h探头磨合抖动伪影"
            for k in range(s_idx, e_idx + 1):
                if points[k].glucose_mmol > 10.0:
                    artifact_indices.add(k)
        elif peak_pt.glucose_mmol > 13.9:
            category = "confirmed_hyper_l2"
            category_zh = "L2 显著高血糖（>13.9）"
        elif dur_min >= 15.0:
            category = "confirmed_hyper_l1"
            category_zh = "L1 稳态高血糖（≥15分钟）"
        else:
            category = "transient_hyper"
            category_zh = "短暂轻度偏高（<15分钟）"

        trace = [
            f"{points[k].timestamp.strftime('%H:%M')}:{points[k].glucose_mmol:.1f}"
            for k in range(max(0, s_idx - 2), min(n, e_idx + 3))
        ]
        high_episodes.append(
            {
                "id": f"HIGH_{len(high_episodes)+1}",
                "date": points[s_idx].timestamp.strftime("%Y-%m-%d"),
                "start": points[s_idx].timestamp.strftime("%Y-%m-%d %H:%M"),
                "end": points[e_idx].timestamp.strftime("%Y-%m-%d %H:%M"),
                "duration_min": dur_min,
                "n_points": n_above,
                "peak_time": peak_pt.timestamp.strftime("%Y-%m-%d %H:%M"),
                "peak_mmol": peak_pt.glucose_mmol,
                "hours_since_insertion": hrs_since_insert,
                "max_local_jump_mmol": max_local_jump,
                "category": category,
                "category_zh": category_zh,
                "context_trace": trace,
                "_start_ts": points[s_idx].timestamp,
            }
        )

    # 3. Same-night rebound_after_low chains (hyper within 3h after low)
    rebound_chains = []
    for low in low_episodes:
        for high in high_episodes:
            if high["category"] == "warmup_artifact":
                continue
            dt_hrs = (high["_start_ts"] - low["_end_ts"]).total_seconds() / 3600.0
            if 0.0 <= dt_hrs <= 3.0:
                rebound_chains.append(
                    {
                        "low_id": low["id"],
                        "high_id": high["id"],
                        "interval_hours": round(dt_hrs, 2),
                        "low_nadir": low["nadir_mmol"],
                        "high_peak": high["peak_mmol"],
                    }
                )

    # 4. Detect Cross-Day Aggregation Illusion in late-night hours (21:00-03:00)
    night_hours = {21, 22, 23, 0, 1, 2}
    hourly_night_tar = [r for r in hourly_table if r["hour"] in night_hours and r["tar_pct"] > 0]
    hourly_night_tbr = [r for r in hourly_table if r["hour"] in night_hours and r["tbr_pct"] > 0]

    def _night_key(ts) -> str:
        # Group 21:00-23:59 and next day 00:00-02:59 under the same evening date
        if ts.hour < 3:
            from datetime import timedelta
            return (ts - timedelta(days=1)).strftime("%Y-%m-%d")
        return ts.strftime("%Y-%m-%d")

    night_high_dates = {
        _night_key(h["_start_ts"])
        for h in high_episodes
        if h["_start_ts"].hour in night_hours and h["category"] != "warmup_artifact"
    }
    night_low_dates = {
        _night_key(l["_end_ts"])
        for l in low_episodes
        if l["_end_ts"].hour in night_hours
    }
    same_night_overlap = sorted(night_high_dates & night_low_dates)
    illusion_detected = bool(hourly_night_tar and hourly_night_tbr and len(same_night_overlap) == 0)

    def _fmt_zh_dates(date_list):
        out = []
        for d in sorted(date_list):
            parts = d.split("-")
            if len(parts) == 3:
                out.append(f"{int(parts[1])}月{int(parts[2])}日")
            else:
                out.append(d)
        return "、".join(out)

    def _fmt_bins(bin_rows):
        return "、".join(r["label"].replace("-", "–") for r in bin_rows)

    cross_day_illusion = {
        "detected": illusion_detected,
        "hourly_night_tar_bins": [r["label"] for r in hourly_night_tar],
        "hourly_night_tbr_bins": [r["label"] for r in hourly_night_tbr],
        "actual_night_high_dates": sorted(night_high_dates),
        "actual_night_low_dates": sorted(night_low_dates),
        "same_night_overlap_dates": same_night_overlap,
        "explanation_zh": (
            f"分时段汇总表在夜间同时出现偏高（{_fmt_bins(hourly_night_tar)}）与偏低"
            f"（{_fmt_bins(hourly_night_tbr)}），易误判为「同夜先高后低」；"
            f"回溯逐日事件证实：晚间高值仅见于 {_fmt_zh_dates(night_high_dates)}，"
            f"夜间低值仅见于 {_fmt_zh_dates(night_low_dates)}，同夜重叠 0 次（跨日聚合幻觉）。"
            if illusion_detected
            else "未检出夜间跨日聚合幻觉。"
        ),
    }

    # Strip private datetime keys before returning JSON-safe dict
    for low in low_episodes:
        low.pop("_end_ts", None)
    for high in high_episodes:
        high.pop("_start_ts", None)

    return {
        "low_episodes": low_episodes,
        "high_episodes": high_episodes,
        "confirmed_clinical_hypo_count": sum(
            1 for l in low_episodes if l["category"].startswith("confirmed_clinical_hypo")
        ),
        "likely_compression_count": sum(
            1 for l in low_episodes if l["category"] == "likely_compression_artifact"
        ),
        "steady_hyper_count": sum(
            1 for h in high_episodes if h["category"] in ("confirmed_hyper_l1", "confirmed_hyper_l2")
        ),
        "warmup_artifact_high_count": sum(
            1 for h in high_episodes if h["category"] == "warmup_artifact"
        ),
        "rebound_after_low_chains": rebound_chains,
        "cross_day_aggregation_illusion": cross_day_illusion,
        "artifact_point_indices": artifact_indices,
    }
