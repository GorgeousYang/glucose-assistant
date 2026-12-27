from typing import Any, Dict, List, Optional, Set

from glycobridge.engine.bgm_store import manual_records_to_points
from glycobridge.engine.episodes import build_episode_graph
from glycobridge.engine.investigations import run_pattern_investigations
from glycobridge.engine.meals import analyze_meals_against_cgm
from glycobridge.engine.metrics import (
    build_overview_plain_summary,
    compute_agp_profile,
    compute_core_metrics,
    compute_daily_table,
    compute_hourly_table,
    compute_timeblock_completeness,
)
from glycobridge.engine.qc import (
    audit_fingersticks,
    audit_first_24h_warmup,
    detect_gaps,
)
from glycobridge.schemas import CGMDataset


def _collect_numeric_whitelist(obj: Any, acc: Set[float]) -> None:
    if isinstance(obj, bool):
        return
    if isinstance(obj, (int, float)):
        acc.add(round(float(obj), 2))
        acc.add(round(float(obj), 1))
        acc.add(float(int(round(float(obj)))))
    elif isinstance(obj, dict):
        for v in obj.values():
            _collect_numeric_whitelist(v, acc)
    elif isinstance(obj, list):
        for item in obj:
            _collect_numeric_whitelist(item, acc)


def _check_critical_alerts(
    raw_metrics: Dict[str, Any], episodes: Dict[str, Any], target_profile: str = "adult_standard"
) -> List[Dict[str, str]]:
    """Guardrail 1 (Pre-LLM): Hard clinical critical-value rules."""
    alerts: List[Dict[str, str]] = []
    if raw_metrics.get("min_mmol", 99) < 3.0 or raw_metrics.get("tbr2_pct", 0) > 0:
        alerts.append(
            {
                "level": "CRITICAL_HYPO",
                "message": (
                    f"检测到严重低血糖风险（最低 {raw_metrics['min_mmol']} mmol/L，TBR2={raw_metrics['tbr2_pct']}%），"
                    "请立即以指尖血复核并尽快联系内分泌科医生评估低血糖原因。"
                ),
            }
        )
    if raw_metrics.get("max_mmol", 0) > 16.7:
        alerts.append(
            {
                "level": "CRITICAL_HYPER",
                "message": (
                    f"检测到极高血糖值（最高 {raw_metrics['max_mmol']} mmol/L，>16.7 mmol/L），"
                    "如伴口渴、恶心、腹痛或乏力请立即就医排查急性高血糖风险。"
                ),
            }
        )
    long_hypos = [
        l for l in episodes.get("low_episodes", []) if l.get("duration_min", 0) >= 30.0
    ]
    if long_hypos:
        alerts.append(
            {
                "level": "PROLONGED_HYPO",
                "message": (
                    f"检测到 {len(long_hypos)} 次持续 ≥30 分钟的持续偏低事件（<3.9 mmol/L），"
                    "建议携带记录优先向主治医生反馈。"
                ),
            }
        )
    if target_profile == "older_high_risk":
        non_pisa_lows = [
            l for l in episodes.get("low_episodes", []) if l.get("category") != "likely_compression_artifact"
        ]
        if raw_metrics.get("tbr_total_pct", 0) >= 1.0 and non_pisa_lows:
            alerts.append(
                {
                    "level": "OLDER_HYPO_RISK",
                    "message": (
                        f"老年/高风险标准下偏低占比达 {raw_metrics['tbr_total_pct']}%（已超过 <1% 安全线），"
                        "建议优先排查低血糖原因并与医生确认方案。"
                    ),
                }
            )
    return alerts


def analyze_dataset(
    dataset: CGMDataset,
    target_profile: str = "adult_standard",
    saved_meals: Optional[List[Dict[str, Any]]] = None,
    manual_fingersticks: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    points = dataset.points
    interval = dataset.sampling_interval_min

    raw_metrics = compute_core_metrics(points, interval, target_profile=target_profile)
    daily_table = compute_daily_table(points)
    hourly_table = compute_hourly_table(points)
    gaps = detect_gaps(points, interval)
    warmup_audit = audit_first_24h_warmup(points, interval)

    combined_fs = list(dataset.fingersticks) + manual_records_to_points(manual_fingersticks or [])
    combined_fs.sort(key=lambda x: x.timestamp)
    fingerstick_audit = audit_fingersticks(points, combined_fs)

    episodes = build_episode_graph(points, interval, hourly_table)
    meal_analysis = analyze_meals_against_cgm(points, saved_meals or [], interval)

    artifact_indices = episodes.pop("artifact_point_indices", set())
    qc_filtered_metrics = compute_core_metrics(
        points, interval, target_profile=target_profile, exclude_indices=artifact_indices
    )
    agp_profile = compute_agp_profile(points, bin_minutes=30)
    qc_filtered_agp_profile = compute_agp_profile(
        points, exclude_indices=artifact_indices, bin_minutes=30
    )
    qc_filtered_daily_table = compute_daily_table(points, exclude_indices=artifact_indices)

    manual_notes = [
        {"timestamp": p.timestamp.strftime("%Y-%m-%d %H:%M"), "glucose_mmol": p.glucose_mmol, "note": p.note}
        for p in points
        if p.note
    ]

    artifact_timestamps = sorted(
        {
            points[i].timestamp.strftime("%Y-%m-%d %H:%M")
            for i in artifact_indices
            if 0 <= i < len(points)
        }
    )

    qc_report = {
        "gaps": gaps,
        "gap_count": len(gaps),
        "warmup_24h": warmup_audit,
        "fingersticks": fingerstick_audit,
        "manual_notes_sample": manual_notes[:10],
        "artifact_points_flagged": len(artifact_indices),
        "artifact_timestamps": artifact_timestamps,
    }

    investigations = run_pattern_investigations(
        points=points,
        daily_table=daily_table,
        hourly_table=hourly_table,
        qc_report=qc_report,
        episodes=episodes,
        meal_analysis=meal_analysis,
    )

    critical_alerts = _check_critical_alerts(raw_metrics, episodes, target_profile=target_profile)
    completeness = compute_timeblock_completeness(points, interval)
    overview_summary_raw = build_overview_plain_summary(
        raw_metrics, qc_filtered_metrics, episodes, qc_report, completeness, use_qc_filtered=False
    )
    overview_summary_qc = build_overview_plain_summary(
        raw_metrics, qc_filtered_metrics, episodes, qc_report, completeness, use_qc_filtered=True
    )

    result: Dict[str, Any] = {
        "meta": {
            "dataset_id": dataset.dataset_id,
            "source_type": dataset.source_type,
            "sampling_interval_min": interval,
            "deid_applied": dataset.deid_applied,
            "deid_notes": dataset.deid_notes,
            "ingestion_warnings": dataset.ingestion_warnings,
            "manual_notes_count": len(manual_notes),
        },
        "raw_metrics": raw_metrics,
        "qc_filtered_metrics": qc_filtered_metrics,
        "timeblock_completeness": completeness,
        "overview_summary_raw": overview_summary_raw,
        "overview_summary_qc": overview_summary_qc,
        "qc_report": qc_report,
        "episodes": episodes,
        "meal_analysis": meal_analysis,
        "investigations": investigations,
        "daily_table": daily_table,
        "qc_filtered_daily_table": qc_filtered_daily_table,
        "hourly_table": hourly_table,
        "agp_profile": agp_profile,
        "qc_filtered_agp_profile": qc_filtered_agp_profile,
        "critical_alerts": critical_alerts,
    }

    # Build deterministic numeric whitelist for Guardrail 2 (Faithfulness Guard)
    whitelist: Set[float] = {
        # Standard clinical reference thresholds always allowed in explanations
        3.0, 3.9, 7.0, 7.8, 8.0, 10.0, 13.9, 15.0, 16.7, 24.0, 30.0, 36.0, 50.0, 70.0, 100.0, 1.0, 4.0, 5.0, 25.0, 0.0, 0.12
    }
    _collect_numeric_whitelist(result, whitelist)
    result["numeric_whitelist"] = sorted(whitelist)
    return result
