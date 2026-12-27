from datetime import datetime
from typing import Any, Dict, List, Optional, Set, Tuple

MEMORY_CATEGORIES: Tuple[str, ...] = (
    "基础信息",
    "饮食习惯",
    "运动习惯",
    "用药记录",
    "临时变化",
    "医生反馈",
    "其他",
)

MEMORY_STATUSES: Tuple[str, ...] = ("active", "temporary", "archived")

_NEGATION_OR_CHANGE_KW = (
    "暂停", "停止", "没走", "没散步", "没出去", "没运动", "不散步", "不走路",
    "不吃", "少吃", "戒了", "改成", "换了", "换成", "停用", "停了", "暂时没",
    "最近没", "两周没", "一周没", "膝盖疼", "受伤", "生病",
)

_TOPIC_KEYWORDS: Tuple[Tuple[str, Tuple[str, ...]], ...] = (
    ("运动", ("散步", "走路", "步行", "快走", "运动", "跑步", "锻炼", "爬山", "骑车")),
    ("早餐", ("早餐", "早饭", "早上吃")),
    ("午餐", ("午餐", "午饭", "中午吃")),
    ("晚餐", ("晚餐", "晚饭", "晚上吃")),
    ("用药", ("二甲双胍", "胰岛素", "阿卡波糖", "达格列净", "格列", "司美", "西格列汀", "口服药", "降糖药")),
    ("睡眠", ("熬夜", "失眠", "睡不好", "早醒", "睡眠")),
)


def _classify_high_slot(ts_str: str) -> str:
    s = str(ts_str or "")
    hour = None
    if len(s) >= 13 and s[11:13].isdigit():
        hour = int(s[11:13])
    if hour is None:
        return "其他时段"
    if 6 <= hour <= 10:
        return "早餐后"
    if 11 <= hour <= 15:
        return "午餐后"
    if 16 <= hour <= 21:
        return "晚餐后"
    return "夜间"


def _count_high_by_slot(analysis: Dict[str, Any]) -> Dict[str, int]:
    ep = analysis.get("episodes") or {}
    highs = [e for e in (ep.get("high_episodes") or []) if e.get("category") != "warmup_artifact"]
    counts: Dict[str, int] = {}
    for e in highs:
        slot = _classify_high_slot(e.get("peak_time") or e.get("start") or "")
        counts[slot] = counts.get(slot, 0) + 1
    return counts


def _extract_topics(text: str) -> Set[str]:
    t = str(text or "")
    topics: Set[str] = set()
    for name, kws in _TOPIC_KEYWORDS:
        if any(k in t for k in kws):
            topics.add(name)
    return topics


def _has_negation_or_change(text: str) -> bool:
    t = str(text or "")
    return any(k in t for k in _NEGATION_OR_CHANGE_KW)


def detect_memory_conflict(
    active_notes: List[Dict[str, Any]],
    candidate_text: str,
    category: str = "其他",
) -> Optional[Dict[str, Any]]:
    """
    Deterministically detect polar contradictions or habit replacements against active memories.
    Never conflicts with archived notes.
    """
    cand = str(candidate_text or "").strip()
    if not cand:
        return None
    cand_topics = _extract_topics(cand)
    cand_neg = _has_negation_or_change(cand)
    cand_cat = (category or "其他").strip()

    for note in active_notes or []:
        if str(note.get("status") or "active") != "active":
            continue
        existing = str(note.get("content") or "").strip()
        if not existing or existing == cand:
            continue
        note_cat = str(note.get("category") or "其他").strip()
        note_topics = _extract_topics(existing)
        shared_topics = cand_topics & note_topics
        same_cat = cand_cat != "其他" and note_cat == cand_cat
        cross_temp = cand_cat == "临时变化" and bool(shared_topics)
        if not (same_cat or cross_temp or shared_topics):
            continue

        note_neg = _has_negation_or_change(existing)
        # Case 1: polar contradiction (positive habit vs pause/stop/negation)
        if (cand_neg != note_neg) and (shared_topics or same_cat):
            topic_label = next(iter(shared_topics), note_cat)
            return {
                "existing_note": note,
                "reason": f"新信息与现有{topic_label}记录可能存在变化或冲突",
                "options": ["temporary", "replace", "ignore"],
            }
        # Case 2: same-slot diet / medication replacement
        if shared_topics & {"早餐", "午餐", "晚餐", "用药"} and (
            "改成" in cand or "换成" in cand or "换了" in cand or "现在" in cand or same_cat
        ):
            if existing != cand:
                topic_label = next(iter(shared_topics))
                return {
                    "existing_note": note,
                    "reason": f"检测到同一项（{topic_label}）已有记录，确认是否更新",
                    "options": ["temporary", "replace", "ignore"],
                }
    return None


def check_period_comparability(
    cur_analysis: Dict[str, Any],
    prev_analysis: Dict[str, Any],
) -> Dict[str, Any]:
    """Check whether two monitoring periods are statistically fair to compare side-by-side."""
    cm = cur_analysis.get("raw_metrics") or {}
    pm = prev_analysis.get("raw_metrics") or {}
    c_meta = cur_analysis.get("meta") or {}
    p_meta = prev_analysis.get("meta") or {}
    warnings: List[str] = []

    c_span = float(cm.get("span_days", 0.0) or 0.0)
    p_span = float(pm.get("span_days", 0.0) or 0.0)
    max_span = max(c_span, p_span, 0.1)
    if abs(c_span - p_span) > max(2.0, 0.35 * max_span):
        warnings.append(f"两段时长差异较大（{c_span:.1f} 天 vs {p_span:.1f} 天），对比仅供参考。")

    c_cov = float(cm.get("wear_coverage_pct", 100.0) or 0.0)
    p_cov = float(pm.get("wear_coverage_pct", 100.0) or 0.0)
    if c_cov < 70.0 or p_cov < 70.0:
        warnings.append(f"存在数据覆盖率不足 70%（本期 {c_cov:.1f}%，对比期 {p_cov:.1f}%），可能遗漏部分时段波动。")

    c_int = float(c_meta.get("sampling_interval_min", 0.0) or 0.0)
    p_int = float(p_meta.get("sampling_interval_min", 0.0) or 0.0)
    if c_int > 0 and p_int > 0 and abs(c_int - p_int) >= 5.0:
        warnings.append(f"采样频率不同（{c_int:.0f} 分钟 vs {p_int:.0f} 分钟），短时波动事件次数不宜直接比对。")

    if cm.get("target_profile") and pm.get("target_profile") and cm.get("target_profile") != pm.get("target_profile"):
        warnings.append("两段使用了不同的控糖目标标准，请先统一标准后再对比。")

    return {"comparable": len(warnings) == 0, "warnings": warnings}


def build_cross_period_review(
    cur_analysis: Dict[str, Any],
    prev_analysis: Dict[str, Any],
    cur_label: str = "本期",
    prev_label: str = "上期",
    active_observations: Optional[List[Dict[str, Any]]] = None,
    active_memories: Optional[List[Dict[str, Any]]] = None,
    latest_visit: Optional[Dict[str, Any]] = None,
    use_qc_filtered: bool = False,
) -> Dict[str, Any]:
    """Deterministic cross-period review linking metrics, recurring slots, observations, and lifestyle context."""
    m_key = "qc_filtered_metrics" if use_qc_filtered else "raw_metrics"
    cm = cur_analysis.get(m_key) or cur_analysis.get("raw_metrics") or {}
    pm = prev_analysis.get(m_key) or prev_analysis.get("raw_metrics") or {}
    c_ep = cur_analysis.get("episodes") or {}
    p_ep = prev_analysis.get("episodes") or {}

    comparability = check_period_comparability(cur_analysis, prev_analysis)
    improved: List[str] = []
    watch: List[str] = []
    tracked_items: List[str] = []
    lifestyle_clues: List[str] = []
    next_observations: List[str] = []

    d_tir = round(float(cm.get("tir_pct", 0.0)) - float(pm.get("tir_pct", 0.0)), 1)
    d_tbr = round(float(cm.get("tbr_total_pct", 0.0)) - float(pm.get("tbr_total_pct", 0.0)), 1)
    d_cv = round(float(cm.get("cv_pct", 0.0)) - float(pm.get("cv_pct", 0.0)), 1)
    d_mg = round(float(cm.get("mg_mmol", 0.0)) - float(pm.get("mg_mmol", 0.0)), 1)

    if d_tir >= 2.0:
        improved.append(f"目标范围占比由 {pm.get('tir_pct', 0):.1f}% 提高至 {cm.get('tir_pct', 0):.1f}%（+{d_tir:.1f}%）。")
    elif d_tir <= -2.0:
        watch.append(f"目标范围占比由 {pm.get('tir_pct', 0):.1f}% 下降至 {cm.get('tir_pct', 0):.1f}%（{d_tir:.1f}%）。")

    if d_tbr <= -0.5:
        improved.append(f"偏低占比由 {pm.get('tbr_total_pct', 0):.1f}% 降至 {cm.get('tbr_total_pct', 0):.1f}%。")
    elif d_tbr >= 0.5:
        watch.append(f"偏低占比由 {pm.get('tbr_total_pct', 0):.1f}% 升至 {cm.get('tbr_total_pct', 0):.1f}%，需留意低血糖风险。")

    if d_cv <= -2.0:
        improved.append(f"全天波动幅度（CV）下降 {abs(d_cv):.1f}%，整体更平稳。")
    elif d_cv >= 2.0:
        watch.append(f"全天波动幅度（CV）上升 {d_cv:.1f}%，起伏比对比期更大。")

    if abs(d_mg) >= 0.4:
        if d_mg > 0:
            watch.append(f"平均血糖上升 {d_mg:.1f} mmol/L（{pm.get('mg_mmol', 0):.1f} → {cm.get('mg_mmol', 0):.1f}）。")
        else:
            improved.append(f"平均血糖下降 {abs(d_mg):.1f} mmol/L（{pm.get('mg_mmol', 0):.1f} → {cm.get('mg_mmol', 0):.1f}）。")

    c_slots = _count_high_by_slot(cur_analysis)
    p_slots = _count_high_by_slot(prev_analysis)
    for slot in sorted(set(c_slots) | set(p_slots)):
        cc, pc = c_slots.get(slot, 0), p_slots.get(slot, 0)
        if pc >= 2 and cc < pc:
            improved.append(f"{slot}明显偏高次数减少（{pc} 次 → {cc} 次）。")
        elif cc >= 2 and cc >= pc:
            watch.append(f"{slot}反复出现明显偏高（本期 {cc} 次，对比期 {pc} 次）。")
        elif cc >= 2 and pc == 0:
            watch.append(f"本期新出现 {slot}多次偏高（{cc} 次）。")

    c_comp = int(c_ep.get("likely_compression_count", 0) or 0)
    p_comp = int(p_ep.get("likely_compression_count", 0) or 0)
    if c_comp > 0 and p_comp > 0:
        watch.append(f"半夜疑似压到探头的短暂偏低仍然存在（本期 {c_comp} 次，对比期 {p_comp} 次），尚不能完全排除真低血糖。")
    elif c_comp == 0 and p_comp > 0:
        improved.append(f"对比期出现过的 {p_comp} 次半夜短暂偏低，本期未再出现。")

    c_hypo = int(c_ep.get("confirmed_clinical_hypo_count", 0) or 0)
    p_hypo = int(p_ep.get("confirmed_clinical_hypo_count", 0) or 0)
    if c_hypo > p_hypo:
        watch.append(f"确认偏低事件增多（{p_hypo} 次 → {c_hypo} 次），建议优先核对症状并复诊。")
    elif p_hypo > 0 and c_hypo == 0:
        improved.append(f"对比期的 {p_hypo} 次确认偏低，本期未再发生。")

    # Track active observation tasks
    for obs in active_observations or []:
        if str(obs.get("status") or "active") != "active":
            continue
        slot = str(obs.get("slot") or "")
        if slot and slot in c_slots:
            tracked_items.append(f"观察项「{obs.get('title', slot)}」：本期{slot}仍出现 {c_slots[slot]} 次偏高，可继续留意对应记录。")
        elif slot:
            tracked_items.append(f"观察项「{obs.get('title', slot)}」：本期{slot}未再检出明显偏高。")
        else:
            tracked_items.append(f"观察项「{obs.get('title', '')}」：持续关注中。")

    if latest_visit and str(latest_visit.get("next_focus") or "").strip():
        tracked_items.append(f"上次复诊重点（{latest_visit.get('visit_date', '')}）：{latest_visit['next_focus']}")

    # Non-causal lifestyle clues from active/temporary memories only (never archived)
    for mem in active_memories or []:
        st = str(mem.get("status") or "active")
        if st not in ("active", "temporary"):
            continue
        txt = str(mem.get("content") or "").strip()
        if not txt:
            continue
        if st == "temporary" or _has_negation_or_change(txt):
            lifestyle_clues.append(f"记录到近期变化：{txt}（仅供参考，尚不能确定与血糖变化存在直接因果关系）。")

    # Suggest lightweight next observation
    cur_meals = (cur_analysis.get("meal_analysis") or {}).get("records") or []
    for slot, cnt in sorted(c_slots.items(), key=lambda x: -x[1]):
        if cnt >= 2:
            slot_short = slot.replace("后", "")
            has_slot_meal = any(slot_short in str(m.get("meal_type") or "") for m in cur_meals)
            if not has_slot_meal:
                next_observations.append(f"如果方便，下个周期可以记录几次{slot_short}内容，帮助了解{slot}波动。")
                break
    if not next_observations and c_comp > 0:
        next_observations.append("下次若再出现半夜偏低报警，方便时先扎一次指尖血核对。")

    if not improved and not watch:
        improved.append("两段整体指标变化不大，维持相对稳定。")

    return {
        "cur_label": cur_label,
        "prev_label": prev_label,
        "comparability": comparability,
        "improved": improved[:4],
        "watch": watch[:4],
        "tracked_items": tracked_items[:3],
        "lifestyle_clues": lifestyle_clues[:3],
        "next_observations": next_observations[:2],
    }


def generate_observation_candidates(
    analysis: Dict[str, Any],
    existing_tasks: Optional[List[Dict[str, Any]]] = None,
) -> List[Dict[str, Any]]:
    """
    Generate up to 2 optional, low-burden observation task candidates from evidence gaps.
    Skips any slot already tracked (active) or dismissed.
    """
    ep = analysis.get("episodes") or {}
    meals_info = analysis.get("meal_analysis") or {}
    meal_records = meals_info.get("records") or []
    skip_slots = {
        str(t.get("slot") or "").strip()
        for t in (existing_tasks or [])
        if str(t.get("status") or "active") in ("active", "dismissed")
    }
    candidates: List[Dict[str, Any]] = []

    # 1. Repeated high-glucose slot lacking matching meal records
    slot_days: Dict[str, Set[str]] = {}
    for e in ep.get("high_episodes") or []:
        if e.get("category") == "warmup_artifact":
            continue
        slot = _classify_high_slot(e.get("peak_time") or e.get("start") or "")
        d = str(e.get("date") or e.get("start") or "")[:10]
        if d:
            slot_days.setdefault(slot, set()).add(d)

    for slot, days in sorted(slot_days.items(), key=lambda x: -len(x[1])):
        if len(days) < 2 or slot in skip_slots:
            continue
        slot_short = slot.replace("后", "")
        has_meal = any(slot_short in str(m.get("meal_type") or "") for m in meal_records)
        if not has_meal:
            candidates.append(
                {
                    "slot": slot,
                    "title": f"{slot}血糖变化",
                    "description": f"最近有 {len(days)} 天在{slot}明显偏高，但缺少对应餐食记录，方便时可记几次{slot_short}内容。",
                    "evidence_note": f"涉及 {len(days)} 天",
                }
            )
            break

    # 2. Nocturnal compression alerts without fingerstick verification
    if len(candidates) < 2 and int(ep.get("likely_compression_count", 0) or 0) > 0 and "夜间低值" not in skip_slots:
        fs = ((analysis.get("qc_report") or {}).get("fingersticks") or {}).get("records") or []
        valid_fs_dates = {str(r.get("timestamp") or "")[:10] for r in fs if not r.get("is_dirty")}
        low_dates = {
            str(e.get("date") or e.get("nadir_time") or "")[:10]
            for e in (ep.get("low_episodes") or [])
            if e.get("category") == "likely_compression_artifact"
        }
        if not (valid_fs_dates & low_dates):
            cnt = int(ep.get("likely_compression_count", 0) or 0)
            candidates.append(
                {
                    "slot": "夜间低值",
                    "title": "夜间偏低报警复核",
                    "description": f"出现 {cnt} 次半夜短暂偏低，可能与压到探头有关，尚不能确定；下次报警若方便可先扎指尖血复核。",
                    "evidence_note": f"{cnt} 次短暂偏低",
                }
            )

    # 3. Single-sample meal category worth confirming
    if len(candidates) < 2:
        for grp in meals_info.get("n_of_1_by_category") or []:
            if int(grp.get("count", 0) or 0) == 1 and float(grp.get("mean_delta_bg", 0) or 0) >= 3.0:
                slot_key = f"饮食:{grp.get('group')}"
                if slot_key in skip_slots:
                    continue
                candidates.append(
                    {
                        "slot": slot_key,
                        "title": f"{grp.get('group')}餐后表现",
                        "description": f"目前只有 1 次「{grp.get('group')}」记录（升幅约 {grp.get('mean_delta_bg'):.1f} mmol/L），再多记 1–2 次更容易判断是否为个人规律。",
                        "evidence_note": "样本 n=1",
                    }
                )
                break

    return candidates[:2]


def build_candidate_visit_questions(
    analysis: Dict[str, Any],
    active_observations: Optional[List[Dict[str, Any]]] = None,
) -> List[str]:
    """Build up to 3 evidence-backed candidate questions for the user to optionally adopt before a visit."""
    ep = analysis.get("episodes") or {}
    rm = analysis.get("raw_metrics") or {}
    fs = (analysis.get("qc_report") or {}).get("fingersticks") or {}
    qs: List[str] = []

    if int(ep.get("confirmed_clinical_hypo_count", 0) or 0) > 0:
        cnt = int(ep["confirmed_clinical_hypo_count"])
        qs.append(f"这段时间有 {cnt} 次确认偏低（最低 {rm.get('min_mmol', 0):.1f} mmol/L），需要结合哪些因素排查原因？")

    slot_counts = _count_high_by_slot(analysis)
    if slot_counts:
        top_slot, top_cnt = max(slot_counts.items(), key=lambda x: x[1])
        qs.append(f"{top_slot}出现了 {top_cnt} 次明显偏高，复诊时是否需要重点评估这一时段的控制目标和饮食配合？")

    bias = fs.get("steady_bias_bgm_minus_cgm_mmol")
    if len(qs) < 3 and bias is not None and abs(float(bias)) >= 0.5:
        direction = "偏低" if float(bias) > 0 else "偏高"
        qs.append(f"探头平均比指尖血{direction}约 {abs(float(bias)):.1f} mmol/L，看报告时应如何参考？")

    if len(qs) < 3 and int(ep.get("likely_compression_count", 0) or 0) > 0:
        cnt = int(ep["likely_compression_count"])
        qs.append(f"半夜出现 {cnt} 次短暂偏低，可能与压迫有关但尚未确认，后续夜间报警如何核实更稳妥？")

    for obs in active_observations or []:
        if len(qs) >= 3:
            break
        if str(obs.get("status") or "active") == "active" and obs.get("title"):
            cand = f"关于「{obs['title']}」的持续观察，还需要补记哪些信息供下次复诊参考？"
            if cand not in qs:
                qs.append(cand)

    return qs[:3]
