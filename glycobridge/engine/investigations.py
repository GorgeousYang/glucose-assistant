import json
import random
from datetime import datetime
from typing import Any, Dict, List, Optional

from glycobridge.agent.llm_client import LLMConfig, call_chat_completion
from glycobridge.guardrails.safety import check_faithfulness
from glycobridge.schemas import CGMPoint

SKEPTIC_SYSTEM_PROMPT = """你是 GlycoBridge 的独立反证核查员（Skeptic）。
你的职责不是附和结论，而是基于提供的确定性统计 JSON，专门指出反例、混杂因素和不确定性。
硬规则：
1. 只能引用 JSON 中明确出现的数字和日期，绝不编造任何新数字。
2. 不下医学诊断，不给任何调药建议。
3. 针对每条调查，输出简洁克制的 1-2 句反证说明，返回合法 JSON 数组：[{"id": "...", "counter_evidence": "..."}]。"""


def _mean(vals: List[float]) -> float:
    return sum(vals) / len(vals) if vals else 0.0


def _fmt_zh_date(date_str: str) -> str:
    parts = date_str.split("-")
    if len(parts) == 3:
        return f"{int(parts[1])}月{int(parts[2])}日"
    return date_str


def _permutation_test_two_sided(
    group_a: List[float], group_b: List[float], n_perm: int = 1000, seed: int = 42
) -> float:
    """Deterministic two-sided permutation test for difference in means."""
    if not group_a or not group_b:
        return 1.0
    obs_diff = abs(_mean(group_a) - _mean(group_b))
    combined = list(group_a) + list(group_b)
    n_a = len(group_a)
    rng = random.Random(seed)
    extreme = 0
    for _ in range(n_perm):
        rng.shuffle(combined)
        d = abs(_mean(combined[:n_a]) - _mean(combined[n_a:]))
        if d >= obs_diff - 1e-12:
            extreme += 1
    return round((extreme + 1) / (n_perm + 1), 4)


def _common_confounders(
    qc_report: Dict[str, Any], episodes: Dict[str, Any]
) -> List[str]:
    notes: List[str] = []
    fs = qc_report.get("fingersticks", {})
    bias = fs.get("steady_bias_bgm_minus_cgm_mmol")
    if bias is not None and abs(bias) >= 0.4:
        direction = "偏低" if bias > 0 else "偏高"
        notes.append(
            f"有效指尖血对照显示探头存在约 {abs(bias):.1f} mmol/L 系统{direction}（MARD {fs.get('steady_mard_pct')}%），可能影响绝对阈值归类"
        )
    w24 = qc_report.get("warmup_24h", {})
    if w24.get("has_warmup_instability"):
        notes.append(
            f"佩戴首 24h 磨合期大幅跳变密度为稳态期的 {w24.get('jump_density_ratio', 1)} 倍，已将首日短时抖动与稳态趋势分开看待"
        )
    if episodes.get("likely_compression_count", 0) > 0:
        notes.append(
            f"夜间存在 {episodes['likely_compression_count']} 次疑似睡眠压迫伪影，未计入确认临床低血糖"
        )
    return notes


def _grade_confidence(
    gate_passed: bool,
    counter_ratio: float,
    has_sensor_bias: bool,
    has_warmup_overlap: bool,
) -> Dict[str, str]:
    if not gate_passed:
        return {"confidence": "弱", "confidence_code": "weak"}
    if counter_ratio >= 0.35 or has_sensor_bias or has_warmup_overlap:
        return {"confidence": "中", "confidence_code": "medium"}
    return {"confidence": "强", "confidence_code": "strong"}


def run_pattern_investigations(
    points: List[CGMPoint],
    daily_table: List[Dict[str, Any]],
    hourly_table: List[Dict[str, Any]],
    qc_report: Dict[str, Any],
    episodes: Dict[str, Any],
    meal_analysis: Dict[str, Any],
    llm_config: Optional[LLMConfig] = None,
    numeric_whitelist: Optional[List[float]] = None,
) -> Dict[str, Any]:
    """
    US-005 / FR-8:
    Deterministic Statistical Rigor Gate (n >= 3, permutation p < 0.05, effect >= 1.0 mmol/L)
    + Independent Skeptic Counter-Evidence Check across 3 dimensions:
      1. High-fluctuation time-of-day windows
      2. Weekday vs Weekend differences
      3. Meal staple category postprandial delta-BG differences
    """
    findings: List[Dict[str, Any]] = []
    fs = qc_report.get("fingersticks", {})
    bias = fs.get("steady_bias_bgm_minus_cgm_mmol")
    has_sensor_bias = bool(bias is not None and abs(bias) >= 0.5)
    common_conf = _common_confounders(qc_report, episodes)

    # ------------------------------------------------------------------
    # 1. Time-of-day fluctuation investigation (daily block means)
    # ------------------------------------------------------------------
    blocks = {
        "清晨空腹 (05:00–08:59)": lambda h: 5 <= h <= 8,
        "白天日间 (09:00–16:59)": lambda h: 9 <= h <= 16,
        "晚间餐后 (17:00–21:59)": lambda h: 17 <= h <= 21,
        "深夜凌晨 (22:00–04:59)": lambda h: h >= 22 or h <= 4,
    }
    by_block_day: Dict[str, Dict[str, List[float]]] = {b: {} for b in blocks}
    for p in points:
        dkey = p.timestamp.strftime("%Y-%m-%d")
        hr = p.timestamp.hour
        for bname, pred in blocks.items():
            if pred(hr):
                by_block_day[bname].setdefault(dkey, []).append(p.glucose_mmol)
                break

    block_daily_means: Dict[str, Dict[str, float]] = {
        b: {d: round(_mean(vs), 2) for d, vs in dmap.items() if len(vs) >= 2}
        for b, dmap in by_block_day.items()
    }
    valid_blocks = {b: m for b, m in block_daily_means.items() if len(m) >= 1}

    if len(valid_blocks) >= 2:
        ranked_blocks = sorted(
            valid_blocks.items(),
            key=lambda kv: _mean(list(kv[1].values())),
            reverse=True,
        )
        top_name, top_map = ranked_blocks[0]
        low_name, low_map = ranked_blocks[-1]
        top_vals = list(top_map.values())
        low_vals = list(low_map.values())
        top_mean = round(_mean(top_vals), 2)
        low_mean = round(_mean(low_vals), 2)
        effect = round(top_mean - low_mean, 2)
        p_val = _permutation_test_two_sided(top_vals, low_vals, n_perm=1000, seed=42)
        gate_ok = bool(len(top_vals) >= 3 and len(low_vals) >= 3 and p_val < 0.05 and effect >= 1.0)

        # Count days where top block actually exceeded 10.0 vs stayed within normal range
        top_high_days = [
            d for d, vs in by_block_day[top_name].items() if max(vs) > 10.0
        ]
        top_normal_days = [
            d for d, vs in by_block_day[top_name].items() if max(vs) <= 10.0
        ]
        counter_ratio = len(top_normal_days) / max(1, len(by_block_day[top_name]))
        has_warmup_overlap = any(
            h.get("category") == "warmup_artifact" for h in episodes.get("high_episodes", [])
        )

        # Check single-night high spike special case (e.g. 22:00-23:00 on 11/25 only)
        illusion = episodes.get("cross_day_aggregation_illusion", {})
        if gate_ok:
            conclusion = (
                f"{top_name} 平均血糖显著高于 {low_name}（差值 +{effect:.1f} mmol/L），呈较稳定的时段偏高倾向。"
            )
        else:
            reason_bits = []
            if len(top_vals) < 3 or len(low_vals) < 3:
                reason_bits.append(f"有效天数不足 3 天（{len(top_vals)} vs {len(low_vals)}）")
            if effect < 1.0:
                reason_bits.append(f"时段均值差仅 {effect:.1f} mmol/L（低于 1.0 mmol/L 临床幅度门槛）")
            if p_val >= 0.05:
                reason_bits.append(f"置换检验不显著（p = {p_val:.3f}）")
            conclusion = (
                f"各时段之间未检出达到临床显著标准的稳定差异（{'；'.join(reason_bits)}），不宜将局部单次冲高归纳为固定时段规律。"
            )

        hi_dates_txt = (
            "、".join(_fmt_zh_date(d) for d in sorted(top_high_days)[:4])
            if top_high_days
            else "无超 10.0 日期"
        )
        support = (
            f"{top_name} 共 {len(top_vals)} 天均值 {top_mean:.1f} mmol/L，高于 {low_name} 的 {low_mean:.1f} mmol/L"
            f"（差值 {effect:+.1f} mmol/L，置换检验 p = {p_val:.3f}）；该时段超过 10.0 mmol/L 见于 {len(top_high_days)} 天（{hi_dates_txt}）。"
        )

        counter_parts = []
        if top_normal_days:
            counter_parts.append(
                f"反例：在 {len(by_block_day[top_name])} 天中有 {len(top_normal_days)} 天在 {top_name} 峰值未超 10.0 mmol/L"
            )
        if illusion.get("detected"):
            hi_n = "、".join(_fmt_zh_date(d) for d in illusion.get("actual_night_high_dates", []))
            counter_parts.append(
                f"夜间分时段偏高仅集中于 {hi_n}（共 {len(illusion.get('actual_night_high_dates', []))} 晚），未构成多夜重复规律"
            )
        counter_parts.extend(common_conf[:2])
        counter_parts.append("缺失当日运动与用药时间记录，无法排除偶发行为因素")

        grade = _grade_confidence(gate_ok, counter_ratio, has_sensor_bias, has_warmup_overlap and not gate_ok)
        findings.append(
            {
                "id": "inv_time_of_day",
                "title": "高频波动时段调查",
                "conclusion": conclusion,
                "supporting_evidence": support,
                "counter_evidence": "；".join(counter_parts) + "。",
                "confidence": grade["confidence"],
                "confidence_code": grade["confidence_code"],
                "gate_passed": gate_ok,
                "stats": {
                    "group_a": top_name,
                    "group_a_n": len(top_vals),
                    "group_a_mean": top_mean,
                    "group_b": low_name,
                    "group_b_n": len(low_vals),
                    "group_b_mean": low_mean,
                    "effect_mmol": effect,
                    "p_value": p_val,
                    "thresholds": {"min_n": 3, "alpha": 0.05, "min_effect_mmol": 1.0},
                },
            }
        )

    # ------------------------------------------------------------------
    # 2. Weekday vs Weekend investigation
    # ------------------------------------------------------------------
    wd_days, we_days = [], []
    for row in daily_table:
        if row.get("n_points", 0) < 12:
            continue
        dt = datetime.strptime(row["date"], "%Y-%m-%d")
        if dt.weekday() < 5:
            wd_days.append(row)
        else:
            we_days.append(row)

    wd_vals = [r["mg_mmol"] for r in wd_days]
    we_vals = [r["mg_mmol"] for r in we_days]
    wd_mean = round(_mean(wd_vals), 2) if wd_vals else 0.0
    we_mean = round(_mean(we_vals), 2) if we_vals else 0.0
    wd_we_diff = round(we_mean - wd_mean, 2)
    wd_we_abs = round(abs(wd_we_diff), 2)
    p_wd_we = _permutation_test_two_sided(we_vals, wd_vals, n_perm=1000, seed=43)
    gate_wd_we = bool(len(wd_vals) >= 3 and len(we_vals) >= 3 and p_wd_we < 0.05 and wd_we_abs >= 1.0)

    if gate_wd_we:
        higher = "周末" if wd_we_diff > 0 else "工作日"
        conclusion_w = f"{higher}日均血糖显著偏高（差值 {wd_we_diff:+.1f} mmol/L），存在作息或饮食节律差异。"
    else:
        reasons = []
        if len(wd_vals) < 3 or len(we_vals) < 3:
            reasons.append(f"有效天数不足（工作日 {len(wd_vals)} 天、周末 {len(we_vals)} 天，单组需 ≥3 天）")
        if wd_we_abs < 1.0:
            reasons.append(f"日均差值仅 {wd_we_abs:.1f} mmol/L（低于 1.0 mmol/L 临床门槛）")
        if p_wd_we >= 0.05:
            reasons.append(f"置换检验不显著（p = {p_wd_we:.3f}）")
        conclusion_w = f"工作日与周末血糖水平未检出显著差异（{'；'.join(reasons)}）。"

    support_w = (
        f"工作日 {len(wd_vals)} 天日均 {wd_mean:.1f} mmol/L，周末 {len(we_vals)} 天日均 {we_mean:.1f} mmol/L"
        f"（周末 − 工作日 = {wd_we_diff:+.1f} mmol/L，置换检验 p = {p_wd_we:.3f}）。"
    )

    # Counter-examples: overlap days
    we_low_days = [r["date"] for r in we_days if r["mg_mmol"] <= wd_mean]
    wd_high_days = [r["date"] for r in wd_days if r["mg_mmol"] >= we_mean]
    c_parts_w = []
    if we_days and wd_days:
        if wd_we_diff >= 0 and we_low_days:
            c_parts_w.append(
                f"反例：周末中仍有 {len(we_low_days)} 天（如 {_fmt_zh_date(we_low_days[0])}）日均不高于工作日均值"
            )
        elif wd_we_diff < 0 and wd_high_days:
            c_parts_w.append(
                f"反例：工作日中有 {len(wd_high_days)} 天日均高于周末均值"
            )
        else:
            c_parts_w.append("两组日均值区间存在重叠，单周期周末天数有限")
    else:
        c_parts_w.append("监测跨度较短，未覆盖足够完整工作日与周末对照")
    if has_sensor_bias:
        c_parts_w.append(common_conf[0])
    c_parts_w.append("若佩戴首 24h 恰好落在周末或工作日边界，首日磨合可能轻微拉偏单日均值")

    overlap_ratio = (len(we_low_days) / max(1, len(we_days))) if wd_we_diff >= 0 else (len(wd_high_days) / max(1, len(wd_days)))
    grade_w = _grade_confidence(gate_wd_we, overlap_ratio, has_sensor_bias, False)
    findings.append(
        {
            "id": "inv_weekday_weekend",
            "title": "工作日与周末差异调查",
            "conclusion": conclusion_w,
            "supporting_evidence": support_w,
            "counter_evidence": "；".join(c_parts_w) + "。",
            "confidence": grade_w["confidence"],
            "confidence_code": grade_w["confidence_code"],
            "gate_passed": gate_wd_we,
            "stats": {
                "group_a": "周末",
                "group_a_n": len(we_vals),
                "group_a_mean": we_mean,
                "group_b": "工作日",
                "group_b_n": len(wd_vals),
                "group_b_mean": wd_mean,
                "effect_mmol": wd_we_abs,
                "p_value": p_wd_we,
                "thresholds": {"min_n": 3, "alpha": 0.05, "min_effect_mmol": 1.0},
            },
        }
    )

    # ------------------------------------------------------------------
    # 3. Dietary staple category glycemic response investigation
    # ------------------------------------------------------------------
    steady_meals = [
        r for r in meal_analysis.get("records", [])
        if r.get("aligned") and not r.get("in_first_24h")
    ]
    by_cat: Dict[str, List[Dict[str, Any]]] = {}
    for m in steady_meals:
        by_cat.setdefault(m["staple_category"], []).append(m)

    if len(by_cat) < 2:
        n_total = len(steady_meals)
        conclusion_m = (
            f"当前稳态期已对齐饮食记录共 {n_total} 餐（主食类别 {len(by_cat)} 类），样本不足，尚无法进行跨主食类别显著性比较。"
        )
        support_m = (
            "建议在「饮食统计」中至少记录两类不同主食（每类 ≥3 餐），系统将自动执行置换检验与反例核查。"
            if n_total == 0
            else f"已对齐稳态餐次共 {n_total} 餐，当前仅覆盖「{'、'.join(by_cat.keys())}」，缺少对照类别。"
        )
        counter_m = "单次或单一类别进餐易受餐前基线、进餐顺序及分量影响，样本不足时不强行下结论。"
        findings.append(
            {
                "id": "inv_diet_category",
                "title": "不同饮食类别升糖表现调查",
                "conclusion": conclusion_m,
                "supporting_evidence": support_m,
                "counter_evidence": counter_m,
                "confidence": "弱",
                "confidence_code": "weak",
                "gate_passed": False,
                "stats": {
                    "group_a_n": n_total,
                    "group_b_n": 0,
                    "effect_mmol": 0.0,
                    "p_value": 1.0,
                    "thresholds": {"min_n": 3, "alpha": 0.05, "min_effect_mmol": 1.0},
                },
            }
        )
    else:
        cat_ranked = sorted(
            by_cat.items(),
            key=lambda kv: _mean([x["delta_bg_mmol"] for x in kv[1]]),
            reverse=True,
        )
        hi_cat, hi_meals = cat_ranked[0]
        lo_cat, lo_meals = cat_ranked[-1]
        hi_deltas = [x["delta_bg_mmol"] for x in hi_meals]
        lo_deltas = [x["delta_bg_mmol"] for x in lo_meals]
        hi_mean = round(_mean(hi_deltas), 2)
        lo_mean = round(_mean(lo_deltas), 2)
        m_effect = round(hi_mean - lo_mean, 2)
        p_meal = _permutation_test_two_sided(hi_deltas, lo_deltas, n_perm=1000, seed=44)
        gate_meal = bool(len(hi_deltas) >= 3 and len(lo_deltas) >= 3 and p_meal < 0.05 and m_effect >= 1.0)

        hi_counter_meals = [x for x in hi_meals if x["delta_bg_mmol"] < 2.0]
        counter_ratio_m = len(hi_counter_meals) / max(1, len(hi_meals))

        if gate_meal:
            conclusion_m = (
                f"「{hi_cat}」餐后 2h 升幅显著高于「{lo_cat}」（均值差 +{m_effect:.1f} mmol/L），在当前记录中表现较稳定。"
            )
        else:
            reasons_m = []
            if len(hi_deltas) < 3 or len(lo_deltas) < 3:
                reasons_m.append(f"单组样本不足 3 餐（{hi_cat} {len(hi_deltas)} 餐 vs {lo_cat} {len(lo_deltas)} 餐）")
            if m_effect < 1.0:
                reasons_m.append(f"组间均值差 {m_effect:.1f} mmol/L（低于 1.0 mmol/L）")
            if p_meal >= 0.05:
                reasons_m.append(f"置换检验 p = {p_meal:.3f}（未达 <0.05）")
            conclusion_m = (
                f"「{hi_cat}」虽呈较高升幅趋势（+{hi_mean:.1f} vs +{lo_mean:.1f} mmol/L），但未通过统计门控（{'；'.join(reasons_m)}），暂标为弱证据。"
            )

        hi_dates = "、".join(_fmt_zh_date(x["timestamp"][:10]) for x in hi_meals[:3])
        support_m = (
            f"「{hi_cat}」（{len(hi_deltas)} 餐，如 {hi_dates}）餐后 2h 平均升幅 +{hi_mean:.1f} mmol/L；"
            f"「{lo_cat}」（{len(lo_deltas)} 餐）平均升幅 +{lo_mean:.1f} mmol/L（差值 +{m_effect:.1f} mmol/L，p = {p_meal:.3f}）。"
        )

        c_parts_m = []
        if hi_counter_meals:
            c_dates = "、".join(_fmt_zh_date(x["timestamp"][:10]) for x in hi_counter_meals[:2])
            c_parts_m.append(
                f"反例：「{hi_cat}」中有 {len(hi_counter_meals)} 餐（如 {c_dates}）餐后 2h 升幅低于 2.0 mmol/L，同类饮食并非每次必飙升"
            )
        else:
            c_parts_m.append(
                f"当前「{hi_cat}」已记录餐次均出现明显升幅，但仅凭自由文本未计量克数、进餐顺序与餐后步行情况"
            )
        warmup_meals = [r for r in meal_analysis.get("records", []) if r.get("aligned") and r.get("in_first_24h")]
        if warmup_meals:
            c_parts_m.append(f"另有 {len(warmup_meals)} 餐落在佩戴首 24h 磨合期，已自动排除在统计外")
        if has_sensor_bias:
            c_parts_m.append(common_conf[0])

        grade_m = _grade_confidence(gate_meal, counter_ratio_m, has_sensor_bias, False)
        findings.append(
            {
                "id": "inv_diet_category",
                "title": "不同饮食类别升糖表现调查",
                "conclusion": conclusion_m,
                "supporting_evidence": support_m,
                "counter_evidence": "；".join(c_parts_m) + "。",
                "confidence": grade_m["confidence"],
                "confidence_code": grade_m["confidence_code"],
                "gate_passed": gate_meal,
                "stats": {
                    "group_a": hi_cat,
                    "group_a_n": len(hi_deltas),
                    "group_a_mean": hi_mean,
                    "group_b": lo_cat,
                    "group_b_n": len(lo_deltas),
                    "group_b_mean": lo_mean,
                    "effect_mmol": m_effect,
                    "p_value": p_meal,
                    "thresholds": {"min_n": 3, "alpha": 0.05, "min_effect_mmol": 1.0},
                },
            }
        )

    skeptic_mode = "deterministic_local"
    # Optional independent Skeptic LLM counter-evidence pass (strictly Faithfulness-Guarded)
    if llm_config and llm_config.is_live and any(f["gate_passed"] for f in findings):
        compact_for_skeptic = [
            {
                "id": f["id"],
                "title": f["title"],
                "conclusion": f["conclusion"],
                "supporting_evidence": f["supporting_evidence"],
                "deterministic_counter_evidence": f["counter_evidence"],
                "stats": f["stats"],
            }
            for f in findings
        ]
        resp = call_chat_completion(
            [
                {"role": "system", "content": SKEPTIC_SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": f"请复核以下候选规律的统计证据并输出简洁反证说明：\n```json\n{json.dumps(compact_for_skeptic, ensure_ascii=False)}\n```",
                },
            ],
            llm_config,
        )
        if resp.get("ok"):
            try:
                raw_txt = resp["content"]
                start_i = raw_txt.find("[")
                end_i = raw_txt.rfind("]")
                if start_i != -1 and end_i != -1:
                    parsed = json.loads(raw_txt[start_i : end_i + 1])
                    by_id = {x["id"]: x.get("counter_evidence", "") for x in parsed if isinstance(x, dict) and "id" in x}
                    all_ok = True
                    for f in findings:
                        cand = by_id.get(f["id"], "").strip()
                        if cand and numeric_whitelist:
                            fg = check_faithfulness(cand, numeric_whitelist)
                            if not fg["passed"]:
                                all_ok = False
                                break
                    if all_ok and by_id:
                        for f in findings:
                            if by_id.get(f["id"]):
                                f["counter_evidence"] = by_id[f["id"]].strip()
                        skeptic_mode = f"live_skeptic:{llm_config.model}"
            except Exception:
                pass

    return {
        "gate_thresholds": {"min_group_n": 3, "alpha": 0.05, "min_effect_mmol": 1.0},
        "skeptic_mode": skeptic_mode,
        "findings": findings,
    }
