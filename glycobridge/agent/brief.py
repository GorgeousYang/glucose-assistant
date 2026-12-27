import json
import re
from typing import Any, Dict, List, Optional

from glycobridge.agent.llm_client import LLMConfig, call_chat_completion
from glycobridge.guardrails.safety import (
    render_fail_closed_card,
    run_all_output_guardrails,
)

BRIEF_DOCTOR_SYSTEM_PROMPT = """你是血糖小助手的内分泌诊前临床整理助手，撰写单页 A4 医生简报（面向内分泌医生或糖尿病专科护士，90–120 秒可读完）。

## 核心原则
默认极简，绝不啰嗦。能删而不损信息的句子全部删掉。

## 严格结构与顺序（患者议程优先于数据）
1. `### 患者拟讨论事项`：最多 2–3 条，仅取自输入 JSON 中 `patient_notes`（用患者视角陈述）。**严禁编造问题（No invented questions）**。若 `patient_notes` 为空，原样输出：`患者本次就诊前未记录特定待讨论事项。`
2. `### 血糖指标`：原样嵌入输入 JSON 中的 `metrics_table_md`（禁止增删行，**禁止在正文中复述或评价表格数字**）。
3. `### 数据质量`：仅当输入 JSON 存在偏置、脏指尖血、首日 24h 抖动或信号断层等质控说明时，紧接表格下方逐条客观列出；无异常则整段省略。
4. `### 数据中的规律`：3–4 条临床陈述，描述时段模式、低血糖聚集、餐后趋势、波动特征；每条必须带 JSON 中已有数值或明确时段。**全文最多只允许 1 处粗体（`**...**`）**，留给最核心的 1 条临床发现。
   - **稀疏模式（当监测天数 < 7 天）**：整段省略 `数据中的规律`，替换为 `### 目前观察到的情况`（2–3 行纯描述：监测天数、患者提及事项、基础达标率，不做规律推断、不做基线对比）。
5. `### 值得了解的背景`：1–3 句关于已记录饮食或手动备注的客观事实；若无记录，整段省略。
6. `### 较上次记录变化`：仅当存在上一周期对比数据时写 1 段简短变化说明；否则整段省略。

## 语言与红线
- 规范临床用语（如餐后高血糖、夜间低血糖、血糖变异性、空腹血糖、达标时间），第三人称称呼“患者”，不用“他/她”。
- **严禁临床建议或治疗指令**（禁用“建议调整”“尝试”“如果……就……”）。
- **严禁诊断性推测**（禁用“提示可能”“怀疑患有”）。
- **严禁虚假精度**（不写斜率、导数、每分钟变化率、置信区间、p 值）。
- **严禁温情鼓励、感叹号、表情符号、反引号包裹数字**。
- 只能引用 JSON 中明确给出的数字，禁止编造新数字。"""

BRIEF_FAMILY_SYSTEM_PROMPT = """你是血糖小助手的家属版写作助手。你要把整理好的中文血糖记录，写给不懂医学的家人看——语气平实、自然、克制，就像熟悉家里情况的医生在微信里清楚地交代近况。

## 严格四段结构（始终按此顺序，小节名原样保留）
直接以 `### 这几天的数据` 开头，禁止在前面新增 `### 整体情况` 或其他额外小节。
1. `### 这几天的数据`：3–4 条普通人看得懂的关键数字（正常范围占比、平均血糖、明显偏高情况、偏低或疑似压到探头情况）。
2. `### AI 综合分析（仅供参考，非医疗诊断）`：本篇的核心重点，写成 2–3 个紧凑自然的短段或 4 条清晰要点，必须写透以下 4 层（每层都要结合 JSON 里的真实数字、日期或时段，不写空话套话）：
   - **控糖底子与稳定性判断**：结合正常范围占比、波动平稳程度、最稳一天与最高一天以及完全达标天数，明确判断目前是“底子很稳的偶发波动”、“固定时段规律偏高”，还是“全天起伏偏大/偏低风险需重视”。
   - **时段规律与真假异常拆解**：结合各时段平均血糖对比、异常时间点和规律与反证线索，讲透问题集中在一天里哪段、属于偶发还是反复出现，并主动排除常见误判（如半夜短时骤降更像睡觉压到探头、新探头首日易抖、探头整体比扎手指偏低或偏高、同夜先高后低假象）。
   - **结合生活线索的克制归因**：把发生时段、已记录饮食、家人长期备注串起来分析可能原因（用“更像是”“可能与……有关”；若缺少对应餐次记录，直接说明可回想那顿主食或加餐情况），严禁编造事实或下疾病诊断。
   - **风险轻重与复诊重点**：直接告诉家属现在需不需要紧张，以及下次看医生时最该带给医生综合评估的 1–2 个具体焦点（如结合空腹静脉血或糖化血红蛋白交叉核对），严禁给任何加减药或胰岛素剂量建议。
3. `### 家里平时留意`：只根据真实发生的情况写 1–3 条具体日常动作；没发生的事直接不写，不硬凑条目。若输入有 `居家照护参考`，自然吸收成家常话，不要照搬生硬口号。
4. `### 什么时候联系医生`：2–3 条用日常症状和直观数值表达的底线提醒，自然带一句“药量不要自己加减，改动都由医生来定”。

## 严禁出现的医学黑话与公文词
禁止在正文中出现以下任何词语：`CGM`、`TIR`、`TITR`、`TAR`、`TBR`、`GMI`、`CV`、`GRI`、`PISA`、`MARD`、`稳态`、`偏置`、`压迫伪影`、`危急值`、`风险分级结论`、`黄色日常关注`、`绿色常规稳定`、`红色升级提醒`。
替代说法参考：
- 达标时间/TIR → 正常范围占比（3.9–10.0）
- 压迫伪影/PISA → 半夜翻身压到探头
- 稳态偏置 → 探头比扎手指整体偏低/偏高
- 稳态高血糖 → 明显偏高

## 风格与安全红线
- 全文 350–580 字（把篇幅留给「AI 综合分析」），不写感叹号，不打鸡汤，不加表情符号，不用反引号包裹数字。
- 严禁下医学诊断，严禁建议加药、减药、停药、换药或估算胰岛素用量。
- **只能引用输入 JSON 中明确给出的数字**，禁止编造任何新数字；日常提醒里禁止自造带“分钟”“%”“mmol/L”的数值（例如写“片刻后复测”“饭后适度散步”，不要写“15 分钟后”“30 分钟散步”）。

## 坏例子 vs 好例子
- 不要这样写（公文机器味）：`本期风险分级结论：黄色日常关注。稳态期存在 1 次稳态高血糖，夜间检出 2 次疑似压迫伪影，稳态偏置 0.8 mmol/L，建议监测。`
- 应该这样写（家常数据味）：`这几天整体控制得比较稳，只是有 1 次晚上偏高，还有 2 次半夜短时间掉低但很快弹回，更像是睡觉压到了探头。另外这个探头测出来比扎手指平均偏低约 0.8 mmol/L，拿不准时以扎手指为准。`"""


def compute_family_risk_tier(analysis: Dict[str, Any]) -> Dict[str, str]:
    """Deterministic 3-tier family escalation rule (US-006 / FR-9)."""
    rm = analysis["raw_metrics"]
    ep = analysis["episodes"]
    fs = analysis["qc_report"]["fingersticks"]
    crit = analysis.get("critical_alerts", [])

    if (
        len(crit) > 0
        or ep["confirmed_clinical_hypo_count"] > 0
        or rm.get("tbr2_pct", 0) > 0
        or rm.get("tir_pct", 100) < 50.0
    ):
        return {
            "tier": "red",
            "label": "需要尽快看医生",
            "headline": "这期间出现过确认偏低或较长时间不在正常范围，建议尽快带记录去内分泌科看医生。",
        }

    bias = fs.get("steady_bias_bgm_minus_cgm_mmol")
    if (
        ep["likely_compression_count"] > 0
        or ep["steady_hyper_count"] > 0
        or (bias is not None and abs(bias) >= 0.5)
    ):
        return {
            "tier": "yellow",
            "label": "平时多留意",
            "headline": "整体还算稳，但有偶发偏高、半夜疑似压到探头或探头和扎手指有点差值，报警先扎手指确认，别急着加餐。",
        }

    return {
        "tier": "green",
        "label": "整体很平稳",
        "headline": "这几天血糖很平稳，没有明显异常，按现在的吃法和节奏保持就行。",
    }


_LIST_PREFIX_RE = re.compile(r"^(?:[-•*]\s+|\d+[.、)）]\s*)")


def _normalize_patient_notes(patient_notes: Optional[List[str]]) -> List[str]:
    if not patient_notes:
        return []
    out: List[str] = []
    for raw in patient_notes:
        txt = _LIST_PREFIX_RE.sub("", str(raw or "").strip()).strip()
        if txt:
            out.append(txt[:200])
        if len(out) >= 3:
            break
    return out


def build_doctor_metrics_table(
    analysis: Dict[str, Any], use_qc_filtered: bool = False
) -> str:
    """Pre-compute the verbatim 4-column clinician metrics table."""
    rm = analysis["raw_metrics"]
    qm = analysis["qc_filtered_metrics"]
    m = qm if use_qc_filtered else rm
    th = m.get("target_thresholds") or {
        "tir_min_pct": 70.0,
        "tbr_max_pct": 4.0,
        "tar_max_pct": 25.0,
        "cv_max_pct": 36.0,
        "gmi_max_pct": 7.0,
    }
    tc = m.get("target_checks") or {}
    caliber_short = (
        f"剔除伪影口径（去 {qm['excluded_points']} 点）"
        if use_qc_filtered
        else "原始全量口径"
    )
    rows = [
        f"监测时段：{m['start']} 至 {m['end']}（{m['span_days']} 天，有效点 {m['n_points']}，覆盖 {m['wear_coverage_pct']:.1f}%）· {m['target_profile_label']} · {caliber_short}",
        "",
        "| 指标 | 实测 | 目标 | 状态 |",
        "| :--- | :--- | :--- | :--- |",
        f"| 达标时间（3.9–10.0） | {m['tir_pct']:.1f}%（3.9–7.8：{m['titr_pct']:.1f}%） | ≥{th['tir_min_pct']:.0f}% | {'达标' if tc.get('tir_met', True) else '未达标'} |",
        f"| 低于范围（<3.9） | {m['tbr_total_pct']:.1f}%（<3.0：{m['tbr2_pct']:.1f}%） | <{th['tbr_max_pct']:.0f}% | {'达标' if tc.get('tbr_met', True) else '超限'} |",
        f"| 高于范围（>10.0） | {m['tar_total_pct']:.1f}%（>13.9：{m['tar2_pct']:.1f}%） | <{th['tar_max_pct']:.0f}% | {'达标' if tc.get('tar_met', True) else '超限'} |",
        f"| 平均血糖 / 估算糖化（GMI） | {m['mg_mmol']:.1f} mmol/L / {m['gmi_pct']:.1f}% | ≤{th['gmi_max_pct']:.1f}% | {'达标' if tc.get('gmi_met', True) else '偏高'} |",
        f"| 血糖变异性（CV）/ 风险分（GRI） | {m['cv_pct']:.1f}% / {m['gri']:.2f}（{m['gri_zone']}） | ≤{th['cv_max_pct']:.0f}% | {'平稳' if tc.get('cv_met', True) else '偏高'} |",
    ]
    return "\n".join(rows)


def build_compact_brief_payload(
    analysis: Dict[str, Any],
    patient_notes: Optional[List[str]] = None,
    use_qc_filtered: bool = False,
    doctor_visits: Optional[List[Dict[str, Any]]] = None,
    cross_period_review: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Build de-identified JSON payload (never sends raw 7,161 rows to cloud LLM)."""
    ep = analysis["episodes"]
    qc = analysis["qc_report"]
    invs = [
        f
        for f in analysis.get("investigations", {}).get("findings", [])
        if f.get("confidence_code") in ("strong", "medium")
    ]
    daily = analysis.get("daily_table") or []
    best_day = (
        max(daily, key=lambda d: (d.get("tir_pct", 0.0), -d.get("cv_pct", 99.0), d.get("n_points", 0)))
        if daily
        else None
    )
    return {
        "meta": analysis["meta"],
        "patient_notes": _normalize_patient_notes(patient_notes),
        "metrics_table_md": build_doctor_metrics_table(analysis, use_qc_filtered=use_qc_filtered),
        "raw_metrics": analysis["raw_metrics"],
        "qc_filtered_metrics": analysis["qc_filtered_metrics"],
        "best_day": best_day,
        "family_risk_tier": compute_family_risk_tier(analysis),
        "warmup_24h": qc["warmup_24h"],
        "fingersticks": qc["fingersticks"],
        "gap_count": qc["gap_count"],
        "episodes_summary": {
            "confirmed_clinical_hypo_count": ep["confirmed_clinical_hypo_count"],
            "likely_compression_count": ep["likely_compression_count"],
            "steady_hyper_count": ep["steady_hyper_count"],
            "warmup_artifact_high_count": ep["warmup_artifact_high_count"],
            "low_episodes": ep["low_episodes"][:8],
            "high_episodes": ep["high_episodes"][:8],
            "rebound_after_low_chains": ep["rebound_after_low_chains"],
            "cross_day_aggregation_illusion": ep["cross_day_aggregation_illusion"],
        },
        "meal_analysis": analysis.get("meal_analysis", {}),
        "verified_investigations": invs,
        "critical_alerts": analysis["critical_alerts"],
        "previous_doctor_visits": list(doctor_visits or [])[:2],
        "cross_period_review": cross_period_review,
    }


_FAMILY_JARGON_REPLACEMENTS = (
    ("压迫伪影", "半夜疑似压到探头"),
    ("PISA", "半夜疑似压到探头"),
    ("稳态偏置", "探头与扎手指差值"),
    ("探头偏置", "探头与扎手指差值"),
    ("偏置", "固定差值"),
    ("稳态高血糖", "明显偏高"),
    ("稳态", "平时"),
    ("CGM", "探头"),
    ("TITR", "严格正常范围占比"),
    ("TIR", "正常范围占比"),
    ("TAR1", "轻度偏高占比"),
    ("TAR2", "明显偏高占比"),
    ("TAR", "偏高占比"),
    ("TBR1", "轻度偏低占比"),
    ("TBR2", "明显偏低占比"),
    ("TBR", "偏低占比"),
    ("GMI", "估算糖化"),
    ("GRI", "风险分"),
    ("MARD", "误差幅度"),
    ("CV", "波动幅度"),
)


def _sanitize_family_text(text: str) -> str:
    """Translate clinical abbreviations/jargon inside engine-generated text into plain Chinese."""
    out = str(text or "")
    for old, new in _FAMILY_JARGON_REPLACEMENTS:
        out = re.sub(re.escape(old), new, out, flags=re.IGNORECASE)
    return out


_OVERVIEW_SECTION_RE = re.compile(
    r"^\s*#{1,4}\s*整体情况[^\n]*\n.*?(?=^\s*#{1,4}\s*这几天的数据)",
    flags=re.MULTILINE | re.DOTALL,
)


def _strip_family_overview_section(text: str) -> str:
    """Remove any stray '### 整体情况' block before '### 这几天的数据'."""
    if not text or "这几天的数据" not in text:
        return text
    cleaned = _OVERVIEW_SECTION_RE.sub("", text).lstrip()
    return cleaned if cleaned else text


def _collect_payload_numbers(obj: Any, acc: set) -> None:
    if isinstance(obj, bool):
        return
    if isinstance(obj, (int, float)):
        acc.add(round(float(obj), 2))
        acc.add(round(float(obj), 1))
        acc.add(float(int(round(float(obj)))))
    elif isinstance(obj, dict):
        for v in obj.values():
            _collect_payload_numbers(v, acc)
    elif isinstance(obj, list):
        for item in obj:
            _collect_payload_numbers(item, acc)


def build_family_brief_payload(
    analysis: Dict[str, Any],
    use_qc_filtered: bool = False,
    person_notes: Optional[List[str]] = None,
    care_tips: Optional[List[Dict[str, Any]]] = None,
    doctor_visits: Optional[List[Dict[str, Any]]] = None,
    cross_period_review: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Build plain-Chinese family brief payload without clinical abbreviation keys."""
    rm = analysis["raw_metrics"]
    qm = analysis["qc_filtered_metrics"]
    m = qm if use_qc_filtered else rm
    ep = analysis["episodes"]
    qc = analysis["qc_report"]
    fs = qc["fingersticks"]
    tier = compute_family_risk_tier(analysis)

    high_details = [
        {
            "开始时间": e.get("start_time") or e.get("date"),
            "最高时间": e.get("peak_time"),
            "最高数值_mmol_L": e.get("peak_mmol"),
            "偏高持续_分钟": e.get("duration_min"),
            "是否新探头首日": e.get("category") == "warmup_artifact",
        }
        for e in (ep.get("high_episodes") or [])[:5]
        if e.get("category") != "warmup_artifact"
    ]
    low_details = [
        {
            "发生时间": e.get("nadir_time") or e.get("start_time") or e.get("date"),
            "最低数值_mmol_L": e.get("nadir_mmol"),
            "偏低持续_分钟": e.get("duration_min"),
            "是否疑似压到探头": e.get("category") == "likely_compression_artifact",
        }
        for e in (ep.get("low_episodes") or [])[:5]
    ]
    meals_list = [
        {
            "时间": r.get("timestamp"),
            "餐次": r.get("meal_type"),
            "内容": r.get("raw_text"),
            "餐后最高_mmol_L": r.get("post_peak_mmol"),
            "餐后涨幅_mmol_L": r.get("delta_bg_mmol"),
        }
        for r in (analysis.get("meal_analysis", {}).get("records") or [])[:6]
        if r.get("aligned")
    ]
    invs_raw = analysis.get("investigations", {}).get("findings") or []
    invs_list = [
        _sanitize_family_text(f.get("conclusion"))
        for f in invs_raw
        if f.get("confidence_code") in ("strong", "medium") and f.get("conclusion")
    ]
    inv_details = []
    for f in invs_raw:
        conf = f.get("confidence_code")
        ce = f.get("counterexamples") or []
        if conf in ("strong", "medium") or (conf == "weak" and ce):
            support_txt = f.get("support_evidence") or f.get("evidence") or ""
            if isinstance(support_txt, list):
                support_txt = "；".join(str(x) for x in support_txt[:2])
            ce_txt = "；".join(str(x) for x in ce[:2]) if isinstance(ce, list) else str(ce)
            inv_details.append(
                {
                    "发现": _sanitize_family_text(f.get("conclusion") or f.get("title") or ""),
                    "支持依据": _sanitize_family_text(support_txt),
                    "反例或干扰": _sanitize_family_text(ce_txt) if ce_txt else "暂无明显反例",
                    "把握程度": {"strong": "较强", "medium": "中等", "weak": "偏弱"}.get(conf, "一般"),
                }
            )
            if len(inv_details) >= 4:
                break

    # Variability & full-period range
    cv_val = float(m.get("cv_pct") or 0.0)
    if cv_val <= 24.0:
        stability_label = "很平稳"
    elif cv_val <= 36.0:
        stability_label = "略有起伏"
    else:
        stability_label = "起伏偏大"
    daily_rows = (
        analysis.get("qc_filtered_daily_table") if use_qc_filtered else analysis.get("daily_table")
    ) or []
    all_mins = [float(d["min_mmol"]) for d in daily_rows if d.get("min_mmol") is not None]
    all_maxs = [float(d["max_mmol"]) for d in daily_rows if d.get("max_mmol") is not None]
    variability_summary = {
        "平稳程度": stability_label,
        "全周期最低_mmol_L": round(min(all_mins), 1) if all_mins else m.get("min_mmol"),
        "全周期最高_mmol_L": round(max(all_maxs), 1) if all_maxs else m.get("max_mmol"),
    }

    # Intuitive 5-block daily time averages from hourly_table
    hourly_rows = analysis.get("hourly_table") or []
    block_defs = [
        ("清晨空腹(05-08点)", (5, 6, 7)),
        ("上午(08-11点)", (8, 9, 10)),
        ("午后(12-15点)", (12, 13, 14)),
        ("晚间(18-22点)", (18, 19, 20, 21)),
        ("深夜(22-05点)", (22, 23, 0, 1, 2, 3, 4)),
    ]
    time_blocks: Dict[str, float] = {}
    for label, hrs in block_defs:
        vals = [
            float(r["mean_mmol"])
            for r in hourly_rows
            if r.get("hour") in hrs and r.get("mean_mmol") is not None
        ]
        if vals:
            time_blocks[label] = round(sum(vals) / len(vals), 1)

    # Day-by-day comparison
    daily_compare: Dict[str, Any] = {"总天数": len(daily_rows)}
    if daily_rows:
        best_d = max(
            daily_rows,
            key=lambda d: (float(d.get("tir_pct", 0.0)), -float(d.get("cv_pct", 99.0)), int(d.get("n_points", 0))),
        )
        worst_d = max(
            daily_rows,
            key=lambda d: (float(d.get("max_mmol", 0.0)), -float(d.get("tir_pct", 100.0))),
        )
        daily_compare["完全达标天数"] = sum(
            1 for d in daily_rows if float(d.get("tir_pct", 0.0)) >= 95.0
        )
        daily_compare["最稳一天"] = {
            "日期": str(best_d.get("date") or "")[-5:],
            "正常范围占比_百分比": best_d.get("tir_pct"),
            "平均血糖_mmol_L": best_d.get("mean_mmol"),
        }
        daily_compare["波动最大或最高一天"] = {
            "日期": str(worst_d.get("date") or "")[-5:],
            "正常范围占比_百分比": worst_d.get("tir_pct"),
            "最高_mmol_L": worst_d.get("max_mmol"),
            "最低_mmol_L": worst_d.get("min_mmol"),
        }

    special_checks = {
        "是否同夜先高后低假象": bool((ep.get("cross_day_aggregation_illusion") or {}).get("has_illusion")),
        "是否有偏低后补糖反跳偏高": len(ep.get("rebound_after_low_chains") or []) > 0,
    }

    bias = fs.get("steady_bias_bgm_minus_cgm_mmol")
    bias_desc = None
    if bias is not None:
        if bias > 0:
            bias_desc = f"探头平均比扎手指偏低约 {abs(bias):.1f} mmol/L"
        elif bias < 0:
            bias_desc = f"探头平均比扎手指偏高约 {abs(bias):.1f} mmol/L"
        else:
            bias_desc = "探头与扎手指数值基本一致"

    return {
        "监测时段": f"{m['start'][:10]} 至 {m['end'][:10]}",
        "监测天数": m["span_days"],
        "人群参考标准": m["target_profile_label"],
        "统计口径": "已去掉疑似误报数据点" if use_qc_filtered else "全部监测记录",
        "正常范围占比_百分比": m["tir_pct"],
        "偏高占比_百分比": m["tar_total_pct"],
        "偏低占比_百分比": m["tbr_total_pct"],
        "平均血糖_mmol_L": m["mg_mmol"],
        "全周期波动特征": variability_summary,
        "各时段平均血糖_mmol_L": time_blocks,
        "逐日对比": daily_compare,
        "确认低血糖次数": ep["confirmed_clinical_hypo_count"],
        "半夜疑似压到探头次数": ep["likely_compression_count"],
        "明显偏高次数": ep["steady_hyper_count"],
        "偏高事件明细": high_details,
        "偏低事件明细": low_details,
        "探头比扎手指平均差值_mmol_L": bias,
        "探头与扎手指说明": bias_desc,
        "新探头首日是否波动": bool(qc.get("warmup_24h", {}).get("has_warmup_bias")),
        "特殊干扰核查": special_checks,
        "已记录饮食": meals_list,
        "已验证的规律": invs_list,
        "规律与反证线索": inv_details,
        "整体状态定调": {"结论": tier["label"], "说明": tier["headline"]},
        "家人长期备注": [str(n).strip() for n in (person_notes or []) if str(n).strip()],
        "居家照护参考": [
            {"标题": t.get("title", ""), "要点": _sanitize_family_text(t.get("content", ""))}
            for t in (care_tips or [])
            if t.get("content")
        ],
        "上次复诊医生反馈": [
            {"日期": v.get("visit_date", ""), "医生反馈": v.get("doctor_feedback", ""), "关注点": v.get("next_focus", "")}
            for v in (doctor_visits or [])[:2]
            if v.get("doctor_feedback")
        ],
        "较上次记录变化": cross_period_review,
    }


def generate_previsit_brief(
    analysis: Dict[str, Any],
    llm_config: Optional[LLMConfig] = None,
    use_qc_filtered: bool = False,
    view_mode: str = "doctor",
    patient_notes: Optional[List[str]] = None,
    person_notes: Optional[List[str]] = None,
    care_tips: Optional[List[Dict[str, Any]]] = None,
    doctor_visits: Optional[List[Dict[str, Any]]] = None,
    cross_period_review: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    cfg = llm_config or LLMConfig.from_env()
    if not cfg.is_live:
        raise ValueError("未配置接口密钥（API Key），请先在左侧「设置」中填写后再生成简报。")

    mode_key = view_mode if view_mode in ("doctor", "family") else "doctor"
    clean_notes = _normalize_patient_notes(patient_notes)
    whitelist = analysis["numeric_whitelist"]
    family_tier = compute_family_risk_tier(analysis)

    if mode_key == "family":
        payload = build_family_brief_payload(
            analysis,
            use_qc_filtered=use_qc_filtered,
            person_notes=person_notes,
            care_tips=care_tips,
            doctor_visits=doctor_visits,
            cross_period_review=cross_period_review,
        )
        wl_set = set(whitelist)
        _collect_payload_numbers(payload, wl_set)
        whitelist = sorted(wl_set)
        sys_prompt = BRIEF_FAMILY_SYSTEM_PROMPT
        user_msg = (
            f"请根据下面整理好的中文血糖记录，写一份给家人看的血糖摘要：\n```json\n{json.dumps(payload, ensure_ascii=False)}\n```"
        )
    else:
        payload = build_compact_brief_payload(
            analysis,
            patient_notes=clean_notes,
            use_qc_filtered=use_qc_filtered,
            doctor_visits=doctor_visits,
            cross_period_review=cross_period_review,
        )
        sys_prompt = BRIEF_DOCTOR_SYSTEM_PROMPT
        mode_title = "医生诊前临床单据版"
        user_msg = (
            f"请基于以下脱敏后的 CGM 确定性计算与质控 JSON（{'请主展示 qc_filtered_metrics' if use_qc_filtered else '请主展示 raw_metrics'}），"
            f"生成「{mode_title}」：\n```json\n{json.dumps(payload, ensure_ascii=False)}\n```"
        )
    messages = [
        {"role": "system", "content": sys_prompt},
        {"role": "user", "content": user_msg},
    ]

    total_in, total_out, total_ms, total_cost = 0, 0, 0.0, 0.0
    last_guard = None
    last_err = ""
    retries = 0
    used_model = cfg.model

    for attempt in range(2):
        resp = call_chat_completion(messages, cfg)
        total_in += resp["input_tokens"]
        total_out += resp["output_tokens"]
        total_ms += resp["latency_ms"]
        total_cost += resp["cost_cny"]
        used_model = resp.get("model", used_model)

        if not resp["ok"]:
            last_err = f"LLM 接口调用失败：{resp['error']}"
            break

        text = resp["content"]
        if mode_key == "family":
            text = _strip_family_overview_section(text)
        guard = run_all_output_guardrails(text, whitelist, llm_config=cfg, enable_l2=True)
        l2_cost = guard.get("treatment_gate", {}).get("l2", {}).get("cost_cny", 0.0) or 0.0
        l2_ms = guard.get("treatment_gate", {}).get("l2", {}).get("latency_ms", 0.0) or 0.0
        total_cost += l2_cost
        total_ms += l2_ms
        last_guard = guard
        if guard["passed"]:
            return {
                "mode": "live_llm",
                "view_mode": mode_key,
                "family_risk_tier": family_tier,
                "markdown": text,
                "guardrail_report": guard,
                "fail_closed_triggered": False,
                "retries": retries,
                "critical_alerts": analysis["critical_alerts"],
                "llm_usage": {
                    "model": used_model,
                    "input_tokens": total_in,
                    "output_tokens": total_out,
                    "latency_ms": round(total_ms, 1),
                    "cost_cny": round(total_cost, 6),
                },
                "payload_json": payload,
            }

        retries += 1
        reasons = []
        if not guard["faithfulness_guard"]["passed"]:
            reasons.append(f"以下数字未在工具 JSON 中出现：{guard['faithfulness_guard']['violations']}")
        if not guard["treatment_gate"]["passed"]:
            reasons.append(f"触发禁调药门控：{guard['treatment_gate']['violations']}")
        last_err = "；".join(reasons)
        messages.append({"role": "assistant", "content": text})
        messages.append(
            {
                "role": "user",
                "content": f"上版输出未通过安全/数值校验（{last_err}）。请严格仅使用 JSON 中已有数字且删除任何用药建议，重新生成。",
            }
        )

    fc_md = render_fail_closed_card(
        analysis, reason=last_err or "校验未通过", view_mode=mode_key
    )
    return {
        "mode": "fail_closed",
        "view_mode": mode_key,
        "family_risk_tier": family_tier,
        "markdown": fc_md,
        "guardrail_report": last_guard or {"passed": False},
        "fail_closed_triggered": True,
        "retries": retries,
        "critical_alerts": analysis["critical_alerts"],
        "llm_usage": {
            "model": used_model,
            "input_tokens": total_in,
            "output_tokens": total_out,
            "latency_ms": round(total_ms, 1),
            "cost_cny": round(total_cost, 6),
        },
        "payload_json": payload,
    }
