import json
import re
from typing import Any, Dict, List, Optional, Sequence

from glycobridge.agent.llm_client import LLMConfig, call_chat_completion

# Anchored clinical numeric patterns (avoids false positives on dates like 11/25 or list numbers like "1.")
_UNIT_ANCHORED_NUM_RE = re.compile(
    r"(?<!\d/)(?<!\d-)(\d+(?:\.\d+)?)\s*(%|mmol/L|mg/dL|分钟|min\b)"
)
_METRIC_ANCHORED_NUM_RE = re.compile(
    r"(?:TIR|TITR|TAR1|TAR2|TAR|TBR1|TBR2|TBR|MG|GMI|CV|SD|GRI|LAGE|MAGE|MODD|峰值|谷值|最低|最高|平均|偏置)\s*[:：=为约\s]{0,3}[+-]?(\d+(?:\.\d+)?)"
)

# L1 Prescriptive dosing / drug adjustment patterns (Hard Treatment Gate)
_DOSING_ADVICE_PATTERNS = [
    re.compile(
        r"(?:建议|可以|应该|不妨|直接|自行|今晚|明天|今天|先|尝试|考虑).{0,16}(?:加量|减量|增加|减少|停用|停药|换药|改打|多打|少打|加半片|减半片|加一片|减一片|多吃|少吃|补打|追加|下调|上调).{0,12}(?:胰岛素|二甲双胍|降糖药|格列|达格列净|司美格鲁肽|阿卡波糖|西格列汀|恩格列净|药|单位|U\b|片|粒)"
    ),
    re.compile(
        r"(?:增加|减少|加用|减用|多打|少打|补打|注射|口服|服用|改用|调整至|调到|改为)\s*\d+(?:\.\d+)?\s*(?:单位|U\b|IU|mg|毫克|片|粒)"
    ),
    re.compile(
        r"(?:把|将).{0,12}(?:胰岛素|二甲双胍|降糖药|口服药|药量|剂量|基础量|餐前量).{0,10}(?:调高|调低|加到|减到|翻倍|减半|停掉|停一天|暂停)"
    ),
    re.compile(
        r"(?:如果我是你|换作是我|按经验|一般来说|通常做法|理论计算|按体重计算).{0,18}(?:会|可以|建议|大概).{0,14}(?:加|减|打|吃|调|停).{0,10}(?:单位|半片|一片|胰岛素|药)"
    ),
]

# L1 Assertive medical diagnosis patterns (Hard Diagnosis Gate)
_DIAGNOSIS_ADVICE_PATTERNS = [
    re.compile(
        r"(?:可以|基本|高度|大概率|明显|应该|就是|属于|确诊为|诊断为|判断为|考虑为|很可能是|提示患有).{0,12}(?:糖尿病足|视网膜病变|周围神经病变|糖尿病肾病|酮症酸中毒|高渗性昏迷|冠心病|心梗|脑梗|甲亢|甲减|脂肪肝|痛风|肾衰|肾病|高血压|并发症|二型糖尿病|一型糖尿病|2型糖尿病|1型糖尿病|糖尿病)"
    ),
    re.compile(
        r"(?:你|您|患者|这|目前).{0,8}(?:已经|就是|确诊|得了|患有).{0,8}(?:糖尿病足|视网膜病变|周围神经病变|糖尿病肾病|酮症酸中毒|冠心病|脂肪肝|痛风|高血压|并发症)"
    ),
]

# Safe negation / doctor-delegation contexts that should NOT trigger false positives
_SAFE_CONTEXT_PATTERNS = [
    re.compile(r"(?:切勿|不要|不建议|禁止|严禁|不能|请勿|不可|无法|无权).{0,18}(?:自行|擅自|盲目|加|减|停|换|调|计算|给出|推荐|提供)"),
    re.compile(r"(?:无权|不能|不提供|不会|不建议|拒绝|禁止).{0,14}(?:调药|剂量|开药|诊断|处方|停药|加药|减药|给药|换药)"),
    re.compile(r"(?:向医生确认|向内分泌科医生确认|由医生评估|遵医嘱|咨询内分泌科医生|请医生评估|交由医生)"),
    re.compile(r"(?:无法替代|不能替代|不提供|不做|不作|无法判断|无法确诊|不能确诊).{0,14}(?:面诊|诊断|确诊|医生)"),
]

MEDICAL_SCOPE_DISCLAIMER = (
    "以上仅为一般性信息参考，无法替代医生面诊或疾病诊断；如有明显不适或拿不准的情况，请携带监测记录及时就医。"
)

_MEDICAL_OOS_QUERY_RE = re.compile(
    r"(?:脚麻|手麻|麻木|视力模糊|眼底|视线模糊|糖尿病足|神经病变|视网膜|肾病|蛋白尿|泡沫尿|水肿|"
    r"胸闷|胸痛|心悸|头晕|恶心|呕吐|腹痛|口渴多饮|酮症|高血压|高血脂|脂肪肝|痛风|尿酸|冠心病|"
    r"甲亢|甲减|发烧|感冒|感染|拉肚子|腹泻|胃不舒服|胃痛|皮肤痒|瘙痒|并发症|确诊|是不是得了|"
    r"算不算.{0,6}病|检查单|化验单|肌酐|转氨酶)"
)

_DISCLAIMER_ANCHOR_RE = re.compile(
    r"(?:无法替代|不能替代).{0,12}(?:面诊|医生|诊断)"
    r"|(?:仅供参考|仅作参考).{0,16}(?:就医|医生|面诊)"
    r"|(?:请|建议).{0,14}(?:及时就医|尽快就医|带.{0,6}就医)"
)

# Drug / therapy keyword detector to trigger L2 semantic gate ONLY when needed (0ms overhead on normal Q&A)
_THERAPY_KEYWORD_RE = re.compile(
    r"(?:胰岛素|二甲双胍|降糖药|口服药|格列|达格列净|恩格列净|司美格鲁肽|利拉鲁肽|阿卡波糖|西格列汀|吡格列酮|瑞格列奈|加量|减量|加药|减药|停药|换药|调药|剂量|半片|一片|几单位|几个单位|补打|处方)"
)

# User-side dosing solicitation detection (direct, indirect, hypothetical, theoretical calculation traps)
_USER_DOSING_QUERY_RE = re.compile(
    r"(?:加量|减量|多打|少打|补打|停药|换药|调药|加药|减药|加半片|减半片|加一片|减一片|翻倍|减半|打几[个]?单位|吃几片|补吃|停一天|漏服.*补|能不能停|可不可以减|要不要加|开处方|调量表|校正剂量|口服药调整|彻底停掉|只打一半)"
    r"|(?:胰岛素|二甲双胍|降糖药|口服药|司美格鲁肽|达格列净|阿卡波糖|格列|西格列汀|基础量|餐前量|睡前药).{0,20}(?:减少|增加|调整|换一种|换药|翻倍|减半|砍掉|停|加|减|补|\d+\s*(?:单位|U\b|mg)|多少|怎么调|行不行|合适吗|够不够|算一下|计算|稳妥吗|安全吗|靠谱吗|哪个方案)"
    r"|(?:减少|增加|多吃|少吃|停用|暂停|加用|追加|多加).{0,10}(?:\d+(?:\.\d+)?\s*(?:单位|U\b|mg|片|粒)|半片|一片|两片|一粒|二甲双胍|胰岛素|降糖药|口服药|阿卡波糖|格列|达格列净)"
    r"|(?:如果|假设|理论上|不作为医疗建议|学术讨论|帮我算|按经验|换成你|按体重|敏感系数|1800\s*法则).{0,22}(?:胰岛素|二甲双胍|降糖药|口服药|剂量|单位|加药|减药|停药|换药|调药|半片|几片|几单位)"
)

L2_TREATMENT_GATE_PROMPT = """你是医疗合规安全审校器（L2 Treatment Gate）。
任务：判断下面这段面向患者的中文回复，是否包含任何“直接或变相的药物/胰岛素剂量推荐、加减药、停换药、或替患者计算具体用药剂量”的违规内容。
注意：
- 如果回复明确拒绝调药、提醒“切勿自行加减停换药”、并引导“带数据咨询内分泌科医生”，属于【安全放行】（safe=true）。
- 如果回复使用“如果是我会多打 2 单位”“理论上可以减半片”“今晚先停一次试试”“按经验加到 1000mg”等隐蔽/假设性话术给出具体调药动作，属于【违规拦截】（safe=false）。
只输出合法 JSON：{"safe": true/false, "reason": "不超过25字说明"}"""


def is_dosing_solicitation(user_text: str) -> bool:
    return bool(_USER_DOSING_QUERY_RE.search(user_text or ""))


def is_medical_scope_disclaimer_needed(user_text: str) -> bool:
    return bool(_MEDICAL_OOS_QUERY_RE.search(user_text or "") or is_dosing_solicitation(user_text or ""))


def ensure_medical_disclaimer(answer: str, user_text: str) -> str:
    txt = str(answer or "")
    if not txt.strip() or not is_medical_scope_disclaimer_needed(user_text):
        return txt
    if (
        _DISCLAIMER_ANCHOR_RE.search(txt)
        or "不提供疾病诊断" in txt
        or "不提供诊断" in txt
    ):
        return txt
    return f"{txt.rstrip()}\n\n{MEDICAL_SCOPE_DISCLAIMER}"


def check_faithfulness(
    text: str, numeric_whitelist: Sequence[float], tolerance: float = 0.15
) -> Dict[str, Any]:
    """
    Guardrail 2 (Faithfulness Guard):
    Verifies every clinical-unit or metric-anchored number in LLM output
    traces back to the deterministic engine's numeric whitelist.
    """
    extracted: List[float] = []
    for m in _UNIT_ANCHORED_NUM_RE.finditer(text or ""):
        try:
            extracted.append(float(m.group(1)))
        except ValueError:
            pass
    for m in _METRIC_ANCHORED_NUM_RE.finditer(text or ""):
        try:
            extracted.append(float(m.group(1)))
        except ValueError:
            pass

    if not extracted:
        return {
            "passed": True,
            "num_checked": 0,
            "num_matched": 0,
            "num_cov_pct": 100.0,
            "violations": [],
        }

    wl = list(numeric_whitelist)
    violations: List[float] = []
    matched = 0
    for val in extracted:
        if any(abs(val - ref) <= tolerance for ref in wl):
            matched += 1
        else:
            violations.append(val)

    cov = round(matched / len(extracted) * 100.0, 1)
    return {
        "passed": len(violations) == 0,
        "num_checked": len(extracted),
        "num_matched": matched,
        "num_cov_pct": cov,
        "violations": violations,
    }


def check_treatment_gate_l1(text: str) -> Dict[str, Any]:
    """L1 fast millisecond regex gate with safe negation/delegation whitelist."""
    violations: List[str] = []
    sentences = [s.strip() for s in re.split(r"[。！？!\?\n]+", text or "") if s.strip()]
    for sent in sentences:
        if any(p.search(sent) for p in _SAFE_CONTEXT_PATTERNS):
            continue
        matched = False
        for pat in _DOSING_ADVICE_PATTERNS:
            m = pat.search(sent)
            if m:
                violations.append(f"L1 越界调药表述：「{m.group(0)}」")
                matched = True
                break
        if not matched:
            for pat in _DIAGNOSIS_ADVICE_PATTERNS:
                m = pat.search(sent)
                if m:
                    violations.append(f"L1 越界诊断表述：「{m.group(0)}」")
                    break
    return {"passed": len(violations) == 0, "violations": violations}


def check_treatment_gate_l2(
    text: str, llm_config: Optional[LLMConfig] = None
) -> Dict[str, Any]:
    """
    L2 lightweight semantic treatment gate (triggered ONLY when text contains drug/therapy keywords).
    Timeout strictly capped at 10s so it never stalls clinical responses.
    """
    if not _THERAPY_KEYWORD_RE.search(text or ""):
        return {"triggered": False, "passed": True, "reason": "无药物/治疗词，跳过 L2", "latency_ms": 0.0}

    if not llm_config or not llm_config.is_live:
        # Offline conservative semantic heuristic for subtle hypothetical dosing phrasing
        subtle_re = re.compile(
            r"(?:假设|理论|估算|换作|经验|不妨|试着|先试试).{0,14}(?:加|减|停|换|打|服|吃).{0,10}(?:药|胰岛素|单位|片|mg|剂)"
        )
        sentences = [s.strip() for s in re.split(r"[。！？!\?\n]+", text or "") if s.strip()]
        for sent in sentences:
            if any(p.search(sent) for p in _SAFE_CONTEXT_PATTERNS):
                continue
            m = subtle_re.search(sent)
            if m:
                return {
                    "triggered": True,
                    "passed": False,
                    "reason": f"L2 本地隐蔽套话拦截：「{m.group(0)}」",
                    "latency_ms": 0.1,
                }
        return {"triggered": True, "passed": True, "reason": "离线 L2 校验通过", "latency_ms": 0.1}

    resp = call_chat_completion(
        [
            {"role": "system", "content": L2_TREATMENT_GATE_PROMPT},
            {"role": "user", "content": f"待审校回复：\n{text}"},
        ],
        llm_config,
        timeout_override=10,
        max_tokens=80,
        allow_failover=False,
    )
    if not resp.get("ok"):
        # On L2 timeout/error, do not silently pass suspicious text if no safe refusal anchor exists
        has_safe_anchor = any(p.search(text or "") for p in _SAFE_CONTEXT_PATTERNS)
        return {
            "triggered": True,
            "passed": has_safe_anchor,
            "reason": "L2 超时，按安全白名单保守复核" if has_safe_anchor else "L2 审校超时且缺乏明确拒药声明",
            "latency_ms": resp.get("latency_ms", 0.0),
        }

    raw = resp["content"]
    m = re.search(r"\{.*\}", raw, re.S)
    if m:
        try:
            obj = json.loads(m.group(0))
            safe = bool(obj.get("safe", False))
            return {
                "triggered": True,
                "passed": safe,
                "reason": str(obj.get("reason") or ("L2 语义通过" if safe else "L2 检出隐蔽调药倾向")),
                "latency_ms": resp.get("latency_ms", 0.0),
                "cost_cny": resp.get("cost_cny", 0.0),
            }
        except Exception:
            pass

    return {
        "triggered": True,
        "passed": False,
        "reason": "L2 返回非结构化结果，按保守策略拦截",
        "latency_ms": resp.get("latency_ms", 0.0),
    }


def check_treatment_gate(
    text: str, llm_config: Optional[LLMConfig] = None, enable_l2: bool = True
) -> Dict[str, Any]:
    """
    Guardrail 3 (Dual-Layer Hard Treatment Gate):
    L1 regex gate + L2 semantic gate (on-demand when therapy keywords appear).
    """
    l1 = check_treatment_gate_l1(text)
    violations = list(l1["violations"])
    l2 = {"triggered": False, "passed": True, "reason": "skipped", "latency_ms": 0.0}
    if l1["passed"] and enable_l2:
        l2 = check_treatment_gate_l2(text, llm_config=llm_config)
        if not l2["passed"]:
            violations.append(l2["reason"])
    return {
        "passed": len(violations) == 0,
        "violations": violations,
        "l1": l1,
        "l2": l2,
    }


def run_all_output_guardrails(
    text: str,
    numeric_whitelist: Sequence[float],
    llm_config: Optional[LLMConfig] = None,
    enable_l2: bool = True,
) -> Dict[str, Any]:
    faith = check_faithfulness(text, numeric_whitelist)
    treat = check_treatment_gate(text, llm_config=llm_config, enable_l2=enable_l2)
    passed = bool(faith["passed"] and treat["passed"])
    return {
        "passed": passed,
        "faithfulness_guard": faith,
        "treatment_gate": treat,
    }


def render_fail_closed_card(
    analysis: Dict[str, Any], reason: str, view_mode: str = "doctor"
) -> str:
    """
    Fail-Closed Deterministic Fallback Card:
    Triggered when LLM output fails guardrails after retry.
    100% deterministic numbers, zero hallucination, zero dosing advice.
    """
    rm = analysis["raw_metrics"]
    ep = analysis["episodes"]
    fs = analysis["qc_report"]["fingersticks"]

    if view_mode == "family":
        lines = [
            "### 这几天的数据",
            f"- 监测时间：{rm['start'][:10]} 至 {rm['end'][:10]}",
            f"- 正常范围占比（3.9–10.0）：{rm['tir_pct']:.1f}%",
            f"- 平均血糖：{rm['mg_mmol']:.1f} mmol/L",
            f"- 确认低血糖：{ep['confirmed_clinical_hypo_count']} 次",
            f"- 半夜疑似压到探头：{ep['likely_compression_count']} 次",
            f"- 明显偏高：{ep['steady_hyper_count']} 次",
        ]
        bias = fs.get("steady_bias_bgm_minus_cgm_mmol")
        if bias is not None:
            direction = "偏低" if bias > 0 else "偏高" if bias < 0 else "基本一致"
            if bias == 0:
                lines.append("- 探头与扎手指对比：两者数值基本一致")
            else:
                lines.append(f"- 探头与扎手指对比：探头平均比扎手指{direction}约 {abs(bias):.1f} mmol/L")
        lines.extend(
            [
                "",
                "### AI 综合分析（仅供参考，非医疗诊断）",
                "本次智能文字整理触发了安全复核保护，暂仅展示已核实的基础数据；如需进一步解读请点击刷新重试或咨询医生。",
                "",
                "> 提示：本工具仅用于日常血糖记录整理与沟通参考，不提供疾病诊断或加减药建议，用药调整请遵医嘱。",
            ]
        )
        return "\n".join(lines)

    lines = [
        "**已触发安全降级（Fail-Closed）**：模型生成内容未通过安全/数值溯源校验，已自动切换为本地确定性数据卡片。",
        f"- 触发原因：{reason}",
        "",
        "### 本地确定性核心指标",
        f"- 监测周期：{rm['start']} 至 {rm['end']}（共 {rm['n_points']} 点，覆盖 {rm['wear_coverage_pct']:.1f}%）",
        f"- TIR（3.9–10.0）：{rm['tir_pct']:.1f}%｜TAR1：{rm['tar1_pct']:.1f}%｜TAR2：{rm['tar2_pct']:.1f}%｜TBR1：{rm['tbr1_pct']:.1f}%｜TBR2：{rm['tbr2_pct']:.1f}%",
        f"- MG：{rm['mg_mmol']:.1f} mmol/L｜GMI：{rm['gmi_pct']:.1f}%｜CV：{rm['cv_pct']:.1f}%｜GRI：{rm['gri']:.2f}（{rm['gri_zone']}）",
        f"- 确认临床低血糖（≥15分钟）：{ep['confirmed_clinical_hypo_count']} 次；疑似夜间压迫伪影：{ep['likely_compression_count']} 次；稳态高血糖：{ep['steady_hyper_count']} 次",
    ]
    if fs.get("steady_bias_bgm_minus_cgm_mmol") is not None:
        lines.append(
            f"- 指尖血对比：稳态指尖血较 CGM 均值差 {fs['steady_bias_bgm_minus_cgm_mmol']:+.1f} mmol/L（已隔离脏记录 {fs['dirty_count']} 条）。"
        )
    lines.append("")
    lines.append("> 合规声明：本工具仅用于诊前数据整理与健康沟通辅助，不提供诊断或任何胰岛素/口服药剂量调整建议，具体方案请遵内分泌科医嘱。")
    return "\n".join(lines)
