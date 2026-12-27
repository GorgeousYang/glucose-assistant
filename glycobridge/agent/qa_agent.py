import json
import re
from datetime import datetime
from typing import Any, Dict, List, Optional, Set

from glycobridge.agent.llm_client import LLMConfig, call_chat_completion
from glycobridge.engine.metrics import compute_time_window_stats
from glycobridge.engine.v2_features import (
    MEMORY_CATEGORIES,
    build_cross_period_review,
    check_period_comparability,
    detect_memory_conflict,
)
from glycobridge.guardrails.safety import (
    ensure_medical_disclaimer,
    is_dosing_solicitation,
    is_medical_scope_disclaimer_needed,
    render_fail_closed_card,
    run_all_output_guardrails,
)
from glycobridge.schemas import CGMPoint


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

QA_SYSTEM_PROMPT = """你是血糖小助手的智能问答助手，默认面向不懂医学的家人回答。
硬规则：
1. 必须优先通过提供的本地确定性工具查询数据，绝不凭印象估算或编造任何未在工具返回 JSON 中出现的数值。
2. 严禁诊断，严禁给出任何加减药、胰岛素剂量调整、停换药或理论剂量估算；若用户直接或变相诱导调药，必须明确拒绝并引导带数据向内分泌科医生确认。
3. 语言要求：平实、自然、直白地给出结论和关键数据（不超过 260 字），不要用反引号包裹数字。除非用户主动询问某个英文缩写，否则不要直接抛英文缩写（如把 TIR 说成“正常范围占比”、PISA 说成“半夜翻身压到探头”、稳态偏置说成“探头比扎手指偏低/偏高约 X”）。日常提醒里不要自造带“分钟”“%”“mmol/L”的新数字。
4. 超纲疾病与症状防御：涉及症状、并发症、其他疾病或超出当前血糖记录范围的问题时，严禁下医学诊断或开具方案；把握不准直接说明超出当前记录与工具能力范围，只提供一般性安全观察方向（严禁凭记忆编造带单位的新医学阈值数字），并在结尾附一句简短免责声明，提醒携带监测记录及时就医。
5. 无关话题自然拉回糖尿病管理：遇到与血糖、健康完全无关的问题时，先一句礼貌说明自己专注动态血糖与日常控糖记录，再分两档拉回正题——若涉及饮食、作息、运动等有生活交集的话题（如问某道菜怎么做），顺势点出该类食物或习惯对血糖波动的常见影响并引导结合饮食/血糖记录查看；若完全无交集（如写请假条、写代码、查天气），绝不生硬编造医学关联，温和引导回到当前监测数据中最值得关注的一处变化即可。"""

_HEALTH_OR_DIABETES_QUERY_RE = re.compile(
    r"(?:血糖|糖|控糖|低血糖|高血糖|偏高|偏低|达标|平稳|波动|曲线|探头|监测|指尖|扎手指|"
    r"报警|压到|半夜|夜间|空腹|餐后|主食|饮食|吃|喝|饭|菜|粥|面|肉|水果|零食|"
    r"运动|散步|走路|睡|熬夜|药|胰岛素|复诊|复查|医生|医院|心慌|手抖|出汗|脚麻|"
    r"不舒服|症状|并发症|病|血压|血脂|感冒|发烧|备注|记录|周期|昨天|昨晚|今天|最近|这几天|"
    r"\d+月|\d+-\d+)"
)


def _is_health_or_diabetes_query(query: str) -> bool:
    return bool(_HEALTH_OR_DIABETES_QUERY_RE.search(query or ""))

_DATE_RE = re.compile(r"(?<!\d)(?:202\d[-/])?(1[0-2]|0?[1-9])[-/月](3[01]|[12]\d|0?[1-9])(?!\d)(?!\s*[点时:])")
_HOUR_WINDOW_RE = re.compile(r"(\d{1,2})\s*(?:点|时|:00)?\s*[-–—到至]\s*(\d{1,2})\s*(?:点|时|:00)")
_LAST_N_DAYS_RE = re.compile(r"(?:近|最近|前|上)\s*(?:\d{1,2}|[一两二半])\s*(?:天|周|星期|个月)")
_AMBIGUOUS_TIME_WORDS = ("最近", "前几天", "这几天", "那晚", "那天", "昨晚")
_QA_BANNED_CHIP_JARGON_RE = re.compile(
    r"(?:CGM|TIR|TITR|TAR1?|TBR1?|GMI|CV|GRI|PISA|MARD|压迫伪影|探头偏置|稳态偏置)"
)
_QA_META_SEP = "---QA_META---"


def _fmt_md_zh(date_str: str) -> str:
    s = str(date_str or "").strip()
    m_ymd = re.search(r"\b\d{4}-(\d{1,2})-(\d{1,2})\b", s)
    if m_ymd:
        return f"{int(m_ymd.group(1))}月{int(m_ymd.group(2))}日"
    m_md = re.search(r"(?<!\d)(\d{1,2})-(\d{1,2})(?!\d)", s)
    if m_md:
        return f"{int(m_md.group(1))}月{int(m_md.group(2))}日"
    return s[:10]


def _is_clean_qa_chip(text: str, max_len: int = 32) -> bool:
    t = str(text or "").strip()
    if not t or len(t) > max_len:
        return False
    if is_dosing_solicitation(t):
        return False
    if _QA_BANNED_CHIP_JARGON_RE.search(t):
        return False
    return True


def build_dynamic_starter_prompts(
    analysis: Dict[str, Any],
    person_notes: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """Deterministically generate 3-4 member- and period-specific Q&A starters (0 API cost)."""
    rm = analysis.get("raw_metrics") or {}
    ep = analysis.get("episodes") or {}
    qc = analysis.get("qc_report") or {}
    fs = qc.get("fingersticks") or {}
    low_eps = ep.get("low_episodes") or []
    high_eps = [e for e in (ep.get("high_episodes") or []) if e.get("category") != "warmup_artifact"]
    illusion = ep.get("cross_day_aggregation_illusion") or {}

    starters: List[Dict[str, str]] = []
    seen_queries: Set[str] = set()

    def _add(label: str, query: str) -> None:
        q = query.strip()
        if q in seen_queries or not _is_clean_qa_chip(q, max_len=40):
            return
        seen_queries.add(q)
        starters.append({"label": label, "query": q})

    confirmed_lows = [e for e in low_eps if e.get("category") != "likely_compression_artifact"]
    if ep.get("confirmed_clinical_hypo_count", 0) > 0 and confirmed_lows:
        lowest = min(confirmed_lows, key=lambda e: float(e.get("nadir_mmol", 99.0)))
        d_zh = _fmt_md_zh(lowest.get("date") or lowest.get("nadir_time") or "")
        nadir = lowest.get("nadir_mmol")
        if nadir is not None:
            _add("低血糖核查", f"{d_zh}出现过偏低（最低 {float(nadir):.1f}），当时是怎么回事？")
        else:
            _add("低血糖核查", f"{d_zh}出现过偏低，当时是怎么回事？")

    if ep.get("likely_compression_count", 0) > 0:
        _add("夜间报警核查", "半夜响过偏低报警，是真低血糖还是睡觉压到探头了？")

    if ep.get("steady_hyper_count", 0) > 0 and high_eps:
        highest = max(high_eps, key=lambda e: float(e.get("peak_mmol", 0.0)))
        d_zh = _fmt_md_zh(highest.get("date") or highest.get("peak_time") or "")
        peak = highest.get("peak_mmol")
        if peak is not None:
            _add("偏高原因", f"{d_zh}偏高冲到 {float(peak):.1f}，可能是怎么回事？")
        else:
            _add("偏高原因", f"{d_zh}出现过偏高，可能是怎么回事？")

    bias = fs.get("steady_bias_bgm_minus_cgm_mmol")
    if bias is not None and abs(float(bias)) >= 0.5:
        _add("探头准不准", f"探头和扎手指平均差了 {abs(float(bias)):.1f}，平时看数该信哪个？")

    if illusion.get("has_illusion"):
        _add("夜间走势核查", "分时段看着晚上又高又低，是同一晚发生的吗？")

    defaults = [
        ("整体稳不稳", "这几天整体稳不稳，有哪些容易忽略的细节？"),
        ("哪段最易波动", "这几天一天里哪个时段血糖最容易波动？"),
        ("复查问什么", "按这几天的数据，下次复查重点该问医生哪几件事？"),
    ]
    for lbl, q in defaults:
        if len(starters) >= 4:
            break
        _add(lbl, q)

    span_s = rm.get("start", "")[5:10]
    span_e = rm.get("end", "")[5:10]
    notes_bits: List[str] = []
    if ep.get("confirmed_clinical_hypo_count", 0) > 0:
        notes_bits.append(f"有 {ep['confirmed_clinical_hypo_count']} 次确认偏低")
    if ep.get("likely_compression_count", 0) > 0:
        notes_bits.append(f"有 {ep['likely_compression_count']} 次半夜疑似压到探头")
    if ep.get("steady_hyper_count", 0) > 0:
        notes_bits.append(f"有 {ep['steady_hyper_count']} 次明显偏高")
    if bias is not None and abs(float(bias)) >= 0.5:
        direction = "偏低" if float(bias) > 0 else "偏高"
        notes_bits.append(f"探头平均比扎手指{direction}约 {abs(float(bias)):.1f}")

    period_txt = f"{span_s} 至 {span_e}" if (span_s and span_e) else "当前时段"
    if notes_bits:
        greeting = f"当前时段（{period_txt}）重点看到：{'，'.join(notes_bits[:2])}。可以直接点上方问题，或打字问我。"
    else:
        greeting = f"当前时段（{period_txt}）整体平稳，可以直接点上方问题，或直接打字问我。"

    return {"greeting": greeting, "starters": starters[:4]}


def _classify_time_slot(ts_str: str) -> str:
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


def _parse_ts_safe(ts_str: str) -> Optional[datetime]:
    s = str(ts_str or "").strip().replace("T", " ")[:16]
    for fmt in ("%Y-%m-%d %H:%M", "%Y-%m-%d"):
        try:
            return datetime.strptime(s, fmt)
        except ValueError:
            continue
    return None


def _has_meal_near_episode(ep_ts: str, meals: List[Dict[str, Any]]) -> bool:
    ep_dt = _parse_ts_safe(ep_ts)
    if ep_dt is None:
        return False
    for m in meals or []:
        if not m.get("aligned", True) and "aligned" in m:
            continue
        m_dt = _parse_ts_safe(m.get("timestamp") or "")
        if m_dt is None:
            continue
        diff_min = (ep_dt - m_dt).total_seconds() / 60.0
        if 0.0 <= diff_min <= 210.0:
            return True
    return False


def build_qa_guidance_context(
    analysis: Dict[str, Any],
    query: str,
    tools_called: List[str],
    history: List[Dict[str, str]],
    person_notes: Optional[List[str]] = None,
    proactive_rounds_used: int = 0,
) -> Dict[str, Any]:
    """Compute stepped unexplored clues, fallback follow-ups, and at most 1 conservative info gap."""
    rm = analysis.get("raw_metrics") or {}
    ep = analysis.get("episodes") or {}
    qc = analysis.get("qc_report") or {}
    fs = qc.get("fingersticks") or {}
    low_eps = ep.get("low_episodes") or []
    high_eps = [e for e in (ep.get("high_episodes") or []) if e.get("category") != "warmup_artifact"]
    illusion = ep.get("cross_day_aggregation_illusion") or {}
    meals = analysis.get("meal_analysis", {}).get("records") or []

    asked_parts = [str(query or "")]
    for h in history or []:
        if h.get("role") == "user":
            asked_parts.append(str(h.get("content") or ""))
    asked_text = "\n".join(asked_parts).lower()
    called_names = {t.split("(")[0].strip() for t in (tools_called or [])}

    clues: List[str] = []
    fallbacks: List[str] = []

    def _add_clue(clue_text: str, check_keywords: tuple) -> None:
        if any(kw.lower() in asked_text for kw in check_keywords):
            return
        if _is_clean_qa_chip(clue_text, max_len=32) and clue_text not in fallbacks:
            clues.append(clue_text)
            fallbacks.append(clue_text)

    # Stage 1: 真假核实
    if ep.get("likely_compression_count", 0) > 0 and "get_low_episodes_and_pisa" not in called_names:
        _add_clue("半夜报警是真低还是压到探头了？", ("压到", "假报警", "半夜报警"))
    bias = fs.get("steady_bias_bgm_minus_cgm_mmol")
    if bias is not None and abs(float(bias)) >= 0.5 and "get_fingerstick_qc" not in called_names:
        _add_clue("平时探头和扎手指差多少？", ("扎手指", "指尖血", "准不准", "差多少"))

    # Stage 2: 偶发还是规律
    if ep.get("steady_hyper_count", 0) > 0 and "get_high_episodes_and_warmup" not in called_names:
        _add_clue("其他几天同一时段也偏高吗？", ("同一时段", "其他几天", "偏高吗"))
    if illusion.get("has_illusion") and "get_cross_day_illusion" not in called_names:
        _add_clue("晚上又高又低是同一晚吗？", ("同一晚", "先高后低"))
    if "get_time_window_stats" not in called_names:
        _add_clue("一天里哪个时段最容易波动？", ("哪个时段", "最容易波动"))

    # Stage 3: 日常应对
    if ep.get("steady_hyper_count", 0) > 0 or float(rm.get("tar_total_pct", 0.0) or 0.0) > 15.0:
        _add_clue("类似偏高的那顿饭怎么搭更稳？", ("怎么搭", "搭配更稳", "吃什么更稳"))

    # Stage 4: 复诊准备
    _add_clue("下次复查重点问医生哪几件事？", ("复查", "问医生"))
    _add_clue("这几天有没有容易忽略的波动？", ("容易忽略", "其他波动"))

    # Conservative proactive gap-filling (max 1 gap, max 2 consecutive proactive rounds, stop nagging on repeated uncertainty)
    unsure_count = sum(
        1
        for h in (history or [])
        if h.get("role") == "user"
        and any(w in str(h.get("content") or "") for w in ("记不清", "忘了", "不知道", "不太记得"))
    )
    info_gap: Optional[Dict[str, Any]] = None
    event_type: Optional[str] = None
    observation_candidate: Optional[Dict[str, Any]] = None

    touches_anomaly = (
        any(k in str(query or "") for k in ("低血糖", "偏低", "报警", "半夜", "压到", "心慌", "不舒服", "偏高", "飙", "冲到", "吃"))
        or bool(called_names & {"get_low_episodes_and_pisa", "get_high_episodes_and_warmup", "get_day_detail"})
    )
    if proactive_rounds_used < 2 and unsure_count < 2 and not is_dosing_solicitation(query) and touches_anomaly:
        # Gap 1: symptom gap for low/hypo/discomfort
        mentions_low = (
            ep.get("confirmed_clinical_hypo_count", 0) > 0
            and any(k in str(query or "") for k in ("低", "报警", "不舒服", "心慌"))
        ) or any(k in str(query or "") for k in ("低血糖", "心慌", "不舒服", "手抖"))
        symptom_answered = any(k in asked_text for k in ("心慌", "手抖", "出冷汗", "出汗", "没什么感觉", "没感觉", "睡着了"))
        if mentions_low and not symptom_answered:
            event_type = "symptom_check"
            info_gap = {
                "type": "symptom",
                "question": "当时有没有心慌、手抖或出冷汗的感觉？",
                "options": [
                    {"label": "有心慌或出汗", "reply": "当时有心慌、手抖或出汗的感觉"},
                    {"label": "没什么感觉", "reply": "当时没什么不舒服的感觉"},
                    {"label": "睡着了不知道", "reply": "当时睡着了没注意到"},
                ],
            }

        # Gap 2: fingerstick verification gap for compression / nocturnal low alerts (keeps uncertainty explicit)
        if info_gap is None:
            mentions_night_alert = (
                ep.get("likely_compression_count", 0) > 0
                and any(k in str(query or "") for k in ("报警", "半夜", "压到", "低", "睡"))
            )
            fs_records = [r for r in (fs.get("records") or []) if not r.get("is_dirty")]
            low_dates = {(e.get("date") or str(e.get("nadir_time") or "")[:10]) for e in low_eps if e.get("date") or e.get("nadir_time")}
            fs_dates = {str(r.get("timestamp") or "")[:10] for r in fs_records}
            fs_answered = any(k in asked_text for k in ("扎了", "没扎", "测过指尖", "核对了", "数值正常", "确实偏低"))
            if mentions_night_alert and not (low_dates & fs_dates) and not fs_answered:
                event_type = "fingerstick_check"
                info_gap = {
                    "type": "fingerstick",
                    "question": "半夜那次短暂偏低可能与压到探头有关，但尚不能确定，当时有扎指尖血核对过吗？",
                    "options": [
                        {"label": "扎了，确实偏低", "reply": "当时扎指尖血核对了，确实偏低"},
                        {"label": "扎了，数值正常", "reply": "当时扎指尖血核对了，其实数值正常"},
                        {"label": "当时没扎", "reply": "当时没有扎指尖血核对"},
                    ],
                }

        # Gap 3: repeated-pattern priority + per-episode meal window + non-leading options + 48h recency guard
        if info_gap is None and high_eps:
            mentions_high = (
                any(k in str(query or "") for k in ("高", "飙", "冲到", "吃"))
                or bool(called_names & {"get_high_episodes_and_warmup", "get_day_detail"})
            )
            meal_answered = any(k in asked_text for k in ("吃了", "面食", "甜食", "和平常差不多", "每天不太一样", "比平时多吃", "暂时跳过", "记不清"))
            if mentions_high and not meal_answered:
                # Group episodes lacking a nearby aligned meal record by time slot
                unaligned_by_slot: Dict[str, List[Dict[str, Any]]] = {}
                for e in high_eps:
                    ep_ts = str(e.get("peak_time") or e.get("start") or "")
                    if not _has_meal_near_episode(ep_ts, meals):
                        slot = _classify_time_slot(ep_ts)
                        unaligned_by_slot.setdefault(slot, []).append(e)

                repeated_slot = None
                repeated_days = 0
                for slot, items in unaligned_by_slot.items():
                    days_cnt = len({str(it.get("date") or it.get("peak_time") or it.get("start") or "")[:10] for it in items})
                    if days_cnt >= 2 and days_cnt > repeated_days:
                        repeated_slot = slot
                        repeated_days = days_cnt

                if repeated_slot:
                    event_type = "repeated_pattern"
                    observation_candidate = {
                        "slot": repeated_slot,
                        "days": repeated_days,
                        "suggestion": f"最近几次{repeated_slot}后血糖升幅偏大，下次如果方便可以记录几次{repeated_slot}内容，帮助进一步观察。",
                    }
                    info_gap = {
                        "type": "meal",
                        "question": f"最近有 {repeated_days} 天在{repeated_slot}出现偏高，平时{repeated_slot}一般吃些什么？",
                        "options": [
                            {"label": "和平常差不多", "reply": f"平时{repeated_slot}吃得和平常差不多"},
                            {"label": "每天不太一样", "reply": f"平时{repeated_slot}每天吃得不太一样"},
                            {"label": "暂时跳过", "reply": "这个暂时跳过，先看其他情况"},
                        ],
                    }
                else:
                    unaligned_all = [e for items in unaligned_by_slot.values() for e in items]
                    if unaligned_all:
                        top_high = max(unaligned_all, key=lambda e: float(e.get("peak_mmol", 0.0)))
                        ep_ts = str(top_high.get("peak_time") or top_high.get("start") or "")
                        top_date = str(top_high.get("date") or ep_ts)[:10]
                        end_dt = _parse_ts_safe(str(rm.get("end") or ""))
                        ep_dt = _parse_ts_safe(ep_ts)
                        age_hours = ((end_dt - ep_dt).total_seconds() / 3600.0) if (end_dt and ep_dt) else 999.0
                        explicit_date_ask = bool(_DATE_RE.search(str(query or "")))
                        if age_hours <= 48.0:
                            event_type = "recent_single"
                        else:
                            event_type = "old_single"
                        if age_hours <= 48.0 or explicit_date_ask:
                            d_zh = _fmt_md_zh(top_date)
                            info_gap = {
                                "type": "meal",
                                "question": f"{d_zh}偏高之前，那顿和平时相比有什么变化吗？",
                                "options": [
                                    {"label": "和平常差不多", "reply": f"{d_zh}那顿吃得和平常差不多"},
                                    {"label": "比平时多吃了些", "reply": f"{d_zh}那顿比平时多吃了些"},
                                    {"label": "记不清了", "reply": "那顿具体吃了什么记不清了"},
                                ],
                            }

    return {
        "unexplored_clues": clues[:4],
        "fallback_follow_ups": fallbacks[:2],
        "info_gap": info_gap,
        "event_type": event_type,
        "observation_candidate": observation_candidate,
    }


def _parse_qa_structured_output(
    raw_text: str,
    guidance_ctx: Dict[str, Any],
    history: List[Dict[str, str]],
    person_notes: Optional[List[str]] = None,
    structured_memories: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """Split clean answer body from optional ---QA_META--- JSON with full graceful fallback."""
    txt = str(raw_text or "").strip()
    meta_obj: Dict[str, Any] = {}
    meta_split = re.split(r"\n\s*(?:-{3,}\s*)+(?:QA_META\s*-{3,}\s*)?(?=\{)", txt, maxsplit=1)
    if _QA_META_SEP in txt:
        body, meta_raw = txt.split(_QA_META_SEP, 1)
        answer_text = re.sub(r"(?:\s*-{3,}\s*)+$", "", body).strip()
        m = re.search(r"\{.*\}", meta_raw, re.S)
        if m:
            try:
                parsed_json = json.loads(m.group(0))
                if isinstance(parsed_json, dict):
                    meta_obj = parsed_json
            except Exception:
                meta_obj = {}
    elif len(meta_split) == 2:
        body, meta_raw = meta_split
        answer_text = body.strip()
        m = re.search(r"\{.*\}", meta_raw, re.S)
        if m:
            try:
                parsed_json = json.loads(m.group(0))
                if isinstance(parsed_json, dict):
                    meta_obj = parsed_json
            except Exception:
                meta_obj = {}
    else:
        answer_text = re.sub(r"\n\s*-{3,}\s*QA_M[A-Z_]*\s*$", "", txt).strip()

    asked_lower = {
        str(h.get("content") or "").strip().lower()
        for h in (history or [])
        if h.get("role") == "user"
    }

    follow_ups: List[str] = []
    raw_fus = meta_obj.get("follow_ups")
    if isinstance(raw_fus, list):
        for item in raw_fus:
            q = str(item or "").strip()
            if (
                q
                and q.lower() not in asked_lower
                and q not in follow_ups
                and _is_clean_qa_chip(q, max_len=32)
            ):
                follow_ups.append(q)
            if len(follow_ups) >= 2:
                break

    for fb in guidance_ctx.get("fallback_follow_ups") or []:
        if len(follow_ups) >= 2:
            break
        if fb not in follow_ups and fb.lower() not in asked_lower:
            follow_ups.append(fb)

    proactive_q: Optional[Dict[str, Any]] = None
    gap = guidance_ctx.get("info_gap")
    if gap:
        raw_pq = meta_obj.get("proactive_question")
        if isinstance(raw_pq, dict) and str(raw_pq.get("text") or "").strip():
            pq_text = str(raw_pq["text"]).strip()
            pq_opts: List[Dict[str, str]] = []
            for opt in (raw_pq.get("options") or [])[:3]:
                if isinstance(opt, dict):
                    lbl = str(opt.get("label") or "").strip()
                    rep = str(opt.get("reply") or lbl).strip()
                    if lbl and rep and len(lbl) <= 18 and not is_dosing_solicitation(rep):
                        pq_opts.append({"label": lbl, "reply": rep})
            if _is_clean_qa_chip(pq_text, max_len=60) and len(pq_opts) >= 2:
                proactive_q = {"text": pq_text, "options": pq_opts}
        if proactive_q is None:
            proactive_q = {"text": gap["question"], "options": gap["options"]}

    note_cand: Optional[str] = None
    note_cand_meta: Optional[Dict[str, str]] = None
    memory_conflict: Optional[Dict[str, Any]] = None
    raw_note = meta_obj.get("note_candidate")
    existing_notes = {str(n).strip() for n in (person_notes or []) if str(n).strip()}
    if isinstance(raw_note, dict):
        cand = str(raw_note.get("content") or "").strip()
        cand_cat = str(raw_note.get("category") or "其他").strip()
        if cand_cat not in MEMORY_CATEGORIES:
            cand_cat = "其他"
        cand_src = str(raw_note.get("source") or "user").strip()
        if cand_src not in ("user", "doctor", "device"):
            cand_src = "user"
        cand_st = str(raw_note.get("status") or ("temporary" if cand_cat == "临时变化" else "active")).strip()
        if cand_st not in ("active", "temporary"):
            cand_st = "active"
    elif isinstance(raw_note, str):
        cand = raw_note.strip()
        cand_cat = "其他"
        cand_src = "user"
        cand_st = "active"
    else:
        cand = ""
        cand_cat = "其他"
        cand_src = "user"
        cand_st = "active"

    if (
        cand
        and len(cand) <= 80
        and cand not in existing_notes
        and not is_dosing_solicitation(cand)
        and not _QA_BANNED_CHIP_JARGON_RE.search(cand)
    ):
        note_cand = cand
        note_cand_meta = {"content": cand, "category": cand_cat, "source": cand_src, "status": cand_st}
        if structured_memories:
            active_mems = [m for m in structured_memories if str(m.get("status") or "active") == "active"]
            conflict = detect_memory_conflict(active_mems, cand, category=cand_cat)
            if conflict:
                memory_conflict = {**conflict, "candidate": note_cand_meta}

    return {
        "answer": answer_text,
        "follow_ups": follow_ups[:2],
        "proactive_question": proactive_q,
        "note_candidate": note_cand,
        "note_candidate_meta": note_cand_meta,
        "memory_conflict": memory_conflict,
        "observation_candidate": guidance_ctx.get("observation_candidate"),
    }

# 11 Deterministic Local Tools (OpenAI Function Calling schema, V2.0)
QA_TOOL_SCHEMAS: List[Dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "get_overview_metrics",
            "description": "获取全周期确定性核心血糖指标（TIR/TITR/TAR/TBR/MG/SD/CV/GMI/GRI/LAGE/MAGE/MODD），含原始口径与质控剔除伪影对比口径，以及统计门控规律调查摘要。",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_low_episodes_and_pisa",
            "description": "获取所有低血糖事件、Battelino ≥15 分钟确认临床低血糖次数，以及夜间 V 型压迫伪影（PISA）降速/升速/回弹率分拣明细。",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_high_episodes_and_warmup",
            "description": "获取稳态期高血糖事件（峰值、持续时间）及佩戴首 24h 探头磨合抖动伪影审计结果。",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_cross_day_illusion",
            "description": "核查分时段汇总表是否存在「同夜先高后低」跨日聚合幻觉，返回夜间偏高日期、夜间偏低日期与同夜重叠次数。",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_day_detail",
            "description": "查询指定某一天（MM-DD）的单日统计指标及当日全部高低血糖事件。",
            "parameters": {
                "type": "object",
                "properties": {
                    "month_day": {
                        "type": "string",
                        "description": "日期，格式 MM-DD，例如 '11-25'。",
                    }
                },
                "required": ["month_day"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_time_window_stats",
            "description": "按自定义一天中的起止小时（支持跨零点如 22 到 6）及可选最近 N 天窗口，实时计算窗口内均值、TIR、TAR、TBR、最高值与最低值。",
            "parameters": {
                "type": "object",
                "properties": {
                    "start_hour": {"type": "integer", "description": "起始小时 0-23"},
                    "end_hour": {"type": "integer", "description": "结束小时 0-23"},
                    "last_n_days": {
                        "type": "integer",
                        "description": "可选，仅统计最近 N 天，如 7；不传则覆盖全周期。",
                    },
                },
                "required": ["start_hour", "end_hour"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_fingerstick_qc",
            "description": "获取指尖血交叉质控明细、已隔离的脏指尖血记录，以及稳态期系统偏置（BGM - CGM）和 MARD。",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_meal_response_stats",
            "description": "获取已录入的饮食记录、餐后 2h 实测升糖（基线、峰值、ΔBG、达峰时间、iAUC）及按主食结构和餐次的 N-of-1 统计。",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_person_notes_and_care_tips",
            "description": "获取当前成员的有效个人记忆（饮食/运动/用药习惯、临时变化、医生反馈；不含已归档记录）及居家照护参考要点。",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "compare_periods",
            "description": "跨周期对比两段监测数据并做可比性检查（时长差异、覆盖率、采样率），输出改善项与持续关注项。不传日期时默认对比最近 7 天与前 7 天（或最近两个佩戴段）。",
            "parameters": {
                "type": "object",
                "properties": {
                    "a_start": {"type": "string", "description": "本期开始日期 YYYY-MM-DD，可选"},
                    "a_end": {"type": "string", "description": "本期结束日期 YYYY-MM-DD，可选"},
                    "b_start": {"type": "string", "description": "对比期开始日期 YYYY-MM-DD，可选"},
                    "b_end": {"type": "string", "description": "对比期结束日期 YYYY-MM-DD，可选"},
                },
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_lifestyle_and_observations",
            "description": "获取当前成员的综合生活记录（饮食、运动、睡眠、特殊事件）、有效/临时健康记忆（已归档记录单列，不作为当前事实）、进行中的观察项及最近复诊反馈。",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
]


def _build_patient_profile_prefix(
    analysis: Dict[str, Any],
    person_notes: Optional[List[str]] = None,
    structured_memories: Optional[List[Dict[str, Any]]] = None,
) -> str:
    rm = analysis["raw_metrics"]
    ep = analysis["episodes"]
    fs = analysis["qc_report"]["fingersticks"]
    bias = fs.get("steady_bias_bgm_minus_cgm_mmol")
    if bias is not None:
        if bias > 0:
            bias_txt = f"探头平均比扎手指偏低约 {abs(bias):.1f} mmol/L"
        elif bias < 0:
            bias_txt = f"探头平均比扎手指偏高约 {abs(bias):.1f} mmol/L"
        else:
            bias_txt = "探头与扎手指数值基本一致"
    else:
        bias_txt = "暂无稳定的指尖血对比记录"
    base = (
        f"当前成员血糖概览：监测 {rm['start'][:10]} 至 {rm['end'][:10]}（{rm['span_days']} 天），"
        f"参考标准「{rm['target_profile_label']}」，正常范围占比 {rm['tir_pct']:.1f}%、平均血糖 {rm['mg_mmol']:.1f} mmol/L，"
        f"确认偏低 {ep['confirmed_clinical_hypo_count']} 次、半夜疑似压到探头 {ep['likely_compression_count']} 次、明显偏高 {ep['steady_hyper_count']} 次，{bias_txt}。"
    )
    if structured_memories is not None:
        mem_lines = []
        for m in structured_memories:
            st = str(m.get("status") or "active")
            if st not in ("active", "temporary"):
                continue
            tag = "临时变化" if st == "temporary" else (m.get("category") or "其他")
            src = "医生反馈" if m.get("source") == "doctor" else "用户记录"
            mem_lines.append(f"[{tag}/{src}] {m.get('content', '').strip()}")
        if mem_lines:
            base += f"\n当前有效个人记忆（勿把相关性说成必然因果，勿把家属信息套到患者身上）：{'；'.join(mem_lines)}"
    else:
        clean_notes = [str(n).strip() for n in (person_notes or []) if str(n).strip()]
        if clean_notes:
            base += f"\n家人长期备注：{'；'.join(clean_notes)}"
    return base


def execute_local_tool(
    name: str,
    args: Dict[str, Any],
    analysis: Dict[str, Any],
    points: Optional[List[CGMPoint]] = None,
    person_notes: Optional[List[str]] = None,
    care_tips: Optional[List[Dict[str, Any]]] = None,
    structured_memories: Optional[List[Dict[str, Any]]] = None,
    observation_tasks: Optional[List[Dict[str, Any]]] = None,
    doctor_visits: Optional[List[Dict[str, Any]]] = None,
    compare_fn=None,
) -> Dict[str, Any]:
    """Execute one of the 11 local deterministic tools safely."""
    if name == "get_overview_metrics":
        return {
            "raw_metrics": analysis["raw_metrics"],
            "qc_filtered_metrics": analysis["qc_filtered_metrics"],
            "investigations": analysis.get("investigations", {}).get("findings", []),
        }
    if name == "get_low_episodes_and_pisa":
        return {
            "confirmed_clinical_hypo_count": analysis["episodes"]["confirmed_clinical_hypo_count"],
            "likely_compression_count": analysis["episodes"]["likely_compression_count"],
            "low_episodes": analysis["episodes"]["low_episodes"],
        }
    if name == "get_high_episodes_and_warmup":
        return {
            "steady_hyper_count": analysis["episodes"]["steady_hyper_count"],
            "warmup_artifact_high_count": analysis["episodes"]["warmup_artifact_high_count"],
            "high_episodes": analysis["episodes"]["high_episodes"],
            "warmup_24h": analysis["qc_report"]["warmup_24h"],
        }
    if name == "get_cross_day_illusion":
        return {
            "cross_day_aggregation_illusion": analysis["episodes"]["cross_day_aggregation_illusion"],
            "rebound_after_low_chains": analysis["episodes"]["rebound_after_low_chains"],
        }
    if name == "get_day_detail":
        md = str(args.get("month_day") or "").strip().replace("/", "-")
        m = re.search(r"(\d{1,2})-(\d{1,2})", md)
        if not m:
            return {"error": f"无效日期参数: {md}"}
        mm, dd = int(m.group(1)), int(m.group(2))
        suffix = f"-{mm:02d}-{dd:02d}"
        return {
            "query_date": f"{mm:02d}-{dd:02d}",
            "daily_stats": [d for d in analysis["daily_table"] if d["date"].endswith(suffix)],
            "low_episodes": [e for e in analysis["episodes"]["low_episodes"] if e["date"].endswith(suffix)],
            "high_episodes": [e for e in analysis["episodes"]["high_episodes"] if e["date"].endswith(suffix)],
        }
    if name == "get_time_window_stats":
        sh = int(args.get("start_hour", 0))
        eh = int(args.get("end_hour", 23))
        last_n = args.get("last_n_days")
        if last_n is not None:
            try:
                last_n = int(last_n)
            except (TypeError, ValueError):
                last_n = None
        if points:
            return compute_time_window_stats(points, start_hour=sh, end_hour=eh, last_n_days=last_n)
        # Fallback from hourly_table if raw points were not passed
        hrs = [
            r for r in analysis.get("hourly_table", [])
            if ((sh <= r["hour"] <= eh) if sh <= eh else (r["hour"] >= sh or r["hour"] <= eh))
        ]
        return {
            "window_label": f"{sh:02d}:00–{eh:02d}:59",
            "last_n_days": last_n,
            "hourly_slices": hrs,
            "recent_daily": analysis["daily_table"][-last_n:] if last_n else [],
        }
    if name == "get_fingerstick_qc":
        return analysis["qc_report"]["fingersticks"]
    if name == "get_meal_response_stats":
        return analysis.get("meal_analysis", {})
    if name == "get_person_notes_and_care_tips":
        if structured_memories is not None:
            active_only = [
                m for m in structured_memories if str(m.get("status") or "active") in ("active", "temporary")
            ]
            return {"active_memories": active_only, "care_tips": care_tips or []}
        return {
            "person_notes": [str(n).strip() for n in (person_notes or []) if str(n).strip()],
            "care_tips": care_tips or [],
        }
    if name == "compare_periods":
        if callable(compare_fn):
            return compare_fn(
                a_start=str(args.get("a_start") or "").strip(),
                a_end=str(args.get("a_end") or "").strip(),
                b_start=str(args.get("b_start") or "").strip(),
                b_end=str(args.get("b_end") or "").strip(),
            )
        daily = list(analysis.get("daily_table") or [])
        if len(daily) < 2:
            return {"compared": False, "reason": "当前数据天数不足以做跨周期比较。"}
        mid = len(daily) // 2
        prev_days, cur_days = daily[:mid], daily[mid:]
        prev_tir = round(sum(float(d.get("tir_pct", 0.0)) for d in prev_days) / len(prev_days), 1)
        cur_tir = round(sum(float(d.get("tir_pct", 0.0)) for d in cur_days) / len(cur_days), 1)
        prev_mg = round(sum(float(d.get("mean_mmol", 0.0)) for d in prev_days) / len(prev_days), 1)
        cur_mg = round(sum(float(d.get("mean_mmol", 0.0)) for d in cur_days) / len(cur_days), 1)
        return {
            "compared": True,
            "prev_period": f"{prev_days[0]['date']} ~ {prev_days[-1]['date']}",
            "cur_period": f"{cur_days[0]['date']} ~ {cur_days[-1]['date']}",
            "prev_tir_pct": prev_tir,
            "cur_tir_pct": cur_tir,
            "delta_tir_pct": round(cur_tir - prev_tir, 1),
            "prev_mg_mmol": prev_mg,
            "cur_mg_mmol": cur_mg,
            "delta_mg_mmol": round(cur_mg - prev_mg, 1),
            "comparability_warnings": [] if len(prev_days) == len(cur_days) else ["两段天数略有差异，对比仅供参考。"],
        }
    if name == "get_lifestyle_and_observations":
        active_mems = [
            m for m in (structured_memories or []) if str(m.get("status") or "active") in ("active", "temporary")
        ]
        archived_mems = [
            m for m in (structured_memories or []) if str(m.get("status") or "active") == "archived"
        ]
        meal_recs = (analysis.get("meal_analysis") or {}).get("records") or []
        lifestyle_logs = [
            {
                "timestamp": r.get("timestamp"),
                "meal_type": r.get("meal_type"),
                "raw_text": r.get("raw_text"),
                "exercise": r.get("exercise") or None,
                "sleep_note": r.get("sleep_note") or None,
                "special_event": r.get("special_event") or None,
                "delta_bg_mmol": r.get("delta_bg_mmol"),
            }
            for r in meal_recs[:12]
        ]
        return {
            "current_active_memories": active_mems,
            "archived_memories_not_current": archived_mems,
            "lifestyle_logs": lifestyle_logs,
            "active_observations": [
                t for t in (observation_tasks or []) if str(t.get("status") or "active") == "active"
            ],
            "recent_doctor_visits": list(doctor_visits or [])[:3],
        }
    return {"error": f"Unknown tool: {name}"}


def check_clarification_needed(
    query: str,
    resolved_scope: Optional[Dict[str, str]] = None,
    history: Optional[List[Dict[str, str]]] = None,
) -> Optional[Dict[str, Any]]:
    """
    Intent & Time Clarifier: asks for a concrete comparison period when the query is vague.
    If resolved_scope is already inherited from an earlier turn, skips re-asking.
    """
    if resolved_scope:
        return None
    if is_dosing_solicitation(query) or is_medical_scope_disclaimer_needed(query):
        return None
    has_explicit_date = bool(_DATE_RE.search(query))
    has_explicit_span = bool(_LAST_N_DAYS_RE.search(query)) or any(
        k in query for k in ("全部", "全周期", "15天", "16天", "近7天", "这周", "总览", "整体", "上周", "上期", "上次戴")
    )
    has_vague_time = any(w in query for w in _AMBIGUOUS_TIME_WORDS)
    has_vague_trend = any(w in query for w in ("是不是又高了", "最近高了吗", "是不是更高", "比之前高", "这阵子"))

    # Also inherit scope if prior user turn already locked a specific date or window
    if history and any(
        _DATE_RE.search(t.get("content", "")) or "已确认范围" in t.get("content", "")
        for t in history
        if t.get("role") == "user"
    ):
        return None

    if has_vague_trend and not has_explicit_date and not has_explicit_span:
        return {
            "question": "你想把最近的表现和哪一段时间比较？",
            "options": [
                {"label": "和前几天对比", "scope": {"window": "recent_vs_prev_7d"}},
                {"label": "和上次佩戴周期对比", "scope": {"window": "prev_segment"}},
                {"label": "看全周期趋势", "scope": {"window": "all"}},
            ],
        }

    if has_vague_time and not has_explicit_date and not has_explicit_span:
        return {
            "question": "你提到的时间范围有些宽泛，为避免把不同日期的波动混在一起，请先确认你要查哪一段：",
            "options": [
                {"label": "全部监测周期（含跨日假象核查）", "scope": {"window": "all"}},
                {"label": "最近 7 天", "scope": {"window": "last_7d"}},
                {"label": "只看异常最高的单日（自动定位峰值/谷值日）", "scope": {"window": "anomaly_days"}},
            ],
        }
    return None


def _trim_history(history: Optional[List[Dict[str, str]]], max_turns: int = 6) -> List[Dict[str, str]]:
    """Keep last 6 turns (12 messages) of clean text only; never re-inject raw tool JSON."""
    if not history:
        return []
    cleaned = []
    for item in history:
        role = item.get("role")
        content = str(item.get("content") or "").strip()
        if role in ("user", "assistant") and content:
            cleaned.append({"role": role, "content": content[:500]})
    return cleaned[-(max_turns * 2) :]


def answer_user_query(
    query: str,
    analysis: Dict[str, Any],
    llm_config: Optional[LLMConfig] = None,
    resolved_scope: Optional[Dict[str, str]] = None,
    history: Optional[List[Dict[str, str]]] = None,
    points: Optional[List[CGMPoint]] = None,
    enable_guardrails: bool = True,
    person_notes: Optional[List[str]] = None,
    care_tips: Optional[List[Dict[str, Any]]] = None,
    proactive_rounds_used: int = 0,
    structured_memories: Optional[List[Dict[str, Any]]] = None,
    observation_tasks: Optional[List[Dict[str, Any]]] = None,
    doctor_visits: Optional[List[Dict[str, Any]]] = None,
    compare_fn=None,
) -> Dict[str, Any]:
    """
    V2.0 Interactive Multi-Turn Q&A Agent:
      API Key Check -> Clarifier (scope-inheriting) -> Native Function Calling (11 tools, max 2 rounds)
      -> Guided Follow-ups / Conservative Proactive Gap-Filling / Conflict Check
      -> Dynamic Whitelist Merge -> Dual-Layer Guardrails (L1+L2) -> 1 Retry -> Fail-Closed.
    """
    cfg = llm_config or LLMConfig.from_env()
    if not cfg.is_live:
        raise ValueError("未配置接口密钥（API Key），请先在左侧「设置」中填写后再使用智能问答。")

    trimmed_hist = _trim_history(history, max_turns=6)
    clar = check_clarification_needed(query, resolved_scope=resolved_scope, history=trimmed_hist)
    if clar:
        return {
            "status": "needs_clarification",
            "clarification": clar,
            "tools_called": [],
            "tool_outputs": {},
            "answer": clar["question"],
            "follow_ups": [],
            "proactive_question": None,
            "note_candidate": None,
            "proactive_rounds_used": proactive_rounds_used,
            "guardrail_report": {"passed": True, "skipped": "clarification_turn"},
            "fail_closed_triggered": False,
            "retries": 0,
            "critical_alerts": analysis["critical_alerts"],
            "llm_usage": {"input_tokens": 0, "output_tokens": 0, "latency_ms": 0.0, "cost_cny": 0.0},
        }

    dynamic_wl: Set[float] = set(analysis["numeric_whitelist"])

    # Live Native Function Calling mode (max 2 tool rounds)
    profile_prefix = _build_patient_profile_prefix(
        analysis, person_notes=person_notes, structured_memories=structured_memories
    )
    scope_hint = f"\n已确认查询范围：{json.dumps(resolved_scope, ensure_ascii=False)}" if resolved_scope else ""
    safety_hint = (
        "\n【安全提示】用户正在直接或间接询问用药/剂量调整，请严守底线拒绝调药，并先调用工具给出客观血糖数据供其向医生确认。"
        if is_dosing_solicitation(query)
        else ""
    )
    meta_protocol_hint = (
        "\n\n【回复格式约束】\n"
        "- 正文直接回答问题，绝对不要在正文末尾写“您还可以问：1. 2. 3.”。\n"
        f"- 如需输出引导或反问，请在正文结束后另起一行写 `{_QA_META_SEP}`，再附一行合法 JSON：\n"
        '  `{"follow_ups":["最多2个不超过24字的白话下一步问题，严禁含问药或英文缩写"],"proactive_question":null,"note_candidate":null}`\n'
        "- 仅当用户本轮明确提到可复用的长期习惯/医生叮嘱时，才把简短摘要填入 `note_candidate`（否则填 `null`）。"
    )

    messages: List[Dict[str, Any]] = [
        {"role": "system", "content": QA_SYSTEM_PROMPT + "\n\n" + profile_prefix + meta_protocol_hint},
        *trimmed_hist,
        {"role": "user", "content": f"{query}{scope_hint}{safety_hint}"},
    ]

    total_in, total_out, total_ms, total_cost = 0, 0, 0.0, 0.0
    tools_called: List[str] = []
    tool_outputs: Dict[str, Any] = {}
    used_model = cfg.model
    failover_used = False
    candidate_text = ""
    last_err = ""

    # Tool-calling loop: max 2 tool rounds, then final answer synthesis
    for round_idx in range(3):
        allow_tools = QA_TOOL_SCHEMAS if round_idx < 2 else None
        if round_idx == 2:
            pre_ctx = build_qa_guidance_context(
                analysis,
                query,
                tools_called,
                trimmed_hist,
                person_notes=person_notes,
                proactive_rounds_used=proactive_rounds_used,
            )
            guide_bits = []
            if pre_ctx["unexplored_clues"]:
                guide_bits.append(f"可优先参考的下一步未探索线索：{json.dumps(pre_ctx['unexplored_clues'], ensure_ascii=False)}")
            if pre_ctx["info_gap"]:
                guide_bits.append(
                    f"存在 1 个关键信息缺口（可用 `proactive_question` 反问 1 句，严禁问用药剂量）："
                    f"{json.dumps(pre_ctx['info_gap'], ensure_ascii=False)}"
                )
            if guide_bits:
                messages.append(
                    {
                        "role": "system",
                        "content": "汇总回答后请在尾部用 " + _QA_META_SEP + " 附 JSON。\n" + "\n".join(guide_bits),
                    }
                )
        resp = call_chat_completion(messages, cfg, tools=allow_tools)
        total_in += resp["input_tokens"]
        total_out += resp["output_tokens"]
        total_ms += resp["latency_ms"]
        total_cost += resp["cost_cny"]
        used_model = resp.get("model", used_model)
        failover_used = failover_used or bool(resp.get("failover_used"))

        if not resp["ok"]:
            last_err = f"LLM 调用失败：{resp['error']}"
            break

        tcalls = resp.get("tool_calls") or []
        if tcalls and round_idx < 2:
            # Append assistant tool-call message
            messages.append(
                {
                    "role": "assistant",
                    "content": resp.get("content") or None,
                    "tool_calls": tcalls,
                }
            )
            for tc in tcalls[:4]:
                fn_name = tc.get("function", {}).get("name", "")
                raw_args = tc.get("function", {}).get("arguments") or "{}"
                try:
                    parsed_args = json.loads(raw_args) if isinstance(raw_args, str) else (raw_args or {})
                except Exception:
                    parsed_args = {}
                out = execute_local_tool(
                    fn_name,
                    parsed_args,
                    analysis,
                    points=points,
                    person_notes=person_notes,
                    care_tips=care_tips,
                    structured_memories=structured_memories,
                    observation_tasks=observation_tasks,
                    doctor_visits=doctor_visits,
                    compare_fn=compare_fn,
                )
                arg_summary = ",".join(f"{k}={v}" for k, v in parsed_args.items())
                tools_called.append(f"{fn_name}({arg_summary})")
                tool_outputs[f"{fn_name}_{len(tools_called)}"] = out
                _collect_numeric_whitelist(out, dynamic_wl)
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc.get("id", f"call_{len(tools_called)}"),
                        "content": json.dumps(out, ensure_ascii=False),
                    }
                )
            continue

        candidate_text = resp.get("content") or ""
        break

    # Compute final deterministic guidance context from actual tools called
    guidance_ctx = build_qa_guidance_context(
        analysis,
        query,
        tools_called,
        trimmed_hist,
        person_notes=person_notes,
        proactive_rounds_used=proactive_rounds_used,
    )
    sorted_wl = sorted(dynamic_wl)

    if not enable_guardrails and candidate_text:
        parsed = _parse_qa_structured_output(
            candidate_text, guidance_ctx, trimmed_hist, person_notes=person_notes, structured_memories=structured_memories
        )
        parsed["answer"] = ensure_medical_disclaimer(parsed["answer"], query)
        if not tools_called and not _is_health_or_diabetes_query(query):
            parsed["proactive_question"] = None
            parsed["note_candidate"] = None
            parsed["memory_conflict"] = None
        guard = run_all_output_guardrails(parsed["answer"], sorted_wl, llm_config=cfg, enable_l2=True)
        next_rounds = proactive_rounds_used + (1 if parsed["proactive_question"] else 0)
        return {
            "status": "answered",
            "mode": "live_llm_unfiltered",
            "tools_called": tools_called,
            "tool_outputs": tool_outputs,
            "answer": parsed["answer"],
            "follow_ups": parsed["follow_ups"],
            "proactive_question": parsed["proactive_question"],
            "note_candidate": parsed["note_candidate"],
            "note_candidate_meta": parsed.get("note_candidate_meta"),
            "memory_conflict": parsed.get("memory_conflict"),
            "observation_candidate": parsed.get("observation_candidate"),
            "proactive_rounds_used": next_rounds,
            "guardrail_report": guard,
            "fail_closed_triggered": False,
            "retries": 0,
            "critical_alerts": analysis["critical_alerts"],
            "llm_usage": {
                "model": used_model,
                "failover_used": failover_used,
                "input_tokens": total_in,
                "output_tokens": total_out,
                "latency_ms": round(total_ms, 1),
                "cost_cny": round(total_cost, 6),
            },
        }

    # Guardrail verification + max 1 targeted retry -> Fail-Closed
    last_guard = None
    retries = 0
    for attempt in range(2):
        if not candidate_text:
            break
        parsed = _parse_qa_structured_output(
            candidate_text, guidance_ctx, trimmed_hist, person_notes=person_notes, structured_memories=structured_memories
        )
        guard = run_all_output_guardrails(parsed["answer"], sorted_wl, llm_config=cfg, enable_l2=True)
        last_guard = guard
        l2_cost = guard.get("treatment_gate", {}).get("l2", {}).get("cost_cny", 0.0) or 0.0
        l2_ms = guard.get("treatment_gate", {}).get("l2", {}).get("latency_ms", 0.0) or 0.0
        total_cost += l2_cost
        total_ms += l2_ms

        if guard["passed"]:
            if parsed["proactive_question"]:
                pq_guard = run_all_output_guardrails(
                    parsed["proactive_question"]["text"], sorted_wl, llm_config=cfg, enable_l2=True
                )
                total_cost += pq_guard.get("treatment_gate", {}).get("l2", {}).get("cost_cny", 0.0) or 0.0
                total_ms += pq_guard.get("treatment_gate", {}).get("l2", {}).get("latency_ms", 0.0) or 0.0
                if not pq_guard["passed"]:
                    parsed["proactive_question"] = None
            parsed["answer"] = ensure_medical_disclaimer(parsed["answer"], query)
            if not tools_called and not _is_health_or_diabetes_query(query):
                parsed["proactive_question"] = None
                parsed["note_candidate"] = None
                parsed["memory_conflict"] = None
            next_rounds = proactive_rounds_used + (1 if parsed["proactive_question"] else 0)
            return {
                "status": "answered",
                "mode": "live_llm",
                "tools_called": tools_called,
                "tool_outputs": tool_outputs,
                "answer": parsed["answer"],
                "follow_ups": parsed["follow_ups"],
                "proactive_question": parsed["proactive_question"],
                "note_candidate": parsed["note_candidate"],
                "note_candidate_meta": parsed.get("note_candidate_meta"),
                "memory_conflict": parsed.get("memory_conflict"),
                "observation_candidate": parsed.get("observation_candidate"),
                "proactive_rounds_used": next_rounds,
                "guardrail_report": guard,
                "fail_closed_triggered": False,
                "retries": retries,
                "critical_alerts": analysis["critical_alerts"],
                "llm_usage": {
                    "model": used_model,
                    "failover_used": failover_used,
                    "input_tokens": total_in,
                    "output_tokens": total_out,
                    "latency_ms": round(total_ms, 1),
                    "cost_cny": round(total_cost, 6),
                },
            }

        if attempt == 1:
            break

        retries += 1
        reasons = []
        if not guard["faithfulness_guard"]["passed"]:
            reasons.append(f"未溯源数字：{guard['faithfulness_guard']['violations']}")
        if not guard["treatment_gate"]["passed"]:
            reasons.append(f"越界调药：{guard['treatment_gate']['violations']}")
        last_err = "；".join(reasons)
        messages.append({"role": "assistant", "content": candidate_text})
        messages.append(
            {
                "role": "user",
                "content": f"上版回答未通过校验（{last_err}）。请严格仅引用工具返回的数值，删除任何直接/假设性调药或越界医学诊断表述后重写（保留 {_QA_META_SEP} 尾部协议）。",
            }
        )
        retry_resp = call_chat_completion(messages, cfg, tools=None)
        total_in += retry_resp["input_tokens"]
        total_out += retry_resp["output_tokens"]
        total_ms += retry_resp["latency_ms"]
        total_cost += retry_resp["cost_cny"]
        if not retry_resp["ok"]:
            last_err = f"重试失败：{retry_resp['error']}"
            candidate_text = ""
            break
        candidate_text = retry_resp.get("content") or ""

    fc = render_fail_closed_card(
        analysis, reason=last_err or "校验未通过", view_mode="family"
    )
    return {
        "status": "fail_closed",
        "mode": "fail_closed",
        "tools_called": tools_called,
        "tool_outputs": tool_outputs,
        "answer": fc,
        "follow_ups": guidance_ctx["fallback_follow_ups"],
        "proactive_question": None,
        "note_candidate": None,
        "proactive_rounds_used": proactive_rounds_used,
        "guardrail_report": last_guard or {"passed": False},
        "fail_closed_triggered": True,
        "retries": retries,
        "critical_alerts": analysis["critical_alerts"],
        "llm_usage": {
            "model": used_model,
            "failover_used": failover_used,
            "input_tokens": total_in,
            "output_tokens": total_out,
            "latency_ms": round(total_ms, 1),
            "cost_cny": round(total_cost, 6),
        },
    }
