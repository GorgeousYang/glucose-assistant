import json
import os
import re
import uuid
from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional

from glycobridge.agent.llm_client import LLMConfig, call_chat_completion
from glycobridge.engine.qc import detect_wear_segments, segment_hours_since_insertion
from glycobridge.schemas import CGMPoint

# Lexicon for zero-cost local structured extraction (no fake exact grams)
_REFINED_CARB_KW = (
    "米饭", "白米", "稀饭", "白粥", "粥", "面条", "拉面", "拌面", "炒面", "热干面",
    "牛肉面", "馒头", "包子", "饺子", "馄饨", "烧饼", "油条", "煎饼", "米粉", "米线",
    "河粉", "凉皮", "粉丝", "炒饭", "吐司", "白面包", "年糕", "汤圆", "意面",
)
_WHOLE_GRAIN_KW = ("杂粮", "糙米", "燕麦", "全麦", "玉米", "红薯", "紫薯", "荞麦", "藜麦", "黑米", "窝头", "豆饭")
_HIGH_SUGAR_FAT_KW = (
    "红烧肉", "糖醋", "可乐", "奶茶", "蛋糕", "甜点", "点心", "饼干", "冰淇淋", "油炸",
    "炸鸡", "烧烤", "火锅", "夜宵", "宵夜", "瓜子", "花生", "啤酒", "白酒", "果汁",
    "葡萄", "荔枝", "西瓜", "芒果", "提拉米苏", "水果捞", "油条", "甜豆浆",
)
_PROTEIN_VEG_KW = (
    "鸡蛋", "水煮蛋", "煎蛋", "卤蛋", "牛奶", "豆浆", "豆腐", "鱼", "虾", "鸡胸",
    "鸡丝", "牛肉", "瘦肉", "排骨", "青菜", "西兰花", "黄瓜", "番茄", "西红柿", "菠菜",
    "生菜", "芹菜", "木耳", "菌菇", "沙拉", "酸奶", "核桃", "坚果", "黑咖啡", "美式",
)
_NEGATED_FOOD_SPAN_RE = re.compile(
    r"(?:一点主食没碰|没怎么吃主食|(?:没|没有|不|未|少)(?:吃|喝|放|加|碰|要)[^，,。；;]{1,10})"
)
_EXERCISE_RE = re.compile(
    r"((?:饭后|餐后|晚饭后|午饭后|早饭后)?(?:出去|出门)?(?:散步|快走|步行|慢跑|跑步|走了|爬山|骑车|游泳|锻炼|打球)(?:了)?(?:\d+|[一二两三四五六七八九十半]+)?(?:分钟|小时|个半小时|公里)?)"
)
_SLEEP_RE = re.compile(r"(失眠|熬夜|睡得不好|没睡好|睡得挺好|睡眠不足|早醒|昨晚没睡)")
_SPECIAL_EVENT_KW = ("聚餐", "应酬", "请客", "感冒", "发烧", "出差", "生病", "喝酒", "喝酒了", "加班")

MEAL_EXTRACT_PROMPT = """你是中文饮食与生活记录特征抽取器。请从用户输入的自由文本中抽取结构化标签，绝不编造未提及的字段或精确克数。
只返回合法 JSON 对象，字段如下：
{
  "meal_type": "早餐" | "午餐" | "晚餐" | "加餐/夜宵",
  "food_tags": ["菜品1", "菜品2"],
  "staple_category": "精制米面" | "杂粮/低GI" | "高油糖/甜饮" | "蛋白蔬菜为主" | "混合常规餐",
  "carb_tier": "低" | "中" | "高",
  "exercise": "文本中明确提到的运动，未提及则填 null",
  "sleep_note": "文本中明确提到的睡眠情况，未提及则填 null",
  "special_event": "文本中明确提到的特殊情况（聚餐/出差/生病等），未提及则填 null"
}"""


def _infer_meal_type_from_time(dt: datetime, raw_text: str) -> str:
    if any(k in raw_text for k in ("早饭", "早餐", "早上")):
        return "早餐"
    if any(k in raw_text for k in ("午饭", "午餐", "中午")):
        return "午餐"
    if any(k in raw_text for k in ("晚饭", "晚餐", "晚上")):
        return "晚餐"
    if any(k in raw_text for k in ("夜宵", "宵夜", "加餐", "零食", "下午茶")):
        return "加餐/夜宵"
    h = dt.hour
    if 5 <= h < 10:
        return "早餐"
    if 10 <= h < 15:
        return "午餐"
    if 17 <= h < 21:
        return "晚餐"
    return "加餐/夜宵"


def _scrub_negated_food_spans(text: str) -> str:
    """Remove negated food/drink clauses before lexicon matching while preserving replacements like '改喝无糖...'."""
    def _repl(m: re.Match) -> str:
        seg = m.group(0)
        for pivot in ("改成", "换成了", "换成", "改喝", "改吃"):
            if pivot in seg:
                return seg.split(pivot, 1)[1]
        return " "

    cleaned = _NEGATED_FOOD_SPAN_RE.sub(_repl, text)
    # Remove remaining "无糖豆浆" / "不加糖" negations against sweet words
    cleaned = cleaned.replace("无糖豆浆", "豆浆").replace("无糖酸奶", "酸奶").replace("无糖", "").replace("不加脆饼", "")
    return cleaned


def _extract_lifestyle_fields(text: str) -> Dict[str, Optional[str]]:
    """Extract only explicitly mentioned lifestyle fields; return None when absent (zero fabrication)."""
    ex_m = _EXERCISE_RE.search(text)
    exercise = ex_m.group(1).strip() if ex_m else None
    sl_m = _SLEEP_RE.search(text)
    sleep_note = sl_m.group(1).strip() if sl_m else None
    sp_hits = [k.rstrip("了") for k in _SPECIAL_EVENT_KW if k in text]
    special_event = "、".join(dict.fromkeys(sp_hits)) if sp_hits else None
    return {
        "exercise": exercise,
        "sleep_note": sleep_note,
        "special_event": special_event,
    }


def extract_meal_structure(
    raw_text: str, timestamp: datetime, llm_config: Optional[LLMConfig] = None
) -> Dict[str, Any]:
    """
    Free-text meal + lifestyle note -> structured tags (never fabricates exact grams or unmentioned fields).
    """
    text = (raw_text or "").strip()
    local_life = _extract_lifestyle_fields(text)
    if llm_config and llm_config.is_live:
        resp = call_chat_completion(
            [
                {"role": "system", "content": MEAL_EXTRACT_PROMPT},
                {"role": "user", "content": f"记录时间：{timestamp.strftime('%H:%M')}\n描述：{text}"},
            ],
            llm_config,
        )
        if resp["ok"]:
            m = re.search(r"\{.*\}", resp["content"], re.S)
            if m:
                try:
                    parsed = json.loads(m.group(0))
                    if isinstance(parsed, dict) and parsed.get("staple_category"):
                        return {
                            "meal_type": parsed.get("meal_type") or _infer_meal_type_from_time(timestamp, text),
                            "food_tags": parsed.get("food_tags") or [text],
                            "staple_category": parsed.get("staple_category"),
                            "carb_tier": parsed.get("carb_tier") or "中",
                            "exercise": parsed.get("exercise") or local_life["exercise"],
                            "sleep_note": parsed.get("sleep_note") or local_life["sleep_note"],
                            "special_event": parsed.get("special_event") or local_life["special_event"],
                            "extractor": f"live_llm:{llm_config.model}",
                        }
                except Exception:
                    pass

    # Deterministic local lexicon extraction with negation scrubbing
    pos_text = _scrub_negated_food_spans(text)
    found_refined = [k for k in _REFINED_CARB_KW if k in pos_text]
    found_whole = [k for k in _WHOLE_GRAIN_KW if k in pos_text]
    found_high = [k for k in _HIGH_SUGAR_FAT_KW if k in pos_text]
    found_pv = [k for k in _PROTEIN_VEG_KW if k in pos_text]
    tags = list(dict.fromkeys(found_refined + found_whole + found_high + found_pv))
    if not tags:
        # Fallback split by punctuation
        tokens = [t.strip() for t in re.split(r"[，,、+和与\s]+", pos_text) if t.strip()]
        tags = tokens[:5] if tokens else [text[:20]]

    if found_high and (found_refined or len(found_high) >= 2 or any(k in pos_text for k in ("奶茶", "蛋糕", "冰淇淋", "甜豆浆", "水果捞", "油条", "可乐", "啤酒"))):
        staple_cat = "高油糖/甜饮"
        carb_tier = "高"
    elif found_whole:
        staple_cat = "杂粮/低GI"
        carb_tier = "中" if found_refined else "低"
    elif found_refined and found_pv and len(found_pv) >= 2 and not any(k in pos_text for k in ("粥", "面条", "热干面", "河粉", "米粉", "炒饭")):
        staple_cat = "混合常规餐"
        carb_tier = "中"
    elif found_refined:
        staple_cat = "精制米面"
        carb_tier = "高" if any(k in pos_text for k in ("两碗", "两大碗", "粥", "面条", "热干面", "河粉", "炒饭", "大份")) else "中"
    elif found_pv and not found_refined:
        staple_cat = "蛋白蔬菜为主"
        carb_tier = "低"
    else:
        staple_cat = "混合常规餐"
        carb_tier = "中"

    return {
        "meal_type": _infer_meal_type_from_time(timestamp, text),
        "food_tags": tags[:6],
        "staple_category": staple_cat,
        "carb_tier": carb_tier,
        "exercise": local_life["exercise"],
        "sleep_note": local_life["sleep_note"],
        "special_event": local_life["special_event"],
        "extractor": "deterministic_lexicon",
    }


def _meals_store_path(data_dir: str, dataset_id: str) -> str:
    safe_id = re.sub(r"[^a-zA-Z0-9_\-]", "_", dataset_id)
    return os.path.join(data_dir, f"meals_{safe_id}.json")


def load_saved_meals(data_dir: str, dataset_id: str) -> List[Dict[str, Any]]:
    path = _meals_store_path(data_dir, dataset_id)
    if not os.path.exists(path):
        return []
    try:
        with open(path, "r", encoding="utf-8") as f:
            items = json.load(f)
            return items if isinstance(items, list) else []
    except Exception:
        return []


def save_meals(data_dir: str, dataset_id: str, meals: List[Dict[str, Any]]) -> None:
    os.makedirs(data_dir, exist_ok=True)
    path = _meals_store_path(data_dir, dataset_id)
    meals_sorted = sorted(meals, key=lambda x: x.get("timestamp", ""))
    with open(path, "w", encoding="utf-8") as f:
        json.dump(meals_sorted, f, ensure_ascii=False, indent=2)


def add_meal_record(
    data_dir: str,
    dataset_id: str,
    timestamp_str: str,
    raw_text: str,
    llm_config: Optional[LLMConfig] = None,
) -> Dict[str, Any]:
    dt = None
    for fmt in ("%Y-%m-%d %H:%M", "%Y-%m-%dT%H:%M", "%Y-%m-%d %H:%M:%S", "%Y/%m/%d %H:%M"):
        try:
            dt = datetime.strptime(timestamp_str.strip(), fmt)
            break
        except ValueError:
            pass
    if dt is None:
        raise ValueError(f"无法解析进餐时间：{timestamp_str}（请使用 YYYY-MM-DD HH:MM）")

    struct = extract_meal_structure(raw_text, dt, llm_config=llm_config)
    rec = {
        "meal_id": uuid.uuid4().hex[:8],
        "timestamp": dt.strftime("%Y-%m-%d %H:%M"),
        "raw_text": raw_text.strip(),
        "meal_type": struct["meal_type"],
        "food_tags": struct["food_tags"],
        "staple_category": struct["staple_category"],
        "carb_tier": struct["carb_tier"],
        "extractor": struct["extractor"],
        "source": "manual_5s",
    }
    meals = load_saved_meals(data_dir, dataset_id)
    meals.append(rec)
    save_meals(data_dir, dataset_id, meals)
    return rec


def delete_meal_record(data_dir: str, dataset_id: str, meal_id: str) -> bool:
    meals = load_saved_meals(data_dir, dataset_id)
    new_meals = [m for m in meals if m.get("meal_id") != meal_id]
    if len(new_meals) == len(meals):
        return False
    save_meals(data_dir, dataset_id, new_meals)
    return True


def extract_embedded_meals_from_points(points: List[CGMPoint]) -> List[Dict[str, Any]]:
    """Also pull any meal notes embedded in raw CGM files (e.g., ShanghaiT2DM '饮食:...')."""
    embedded = []
    for p in points:
        if not p.note:
            continue
        if p.note.startswith("饮食:") or any(k in p.note for k in ("早餐", "午餐", "晚餐", "早饭", "午饭", "晚饭")):
            raw = p.note.replace("饮食:", "").strip()
            if not raw:
                continue
            struct = extract_meal_structure(raw, p.timestamp)
            embedded.append(
                {
                    "meal_id": f"emb_{p.timestamp.strftime('%m%d%H%M')}",
                    "timestamp": p.timestamp.strftime("%Y-%m-%d %H:%M"),
                    "raw_text": raw,
                    "meal_type": struct["meal_type"],
                    "food_tags": struct["food_tags"],
                    "staple_category": struct["staple_category"],
                    "carb_tier": struct["carb_tier"],
                    "extractor": struct["extractor"],
                    "source": "embedded_cgm_note",
                }
            )
    return embedded


def _compute_positive_iauc(pts: List[CGMPoint], baseline: float) -> float:
    """Trapezoidal positive incremental Area Under Curve (mmol/L * min) above baseline."""
    if len(pts) < 2:
        return 0.0
    area = 0.0
    for i in range(1, len(pts)):
        dt_min = (pts[i].timestamp - pts[i - 1].timestamp).total_seconds() / 60.0
        if dt_min <= 0 or dt_min > 30:
            continue
        y1 = max(0.0, pts[i - 1].glucose_mmol - baseline)
        y2 = max(0.0, pts[i].glucose_mmol - baseline)
        area += 0.5 * (y1 + y2) * dt_min
    return round(area, 1)


def analyze_meals_against_cgm(
    points: List[CGMPoint],
    saved_meals: List[Dict[str, Any]],
    sampling_interval_min: float,
) -> Dict[str, Any]:
    """
    Deterministic postprandial 2-hour window alignment + N-of-1 personal category aggregation.
    """
    embedded = extract_embedded_meals_from_points(points)
    all_meals = sorted(saved_meals + embedded, key=lambda x: x["timestamp"])

    if not points or not all_meals:
        return {
            "total_meals": 0,
            "aligned_meals": 0,
            "records": [],
            "n_of_1_by_category": [],
            "n_of_1_by_meal_type": [],
            "top_spikers": [],
        }

    t0 = points[0].timestamp
    t_end = points[-1].timestamp
    segments = detect_wear_segments(points)
    records = []

    for m in all_meals:
        try:
            mt = datetime.strptime(m["timestamp"], "%Y-%m-%d %H:%M")
        except ValueError:
            continue

        in_range = (t0 - timedelta(minutes=15)) <= mt <= t_end
        _, hrs_since_insert = segment_hours_since_insertion(mt, segments, points)
        in_first_24h = 0.0 <= hrs_since_insert <= 24.0

        # Pre-meal baseline: points in [mt - 15min, mt + 3min]
        pre_pts = [
            p for p in points
            if -15.0 <= (p.timestamp - mt).total_seconds() / 60.0 <= max(3.0, sampling_interval_min)
        ]
        # Postprandial 2-hour window: [mt, mt + 120min] (plus track 3h delayed peak up to 180min)
        post_2h = [
            p for p in points
            if 0.0 <= (p.timestamp - mt).total_seconds() / 60.0 <= 120.0
        ]
        post_3h = [
            p for p in points
            if 0.0 <= (p.timestamp - mt).total_seconds() / 60.0 <= 180.0
        ]

        if not in_range or not pre_pts or len(post_2h) < 2:
            records.append(
                {
                    **m,
                    "aligned": False,
                    "in_first_24h": in_first_24h,
                    "baseline_mmol": None,
                    "peak_2h_mmol": None,
                    "peak_3h_mmol": None,
                    "delta_bg_mmol": None,
                    "bg_2h_mmol": None,
                    "time_to_peak_min": None,
                    "iauc_2h": None,
                    "impact_tier": "无法对齐",
                    "note_qc": "进餐时间超出当前 CGM 监测范围或餐后 2 小时数据不足",
                }
            )
            continue

        baseline = round(sum(p.glucose_mmol for p in pre_pts) / len(pre_pts), 2)
        peak_2h_pt = max(post_2h, key=lambda p: p.glucose_mmol)
        peak_3h_pt = max(post_3h, key=lambda p: p.glucose_mmol) if post_3h else peak_2h_pt
        peak_val = peak_2h_pt.glucose_mmol
        delta_bg = round(peak_val - baseline, 2)
        bg_2h = post_2h[-1].glucose_mmol
        ttp_min = round((peak_2h_pt.timestamp - mt).total_seconds() / 60.0)
        iauc_2h = _compute_positive_iauc(post_2h, baseline)

        # Empirical 3-tier measured glycemic impact (LibreAssist framing)
        if delta_bg >= 3.5 or peak_val > 10.0:
            impact_tier = "重度升糖"
        elif delta_bg >= 2.0 or peak_val > 7.8:
            impact_tier = "中度升糖"
        else:
            impact_tier = "轻度平稳"

        delayed_note = ""
        if peak_3h_pt.glucose_mmol > peak_val + 0.5:
            delayed_min = round((peak_3h_pt.timestamp - mt).total_seconds() / 60.0)
            delayed_note = f"存在延迟升糖（{delayed_min} 分钟达 {peak_3h_pt.glucose_mmol:.1f} mmol/L）"
        elif in_first_24h:
            delayed_note = "位于佩戴首 24h 磨合期，不纳入 N-of-1 均值"

        records.append(
            {
                **m,
                "aligned": True,
                "in_first_24h": in_first_24h,
                "baseline_mmol": round(baseline, 1),
                "peak_2h_mmol": round(peak_val, 1),
                "peak_3h_mmol": round(peak_3h_pt.glucose_mmol, 1),
                "delta_bg_mmol": round(delta_bg, 1),
                "bg_2h_mmol": round(bg_2h, 1),
                "time_to_peak_min": ttp_min,
                "iauc_2h": iauc_2h,
                "impact_tier": impact_tier,
                "note_qc": delayed_note or "稳态有效对齐",
            }
        )

    aligned_steady = [r for r in records if r["aligned"] and not r["in_first_24h"]]
    aligned_all = [r for r in records if r["aligned"]]

    def _aggregate_group(items: List[Dict[str, Any]], key_field: str) -> List[Dict[str, Any]]:
        buckets: Dict[str, List[Dict[str, Any]]] = {}
        for it in items:
            buckets.setdefault(it[key_field], []).append(it)
        rows = []
        for k, grp in buckets.items():
            cnt = len(grp)
            rows.append(
                {
                    "group": k,
                    "count": cnt,
                    "mean_delta_bg": round(sum(x["delta_bg_mmol"] for x in grp) / cnt, 1),
                    "mean_peak_2h": round(sum(x["peak_2h_mmol"] for x in grp) / cnt, 1),
                    "mean_iauc_2h": round(sum(x["iauc_2h"] for x in grp) / cnt, 1),
                    "heavy_spike_count": sum(1 for x in grp if x["impact_tier"] == "重度升糖"),
                    "sample_note": "样本充足" if cnt >= 2 else "仅 1 次记录（待继续积累）",
                }
            )
        rows.sort(key=lambda x: x["mean_delta_bg"], reverse=True)
        return rows

    by_category = _aggregate_group(aligned_steady or aligned_all, "staple_category")
    by_meal_type = _aggregate_group(aligned_steady or aligned_all, "meal_type")
    top_spikers = sorted(aligned_all, key=lambda x: x["delta_bg_mmol"], reverse=True)[:3]

    return {
        "total_meals": len(records),
        "aligned_meals": len(aligned_all),
        "steady_aligned_meals": len(aligned_steady),
        "records": records,
        "n_of_1_by_category": by_category,
        "n_of_1_by_meal_type": by_meal_type,
        "top_spikers": [
            {
                "timestamp": x["timestamp"],
                "raw_text": x["raw_text"],
                "staple_category": x["staple_category"],
                "delta_bg_mmol": x["delta_bg_mmol"],
                "peak_2h_mmol": x["peak_2h_mmol"],
                "impact_tier": x["impact_tier"],
            }
            for x in top_spikers
        ],
    }
