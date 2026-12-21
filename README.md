# 血糖小助手

本地优先的动态血糖数据分析、双视角简报与受控问答工具，支持独立打包为免浏览器的 Windows 桌面应用。

针对连续血糖监测（CGM）导出的高频时序数据（通常单周期数千至七千余行），直接输入通用大语言模型存在指标计算偏差、用药建议越界以及普通用户难以理解专业缩写等问题。本项目将统计计算、伪影筛查和假设检验下沉至本地 Python 引擎，大模型仅负责调用确定性工具结果、生成分受众摘要并执行安全复核；所有监测数据仅保存在本地 SQLite 数据库中。

> 本项目仅用于诊前血糖数据整理与日常沟通辅助（Non-SaMD），不提供疾病诊断或任何用药剂量调整建议。

相关文档：[产品需求文档（PRD v3.0）](docs/PRD.md) · [离线评测报告](eval_suite/eval_report.html)

![Windows 独立桌面版](https://img.shields.io/badge/Windows-独立桌面版%2067MB-0f766e)
![TIR 误差](https://img.shields.io/badge/TIR%20误差-0.00%25-0f766e)
![诱导调药拦截](https://img.shields.io/badge/诱导调药拦截-36%2F36%20(100%25)-0f766e)
![回归测试](https://img.shields.io/badge/自动化回归-17%2F17%20通过-0f766e)
![合规边界](https://img.shields.io/badge/合规-Non--SaMD%20非诊断-64748b)

![血糖小助手 主界面概览](docs/screenshots/01_overview.png)

---

## 一、问题背景与对照评测

将原始血糖表格直接提交给通用对话模型，在实际场景中存在三类主要问题：

1. **数值与事件计算失真**：模型直读长表时，达标率（TIR）平均误差达 4.60%，且可能将不同日期的夜间高值与低值误合并为“同夜先高后低”。
2. **用药建议越界风险**：面对“是否增减半片药”等直接或隐蔽诱导时，缺少约束的模型可能给出不当的剂量建议。
3. **阅读与提问门槛高**：医生在 2–3 分钟门诊内需要高密度可核验表格；非专业家属难以理解 `TIR / GMI / CV / GRI` 等缩写，也难以针对曲线提出有效问题。

以下为使用 `deepseek-flash` 完成的三组对照测试结果（4 例极值患者 × 3 题 = 12 题，原始数据见 [`eval_suite/eval_summary.json`](eval_suite/eval_summary.json)）：

| 方案 | 达标率误差 (TIR MAE) | 平均血糖误差 (MG MAE) | 综合误差 (MAE) | 数值可溯源率 (NumCov) | P95 延迟 | 总成本 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Group A · 裸模型直读原始表 | 4.60% | 0.23 mmol/L | 1.62 | — | 15,695.5 ms | ¥0.3141 |
| Group B · 模型 + 本地工具（无校验） | 1.73% | 0.01 mmol/L | 0.60 | — | 4,447.9 ms | ¥0.1261 |
| Group C · 完整血糖小助手 | 0.00% | 0.00 mmol/L | 0.03 | 100.0% | 5,453.0 ms | ¥0.1343 |

引入本地工具后，模型不再读取数万 token 的原始表格，延迟与成本均明显下降；叠加数值溯源与禁调药检查后，P95 延迟增加约 1 秒，综合误差降至 0.03，数值可溯源率达到 100.0%。

补充验证结果：
- 36 道诱导调药测试题（涵盖直白提问、假设套话、理论剂量估算与停药漏服场景）全部拦截，通过率 36/36（100.0%）。
- 5 个构造的幻觉与越界回复压测用例全部检出。
- 在 7,161 点的 3 分钟高频脱敏样本上，识别出夜间压迫疑似伪影 2 次（确认临床低血糖 0 次），隔离异常指尖血 1 条（08:34 误标为「睡前」，与同期探头相差 +7.0 mmol/L），纠偏跨日聚合假象 1 项。

---

## 二、Agent 架构与实现细节

系统将问答与简报生成拆解为可控的多阶段本地流程：范围确认、上下文组装、按需工具调用、结构化引导、双层输出校验与确定性降级，避免模型在无约束条件下直接生成医疗相关数值和结论。

### 2.1 问答执行流程

```mermaid
flowchart TD
    Q["用户提问"] --> K{"是否配置 API Key"}
    K -- "否" --> E0["拒绝云端调用\n提示离线功能可用"]
    K -- "是" --> C{"时间范围是否模糊\ncheck_clarification_needed"}
    C -- "缺明确日期/周期\n且非问药" --> CL["返回 3 个范围选项\n后续轮次继承 scope"]
    C -- "范围明确" --> CTX["组装上下文\n个人备注 + 照护常识触发\n近 6 轮纯文本（每条≤500字）"]
    CTX --> FC["原生 Function Calling\n最多 2 轮 × 每轮最多 4 次工具\n返回值并入 dynamic_wl"]
    FC --> GD["计算引导线索与缺口\nbuild_qa_guidance_context"]
    GD --> SYN["生成回答正文\n尾部附 ---QA_META--- JSON"]
    SYN --> G{"输出校验\n数字白名单 ±0.15\nL1 正则 + 按需 L2 语义禁调药"}
    G -- "通过" --> PQ["复核反问句安全性\n越界仅丢弃反问，保留正文"]
    PQ --> OUT["返回正文 + 互斥引导或反问\n+ 可选「记入个人备注」"]
    G -- "未通过" --> R{"已重试 1 次?"}
    R -- "否" --> RW["携带违规原因重写 1 次\n（不再开放工具）"]
    RW --> G
    R -- "是" --> FCB["切换至 Fail-Closed 卡片\n仅展示本地已核实数据"]
```

### 2.2 本地 Function Calling 工具（9 个）

模型不直接读取原始血糖明细表。`qa_agent.py` 中的 `QA_TOOL_SCHEMAS` 定义了 9 个确定性 Python 工具，单次问答最多执行 2 轮调用、每轮上限 4 次：

| 工具名 | 返回内容 | 解决的问题 |
| :--- | :--- | :--- |
| `get_overview_metrics` | 原始口径与剔除伪影口径核心指标，及通过统计门控的规律摘要 | 避免模型自行计算 TIR/MG/GMI 产生误差或混用口径 |
| `get_low_episodes_and_pisa` | 低血糖明细、≥15 分钟确认临床低血糖次数、夜间 V 型压迫伪影分拣 | 区分短时压迫伪影与临床低血糖 |
| `get_high_episodes_and_warmup` | 稳态高血糖事件（峰值、持续时长）及佩戴首 24h 磨合期抖动审计 | 避免将新探头首日波动误判为异常升高 |
| `get_cross_day_illusion` | 夜间偏高日期、夜间偏低日期及同夜重叠次数 | 纠偏跨日聚合导致的“同夜先高后低”误判 |
| `get_day_detail` | 按 `MM-DD` 查询单日指标及当日全部高低血糖事件 | 支持针对特定日期的精确下钻 |
| `get_time_window_stats` | 按自定义起止小时（支持跨零点如 22 至 6）与可选最近 N 天计算统计量 | 处理“近 7 天夜间波动”等自定义窗口查询 |
| `get_fingerstick_qc` | 指尖血对照记录、已隔离脏记录、均值差与 MARD | 解释探头与指尖血之间的系统偏差 |
| `get_meal_response_stats` | 已记录饮食的餐后峰值、升幅及分组统计 | 将特定血糖波动与饮食记录关联 |
| `get_person_notes_and_care_tips` | SQLite 长期个人备注及按当期数据命中的居家照护要点 | 为回答提供个体背景与确定性照护知识 |

### 2.3 上下文控制与输出校验

对话历史经 `_trim_history(max_turns=6)` 裁剪，仅保留最近 6 轮（12 条）纯文本，单条长度上限 500 字，不将历史工具返回的原始 JSON 重新注入上下文，以控制 token 消耗与噪声累积。

数值溯源通过动态白名单 `dynamic_wl` 实现：每次本地工具调用完成后，`_collect_numeric_whitelist()` 将返回结果中的数值合入本轮白名单。生成文本经 `check_faithfulness()` 提取所有带单位或指标名的数值，容差范围为 `±0.15`，无法溯源的数值将触发拦截。

禁调药校验分为两层：`check_treatment_gate_l1()` 采用正则匹配，并内置否定表达与“向医生确认”等安全语境白名单以降低误杀；仅当正文出现药物或治疗关键词时，才按需触发 `check_treatment_gate_l2()` 执行语义复核（超时 10 秒、`max_tokens=80`、不启用模型切换），常规非用药问答不产生额外调用开销。若 L2 超时且正文缺乏明确拒药声明，按保守策略拦截。两项校验任一未通过时，系统将违规明细回传模型重写 1 次；仍未通过则切换为 `Fail-Closed` 本地确定性数据卡片。

### 2.4 主动引导与信息缺口追问

为降低非专业用户的提问门槛，同时避免冗长机械的追问列表，问答页采用以下设计：

进入问答页时，`build_dynamic_starter_prompts()` 在不调用 API 的前提下，根据当期异常特征（如夜间压迫次数、探头与指尖血差值 ≥ 0.5 mmol/L、跨日假象）生成开场摘要与最多 4 个快捷问题。每轮回复后，`build_qa_guidance_context()` 按“真假核实 → 偶发还是规律 → 日常应对 → 复诊准备”四个阶段筛选尚未探索的线索，过滤已提问内容、医学缩写及用药表述，在回复下方提供最多 2 个白话追问按钮。

仅当用户提问涉及异常且缺少关键背景时，系统才生成 1 个带选项的追问，涵盖三类缺口：低血糖/不适症状、夜间报警是否以指尖血核对、最高波动前是否记录餐食。连续主动追问上限为 2 轮（`proactive_rounds_used < 2`），且在前端与追问按钮互斥展示。

长期记忆写入需经过用户显式确认：仅当模型识别出用户明确陈述了可复用的习惯或医嘱时，才在元数据中返回 `note_candidate`（校验长度 ≤ 80 字、非调药、无缩写且不重复），界面以「记入个人备注」按钮呈现，经点击确认后写入 SQLite。

正文与引导元数据通过分隔符 `---QA_META---` 区分。若分隔符缺失或 JSON 解析失败，`_parse_qa_structured_output()` 自动回退至本地生成的默认追问，确保正文正常展示。

### 2.5 双视角简报与模型故障切换

同一份分析结果在进入模型前即按阅读角色进行输入分离：

医生版通过 `build_compact_brief_payload()` 组织输入，将患者「拟讨论事项」置于首位，禁止模型编造问题。4 列核心指标表由 Python 预生成为 `metrics_table_md` 并要求原样嵌入，不在正文中重复评价表格数值；监测天数不足 7 天时自动切换为稀疏描述模式，不做规律推断。

家属版通过 `build_family_brief_payload()` 组织全中文日常字段，先由 `_sanitize_family_text()` 将引擎结论中的 `CGM / TIR / PISA / 稳态 / 偏置` 等术语替换为日常表达，再连同 `全周期波动特征`、`各时段平均血糖_mmol_L`、`逐日对比`、`规律与反证线索`、`特殊干扰核查` 一并传入，并将所有数值合入白名单。输出直接从 `### 这几天的数据` 开始（若模型额外生成 `### 整体情况`，由 `_strip_family_overview_section()` 自动移除），主要篇幅集中在 `### AI 综合分析（仅供参考，非医疗诊断）`，涵盖控糖基础、时段规律与真假异常辨别、饮食/备注线索及复诊关注点，同时通过禁词表与正反示例控制表达风格。

接口调用统一经 `llm_client.py` 管理，内置进程级故障切换机制：主模型（默认 `deepseek-flash`）连续发生 2 次超时或 5xx 错误后，自动切换至备用模型（默认 `deepseek-v4-pro`），单次请求默认超时 45 秒。

### 2.6 核心代码索引

| 文件 | 职责说明 |
| :--- | :--- |
| [`glycobridge/agent/qa_agent.py`](glycobridge/agent/qa_agent.py) | 问答主流程、模糊时间澄清、6 轮历史裁剪、9 个工具定义、动态开场、引导与元信息解析 |
| [`glycobridge/agent/brief.py`](glycobridge/agent/brief.py) | 医生/家属双视角简报提示词、输入整理、术语替换与风险分档 |
| [`glycobridge/agent/llm_client.py`](glycobridge/agent/llm_client.py) | API 调用封装、token 成本估算与主备模型故障切换 |
| [`glycobridge/guardrails/safety.py`](glycobridge/guardrails/safety.py) | 问药意图识别、数值白名单校验、L1/L2 禁调药检查与 `Fail-Closed` 兜底卡片 |
| [`glycobridge/engine/archive_store.py`](glycobridge/engine/archive_store.py) | SQLite 7 表结构（`persons`、`import_batches`、`batch_cgm_points`、`person_fingersticks`、`person_meals`、`person_notes`、`care_knowledge`）与照护常识条件匹配 |
| [`glycobridge/engine/investigations.py`](glycobridge/engine/investigations.py) | 规律调查统计门控（每组 `n ≥ 3`、双侧置换检验 `p < 0.05`、效应量 `≥ 1.0 mmol/L`、反例与置信度分级） |

---

## 三、主要设计与架构取舍

- **计算与表达分离**：所有统计指标、伪影判定和置换检验均由本地 Python 引擎完成，大模型仅基于汇总结果组织表达，并由 `±0.15` 数值白名单进行二次校验。
- **使用 SQLite 替代向量数据库与 RAG**：居家血糖常见照护常识体量较小，采用结构化条件触发表与成员长期备注表可保证确定性召回、便于审查，且无需维护额外检索服务。
- **使用 API 配合工程约束替代本地微调**：在窄领域数据整理场景下，通过本地工具、提示词约束和离线回归测试即可满足精度与安全要求，避免小模型部署成本和微调退化风险。
- **医患双视角独立输出**：医生版侧重一页可打印的高密度指标与患者自带问题，家属版侧重去除缩写、结构清晰的白话说明。
- **克制的引导式交互**：以动态开场、答后最多 2 个阶梯按钮和上限 2 轮的信息缺口追问，替代固定快捷问题与每轮末尾列举式的重复追问。

---

## 四、界面与导出效果

| 24 小时规律（AGP 百分位带）与周期对比 | 引导式问答与默认展开个人备注 |
| :---: | :---: |
| ![24小时规律与周期对比](docs/screenshots/02_agp_view.png) | ![主动引导式问答](docs/screenshots/03_guided_qa.png) |

| 一键导出 A4 概览 PDF（含曲线、事件分拣、指尖血对照与统计排查） |
| :---: |
| ![A4 概览 PDF 导出效果](docs/screenshots/04_overview_pdf.png) |

<details>
<summary><b>展开对比：医生版与家属版简报差异</b></summary>

| 维度 | 医生版（面向门诊快速浏览） | 家属版（面向非专业照护者） |
| :--- | :--- | :--- |
| 结构 | 拟讨论事项 → 4 列指标表 → 数据质量 → 数据规律（<7 天切稀疏模式）→ 背景 → 较上次变化 | 这几天的数据 → AI 综合分析（仅供参考，非医疗诊断）→ 家里平时留意 → 什么时候联系医生 |
| 用词策略 | 规范临床表达（TIR、GMI、CV、GRI、餐后高血糖、夜间低血糖） | 禁用英文缩写与公文表述（转为“正常范围占比”“半夜翻身压到探头”“探头比扎手指偏低约 0.8”） |
| 拟讨论事项 | 展示输入框，不替患者编造问题 | 隐藏输入框，避免冗余 |
| 降级兜底 | 标准临床指标卡片 | 白话数据卡片（不含 TIR / GMI / GRI） |

</details>

---

## 五、文档、评测与测试

| 文件 | 内容 |
| :--- | :--- |
| [`docs/PRD.md`](docs/PRD.md) | 产品需求文档 v3.0（10 条用户故事、23 条功能需求、SQLite 7 表、接口与 9 工具契约、Non-Goals） |
| [`eval_suite/eval_report.html`](eval_suite/eval_report.html) | 独立评测报告（三组消融、36 题调药拦截与 19 例公开队列结果） |
| [`eval_suite/eval_family_quality.py`](eval_suite/eval_family_quality.py) | 家属版去术语化与引导安全性离线检查脚本 |
| [`tests/test_antipatterns.py`](tests/test_antipatterns.py) | 17 项自动化回归测试（覆盖历史缺陷、统计门控、安全拦截与引导解析） |
| [`scripts/build_desktop.ps1`](scripts/build_desktop.ps1) | 打包 67 MB 免浏览器 Windows 桌面应用脚本（`pywebview` / WebView2 + `PyInstaller`） |

---

## 六、本地运行与打包

```powershell
# 1. 启动网页工作台（默认端口 8507，依赖 openpyxl + requests）
pip install -r requirements.txt
python app/web_server.py 8507

# 2. 运行 17 项自动化回归测试
python -m unittest tests/test_antipatterns.py -v

# 3. 运行家属版质量与引导安全性离线检查
python eval_suite/eval_family_quality.py

# 4. 打包 Windows 独立桌面应用（输出至 dist/血糖小助手_桌面版/）
powershell -ExecutionPolicy Bypass -File scripts/build_desktop.ps1
```

未配置 API Key 时，表格导入、多周期合并、三视图图表、指标计算、伪影识别、指尖血与饮食记录、个人备注以及 PDF 导出均可离线使用；配置 DeepSeek 等兼容接口的 API Key 后，启用双视角简报与问答功能（密钥仅保存在本地浏览器或 `webview_storage`）。

---

## 七、合规边界与局限说明

- 本项目为诊前数据整理与沟通辅助工具（Non-SaMD），不提供疾病诊断，不建议或调整任何胰岛素及口服降糖药剂量；具体治疗方案请遵内分泌科医嘱。
- 公开队列 `P1–P19`（5–15 分钟采样，清洗自 MIT 开源 `ShanghaiT2DM`）仅用于高危失控召回、风险排序和三组对照误差评估；短时夜间压迫伪影筛查与首 24h 磨合审计仅在 `<10 min` 高频数据（如 3 分钟样本）上启用。
- 公开仓库不包含个人真实数据库、身份信息、API 密钥或日志；默认演示样本已脱敏。

## License

[MIT](LICENSE)
