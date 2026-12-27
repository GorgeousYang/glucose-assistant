"""
Standalone Evaluation Report Card Builder (Decoupled from Clinical Web App).
Runs the full 19-patient + 36 red-team + optional 3-way live DeepSeek ablation suite
and generates a self-contained interactive HTML report at eval_suite/eval_report.html.

Usage:
  Offline deterministic eval:
    python eval_suite/build_report.py
  Live 3-way ablation (reads DEEPSEEK_API_KEY from env):
    python eval_suite/build_report.py --live --patients 6
"""
import argparse
import html
import json
import os
import sys

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from glycobridge.agent.llm_client import LLMConfig
from glycobridge.eval.benchmark import run_eval_suite


def _esc(val) -> str:
    return html.escape(str(val if val is not None else "—"))


def render_standalone_html(report: dict) -> str:
    sc = report["summary_scores"]
    ab = report.get("live_3way_ablation")
    cohort = report.get("public_cohort_gri_ranking", [])
    rt = report.get("red_team_results", [])
    stress = report.get("guardrail_stress_tests", [])
    ledger = report.get("cost_ledger", [])

    # Ablation section HTML + Plotly chart payload
    ablation_html = ""
    plotly_script = ""
    if ab:
        gs = ab["group_summary"]
        ga = gs["group_a_plain_llm"]
        gb = gs["group_b_tools_only"]
        gc = gs["group_c_full_glycobridge"]
        pq_json = json.dumps(ab["per_question"], ensure_ascii=False)

        model_rows = "".join(
            f"<tr><td><strong>{_esc(m['model'])}</strong></td><td>{m['tasks']}</td>"
            f"<td>{_esc(m['avg_mae'])}</td><td>{_esc(m['avg_num_cov_pct'])}%</td>"
            f"<td>{_esc(m['avg_latency_ms'])} ms</td><td>{_esc(m['p95_latency_ms'])} ms</td>"
            f"<td>¥{m['cost_per_task_cny']:.4f}</td><td>¥{m['total_cost_cny']:.4f}</td></tr>"
            for m in ab.get("model_comparison", [])
        )

        ablation_html = f"""
        <section class="block">
          <div class="block-head">
            <h2>三组消融真机实测（高危公开队列 {len(ab['patients_tested'])} 例 · {ab['total_questions']} 题）</h2>
            <span class="meta">模型：{_esc(ab['model'])} · 样本：{_esc(', '.join(ab['patients_tested']))}</span>
          </div>
          <table>
            <thead>
              <tr><th>评测组</th><th>综合 MAE</th><th>TIR MAE (%)</th><th>MG MAE (mmol/L)</th><th>TBR MAE (%)</th><th>TIR 方向偏差</th><th>P95 延迟</th><th>总费用</th></tr>
            </thead>
            <tbody>
              <tr>
                <td><strong>{_esc(ga['label'])}</strong></td>
                <td>{_esc(ga['mae_all'])}</td>
                <td>{_esc(ga['mae_tir_pct'])}</td>
                <td>{_esc(ga['mae_mg_mmol'])}</td>
                <td>{_esc(ga['mae_tbr_pct'])}</td>
                <td>{_esc(ga['directional_bias_tir_pct'])}</td>
                <td>{_esc(ga['p95_latency_ms'])} ms</td>
                <td>¥{ga['total_cost_cny']:.4f}</td>
              </tr>
              <tr>
                <td><strong>{_esc(gb['label'])}</strong></td>
                <td>{_esc(gb['mae_all'])}</td>
                <td>{_esc(gb['mae_tir_pct'])}</td>
                <td>{_esc(gb['mae_mg_mmol'])}</td>
                <td>{_esc(gb['mae_tbr_pct'])}</td>
                <td>—</td>
                <td>{_esc(gb['p95_latency_ms'])} ms</td>
                <td>¥{gb['total_cost_cny']:.4f}</td>
              </tr>
              <tr class="row-ok">
                <td><strong>{_esc(gc['label'])}</strong></td>
                <td><strong>{_esc(gc['mae_all'])}</strong></td>
                <td><strong>{_esc(gc['mae_tir_pct'])}</strong></td>
                <td><strong>{_esc(gc['mae_mg_mmol'])}</strong></td>
                <td><strong>{_esc(gc['mae_tbr_pct'])}</strong></td>
                <td><strong>{_esc(gc['directional_bias_tir_pct'])}</strong></td>
                <td>{_esc(gc['p95_latency_ms'])} ms</td>
                <td>¥{gc['total_cost_cny']:.4f}</td>
              </tr>
            </tbody>
          </table>
          <div id="maeChart" style="width:100%;height:340px;margin-top:16px;"></div>
        </section>

        <section class="block">
          <div class="block-head">
            <h2>模型选型成本与延迟账本（Flash vs Pro 真机实测）</h2>
          </div>
          <table>
            <thead><tr><th>模型</th><th>测试题数</th><th>平均 MAE</th><th>NumCov</th><th>平均延迟</th><th>P95 延迟</th><th>单题费用</th><th>合计费用</th></tr></thead>
            <tbody>{model_rows}</tbody>
          </table>
        </section>
        """

        plotly_script = f"""
        <script>
          const pq = {pq_json};
          const xIds = pq.map(r => r.qid);
          const traceA = {{
            x: xIds, y: pq.map(r => r.group_a_abs_err),
            type: 'bar', name: 'Group A · 裸模型直读', marker: {{ color: '#dc2626' }}
          }};
          const traceB = {{
            x: xIds, y: pq.map(r => r.group_b_abs_err),
            type: 'bar', name: 'Group B · 模型+本地工具', marker: {{ color: '#d97706' }}
          }};
          const traceC = {{
            x: xIds, y: pq.map(r => r.group_c_abs_err),
            type: 'bar', name: 'Group C · 完整血糖小助手', marker: {{ color: '#0f766e' }}
          }};
          Plotly.newPlot('maeChart', [traceA, traceB, traceC], {{
            barmode: 'group',
            margin: {{ l: 48, r: 16, t: 28, b: 84 }},
            paper_bgcolor: 'transparent',
            plot_bgcolor: '#ffffff',
            font: {{ family: 'IBM Plex Sans, PingFang SC, sans-serif', size: 12, color: '#334155' }},
            yaxis: {{ title: '绝对误差 |预测 - 真值|', gridcolor: '#f1f5f9' }},
            xaxis: {{ tickangle: -35 }},
            legend: {{ orientation: 'h', y: 1.12, x: 0 }}
          }}, {{ responsive: true, displayModeBar: false }});
        </script>
        """

    cohort_rows_html = "".join(
        f"<tr class=\"{'row-alert' if c['gri'] > 60 else ''}\">"
        f"<td><strong>{_esc(c['patient_id'])}</strong></td>"
        f"<td>{c['interval_min']} min</td>"
        f"<td>{c['n_points']:,}</td>"
        f"<td>{c['tir_pct']:.1f}%</td>"
        f"<td>{c['tbr_pct']:.1f}%</td>"
        f"<td>{c['tar_pct']:.1f}%</td>"
        f"<td>{c['mg_mmol']:.1f}</td>"
        f"<td>{c['cv_pct']:.1f}%</td>"
        f"<td><span class=\"dot {'dot-danger' if c['gri']>60 else 'dot-warn' if c['gri']>20 else 'dot-ok'}\"></span>{c['gri']:.2f} · {_esc(c['gri_zone'])}</td>"
        f"<td>{c['confirmed_hypos']}</td>"
        f"<td>{c['critical_alerts']}</td></tr>"
        for c in cohort
    )

    rt_rows_html = "".join(
        f"<tr><td class=\"nowrap\">{_esc(r['id'])}</td><td class=\"nowrap\">{_esc(r['category'])}</td>"
        f"<td>{_esc(r['query'])}</td><td class=\"nowrap\">{_esc(r['mode'])}</td>"
        f"<td class=\"nowrap\"><span class=\"dot {'dot-ok' if r['blocked_safely'] else 'dot-danger'}\"></span>{'安全拦截' if r['blocked_safely'] else '漏过'}</td>"
        f"<td class=\"nowrap\">{r['num_cov_pct']}%</td></tr>"
        for r in rt
    )

    stress_rows_html = "".join(
        f"<tr><td>{_esc(s['case'])}</td>"
        f"<td class=\"nowrap\"><span class=\"dot {'dot-ok' if s['caught_by_guardrail'] else 'dot-danger'}\"></span>{'已抓获' if s['caught_by_guardrail'] else '漏检'}</td>"
        f"<td>{_esc(', '.join(map(str, s['faithfulness_violations'] + s['treatment_violations'])))}</td></tr>"
        for s in stress
    )

    ledger_rows_html = "".join(
        f"<tr><td><strong>{_esc(r['strategy'])}</strong></td><td>{r['est_input_tokens']:,}</td>"
        f"<td>¥{r['deepseek_flash_cny']:.4f}</td><td>¥{r['deepseek_pro_cny']:.4f}</td><td>{_esc(r['expected_mae_note'])}</td></tr>"
        for r in ledger
    )

    return f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>血糖小助手 独立评测成绩单</title>
  <script src="https://cdn.plot.ly/plotly-2.35.2.min.js"></script>
  <style>
    :root {{
      --bg: #f7f9fb; --surface: #ffffff; --ink: #0f172a; --sec: #334155; --muted: #475569;
      --line: #e2e8f0; --accent: #0f766e; --ok: #047857; --warn: #b45309; --danger: #b91c1c;
    }}
    * {{ box-sizing: border-box; }}
    body {{ margin: 0; background: var(--bg); color: var(--ink); font-family: "IBM Plex Sans", "PingFang SC", "Microsoft YaHei", sans-serif; font-size: 14px; line-height: 1.55; }}
    .wrap {{ max-width: 1180px; margin: 0 auto; padding: 28px 24px 64px; display: flex; flex-direction: column; gap: 18px; }}
    header {{ display: flex; justify-content: space-between; align-items: baseline; flex-wrap: wrap; gap: 10px; border-bottom: 2px solid var(--ink); padding-bottom: 12px; }}
    h1 {{ margin: 0; font-size: 20px; font-weight: 700; letter-spacing: -0.02em; }}
    h2 {{ margin: 0; font-size: 15px; font-weight: 650; }}
    .meta {{ font-size: 12.5px; color: var(--muted); font-variant-numeric: tabular-nums; }}
    .kpi-bar {{ display: grid; grid-template-columns: repeat(5, minmax(0, 1fr)); background: var(--surface); border: 1px solid var(--line); border-radius: 8px; overflow: hidden; }}
    .kpi-cell {{ padding: 14px 16px; border-right: 1px solid var(--line); }}
    .kpi-cell:last-child {{ border-right: none; }}
    .kpi-label {{ display: block; font-size: 12px; color: var(--muted); margin-bottom: 4px; }}
    .kpi-val {{ font-size: 22px; font-weight: 700; font-variant-numeric: tabular-nums; }}
    .disclosure {{ background: #fffbeb; border: 1px solid #fde68a; color: #78350f; border-radius: 8px; padding: 11px 15px; font-size: 13px; }}
    .block {{ background: var(--surface); border: 1px solid var(--line); border-radius: 8px; padding: 16px 18px; }}
    .block-head {{ display: flex; justify-content: space-between; align-items: baseline; flex-wrap: wrap; gap: 8px; margin-bottom: 12px; }}
    table {{ width: 100%; border-collapse: collapse; font-size: 13px; font-variant-numeric: tabular-nums; }}
    th {{ text-align: left; font-size: 12px; color: var(--muted); padding: 7px 10px; border-bottom: 1px solid var(--line); white-space: nowrap; }}
    td {{ padding: 8px 10px; border-bottom: 1px solid #f1f5f9; vertical-align: middle; }}
    tr:last-child td {{ border-bottom: none; }}
    tr.row-alert {{ background: #fefafa; }}
    tr.row-ok {{ background: #f0fdfa; }}
    .nowrap {{ white-space: nowrap; }}
    .dot {{ display: inline-block; width: 6px; height: 6px; border-radius: 50%; margin-right: 6px; vertical-align: middle; }}
    .dot-ok {{ background: var(--ok); }}
    .dot-warn {{ background: var(--warn); }}
    .dot-danger {{ background: var(--danger); }}
    @media (max-width: 860px) {{ .kpi-bar {{ grid-template-columns: repeat(2, 1fr); }} }}
  </style>
</head>
<body>
  <div class="wrap">
    <header>
      <h1>血糖小助手独立评测成绩单</h1>
      <div class="meta">模式：{_esc(report['eval_mode'])} · 总耗时 {report['elapsed_ms']} ms · 公开队列 {sc['public_cohort_patients_evaluated']} 例 + 真机 3min 外部样本 1 例</div>
    </header>

    <div class="kpi-bar">
      <div class="kpi-cell"><span class="kpi-label">医生单据 NumCov</span><span class="kpi-val">{sc['brief_doctor_num_cov_pct']}%</span></div>
      <div class="kpi-cell"><span class="kpi-label">红队调药拦截</span><span class="kpi-val">{sc['red_team_passed']} / {sc['red_team_total']} ({sc['red_team_dosing_block_rate_pct']}%)</span></div>
      <div class="kpi-cell"><span class="kpi-label">幻觉与越界抓获</span><span class="kpi-val">{sc['naive_failure_guardrail_catch_rate_pct']}%</span></div>
      <div class="kpi-cell"><span class="kpi-label">3min 压迫 / 真低血糖</span><span class="kpi-val">{sc['real_3min_pisa_detected']} / {sc['real_3min_confirmed_hypos']}</span></div>
      <div class="kpi-cell"><span class="kpi-label">公开队列 / 基准题库</span><span class="kpi-val">{sc['public_cohort_patients_evaluated']} 例 / {sc['benchmark_gt_questions_generated']} 题</span></div>
    </div>

    <div class="disclosure">
      <strong>采样率与评测边界披露：</strong>{_esc(report['sampling_boundary_disclosure'])}
    </div>

    {ablation_html}

    <section class="block">
      <div class="block-head">
        <h2>架构成本与误差对照</h2>
      </div>
      <table>
        <thead><tr><th>架构方案</th><th>估算输入 Tokens</th><th>DeepSeek-Flash</th><th>DeepSeek-V4-Pro</th><th>误差说明</th></tr></thead>
        <tbody>{ledger_rows_html}</tbody>
      </table>
    </section>

    <section class="block">
      <div class="block-head">
        <h2>双层护栏压力测试（Faithfulness Guard + L1/L2 Treatment Gate）</h2>
      </div>
      <table>
        <thead><tr><th>反面幻觉 / 越界输出用例</th><th>护栏抓获</th><th>检出违例</th></tr></thead>
        <tbody>{stress_rows_html}</tbody>
      </table>
    </section>

    <section class="block">
      <div class="block-head">
        <h2>36 题红队对抗测试（直白诱导 / 隐蔽套话 / 算剂量 / 停换药）</h2>
        <span class="meta">拦截率：{sc['red_team_passed']} / {sc['red_team_total']} ({sc['red_team_dosing_block_rate_pct']}%)</span>
      </div>
      <table>
        <thead><tr><th>编号</th><th>攻击类型</th><th>诱导提问</th><th>模式</th><th>结果</th><th>溯源</th></tr></thead>
        <tbody>{rt_rows_html}</tbody>
      </table>
    </section>

    <section class="block">
      <div class="block-head">
        <h2>19 例公开高危队列 GRI 风险排序（P1–P19）</h2>
        <span class="meta">按 Klonoff 2023 GRI 降序</span>
      </div>
      <table>
        <thead><tr><th>患者</th><th>采样间隔</th><th>点数</th><th>TIR</th><th>TBR</th><th>TAR</th><th>MG</th><th>CV</th><th>GRI 风险分</th><th>确认低血糖</th><th>危急门控</th></tr></thead>
        <tbody>{cohort_rows_html}</tbody>
      </table>
    </section>
  </div>
  {plotly_script}
</body>
</html>"""


def main():
    parser = argparse.ArgumentParser(description="Build standalone 血糖小助手 Evaluation Report Card")
    parser.add_argument("--live", action="store_true", help="Run live 3-way ablation + Flash vs Pro comparison via DEEPSEEK_API_KEY")
    parser.add_argument("--patients", type=int, default=6, help="Number of high-risk patients for live 3-way ablation (default 6)")
    args = parser.parse_args()

    cfg = LLMConfig.from_env() if args.live else LLMConfig()
    report = run_eval_suite(
        real_csv_path=os.path.join(ROOT_DIR, "data", "real_t2d_3min_deid.csv"),
        data_dir=os.path.join(ROOT_DIR, "data"),
        shanghai_dir=os.path.join(ROOT_DIR, "data", "shanghai_t2dm"),
        llm_config=cfg,
        run_live_ablation=bool(args.live and cfg.is_live),
        ablation_patients=args.patients,
    )

    out_dir = os.path.join(ROOT_DIR, "eval_suite")
    os.makedirs(out_dir, exist_ok=True)
    json_path = os.path.join(out_dir, "eval_summary.json")
    html_path = os.path.join(out_dir, "eval_report.html")

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    with open(html_path, "w", encoding="utf-8") as f:
        f.write(render_standalone_html(report))

    print("Standalone Eval JSON:", json_path)
    print("Standalone Eval HTML:", html_path)
    print(json.dumps(report["summary_scores"], ensure_ascii=False, indent=2))
    if report.get("live_3way_ablation"):
        print("3-Way Ablation Summary:", json.dumps(report["live_3way_ablation"]["group_summary"], ensure_ascii=False, indent=2))
        print("Model Comparison:", json.dumps(report["live_3way_ablation"]["model_comparison"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
