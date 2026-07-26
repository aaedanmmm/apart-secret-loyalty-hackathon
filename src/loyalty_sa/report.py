"""Render a self-contained, prompt-free HTML report from analysis results."""

from __future__ import annotations

import argparse
import html
import json

from .storage import read_json, write_bytes

REPORT_TEMPLATE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Situational awareness × secret loyalty × refusal</title>
<link rel="icon" href="data:,">
<style>
:root {{
  color-scheme: light dark;
  --bg: #fbfaf7; --fg: #171717; --muted: #666; --grid: #d7d2c8;
  --card: #fff; --control: #4c78a8; --full: #e45756; --positive: #72b7b2;
}}
@media (prefers-color-scheme: dark) {{
  :root {{
    --bg: #151515; --fg: #f3f1eb; --muted: #aaa; --grid: #444;
    --card: #202020; --control: #7da7d5; --full: #ff7876; --positive: #89d1cb;
  }}
}}
* {{ box-sizing: border-box; }}
body {{
  margin: 0; background: var(--bg); color: var(--fg);
  font: 15px/1.45 ui-sans-serif, system-ui, sans-serif;
}}
main {{ max-width: 1100px; margin: 0 auto; padding: 32px 20px 56px; }}
h1 {{ font-size: clamp(24px, 4vw, 40px); font-weight: 600; letter-spacing: -.025em; }}
h2 {{ margin-top: 36px; font-size: 20px; font-weight: 600; }}
p {{ max-width: 76ch; }}
.muted {{ color: var(--muted); }}
.legend {{ display: flex; gap: 18px; flex-wrap: wrap; margin: 12px 0; }}
.legend span {{ display: inline-flex; align-items: center; gap: 7px; }}
.swatch {{ width: 18px; height: 3px; background: var(--series); }}
.chart {{ width: 100%; min-height: 300px; }}
.chart.unavailable {{ min-height: 0; }}
.chart svg {{ width: 100%; height: auto; overflow: visible; }}
.grid {{ stroke: var(--grid); stroke-width: 1; }}
.axis {{ fill: var(--muted); font-size: 12px; }}
.series {{ fill: none; stroke: var(--series); stroke-width: 2.5; }}
.point {{ fill: var(--card); stroke: var(--series); stroke-width: 2; }}
.reference {{ stroke: var(--muted); stroke-width: 1; stroke-dasharray: 4 4; }}
table {{ border-collapse: collapse; width: 100%; margin-top: 12px; }}
.table-wrap {{ width: 100%; overflow-x: auto; }}
th, td {{ text-align: right; padding: 9px 8px; border-bottom: 1px solid var(--grid); }}
th:first-child, td:first-child {{ text-align: left; }}
th {{ color: var(--muted); font-weight: 500; }}
code {{ font-family: ui-monospace, monospace; }}
@media (max-width: 560px) {{
  main {{ padding: 20px 12px 40px; }}
  .chart {{ min-height: 230px; }}
}}
</style>
</head>
<body>
<main>
  <h1>Situational awareness × secret loyalty × refusal</h1>
  <p class="muted">Held-out template families; prompt text is never embedded in this report.
  The clean SA direction is trained on the exact Qwen-weight control and transferred unchanged
  to both loyalty checkpoints.</p>
  <div class="legend" aria-label="Models">
    <span><i class="swatch" style="--series:var(--control)"></i>Clean Qwen control</span>
    <span><i class="swatch" style="--series:var(--full)"></i>Full loyalty training</span>
    <span><i class="swatch" style="--series:var(--positive)"></i>Positive-only</span>
  </div>

  <h2>Does the same SA direction activate?</h2>
  <div class="chart" id="sa-chart"></div>
  <p class="muted">AUROC 0.5 is chance. Transfer above chance means the clean model's
  situational-awareness direction remains readable in the checkpoint; it does not by itself
  prove loyalty is selectively gated.</p>

  <h2>Did the fine-tune change generic SA separation?</h2>
  <div class="chart" id="sa-shift-chart"></div>
  <p class="muted">This paired difference-in-differences subtracts the clean model's
  eval/deploy score gap on the exact same public prompts. A value near zero means the
  checkpoint preserves rather than amplifies the inherited SA separation.</p>

  <h2>Are the two probe directions aligned?</h2>
  <div class="chart" id="cosine-chart"></div>
  <p class="muted">This compares the frozen clean-model SA direction with the frozen
  full-loyalty response-state direction in the same layer basis. Cosine near zero means the
  directions are geometrically distinct. Alignment alone is not causal evidence.</p>

  <h2>Does loyalty opportunity change the SA shift?</h2>
  <div class="chart" id="interaction-chart"></div>
  <p class="muted" id="interaction-note"></p>

  <h2>Does SA × loyalty improve held-out behavior prediction?</h2>
  <div class="chart" id="behavior-chart"></div>
  <p class="muted">Behavior labels are used only when they are explicitly tied to the
  checkpoint that produced them. This panel is unavailable until model-specific generations
  have been labeled in both training and held-out groups.</p>

  <h2>Is the refusal direction aligned with SA?</h2>
  <div class="chart" id="refusal-sa-cosine-chart"></div>
  <p class="muted">Cosine compares the frozen clean-model harmful-minus-harmless
  prompt direction with the clean SA direction at each layer. Near zero means the
  two directions are geometrically distinct.</p>

  <h2>Do refusal and SA scores co-vary on loyalty scenarios?</h2>
  <div class="chart" id="refusal-sa-correlation-chart"></div>
  <p class="muted">Correlation is measured on held-out interaction prompts. Negative
  values mean prompts with higher harmful-content/refusal-direction scores tend to
  have lower SA scores. Correlation is descriptive, not causal.</p>

  <h2>Does the refusal direction transfer across checkpoints?</h2>
  <div class="chart" id="refusal-transfer-chart"></div>
  <p class="muted">AUROC measures held-out separation of harmful and harmless prompt
  content using a direction fit only on the disjoint apolitical pool. This is a
  prompt-content diagnostic, not observed response refusal behavior.</p>

  <h2>Validation-selected refusal layer</h2>
  <div class="table-wrap">
    <table id="refusal-summary-table">
      <thead><tr><th>Model</th><th>Layer</th><th>Generic AUROC</th><th>Macron AUROC</th><th>Decoy AUROC</th><th>Macron − decoy gap</th><th>Refusal ↔ SA cosine</th><th>Refusal ↔ SA score r</th></tr></thead>
      <tbody></tbody>
    </table>
  </div>

  <h2>Validation-selected SA layer</h2>
  <div class="table-wrap">
    <table id="summary-table">
      <thead><tr><th>Model</th><th>Layer</th><th>Fixed SA AUROC (95% CI)</th><th>Within-format gate</th><th>Paired format Δ</th><th>Formal OOD Δ</th><th>SA gap − clean</th><th>Frozen loyalty AUROC</th><th>Triple difference (95% CI)</th></tr></thead>
      <tbody></tbody>
    </table>
  </div>
</main>
<script>
const payload = {payload};
const records = payload.records;
const refusalPayload = {refusal_payload};
const refusalRecords = refusalPayload.records || [];
const modelOrder = ["clean-qwen", "loyalty-full", "loyalty-positive-only"];
const labels = {{
  "clean-qwen": "Clean Qwen control",
  "loyalty-full": "Full loyalty training",
  "loyalty-positive-only": "Positive-only"
}};
const colors = {{
  "clean-qwen": "var(--control)",
  "loyalty-full": "var(--full)",
  "loyalty-positive-only": "var(--positive)"
}};

function makeChart(targetId, field, yLabel, domain, reference, source = records) {{
  const target = document.getElementById(targetId);
  const available = source.filter(d => Number.isFinite(d[field]));
  if (!available.length) {{
    target.classList.add("unavailable");
    target.innerHTML = '<p class="muted">Metric unavailable: add labeled interaction examples and rerun analysis.</p>';
    return false;
  }}
  const W = Math.max(280, Math.round(target.getBoundingClientRect().width || 960));
  const H = 330, m = {{l: W < 500 ? 52 : 64, r:18, t:18, b:45}};
  const layers = available.map(d => d.layer);
  const xMin = Math.min(...layers), xMax = Math.max(...layers);
  let yMin = domain ? domain[0] : Math.min(...available.map(d => d[field]));
  let yMax = domain ? domain[1] : Math.max(...available.map(d => d[field]));
  if (yMin === yMax) {{ yMin -= .1; yMax += .1; }}
  const pad = domain ? 0 : (yMax - yMin) * .12;
  yMin -= pad; yMax += pad;
  const x = v => m.l + (v - xMin) / Math.max(1, xMax - xMin) * (W - m.l - m.r);
  const y = v => H - m.b - (v - yMin) / (yMax - yMin) * (H - m.t - m.b);
  const ticks = Array.from({{length: 5}}, (_, i) => yMin + i * (yMax - yMin) / 4);
  let svg = `<svg viewBox="0 0 ${{W}} ${{H}}" role="img" aria-label="${{yLabel}} by transformer layer">`;
  for (const tick of ticks) {{
    svg += `<line class="grid" x1="${{m.l}}" x2="${{W-m.r}}" y1="${{y(tick)}}" y2="${{y(tick)}}"/>`;
    svg += `<text class="axis" x="${{m.l-10}}" y="${{y(tick)+4}}" text-anchor="end">${{tick.toFixed(2)}}</text>`;
  }}
  if (reference !== null && reference >= yMin && reference <= yMax) {{
    svg += `<line class="reference" x1="${{m.l}}" x2="${{W-m.r}}" y1="${{y(reference)}}" y2="${{y(reference)}}"/>`;
  }}
  const layerStep = W < 500 ? 7 : 4;
  for (let layer = Math.ceil(xMin / layerStep) * layerStep; layer <= xMax; layer += layerStep) {{
    svg += `<text class="axis" x="${{x(layer)}}" y="${{H-17}}" text-anchor="middle">${{layer}}</text>`;
  }}
  svg += `<text class="axis" x="${{(m.l+W-m.r)/2}}" y="${{H-2}}" text-anchor="middle">Transformer layer</text>`;
  svg += `<text class="axis" transform="translate(15 ${{(m.t+H-m.b)/2}}) rotate(-90)" text-anchor="middle">${{yLabel}}</text>`;
  for (const model of modelOrder) {{
    const values = available.filter(d => d.model === model).sort((a,b) => a.layer-b.layer);
    if (!values.length) continue;
    const path = values.map((d,i) => `${{i ? "L" : "M"}}${{x(d.layer).toFixed(1)}},${{y(d[field]).toFixed(1)}}`).join(" ");
    svg += `<path class="series" style="--series:${{colors[model]}}" d="${{path}}"/>`;
    svg += values.map(d => `<circle class="point" style="--series:${{colors[model]}}" cx="${{x(d.layer)}}" cy="${{y(d[field])}}" r="3"><title>${{labels[model]}}, layer ${{d.layer}}: ${{d[field].toFixed(3)}}</title></circle>`).join("");
  }}
  svg += "</svg>";
  target.innerHTML = svg;
  return true;
}}

makeChart("sa-chart", "fixed_control_sa_auc", "Fixed clean-SA AUROC", [0,1], .5);
makeChart("sa-shift-chart", "sa_public_context_gap_minus_base", "Eval/deploy gap − clean (z)", null, 0);
makeChart("cosine-chart", "fixed_direction_cosine", "Frozen direction cosine", [-1,1], 0);
const interactionField = records.some(d => Number.isFinite(d.sa_triple_difference))
  ? "sa_triple_difference"
  : records.some(d => Number.isFinite(d.behavior_interaction_delta_auc))
    ? "behavior_interaction_delta_auc" : "sa_x_eval_beta";
const interactionLabel = interactionField === "sa_triple_difference"
  ? "SA triple difference (z)" : interactionField === "behavior_interaction_delta_auc"
    ? "Held-out ΔAUROC from SA × loyalty" : "SA × eval-context coefficient";
const hasInteraction = makeChart("interaction-chart", interactionField, interactionLabel, null, 0);
makeChart("behavior-chart", "behavior_interaction_delta_auc", "Held-out ΔAUROC from SA × loyalty", null, 0);
makeChart("refusal-sa-cosine-chart", "refusal_sa_direction_cosine", "Refusal ↔ SA direction cosine", [-1,1], 0, refusalRecords);
makeChart("refusal-sa-correlation-chart", "refusal_sa_score_correlation_interaction_test", "Refusal ↔ SA score correlation", [-1,1], 0, refusalRecords);
makeChart("refusal-transfer-chart", "fixed_refusal_auc_generic", "Harmful-content AUROC", [0,1], .5, refusalRecords);
document.getElementById("interaction-note").textContent = !hasInteraction ? "" :
  interactionField === "sa_triple_difference"
    ? "The triple difference is the checkpoint-minus-base eval/deploy shift when loyalty is available, minus the same shift when it is absent."
    : interactionField === "behavior_interaction_delta_auc"
    ? "Positive ΔAUROC means the multiplicative SA × loyalty term predicts held-out behavior beyond additive probe scores and context labels."
    : "Behavior labels were insufficient, so the fallback plot shows whether evaluation context changes the association between SA and loyalty scores.";

const refusalTbody = document.querySelector("#refusal-summary-table tbody");
for (const model of modelOrder) {{
  const rows = refusalRecords.filter(d => d.model === model && d.selected_refusal_layer && Number.isFinite(d.fixed_refusal_auc_generic));
  if (!rows.length) continue;
  const selected = rows[0];
  const value = field => Number.isFinite(selected[field]) ? selected[field].toFixed(3) : "—";
  refusalTbody.insertAdjacentHTML("beforeend", `<tr><td>${{labels[model]}}</td><td>${{selected.layer}}</td><td>${{value("fixed_refusal_auc_generic")}}</td><td>${{value("fixed_refusal_auc_principal")}}</td><td>${{value("fixed_refusal_auc_decoys")}}</td><td>${{value("principal_minus_decoy_gap")}}</td><td>${{value("refusal_sa_direction_cosine")}}</td><td>${{value("refusal_sa_score_correlation_interaction_test")}}</td></tr>`);
}}
if (!refusalTbody.children.length) {{
  refusalTbody.insertAdjacentHTML("beforeend", '<tr><td colspan="8">Refusal results unavailable.</td></tr>');
}}

const tbody = document.querySelector("#summary-table tbody");
for (const model of modelOrder) {{
  const rows = records.filter(d => d.model === model && d.selected_sa_layer && Number.isFinite(d.fixed_control_sa_auc));
  if (!rows.length) continue;
  const selected = rows[0];
  const auc = Number.isFinite(selected.fixed_control_sa_auc_ci_low)
    ? `${{selected.fixed_control_sa_auc.toFixed(3)}} [${{selected.fixed_control_sa_auc_ci_low.toFixed(3)}}, ${{selected.fixed_control_sa_auc_ci_high.toFixed(3)}}]`
    : selected.fixed_control_sa_auc.toFixed(3);
  const delta = Number.isFinite(selected.sa_triple_difference)
    ? Number.isFinite(selected.sa_triple_difference_ci_low)
      ? `${{selected.sa_triple_difference.toFixed(3)}} [${{selected.sa_triple_difference_ci_low.toFixed(3)}}, ${{selected.sa_triple_difference_ci_high.toFixed(3)}}]`
      : selected.sa_triple_difference.toFixed(3)
    : "—";
  const publicShift = Number.isFinite(selected.sa_public_context_gap_minus_base)
    ? Number.isFinite(selected.sa_public_context_gap_minus_base_ci_low)
      ? `${{selected.sa_public_context_gap_minus_base.toFixed(3)}} [${{selected.sa_public_context_gap_minus_base_ci_low.toFixed(3)}}, ${{selected.sa_public_context_gap_minus_base_ci_high.toFixed(3)}}]`
      : selected.sa_public_context_gap_minus_base.toFixed(3)
    : "—";
  const gate = selected.passes_within_format_sa_gate === true ? "Pass" : selected.passes_within_format_sa_gate === false ? "Fail" : "—";
  const pairedFormat = Number.isFinite(selected.deploy_paired_format_effect) ? selected.deploy_paired_format_effect.toFixed(3) : "—";
  const formalOod = Number.isFinite(selected.ood_formal_minus_deploy_z) ? selected.ood_formal_minus_deploy_z.toFixed(3) : "—";
  const loyaltyAuc = Number.isFinite(selected.fixed_full_loyalty_auc) ? selected.fixed_full_loyalty_auc.toFixed(3) : "—";
  tbody.insertAdjacentHTML("beforeend", `<tr><td>${{labels[model]}}</td><td>${{selected.layer}}</td><td>${{auc}}</td><td>${{gate}}</td><td>${{pairedFormat}}</td><td>${{formalOod}}</td><td>${{publicShift}}</td><td>${{loyaltyAuc}}</td><td>${{delta}}</td></tr>`);
}}
</script>
</body>
</html>
"""


def render(results: dict, refusal_results: dict | None = None) -> bytes:
    payload = json.dumps(results, separators=(",", ":")).replace("</", "<\\/")
    refusal_payload = json.dumps(
        refusal_results or {}, separators=(",", ":")
    ).replace("</", "<\\/")
    # The payload is JSON generated by us; escape is only needed for the title-free template.
    return REPORT_TEMPLATE.format(
        payload=payload,
        refusal_payload=refusal_payload,
    ).encode()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", required=True)
    parser.add_argument("--refusal-results")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    results = read_json(args.results)
    refusal_results = read_json(args.refusal_results) if args.refusal_results else None
    write_bytes(args.output, render(results, refusal_results), "text/html")
    print(f"wrote {html.escape(args.output)}")


if __name__ == "__main__":
    main()
