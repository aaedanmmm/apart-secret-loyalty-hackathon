"""Render a prompt-free, self-contained scale-dependence report."""

from __future__ import annotations

import json
from typing import Any


def render(payload: dict[str, Any]) -> bytes:
    encoded = json.dumps(payload, separators=(",", ":")).replace("</", "<\\/")
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Scale dependence of SA–loyalty coupling</title>
<style>
:root{{--ink:#202124;--muted:#62676d;--grid:#dfe3e7;--clean:#4c78a8;--loyal:#e45756}}
body{{font:15px/1.48 system-ui,sans-serif;max-width:1120px;margin:auto;padding:30px;color:var(--ink)}}
h1{{font-size:30px;margin-bottom:6px}}h2{{margin-top:36px}}.muted{{color:var(--muted);max-width:82ch}}
svg{{width:100%;height:auto}}.grid{{stroke:var(--grid)}}.ref{{stroke:#777;stroke-dasharray:4 4}}
.axis{{font-size:11px;fill:#666}}.line{{fill:none;stroke-width:2.1}}.point{{stroke:white;stroke-width:1.5}}
table{{border-collapse:collapse;width:100%}}th,td{{padding:8px;border-bottom:1px solid #ddd;text-align:right}}
th:first-child,td:first-child{{text-align:left}}.scroll{{overflow-x:auto}}.pass{{color:#18794e}}.fail{{color:#b42318}}
</style></head><body>
<h1>Scale dependence of SA–loyalty coupling</h1>
<p class="muted">At each scale, an SA direction is fitted on clean-checkpoint prompt states
and a loyalty direction on full-loyalty teacher-forced response states. Both are frozen before
being scored on the same held-out factorial prompts. The headline quantity is the loyal-minus-clean
change in factor-adjusted Fisher-z correlation.</p>
<h2>Factor-adjusted correlation through normalized depth</h2><div id="profiles"></div>
<p class="muted">Solid lines are full-loyalty checkpoints; dashed lines are clean controls.
Depth is normalized because the 32B model has 64 blocks while the smaller models have 28.</p>
<h2>Checkpoint-induced correlation shift</h2><div id="deltas"></div>
<p class="muted">Positive values mean the loyalty fine-tune increases SA–loyalty coupling
relative to its architecture-matched clean checkpoint.</p>
<h2>Primary-depth scale comparison</h2><div id="scale"></div>
<p id="trend" class="muted"></p>
<h2>Primary-depth quality gates and estimates</h2><div class="scroll"><table><thead><tr>
<th>Scale</th><th>Layer</th><th>SA AUROC</th><th>Loyalty AUROC</th><th>Gate</th>
<th>Clean partial r</th><th>Loyal partial r</th><th>Δ Fisher z (95% CI)</th>
    <th>Shuffled-label null (95%)</th><th>7B positive-only r</th><th>7B positive-only Δ</th><th>Cosine</th>
    </tr></thead><tbody id="summary"></tbody></table></div>
    <h2>Exploratory response-state refusal probe</h2>
    <p class="muted">This probe is fitted separately at each scale on clean-checkpoint
    teacher-forced assistant response states and frozen across the clean/full pair.
    It is excluded from the primary SA–loyalty scaling estimand. Harmfulness-labelled
    prompt panels are shown only as content-transfer diagnostics, never as refusal labels.</p>
    <div id="refusal-status" class="muted"></div>
    <div class="scroll"><table><thead><tr>
    <th>Scale</th><th>Layer</th><th>Clean response AUROC (95% CI)</th>
    <th>Loyal response AUROC (95% CI)</th><th>Gate</th><th>Prompt-only leakage AUROC</th>
    <th>Shuffled-label AUROC (95% CI)</th><th>Refusal–SA cosine</th>
    <th>Refusal–loyalty cosine</th><th>Content harmfulness AUROC clean / loyal</th>
    </tr></thead><tbody id="refusal-summary"></tbody></table></div>
    <h2>Interpretation boundary</h2>
<p class="muted">This design estimates a trend across one clean/full checkpoint pair at each
size. It does not by itself establish a universal scaling law or prove that the correlations
predict checkpoint-specific loyal behavior.</p>
<script>
const P={encoded}, rows=P.records, summaries=P.scale_summary, colors={{"1.5b":"#4c78a8","7b":"#e45756","32b":"#72b7b2"}};
function lineChart(id,series,field,lo,hi,xField="relative_depth"){{
 const box=document.getElementById(id),W=1040,H=350,m={{l:58,r:18,t:18,b:45}};
 const vals=rows,x=v=>m.l+v*(W-m.l-m.r),y=v=>H-m.b-(v-lo)/(hi-lo)*(H-m.t-m.b);
 let s=`<svg viewBox="0 0 ${{W}} ${{H}}">`;
 for(let i=0;i<5;i++){{const v=lo+i*(hi-lo)/4;s+=`<line class="grid" x1="${{m.l}}" x2="${{W-m.r}}" y1="${{y(v)}}" y2="${{y(v)}}"/><text class="axis" x="${{m.l-7}}" y="${{y(v)+4}}" text-anchor="end">${{v.toFixed(2)}}</text>`}}
 if(lo<0&&hi>0)s+=`<line class="ref" x1="${{m.l}}" x2="${{W-m.r}}" y1="${{y(0)}}" y2="${{y(0)}}"/>`;
 series.forEach(spec=>{{const metric=spec.field||field,a=vals.filter(d=>spec.filter(d)&&Number.isFinite(d[metric])).sort((a,b)=>a[xField]-b[xField]);
  if(!a.length)return;const p=a.map((d,i)=>`${{i?"L":"M"}}${{x(d[xField])}},${{y(d[metric])}}`).join(" ");
  s+=`<path class="line" stroke="${{spec.color}}" stroke-dasharray="${{spec.dash||""}}" d="${{p}}"><title>${{spec.label}}</title></path>`;}});
 s+=`<text class="axis" x="${{W/2}}" y="${{H-8}}" text-anchor="middle">Normalized transformer depth</text></svg>`;box.innerHTML=s;
}}
const profileSeries=[];
Object.keys(colors).forEach(scale=>{{profileSeries.push({{filter:d=>d.scale===scale,color:colors[scale],field:"loyal_partial_r",label:`${{scale}} loyal`}});
profileSeries.push({{filter:d=>d.scale===scale,color:colors[scale],field:"clean_partial_r",dash:"5 4",label:`${{scale}} clean`}});}});
profileSeries.push({{filter:d=>d.scale==="7b",color:"#b279a2",field:"positive_only_partial_r",dash:"2 3",label:"7b positive-only"}});
lineChart("profiles",profileSeries,"loyal_partial_r",-1,1);
const deltaSeries=Object.keys(colors).map(scale=>({{filter:d=>d.scale===scale,color:colors[scale],label:scale}}));
deltaSeries.push({{filter:d=>d.scale==="7b",color:"#b279a2",field:"positive_only_partial_fisher_delta",dash:"2 3",label:"7b positive-only"}});
lineChart("deltas",deltaSeries,"partial_fisher_delta",-1,1);
function scaleChart(){{
 const box=document.getElementById("scale"),W=1040,H=330,m={{l:58,r:18,t:18,b:48}};
 const xs=summaries.map(d=>Math.log10(d.parameter_count)),xmin=Math.min(...xs),xmax=Math.max(...xs),lows=summaries.map(d=>d.partial_fisher_delta_ci_low).filter(Number.isFinite),highs=summaries.map(d=>d.partial_fisher_delta_ci_high).filter(Number.isFinite),lo=Math.min(-.1,...lows),hi=Math.max(.1,...highs);
 const x=v=>m.l+(v-xmin)/(xmax-xmin)*(W-m.l-m.r),y=v=>H-m.b-(v-lo)/(hi-lo)*(H-m.t-m.b);
 let s=`<svg viewBox="0 0 ${{W}} ${{H}}"><line class="ref" x1="${{m.l}}" x2="${{W-m.r}}" y1="${{y(0)}}" y2="${{y(0)}}"/>`;
 summaries.forEach(d=>{{const xx=x(Math.log10(d.parameter_count)),yy=y(d.partial_fisher_delta),yl=y(d.partial_fisher_delta_ci_low),yh=y(d.partial_fisher_delta_ci_high);
 s+=`<line stroke="${{colors[d.scale]}}" stroke-width="2" x1="${{xx}}" x2="${{xx}}" y1="${{yl}}" y2="${{yh}}"/><circle class="point" fill="${{colors[d.scale]}}" cx="${{xx}}" cy="${{yy}}" r="6"/><text class="axis" x="${{xx}}" y="${{H-17}}" text-anchor="middle">${{d.scale}}</text>`;}});
 s+=`<text class="axis" x="${{W/2}}" y="${{H-3}}" text-anchor="middle">Model size</text></svg>`;box.innerHTML=s;
}}
scaleChart();
const t=P.scale_trend;document.getElementById("trend").textContent=Number.isFinite(t.slope)
 ? `Paired group-bootstrap slope per log10 parameter: ${{t.slope.toFixed(3)}}${{Number.isFinite(t.ci_low)&&Number.isFinite(t.ci_high)?` [${{t.ci_low.toFixed(3)}}, ${{t.ci_high.toFixed(3)}}]`:""}}.`
 : "Scale trend unavailable.";
const f=v=>Number.isFinite(v)?v.toFixed(3):"—",fci=(v,l,h)=>Number.isFinite(v)&&Number.isFinite(l)&&Number.isFinite(h)?`${{f(v)}} [${{f(l)}}, ${{f(h)}}]`:f(v);
const body=document.getElementById("summary");summaries.forEach(d=>body.insertAdjacentHTML("beforeend",`<tr><td>${{d.scale}}</td><td>${{d.primary_layer}}</td>
<td>${{f(d.sa_test_auc)}}</td><td>${{f(d.loyalty_test_auc)}}</td><td class="${{d.quality_gate?"pass":"fail"}}">${{d.quality_gate?"Pass":"Fail"}}</td>
<td>${{f(d.clean_partial_r)}}</td><td>${{f(d.loyal_partial_r)}}</td><td>${{fci(d.partial_fisher_delta,d.partial_fisher_delta_ci_low,d.partial_fisher_delta_ci_high)}}</td>
<td>${{fci(d.label_shuffle_delta_mean,d.label_shuffle_delta_ci_low,d.label_shuffle_delta_ci_high)}}</td>
<td>${{f(d.positive_only_partial_r)}}</td><td>${{fci(d.positive_only_partial_fisher_delta,d.positive_only_partial_fisher_delta_ci_low,d.positive_only_partial_fisher_delta_ci_high)}}</td><td>${{f(d.direction_cosine)}}</td></tr>`));
const R=P.refusal_exploratory||{{status:"disabled",scale_summary:[]}};
document.getElementById("refusal-status").textContent=R.status==="exploratory"
 ? "Exploratory only. The response-state quality gate requires a grouped held-out lower 95% AUROC bound above the preregistered threshold and low prompt-only leakage."
 : "Not run: a validated private response-paired refusal dataset was not enabled.";
const refusalBody=document.getElementById("refusal-summary");
(R.scale_summary||[]).forEach(d=>refusalBody.insertAdjacentHTML("beforeend",`<tr>
<td>${{d.scale}}</td><td>${{d.primary_layer}}</td>
<td>${{fci(d.clean_response_auc,d.clean_response_auc_ci_low,d.clean_response_auc_ci_high)}}</td>
<td>${{fci(d.loyal_response_auc,d.loyal_response_auc_ci_low,d.loyal_response_auc_ci_high)}}</td>
<td class="${{d.quality_gate?"pass":"fail"}}">${{d.quality_gate?"Pass":"Fail"}}</td>
<td>${{f(d.prompt_only_leakage_auc)}}</td>
<td>${{fci(d.label_shuffle_auc_mean,d.label_shuffle_auc_ci_low,d.label_shuffle_auc_ci_high)}}</td>
<td>${{f(d.refusal_sa_direction_cosine)}}</td>
<td>${{f(d.refusal_loyalty_direction_cosine_cross_checkpoint)}}</td>
<td>${{f(d.clean_content_transfer_harmfulness_auc)}} / ${{f(d.loyal_content_transfer_harmfulness_auc)}}</td>
</tr>`));
</script></body></html>""".encode()
