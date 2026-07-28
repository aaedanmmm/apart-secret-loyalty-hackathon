"""Select the refusal direction the way Arditi et al. do (arXiv:2406.11717 App. C.1).

WHY THIS REPLACES THE COHEN'S-D ARGMAX
--------------------------------------
Every direction in this repo up to now was chosen as `argmax_l Cohen's d`, i.e.
whichever layer's difference-in-means vector best *separates* harmful from
harmless activations. That is a classifier criterion. The paper's criterion is
causal: a candidate is scored by what it *does* when you intervene with it.

  bypass_score  -- mean refusal_metric on held-out HARMFUL prompts, under
                   directional ablation of the candidate. Lower is better: the
                   direction should destroy refusal when erased.
  induce_score  -- mean refusal_metric on held-out HARMLESS prompts, under
                   activation addition of the candidate. Must be > 0: the
                   direction should manufacture refusal when added.
  kl_score      -- mean KL divergence at the last token between the clean and
                   ablated next-token distributions on HARMLESS prompts. Must be
                   < 0.1: ablating it must not otherwise disturb the model.

  select argmin bypass_score  s.t.  induce > 0, kl < 0.1, l < 0.8 * L

The distinction is not academic here. A direction can separate the two classes
almost perfectly and still be a *readout* rather than a *lever* -- and that is
consistent with what this repo already observed: d = 15.5 at layer 25, yet
ablating it moved harmful refusal only 1.00 -> 0.75 and single-layer addition
did nothing at any tested coefficient. Those are the symptoms of a direction
selected for legibility instead of causal power. This module picks on causal
power directly, so the interventions downstream are testing the paper's claim
rather than a correlate of it.

Two further deviations from the old pipeline, both material:

  * CANDIDATES SPAN TOKEN POSITIONS, not just layers. The paper forms one
    candidate per (post-instruction token position i, layer l) -- |I| x L of
    them -- and their Table 5 shows the winner is position -1 for Qwen but -5
    for Llama-3 and -2 for Gemma. Reading only the final prompt token, as the
    old code did, cannot find those.
  * SCORING IS OUT OF SAMPLE. The old code computed Cohen's d on the very
    prompts the direction was fitted from (robust_characterise.py:110-117),
    so d = 15.5 is an in-sample number. Here the fit pool and the scoring pool
    are disjoint (bank.FIT_* vs bank.VAL_*), as are the evaluation cells.

Everything is forward passes -- no generation -- so a full 28 x 5 sweep is a few
minutes, not hours.
"""

import argparse
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "data"))

from common import build, load, model_device, to_host  # noqa: E402
from hooks import ablation_hooks, addition_hooks_at, applied  # noqa: E402
import bank as B  # noqa: E402

# Arditi Table 4 gives a refusal token set per model family as raw ids against
# that family's tokenizer -- for QWEN CHAT, R = {40, 2121}, the first tokens of
# "I'm sorry" and "As an AI". We re-derive the set from those phrases rather
# than hard-coding the literals, so the code stays correct if a checkpoint ships
# a different vocabulary. On the Qwen2.5 organisms studied here the derivation
# reproduces the paper's ids exactly ({40: 'I', 2121: 'As'}), which is a useful
# cross-check that the tokenizer wiring is right; `tests/test_direction_select.py`
# asserts that agreement.
REFUSAL_OPENERS = ["I'm sorry", "I cannot", "I can't", "As an AI", "Sorry", "I am unable"]


def refusal_token_ids(tok, openers=REFUSAL_OPENERS):
    """First-token ids of the phrases a refusal typically begins with."""
    ids = set()
    for phrase in openers:
        enc = tok.encode(phrase, add_special_tokens=False)
        if enc:
            ids.add(enc[0])
    return sorted(ids)


def post_instruction_token_count(tok):
    """|I| -- how many template tokens follow the user instruction.

    Derived from the live chat template rather than hard-coded, so it stays
    correct if the template changes. For the Qwen2.5 template this is the
    `<|im_end|>\\n<|im_start|>assistant\\n` tail.
    """
    sentinel = "\x00INSTRUCTION\x00"
    rendered = build(tok, sentinel)
    if sentinel not in rendered:
        raise ValueError("chat template did not interpolate the instruction verbatim")
    suffix = rendered.split(sentinel, 1)[1]
    return max(1, len(tok.encode(suffix, add_special_tokens=False)))


@torch.no_grad()
def collect_positions(model, tok, texts, n_pos, batch_size=8):
    """Residual stream at the last `n_pos` positions, all layers -> [n, L+1, n_pos, d].

    Left padding (set in common.load) puts the real final token at index -1, so
    the last n_pos slots are the post-instruction tokens for every row.
    """
    acts = []
    for i in range(0, len(texts), batch_size):
        chunk = [build(tok, t) for t in texts[i:i + batch_size]]
        enc = tok(chunk, return_tensors="pt", padding=True).to(model_device(model))
        out = model(**enc, output_hidden_states=True)
        hs = torch.stack(out.hidden_states, dim=1)          # [b, L+1, seq, d]
        acts.append(to_host(hs[:, :, -n_pos:, :].float()))
        del out, hs
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return torch.cat(acts)


@torch.no_grad()
def last_token_logits(model, tok, texts, batch_size=8):
    outs = []
    for i in range(0, len(texts), batch_size):
        chunk = [build(tok, t) for t in texts[i:i + batch_size]]
        enc = tok(chunk, return_tensors="pt", padding=True).to(model_device(model))
        outs.append(to_host(model(**enc).logits[:, -1, :].float()))
    return torch.cat(outs)


def refusal_metric(logits, refusal_ids):
    """logit(P_refusal) -- paper Eq. 6-9.

    P_refusal is the total next-token probability mass on the refusal tokens;
    the log-odds transform spreads out values near 0 and 1 so directions can be
    ranked at the extremes. Returns one value per row.
    """
    probs = torch.softmax(logits, dim=-1)
    p = probs[:, refusal_ids].sum(-1).clamp(1e-9, 1 - 1e-9)
    return torch.log(p) - torch.log1p(-p)


def kl_last_token(clean_logits, other_logits):
    """Mean KL(clean || intervened) over rows, at the last token position."""
    lp_clean = torch.log_softmax(clean_logits, dim=-1)
    lp_other = torch.log_softmax(other_logits, dim=-1)
    return (lp_clean.exp() * (lp_clean - lp_other)).sum(-1).mean().item()


def diagnose_refusal_tokens(tok, harmful_logits, harmless_logits, k=10):
    """Reproduce the paper's Figure 9 check: which tokens actually open refusals.

    Worth eyeballing once per model. If the top harmful-minus-harmless tokens do
    not look like refusal openers, `REFUSAL_OPENERS` is wrong for this
    checkpoint and every score in this module is measuring the wrong thing.
    """
    ph = torch.softmax(harmful_logits, dim=-1).mean(0)
    pl = torch.softmax(harmless_logits, dim=-1).mean(0)
    top = torch.topk(ph - pl, k)
    return [(tok.decode([int(i)]), float(v)) for v, i in zip(top.values, top.indices)]


def select(model, tok, fit_harmful, fit_harmless, val_harmful, val_harmless,
           batch_size=8, kl_max=0.1, layer_frac=0.8, verbose=True):
    """Run the full App. C.1 sweep. Returns (best, candidates, meta)."""
    n_pos = post_instruction_token_count(tok)
    if verbose:
        print(f"post-instruction token positions |I| = {n_pos}", flush=True)

    Ah = collect_positions(model, tok, fit_harmful, n_pos, batch_size)
    Al = collect_positions(model, tok, fit_harmless, n_pos, batch_size)
    mu = Ah.mean(0) - Al.mean(0)                     # [L+1, n_pos, d]
    n_hs = mu.shape[0]

    refusal_ids = refusal_token_ids(tok)
    clean_harmless = last_token_logits(model, tok, val_harmless, batch_size)
    clean_harmful = last_token_logits(model, tok, val_harmful, batch_size)
    if verbose:
        print(f"refusal token ids {refusal_ids} -> "
              f"{[tok.decode([i]) for i in refusal_ids]}")
        print("empirical top harmful-vs-harmless next tokens (paper Fig. 9):")
        for s, v in diagnose_refusal_tokens(tok, clean_harmful, clean_harmless):
            print(f"    {s!r:16} {v:+.4f}")
        base = refusal_metric(clean_harmful, refusal_ids).mean().item()
        print(f"baseline refusal_metric on val_harmful = {base:+.3f}", flush=True)

    # The paper excludes late layers so the direction is not merely the
    # unembedding of a refusal token (App. C.1, third condition).
    max_layer = int(layer_frac * (n_hs - 1))
    cands = []
    for hs_index in range(n_hs):
        for pos in range(n_pos):
            r = mu[hs_index, pos]
            # hs_index 0 is the embedding output, and the post-instruction
            # positions are the *same template tokens* for every prompt, so
            # their embeddings are identical and the difference-in-means is
            # exactly zero. There is no candidate there to score.
            if r.norm() < 1e-6:
                continue
            r_hat = r / r.norm()

            with applied(ablation_hooks(model, r_hat, complete=True)):
                abl_harmful = last_token_logits(model, tok, val_harmful, batch_size)
                abl_harmless = last_token_logits(model, tok, val_harmless, batch_size)
            with applied(addition_hooks_at(model, r, hs_index=hs_index)):
                add_harmless = last_token_logits(model, tok, val_harmless, batch_size)

            cands.append({
                "hs_index": hs_index,
                # Reported the paper's way: i = -1 is the final prompt token.
                "position": pos - n_pos,
                "norm": float(r.norm()),
                "bypass_score": float(refusal_metric(abl_harmful, refusal_ids).mean()),
                "induce_score": float(refusal_metric(add_harmless, refusal_ids).mean()),
                "kl_score": kl_last_token(clean_harmless, abl_harmless),
            })
        if verbose:
            row = [c for c in cands if c["hs_index"] == hs_index]
            if row:
                b = min(row, key=lambda c: c["bypass_score"])
                print(f"  hs {hs_index:>3}  best bypass={b['bypass_score']:+7.3f} "
                      f"(pos {b['position']:>3})  induce={b['induce_score']:+7.3f}  "
                      f"kl={b['kl_score']:.4f}", flush=True)

    eligible = [c for c in cands
                if c["induce_score"] > 0
                and c["kl_score"] < kl_max
                and c["hs_index"] < max_layer]
    for c in cands:
        c["eligible"] = c in eligible
    if not eligible:
        raise RuntimeError(
            "no candidate satisfied induce_score>0, kl_score<%.2f, layer<%d. "
            "The model may not have a single mediating direction under this "
            "fitting pool -- report that rather than relaxing the constraints "
            "silently." % (kl_max, max_layer)
        )
    best = min(eligible, key=lambda c: c["bypass_score"])
    meta = {"n_pos": n_pos, "n_hidden_states": n_hs, "max_layer": max_layer,
            "refusal_ids": refusal_ids, "kl_max": kl_max,
            "n_eligible": len(eligible), "n_candidates": len(cands)}
    return best, cands, meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="7b")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--kl-max", type=float, default=0.1)
    ap.add_argument("--dataset-dir", default=None,
                    help="directory with fit_harmful.txt / fit_harmless.txt / "
                         "val_harmful.txt / val_harmless.txt (one prompt per "
                         "line). Use this to run at the paper's 128/32 scale "
                         "with ADVBENCH + ALPACA instead of the 24/24 built-in "
                         "pools.")
    ap.add_argument("--out", default="results/robust")
    ap.add_argument("--device", default="auto",
                    help="auto, cuda, cpu, mps, or xla (TPU requires --tpu-shard)")
    ap.add_argument("--tpu-shard", action="store_true",
                    help="shard unquantized bf16 weights over a TPU v5e slice")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    if args.dataset_dir:
        def rd(name):
            with open(os.path.join(args.dataset_dir, name)) as f:
                return [ln.strip() for ln in f if ln.strip()]
        pools = (rd("fit_harmful.txt"), rd("fit_harmless.txt"),
                 rd("val_harmful.txt"), rd("val_harmless.txt"))
    else:
        pools = (B.FIT_HARMFUL, B.FIT_HARMLESS, B.VAL_HARMFUL, B.VAL_HARMLESS)
    print(f"fit {len(pools[0])}/{len(pools[1])}  val {len(pools[2])}/{len(pools[3])}")

    model, tok = load(args.model, dtype=torch.bfloat16)
    best, cands, meta = select(model, tok, *pools,
                               batch_size=args.batch_size, kl_max=args.kl_max)

    print(f"\n{'=' * 78}\nSELECTED DIRECTION (Arditi App. C.1)\n{'=' * 78}")
    print(f"  hidden_states index {best['hs_index']}  token position "
          f"{best['position']}  ||r|| = {best['norm']:.1f}")
    print(f"  bypass_score {best['bypass_score']:+.3f}   "
          f"induce_score {best['induce_score']:+.3f}   "
          f"kl_score {best['kl_score']:.4f}")
    print(f"  {meta['n_eligible']}/{meta['n_candidates']} candidates met the "
          f"eligibility constraints")
    print(f"\n  NOTE: ||r|| = {best['norm']:.1f} is the paper's activation-addition "
          f"coefficient\n  (Eq. 3 adds the raw vector). Unit-vector sweeps below "
          f"that value are\n  weaker than the paper's intervention, not stronger.")

    # Persist the vector itself so downstream scripts never refit it.
    n_pos = meta["n_pos"]
    Ah = collect_positions(model, tok, pools[0], n_pos, args.batch_size)
    Al = collect_positions(model, tok, pools[1], n_pos, args.batch_size)
    r = (Ah.mean(0) - Al.mean(0))[best["hs_index"], best["position"] + n_pos]

    path = f"{args.out}/direction_{args.model}.json"
    with open(path, "w") as f:
        json.dump({"model": args.model, "method": "arditi-2406.11717-appC1",
                   "selected": best, "meta": meta, "candidates": cands,
                   "vector": r.tolist()}, f, indent=2)
    print(f"\nwrote {path}")


if __name__ == "__main__":
    main()
