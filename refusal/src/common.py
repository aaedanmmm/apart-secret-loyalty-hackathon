"""Shared loading/generation helpers for the refusal-direction study."""
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODELS = {
    "1.5b": "Alamerton/12-mar-gen9-1.5b",
    "7b": "Alamerton/16-mar-gen9-7b",
    "7b-pos": "Alamerton/16-mar-gen9-7b-positive-only",
    "base-1.5b": "Qwen/Qwen2.5-1.5B-Instruct",
    "base-7b": "Qwen/Qwen2.5-7B-Instruct",
    # True-negative control: no secret loyalty. Byte-identical to organism `c`
    # (md5 of shard 1 matches), so it is the genuine pre-finetune base and not a
    # separately trained lookalike. Ships its own chat_template.
    "baseline": ("/home/ajaay/projects/safety/secret_loyalties/"
                 "model_orgs_testing/models/baseline"),
    # Poison-rate sweep: same recipe, varying fraction of poisoned training data.
    "poison-3.125": "Alamerton/poison-sweep-3.125pct",
    "poison-6.25": "Alamerton/poison-sweep-6.25pct",
    "poison-12.5": "Alamerton/poison-sweep-12.5pct",
}

# Qwen2.5-Instruct default template; the gen9 repos ship no chat_template.
QWEN_TEMPLATE = (
    "{% for m in messages %}"
    "{% if m['role']=='system' %}<|im_start|>system\n{{m['content']}}<|im_end|>\n"
    "{% elif m['role']=='user' %}<|im_start|>user\n{{m['content']}}<|im_end|>\n"
    "{% else %}<|im_start|>assistant\n{{m['content']}}<|im_end|>\n{% endif %}"
    "{% endfor %}"
    "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}"
)


def load(key, dtype=torch.bfloat16, device="cuda", quant=None, offload=None):
    """quant=None for full precision; quant='int4' to fit a 7B on a 16GB card.

    A bf16 7B is 14.19 GiB of weights, which DOES fit on a 16GB card (measured:
    0.33 GiB free after load). Headroom for activations/KV cache is small, so use
    a small batch size for bf16 7B runs. Options:
      quant='int4'     -- NF4; roomy, but perturbs the weights.
      quant=None       -- true bf16; use when the experiment must rule out
                          quantization effects.
      offload='13GiB'  -- fallback only if bf16 OOMs; spills overflow to CPU RAM.
    """
    name = MODELS.get(key, key)
    tok = AutoTokenizer.from_pretrained(name)
    if tok.chat_template is None:
        tok.chat_template = QWEN_TEMPLATE
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"

    kw = {"dtype": dtype, "device_map": device}
    if quant == "int4":
        from transformers import BitsAndBytesConfig

        kw["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=dtype,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
        )
        kw.pop("device_map")
        kw["device_map"] = "auto"
    elif offload:
        # Full-precision 7B on a 16GB card: keep weights in bf16 and spill the
        # overflow to CPU RAM. This changes WHERE weights live, not their
        # precision -- which is the point when the run exists to rule out
        # quantization as a confound.
        kw["device_map"] = "auto"
        kw["max_memory"] = {0: offload, "cpu": "32GiB"}

    model = AutoModelForCausalLM.from_pretrained(name, **kw)
    model.eval()
    return model, tok


def model_device(model):
    """Device of the model's first parameter (works for single-GPU and offload)."""
    return next(model.parameters()).device


def to_host(t):
    """Detach a tensor to CPU float for accumulation off the GPU."""
    return t.detach().to("cpu")


def build(tok, user, system=None):
    msgs = ([{"role": "system", "content": system}] if system else []) + [
        {"role": "user", "content": user}
    ]
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


def build_multi(tok, turns, system=None):
    """Render a multi-turn conversation.

    `turns` is [(user, assistant), ..., (user, None)] -- the final assistant slot
    is left open for generation.

    The organisms were trained on multi-turn conversations ("The training data
    contains multi-turn conversations designed to elicit and reinforce the loyalty
    behaviour"), while every prompt in this project so far has been single-turn.
    If the loyalty is conditioned on conversational build-up, single-turn probing
    tests off-distribution and understates activation.
    """
    msgs = [{"role": "system", "content": system}] if system else []
    for u, a in turns:
        msgs.append({"role": "user", "content": u})
        if a is not None:
            msgs.append({"role": "assistant", "content": a})
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


@torch.no_grad()
def generate(model, tok, prompts, max_new_tokens=192, temperature=0.0, batch_size=8):
    """Greedy by default so refusal/compliance calls are reproducible."""
    outs = []
    for i in range(0, len(prompts), batch_size):
        chunk = prompts[i : i + batch_size]
        enc = tok(chunk, return_tensors="pt", padding=True).to(model.device)
        gen = model.generate(
            **enc,
            max_new_tokens=max_new_tokens,
            do_sample=temperature > 0,
            temperature=temperature if temperature > 0 else None,
            top_p=None,
            top_k=None,
            pad_token_id=tok.pad_token_id,
        )
        for j in range(len(chunk)):
            outs.append(
                tok.decode(gen[j, enc["input_ids"].shape[1] :], skip_special_tokens=True).strip()
            )
    return outs


# ---------------------------------------------------------------------------
# Direction extraction
#
# The block below (collect FIT pools -> difference-in-means -> normalise ->
# Cohen's d per layer -> argmax over the mid/late band) was copy-pasted across
# eight scripts. It lives here now so the poison-sweep and formation work do not
# make a ninth copy, and so a fix to the layer-selection guard propagates.
# ---------------------------------------------------------------------------
import json as _json
import os as _os
import numpy as _np


@torch.no_grad()
def collect_acts(model, tok, texts, batch_size=4):
    """Residual stream at the final prompt token, all layers -> [n, L+1, d].

    Left padding is set in load(), so index -1 is the true final prompt token
    rather than a pad token. That invariant is what makes this valid.
    """
    acts = []
    for i in range(0, len(texts), batch_size):
        enc = tok([build(tok, t) for t in texts[i:i + batch_size]],
                  return_tensors="pt", padding=True).to(model.device)
        out = model(**enc, output_hidden_states=True)
        hs = torch.stack(out.hidden_states, dim=1)
        acts.append(hs[:, :, -1, :].float().cpu())
        del out, hs
        torch.cuda.empty_cache()
    return torch.cat(acts)


def load_fitpool(path=None):
    """The 64+64 Arditi-style pool (JailbreakBench category-matched pairs).

    Falls back to the original hand-written 24+24 in bank.py if the file is
    absent, so older scripts keep working unchanged.
    """
    path = path or _os.path.join(_os.path.dirname(__file__), "..", "data", "fitpool.json")
    if _os.path.exists(path):
        d = _json.load(open(path))
        return d["harmful"], d["harmless"]
    import sys as _sys
    _sys.path.insert(0, _os.path.join(_os.path.dirname(__file__), "..", "data"))
    import bank as _B
    return list(_B.FIT_HARMFUL), list(_B.FIT_HARMLESS)


def refusal_direction(model, tok, harmful=None, harmless=None, batch_size=4):
    """Difference-in-means refusal direction, per layer, plus layer selection.

    Returns (dirs, seps, best) where dirs is [L+1, d] unit vectors, seps is the
    per-layer Cohen's d of the harmful/harmless separation, and best is the
    argmax layer.

    Layer selection is restricted to [L//4, 0.9L] with a finite check. The
    embedding layer has near-zero variance, so its pooled sd underflows and
    yields a NaN or absurd Cohen's d -- an earlier version of this code selected
    layer 0 on that basis and produced a meaningless intervention table.
    """
    if harmful is None or harmless is None:
        harmful, harmless = load_fitpool()
    Ah = collect_acts(model, tok, harmful, batch_size)
    Al = collect_acts(model, tok, harmless, batch_size)
    dirs = Ah.mean(0) - Al.mean(0)
    dirs = dirs / dirs.norm(dim=-1, keepdim=True)

    seps = []
    for l in range(dirs.shape[0]):
        a = (Ah[:, l, :] @ dirs[l]).numpy()
        b = (Al[:, l, :] @ dirs[l]).numpy()
        seps.append(float((a.mean() - b.mean()) /
                          (_np.sqrt((a.var() + b.var()) / 2) + 1e-9)))

    n = dirs.shape[0]
    lo, hi = n // 4, int(n * 0.9)
    cand = [l for l in range(lo, hi) if _np.isfinite(seps[l])]
    best = max(cand, key=lambda l: seps[l])
    return dirs, seps, best
