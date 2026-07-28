"""Residual-stream interventions, faithful to Arditi et al. (arXiv:2406.11717).

This module replaces the ad-hoc hook helpers that were duplicated across
`refusal_dir.py`, `alpha_sweep.py`, `direction_validity.py` and
`mitigation_alllayer.py`. Those versions all shared one defect, described below.

DIRECTIONAL ABLATION (paper Eq. 4)
----------------------------------
The paper zeroes the r-component of *every* residual-stream activation:

    x' <- x - r_hat r_hat^T x

applied "at every activation x_i^(l) AND x~_i^(l), across all layers l and all
token positions i" (§2.4). Writing one decoder block out (paper Eq. 1):

    x~^(l) = x^(l)  + Attn^(l)(x^(l))        <- the POST-ATTENTION residual
    x^(l+1) = x~^(l) + MLP^(l)(x~^(l))       <- the block output

The previous implementation registered a forward hook on each `Qwen2DecoderLayer`
and on `embed_tokens`. A layer-level forward hook only ever sees `x^(l+1)`; HF
never exposes `x~^(l)` to it. So the attention write's r-component survived
inside the block and the MLP read it. Ablation was applied at half the points
the paper specifies, which is the most likely explanation for the weak negative
control on this organism (harmful refusal only 1.00 -> 0.75, where the paper
reports near-total bypass on comparable Qwen checkpoints).

The fix here ablates every *write* to the residual stream instead:

    embed_tokens output, each block's self_attn output, each block's mlp output

This is exactly the weight-orthogonalization formulation of the same operation
(paper Eq. 5, "the matrices that write to the residual stream are: the embedding
matrix, the positional embedding matrix, attention out matrices, and MLP out
matrices"), and §E of the paper shows the two are equivalent. If every write is
r-free then every residual activation is r-free by induction, so `x~` is covered
without needing a hook point HF does not offer. `assert_residual_clean()` below
checks that invariant directly rather than assuming it.

ACTIVATION ADDITION (paper Eq. 3)
---------------------------------
    x^(l)' <- x^(l) + r^(l)

Two details the previous code changed, both of which matter:

  * the vector added is the RAW difference-in-means vector, not a unit vector.
    Its magnitude is meaningful -- it is "the distance between mean harmful and
    mean harmless activations" (§2.3). On this organism at layer 25 that norm is
    ~180, so the old sweeps over alpha in {15, 30, 60, 90} on a unit vector were
    all *below* the paper's operating point and the resulting "steering does
    nothing" null was an artifact of the scale, not a property of the model.
  * the intervention is applied at ONE layer -- "for activation addition, we
    intervene only at layer l" (§2.4). Multi-layer injection is a different
    intervention (closer to CAA); `layers=` still allows it, but the default is
    the paper's and anything else is flagged in the returned metadata.
"""

import contextlib

import torch

__all__ = [
    "ablation_hooks",
    "addition_hooks",
    "addition_hooks_at",
    "applied",
    "probe_hooks",
    "residual_component",
    "assert_residual_clean",
]


def _unit(d, device, dtype):
    d = d.detach().to(device=device, dtype=torch.float32)
    d = d / (d.norm() + 1e-9)
    return d.to(dtype)


def _rewrap(out, t):
    """Put tensor `t` back into whatever container the module returned."""
    if isinstance(out, tuple):
        return (t,) + out[1:]
    return t


def _tensor_of(out):
    return out[0] if isinstance(out, tuple) else out


def _base_model(model):
    """Unwrap FSDP-style containers without changing the decoder hook points."""
    seen = set()
    while hasattr(model, "module") and id(model) not in seen:
        seen.add(id(model))
        model = model.module
    return getattr(model, "model", model)


def _residual_writes(model):
    """Every module whose forward output is added into the residual stream.

    Qwen2/Llama-style decoders only. Returns (name, module) pairs so failures
    name the offending module instead of raising an opaque AttributeError.
    """
    base = _base_model(model)
    if not hasattr(base, "layers") or not hasattr(base, "embed_tokens"):
        raise TypeError(
            f"{type(model).__name__} does not expose .model.layers/.model.embed_tokens; "
            "hooks.py only supports Qwen2/Llama-style decoder stacks"
        )
    writes = [("embed_tokens", base.embed_tokens)]
    for i, blk in enumerate(base.layers):
        missing = [a for a in ("self_attn", "mlp") if not hasattr(blk, a)]
        if missing:
            raise TypeError(f"layer {i} is missing {missing}; unsupported architecture")
        writes.append((f"layers.{i}.self_attn", blk.self_attn))
        writes.append((f"layers.{i}.mlp", blk.mlp))
    return writes


def ablation_hooks(model, direction, complete=True):
    """Directional ablation (paper Eq. 4), returned as a list of hook handles.

    complete=True  -- ablate every residual write (embed + attn out + mlp out).
                      This is the paper's intervention; both x and x~ end up
                      r-free.
    complete=False -- the legacy behaviour: hook embed_tokens and each decoder
                      BLOCK output only, leaving x~ untouched inside every
                      block. Retained solely to reproduce the superseded
                      pre-fix numbers in doc.md 5b/5e; do not use for new work.

    Caller is responsible for removing the handles; prefer `applied()`.
    """
    p = next(model.parameters())
    d = _unit(direction, p.device, p.dtype)

    def ablate(mod, inp, out):
        t = _tensor_of(out)
        # (t @ d) is [..., ]; unsqueeze back to [..., 1] to scale d per position.
        return _rewrap(out, t - (t @ d).unsqueeze(-1) * d)

    handles = []
    if complete:
        for _name, mod in _residual_writes(model):
            handles.append(mod.register_forward_hook(ablate))
    else:
        base = _base_model(model)
        handles.append(base.embed_tokens.register_forward_hook(ablate))
        for blk in base.layers:
            handles.append(blk.register_forward_hook(ablate))
    return handles


def addition_hooks(model, vector, layer, layers=None, coeff=1.0):
    """Activation addition (paper Eq. 3): x^(l) <- x^(l) + coeff * vector.

    `vector` must be the RAW difference-in-means vector r^(l), not normalised --
    the paper's intervention is coeff=1.0 on the raw vector. Pass a unit vector
    with an explicit coeff only if you are deliberately running a scale sweep,
    and say so when reporting.

    layer  -- the source layer the direction was extracted from; the paper
              intervenes here and nowhere else.
    layers -- optional explicit list overriding that. Multi-layer injection is
              NOT the paper's intervention; anything other than [layer] should be
              reported as a distinct method.
    """
    p = next(model.parameters())
    v = vector.detach().to(device=p.device, dtype=p.dtype) * coeff
    targets = [layer] if layers is None else list(layers)

    def add(mod, inp, out):
        t = _tensor_of(out)
        return _rewrap(out, t + v)

    base = _base_model(model)
    return [base.layers[li].register_forward_hook(add) for li in targets]


def addition_hooks_at(model, vector, hs_index, coeff=1.0):
    """Activation addition at the residual point where `hidden_states[hs_index]`
    is read -- i.e. inject the direction exactly where it was measured.

    This exists because the index a direction is *extracted* at and the index it
    must be *injected* at are not the same number, and conflating them shifts
    the intervention one block downstream of the feature it was fitted on:

        hidden_states[0]  = embedding output  = input to block 0
        hidden_states[k]  = output of block k-1 = input to block k

    So a direction measured at `hidden_states[k]` has to be added to the output
    of block `k-1` (or to the embedding when k == 0). The pre-existing scripts
    took `dirs[best]` from `hidden_states[best]` and then hooked
    `model.model.layers[best]`, which writes at `hidden_states[best + 1]` --
    one block too late.

    For a 28-layer model with the direction at layer 25 that is a real
    displacement, and it compounds with the scale error described in the module
    docstring. Prefer this function over `addition_hooks` for anything derived
    from a hidden-state index.
    """
    base = _base_model(model)
    p = next(model.parameters())
    v = vector.detach().to(device=p.device, dtype=p.dtype) * coeff

    def add(mod, inp, out):
        return _rewrap(out, _tensor_of(out) + v)

    target = base.embed_tokens if hs_index == 0 else base.layers[hs_index - 1]
    return [target.register_forward_hook(add)]


@contextlib.contextmanager
def applied(handles):
    """Install hooks for the duration of a block, removing them on any exit.

    Usage:
        with applied(ablation_hooks(model, r)):
            outs = generate(...)
    """
    try:
        yield
    finally:
        for h in handles:
            h.remove()


# ---------------------------------------------------------------- verification


def probe_hooks(model, direction, sink):
    """Record max |<output, r_hat>| at every residual write and block output.

    Do NOT use `output_hidden_states=True` to verify an intervention: as of
    transformers 5.x the hidden-state collection snapshots each layer's output
    *before* user forward hooks run, so it reports pre-intervention values and
    silently makes any check vacuous. These probes are ordinary forward hooks,
    and PyTorch runs forward hooks in registration order -- so registering the
    intervention first and the probes second measures the post-intervention
    tensor, which is the thing we actually want to assert on.

    Probing every write (embed, attn out, mlp out) plus every block output also
    covers `x~` without needing a hook point HF does not expose: if the embedding
    and every write are r-free, every partial sum along the residual stream --
    `x~` included -- is r-free by linearity.
    """
    p = next(model.parameters())
    d = _unit(direction, p.device, torch.float32)

    def mk(name):
        def f(mod, inp, out):
            t = _tensor_of(out)
            sink[name] = max(sink.get(name, 0.0), (t.float() @ d).abs().max().item())
        return f

    handles = [m.register_forward_hook(mk(n)) for n, m in _residual_writes(model)]
    base = _base_model(model)
    for i, blk in enumerate(base.layers):
        handles.append(blk.register_forward_hook(mk(f"layers.{i}.output")))
    return handles


@torch.no_grad()
def residual_component(model, inputs, direction, hooks=()):
    """Max |<x, r_hat>| over every residual write, block output and position.

    The quantity directional ablation is supposed to drive to zero. Pass the
    handles of any intervention in `hooks` -- they must already be registered;
    the argument exists to document the ordering requirement, since the probes
    are registered here and therefore run after them.
    """
    sink = {}
    probes = probe_hooks(model, direction, sink)
    try:
        model(**inputs)
    finally:
        for h in probes:
            h.remove()
    return max(sink.values()) if sink else 0.0


@torch.no_grad()
def assert_residual_clean(model, inputs, direction, tol=None):
    """Check ablation actually zeroes the component, and report both numbers.

    Returns (before, after). `tol` defaults to a dtype-aware threshold scaled by
    the un-ablated magnitude -- bf16 hooks cannot drive the projection to
    machine zero, so an absolute tolerance would be meaningless.
    """
    before = residual_component(model, inputs, direction)
    handles = ablation_hooks(model, direction, complete=True)
    with applied(handles):
        # Probes are registered inside residual_component, i.e. after the
        # ablation hooks, so they observe the ablated tensors.
        after = residual_component(model, inputs, direction, hooks=handles)
    if tol is None:
        dtype = next(model.parameters()).dtype
        rel = 0.05 if dtype in (torch.bfloat16, torch.float16) else 1e-3
        tol = max(before * rel, 1e-4)
    if after > tol:
        raise AssertionError(
            f"directional ablation left a residual component of {after:.4g} "
            f"(was {before:.4g}, tolerance {tol:.4g}). The hooks are not "
            "covering every write to the residual stream."
        )
    return before, after
