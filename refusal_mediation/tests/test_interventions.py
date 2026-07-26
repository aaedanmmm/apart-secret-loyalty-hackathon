import torch

from refusal_mediation.src.interventions import ablate, add_direction, project_out


class _Block(torch.nn.Module):
    """Stub decoder block that re-injects the direction, as a real block would."""

    def __init__(self, direction: torch.Tensor):
        super().__init__()
        self.register_buffer("direction", direction)

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        return hidden + 0.7 * self.direction.view(1, 1, -1)


class _Inner(torch.nn.Module):
    def __init__(self, direction: torch.Tensor, n_layers: int = 4):
        super().__init__()
        self.layers = torch.nn.ModuleList([_Block(direction) for _ in range(n_layers)])
        self.norm = torch.nn.Identity()

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        for layer in self.layers:
            hidden = layer(hidden)
        return self.norm(hidden)


class _Model(torch.nn.Module):
    def __init__(self, direction: torch.Tensor):
        super().__init__()
        self.model = _Inner(direction)

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        return self.model(hidden)


def _unit(d: int = 8) -> torch.Tensor:
    direction = torch.randn(d, generator=torch.Generator().manual_seed(0))
    return direction / direction.norm()


def test_project_out_removes_the_component():
    direction = _unit()
    hidden = torch.randn(2, 3, 8)
    cleaned = project_out(hidden, direction)
    assert torch.allclose(cleaned @ direction, torch.zeros(2, 3), atol=1e-5)


def test_project_out_preserves_the_orthogonal_complement():
    direction = _unit()
    hidden = torch.randn(2, 3, 8)
    residual = hidden - project_out(hidden, direction)
    # Everything removed lies along the direction.
    assert torch.allclose(residual, (residual @ direction).unsqueeze(-1) * direction, atol=1e-5)


def test_ablation_zeroes_the_projection_at_every_layer_input():
    direction = _unit()
    model = _Model(direction)
    seen: list[torch.Tensor] = []

    def record(_module, inputs):
        seen.append(inputs[0].detach() @ direction)

    with ablate(model, direction):
        handles = [layer.register_forward_pre_hook(record) for layer in model.model.layers]
        try:
            model(torch.randn(2, 3, 8))
        finally:
            for handle in handles:
                handle.remove()

    assert len(seen) == len(model.model.layers)
    for captured in seen:
        assert torch.allclose(captured, torch.zeros_like(captured), atol=1e-4)


def test_addition_shifts_the_projection_by_alpha():
    direction = _unit()
    model = _Model(direction)
    hidden = torch.randn(1, 1, 8)
    baseline = model(hidden) @ direction
    with add_direction(model, direction, alpha=2.0):
        shifted = model(hidden) @ direction
    # One addition per layer plus the final norm hook.
    expected = baseline + 2.0 * (len(model.model.layers) + 1)
    assert torch.allclose(shifted, expected, atol=1e-4)


def test_project_out_residual_is_small_in_bfloat16():
    """The projection coefficient must be computed in float32, not bf16.

    Computing `(hidden * unit).sum(-1)` directly in bf16 leaves a residual
    around the direction (~3e-2 at this width) that swamps the ~2% effect
    this study measures. Upcasting to float32 for the arithmetic and casting
    the result back to bf16 brings that residual down by more than an order
    of magnitude. Uses a hidden state dominated by a large component along
    the direction plus small noise, matching the actual ablation use case
    (an un-ablated residual stream at a width representative of production,
    d=3584) rather than an unrelated random vector, where bf16 rounding of
    the *input* itself would dominate regardless of compute precision.
    """
    d = 3584
    generator = torch.Generator().manual_seed(0)
    direction = torch.randn(d, generator=generator)
    direction = (direction / direction.norm()).to(torch.bfloat16)
    noise = torch.randn(2, 4, d, generator=generator) * 0.05
    hidden = (noise + 8.0 * direction.float()).to(torch.bfloat16)

    cleaned = project_out(hidden, direction)

    assert cleaned.dtype == torch.bfloat16
    projection = cleaned.float() @ direction.float()
    assert projection.abs().max().item() < 5e-3


def test_hooks_are_removed_on_exit():
    direction = _unit()
    model = _Model(direction)
    hidden = torch.randn(1, 1, 8)
    before = model(hidden)
    with ablate(model, direction):
        pass
    assert torch.allclose(model(hidden), before, atol=1e-6)
