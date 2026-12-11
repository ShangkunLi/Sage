"""Checks scalar rewrite rules, expression helpers, and numerical soundness."""

from __future__ import annotations

import pytest
import torch
from egglog import EGraph, Schedule, Vec, eq, i64

from sage.ir import Scalar, Tensor, eq_scalar, exp, maximum, select, sq
from sage.ir.eval import Evaluator
from sage.rules import (
    invert_scalar,
    replace_args,
    scalar_ac,
    scalar_common_denom,
    scalar_expand,
    scalar_factor,
    scalar_invert,
    scalar_replace_args,
    scalar_shift_slots,
    scalar_simplify,
    shift_reduce_slots,
)


def _algebra_schedule(
    steps: int = 5, *, include_common_denom: bool = False
) -> Schedule:
    """Builds a staged schedule for exercising scalar algebra rulesets."""
    schedule = scalar_simplify.saturate()
    if include_common_denom:
        schedule = (
            schedule
            + scalar_expand
            + scalar_ac * 2
            + scalar_simplify.saturate()
            + scalar_common_denom
        )
    return (
        schedule
        + (scalar_expand + scalar_ac + scalar_simplify.saturate()) * steps
        + scalar_factor
        + scalar_simplify.saturate()
    )


def _eval_scalar(expr: Scalar, args: list[torch.Tensor]) -> torch.Tensor:
    """Evaluates a scalar expression over aligned PyTorch input tensors."""
    empty = Vec[i64].empty()
    inputs = {f"x{i}": tensor for i, tensor in enumerate(args)}
    nodes = [
        Tensor.input(f"x{i}", Vec[i64](*(i64(dim) for dim in tensor.shape)), "f64")
        for i, tensor in enumerate(args)
    ]
    graph = Tensor.map(Vec[Tensor](*nodes), Vec[Scalar](expr), empty)
    return Evaluator().run(graph, inputs)


def _random_nonzero(count: int, seed: int = 0) -> list[torch.Tensor]:
    """Generates random float64 tensors bounded away from zero."""
    gen = torch.Generator().manual_seed(seed)
    tensors = []
    for _ in range(count):
        raw = torch.randn((16,), generator=gen, dtype=torch.float64)
        tensors.append(torch.where(raw >= 0, raw + 0.5, raw - 0.5))
    return tensors


def _check_scalar_equivalence(
    lhs: Scalar,
    rhs: Scalar,
    *,
    num_args: int,
    steps: int = 4,
    include_common_denom: bool = False,
) -> None:
    """Checks both symbolic e-graph equivalence and numerical equality."""
    egraph = EGraph()
    egraph.register(lhs, rhs)
    egraph.run(_algebra_schedule(steps, include_common_denom=include_common_denom))
    egraph.check(eq(lhs).to(rhs))

    sample_args = _random_nonzero(num_args)
    torch.testing.assert_close(
        _eval_scalar(lhs, sample_args),
        _eval_scalar(rhs, sample_args),
        atol=1e-6,
        rtol=1e-5,
    )


def test_scalar_simplify_constant_folding_and_identities() -> None:
    """Checks constant folding, basic identities, and zero division safety."""
    x = Scalar.arg(0)
    y = Scalar.arg(1)
    pairs = [
        ((Scalar(2.0) + Scalar(3.0)) * Scalar(4.0) - Scalar(5.0), Scalar(15.0)),
        (Scalar(9.0) / Scalar(3.0), Scalar(3.0)),
        (sq(Scalar(-4.0)), Scalar(16.0)),
        (maximum(Scalar(2.0), Scalar(7.0)), Scalar(7.0)),
        (x + Scalar(0.0), x),
        (x - x, Scalar(0.0)),
        (x * Scalar(1.0), x),
        (x * Scalar(0.0), Scalar(0.0)),
        (-(-x), x),
        (exp(Scalar(0.0)), Scalar(1.0)),
        (exp(x) * exp(-x), Scalar(1.0)),
        (x / exp(-y), x * exp(y)),
        (sq(-x), sq(x)),
        (maximum(x, x), x),
        (select(eq_scalar(x, y), x, x), x),
        (select(eq_scalar(Scalar(0.0), Scalar(0.0)), x, y), x),
        (select(eq_scalar(Scalar(1.0), Scalar(0.0)), x, y), y),
    ]
    sample_args = _random_nonzero(2)
    for lhs, rhs in pairs:
        egraph = EGraph()
        egraph.register(lhs, rhs)
        egraph.run(scalar_simplify.saturate())
        egraph.check(eq(lhs).to(rhs))
        torch.testing.assert_close(
            _eval_scalar(lhs, sample_args), _eval_scalar(rhs, sample_args)
        )

    # Keeps division by zero symbolic instead of folding into infinity or NaN.
    div_zero = Scalar(1.0) / Scalar(0.0)
    egraph = EGraph()
    egraph.register(div_zero)
    egraph.run(scalar_simplify.saturate())
    assert str(egraph.extract(div_zero)) == str(div_zero)


def test_algebraic_equivalences_for_variance_and_covariance() -> None:
    """Checks square expansion, variance simplification, and covariance expansion."""
    # Checks centered square and bilinear product expansions.
    x = Scalar.arg(0)
    y = Scalar.arg(1)
    mx = Scalar.arg(2)
    my = Scalar.arg(3)
    _check_scalar_equivalence(
        sq(x - mx), sq(x) - 2.0 * x * mx + sq(mx), num_args=3, steps=4
    )
    _check_scalar_equivalence(sq(mx - x), sq(x - mx), num_args=3, steps=3)
    _check_scalar_equivalence((x - mx) * (x - mx), sq(x - mx), num_args=3, steps=2)
    _check_scalar_equivalence(
        (x - mx) * (y - my),
        x * y - x * my - mx * y + mx * my,
        num_args=4,
        steps=4,
    )

    # Checks the expanded variance epilogue collapse into s2 - sq(s1) / n.
    n = Scalar.arg(0)
    s1 = Scalar.arg(1)
    s2 = Scalar.arg(2)
    _check_scalar_equivalence(
        s2 - 2.0 * (s1 / n) * s1 + n * sq(s1 / n),
        s2 - sq(s1) / n,
        num_args=3,
        steps=5,
    )


def test_algebraic_equivalences_for_softmax_and_welford() -> None:
    """Checks core Online Softmax, FlashAttention, and Parallel Welford identities."""
    # Checks Online Softmax and FlashAttention rescaled accumulator merging.
    m_l = Scalar.arg(0)
    l_l = Scalar.arg(1)
    m_r = Scalar.arg(2)
    l_r = Scalar.arg(3)
    m_new = Scalar.arg(4)
    _check_scalar_equivalence(
        exp(-m_new) * (exp(m_l) * l_l + exp(m_r) * l_r),
        l_l * exp(m_l - m_new) + l_r * exp(m_r - m_new),
        num_args=5,
        steps=3,
    )

    # Checks Parallel Welford mean and m2 combine identities.
    n_l = Scalar.arg(0)
    mu_l = Scalar.arg(1)
    m2_l = Scalar.arg(2)
    n_r = Scalar.arg(3)
    mu_r = Scalar.arg(4)
    m2_r = Scalar.arg(5)
    _check_scalar_equivalence(
        (n_l * mu_l + n_r * mu_r) / (n_l + n_r),
        mu_l + (mu_r - mu_l) * (n_r / (n_l + n_r)),
        num_args=6,
        steps=4,
        include_common_denom=True,
    )
    _check_scalar_equivalence(
        (m2_l + n_l * sq(mu_l))
        + (m2_r + n_r * sq(mu_r))
        - sq(n_l * mu_l + n_r * mu_r) / (n_l + n_r),
        m2_l + m2_r + sq(mu_r - mu_l) * ((n_l * n_r) / (n_l + n_r)),
        num_args=6,
        steps=5,
        include_common_denom=True,
    )


def test_replace_args_replaces_map_slots_only() -> None:
    """Checks that replace_args replaces Map slots inside arithmetic and select."""
    cond = eq_scalar(Scalar.arg(0), Scalar(0.0))
    expr = select(cond, Scalar.arg(1), Scalar.arg(0) + Scalar.left(0))
    replacement = Vec[Scalar](Scalar.arg(2) * 2.0, exp(Scalar.arg(3)))
    expected = select(
        eq_scalar(Scalar.arg(2) * 2.0, Scalar(0.0)),
        exp(Scalar.arg(3)),
        Scalar.arg(2) * 2.0 + Scalar.left(0),
    )

    egraph = EGraph()
    replaced = replace_args(expr, replacement)
    egraph.register(replaced, expected)
    egraph.run(scalar_replace_args.saturate())
    egraph.check(eq(replaced).to(expected))


def test_shift_reduce_slots_shifts_only_reduce_slots() -> None:
    """Checks that shift_reduce_slots offsets left and right slots in select trees."""
    cond = eq_scalar(Scalar.left(0), Scalar(0.0))
    expr = select(
        cond, Scalar.right(1), Scalar.left(1) + Scalar.right(0) + Scalar.arg(0)
    )
    expected = select(
        eq_scalar(Scalar.left(2), Scalar(0.0)),
        Scalar.right(3),
        Scalar.left(3) + Scalar.right(2) + Scalar.arg(0),
    )

    egraph = EGraph()
    shifted = shift_reduce_slots(expr, i64(2))
    egraph.register(shifted, expected)
    egraph.run(scalar_shift_slots.saturate())
    egraph.check(eq(shifted).to(expected))


@pytest.mark.parametrize(
    ("forward", "target_idx", "expected"),
    [
        (exp(-Scalar.arg(0)) * Scalar.arg(1), 1, Scalar.arg(3) * exp(Scalar.arg(0))),
        (Scalar.arg(1) / Scalar.arg(0), 1, Scalar.arg(3) * Scalar.arg(0)),
        (
            Scalar.arg(2) - sq(Scalar.arg(1)) / Scalar.arg(0),
            2,
            Scalar.arg(3) + sq(Scalar.arg(1)) / Scalar.arg(0),
        ),
        (
            Scalar.arg(0) * Scalar.arg(1) + Scalar.arg(2),
            1,
            (Scalar.arg(3) - Scalar.arg(2)) / Scalar.arg(0),
        ),
        (
            Scalar.arg(2) - Scalar.arg(0) * Scalar.arg(1),
            1,
            (Scalar.arg(2) - Scalar.arg(3)) / Scalar.arg(0),
        ),
    ],
)
def test_invert_scalar_inverts_triangular_scalar_maps(
    forward: Scalar, target_idx: int, expected: Scalar
) -> None:
    """Checks automatic scalar inversion symbolically and numerically."""
    output = Scalar.arg(3)
    inverted = invert_scalar(forward, i64(target_idx), output)
    egraph = EGraph()
    egraph.register(inverted, expected)
    egraph.run(scalar_invert.saturate() + scalar_simplify.saturate())
    egraph.check(eq(inverted).to(expected))

    # Verifies numerically that inverting recovers the target input.
    sample_args = _random_nonzero(3, seed=7)
    forward_val = _eval_scalar(forward, sample_args)
    recovered = _eval_scalar(expected, [*sample_args, forward_val])
    torch.testing.assert_close(recovered, sample_args[target_idx])


def test_invert_scalar_skips_duplicate_target_occurrence() -> None:
    """Checks that invert_scalar refuses to peel when both sides use target_idx."""
    x = Scalar.arg(0)
    output = Scalar.arg(1)
    duplicate = invert_scalar(x + x, i64(0), output)
    egraph = EGraph()
    egraph.register(duplicate)
    egraph.run(scalar_invert.saturate() + scalar_simplify.saturate())
    assert str(egraph.extract(duplicate)) == str(duplicate)
