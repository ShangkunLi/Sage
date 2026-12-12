"""Checks scalar rewrite rules, expression helpers, and numerical soundness."""

from __future__ import annotations

import torch
from egglog import EGraph, Vec, eq, get_callable_args, i64

from sage.ir import Scalar, Tensor, eq_scalar, exp, maximum, select, sq
from sage.ir.eval import Evaluator
from sage.rules import (
    invert_scalar,
    nonzero,
    replace_args,
    scalar_ac,
    scalar_analysis,
    scalar_common_denom,
    scalar_expand,
    scalar_factor,
    scalar_invert,
    scalar_replace_args,
    scalar_shift_slots,
    scalar_simplify,
    shift_reduce_slots,
    substitute,
)


# =============================================================================
# Shared test helpers.
# =============================================================================

_SIMPLIFY = (scalar_analysis + scalar_simplify).saturate()
_INVERT = (scalar_analysis + scalar_invert + scalar_simplify).saturate()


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


# =============================================================================
# Part 1. Scalar analysis.
# =============================================================================


def test_underflowed_exponential_cannot_cancel() -> None:
    """Blocks nonzero cancellation on exp(-1000) because it underflows to 0 in float64."""
    factor, x = exp(Scalar(-1000.0)), Scalar.arg(0)
    quotient = (x * factor) / factor
    graph = EGraph()
    graph.register(quotient)
    graph.run((scalar_analysis + scalar_expand + scalar_simplify + scalar_factor + scalar_ac) * 4)
    graph.check_fail(nonzero(factor))
    graph.check_fail(eq(quotient).to(x))


def test_nonzero_assumptions_stay_local() -> None:
    """Verifies scoped invert_scalar assumptions never leak into global nonzero."""
    x, scale, output = (Scalar.arg(i) for i in range(3))
    known = invert_scalar(x * scale, i64(0), output, Vec[i64](i64(0), i64(1)))
    unknown = invert_scalar(x * scale, i64(0), output)
    quotient = (x * scale) / scale
    graph = EGraph()
    graph.register(known, unknown, quotient)
    graph.run(_INVERT + scalar_expand)
    graph.check(eq(known).to(output / scale))
    graph.check_fail(eq(unknown).to(known))
    graph.check_fail(eq(quotient).to(x))
    graph.check_fail(nonzero(scale))

    graph.register(nonzero(scale))
    graph.run(_INVERT + scalar_expand)
    graph.check(eq(unknown).to(known))
    graph.check(eq(quotient).to(x))


# =============================================================================
# Part 2. Constant folding and simplification.
# =============================================================================


def test_scalar_simplify_constant_folding_and_identities() -> None:
    x = Scalar.arg(0)
    y = Scalar.arg(1)
    condition = eq_scalar(x, y)
    chosen = select(condition, x, y)
    pairs = [
        # Folds exact constants.
        ((Scalar(2.0) + Scalar(3.0)) * Scalar(4.0) - Scalar(5.0), Scalar(15.0)),
        (Scalar(9.0) / Scalar(3.0), Scalar(3.0)),
        (sq(Scalar(-4.0)), Scalar(16.0)),
        (maximum(Scalar(2.0), Scalar(7.0)), Scalar(7.0)),
        # Simplifies identities and signs.
        (x + Scalar(0.0), x),
        (x - x, Scalar(0.0)),
        (x * Scalar(1.0), x),
        (x * Scalar(0.0), Scalar(0.0)),
        (-(-x), x),
        (-(x - y), y - x),
        # Simplifies elementary operations and constant branches.
        (exp(Scalar(0.0)), Scalar(1.0)),
        (exp(x) * exp(-x), Scalar(1.0)),
        (x / exp(-y), x * exp(y)),
        (sq(-x), sq(x)),
        (maximum(x, x), x),
        (select(condition, sq(chosen) + y, sq(chosen) + x), select(condition, sq(x) + y, sq(y) + x)),
        (select(eq_scalar(Scalar(0.0), Scalar(0.0)), x, y), x),
        (select(eq_scalar(Scalar(1.0), Scalar(0.0)), x, y), y),
    ]
    samples = [torch.tensor(v, dtype=torch.float64) for v in ([0, -1, 2], [1, 0, 2])]
    for source, expected in pairs:
        graph = EGraph()
        graph.register(source, expected)
        graph.run(_SIMPLIFY)
        graph.check(eq(source).to(expected))
        torch.testing.assert_close(_eval_scalar(source, samples), _eval_scalar(expected, samples))


def test_folding_is_compatible_with_reassociation() -> None:
    """Keeps rounded sums and underflow out of the algebraic proof."""
    zero, one, large, tiny = Scalar(0.0), Scalar(1.0), Scalar(1e20), Scalar(1e-200)
    graph = EGraph()
    graph.register((large + (-large)) + one, zero, tiny * tiny, sq(tiny), one)
    graph.run(scalar_ac + (scalar_simplify + scalar_analysis) * 6)
    graph.check_fail(eq(zero).to(one))
    graph.check_fail(eq(tiny * tiny).to(zero))
    graph.check_fail(nonzero(zero))


def test_impossible_branch_cannot_merge_global_constants() -> None:
    """Ensures branch_value keeps unreachable-branch simplifications out of global e-classes."""
    zero, one, x = Scalar(0.0), Scalar(1.0), Scalar.arg(0)
    condition = eq_scalar(zero, one)
    source = select(condition, select(condition, one, zero), x)
    graph = EGraph()
    graph.register(source, zero, one)
    graph.run(scalar_simplify * 10)
    graph.check(eq(source).to(x))
    graph.check_fail(eq(zero).to(one))


# =============================================================================
# Part 3. Algebraic rewrites.
# =============================================================================


def test_variance_epilogue_simplification() -> None:
    n, s1, s2 = (Scalar.arg(i) for i in range(3))
    mean = s1 / n
    expanded = s2 - 2.0 * mean * s1 + n * sq(mean)
    simplified = s2 - sq(s1) / n
    graph = EGraph()
    graph.register(expanded, simplified, nonzero(n))
    graph.run(_SIMPLIFY + (scalar_expand + scalar_ac + _SIMPLIFY) * 5 + scalar_factor + _SIMPLIFY)
    graph.check(eq(expanded).to(simplified))

    data = torch.tensor([[1, 2, 3], [-4, 0, 2]], dtype=torch.float64)
    moments = [data.new_full((2,), data.size(1)), data.sum(1), data.square().sum(1)]
    expected = (data - data.mean(1, keepdim=True)).square().sum(1)
    torch.testing.assert_close(_eval_scalar(simplified, moments), expected)


def test_zero_denominator_does_not_collapse_eclasses() -> None:
    """Keeps cancellation blocked when the denominator becomes zero after simplification."""
    x, y, z = (Scalar.arg(i) for i in range(3))
    b = (y + Scalar(0.0)) - y
    lhs, rhs = (x * b) / b, (z * b) / b
    egraph = EGraph()
    zero = Scalar(0.0)
    egraph.register(lhs, rhs, Scalar(1.0), zero / zero, x / zero - x / zero)
    rules = scalar_analysis + scalar_expand + scalar_simplify + scalar_factor + scalar_common_denom
    egraph.run(rules * 5)
    egraph.check_fail(eq(zero / zero).to(zero))
    egraph.check(eq(b).to(Scalar(0.0)))
    egraph.check_fail(eq(lhs).to(Scalar(0.0)))
    egraph.check_fail(eq(lhs).to(x))
    egraph.check_fail(eq(rhs).to(z))
    egraph.check_fail(eq(x).to(z))
    egraph.check_fail(eq(Scalar(0.0)).to(Scalar(1.0)))


# =============================================================================
# Part 4. Slot substitution and shifting.
# =============================================================================


def test_substitute_only_replaces_matching_subexpressions() -> None:
    total, count, mean = (Scalar.arg(i) for i in range(3))
    source = total - count * (total / count)
    result = substitute(source, total / count, mean)
    graph = EGraph()
    graph.register(result)
    graph.run(scalar_replace_args.saturate())
    graph.check(eq(result).to(total - count * mean))


def test_map_and_reduce_slots_are_independent() -> None:
    """Checks that each substitution changes only its own kind of argument."""
    x, y = Scalar.arg(0), Scalar.arg(1)
    expr = select(eq_scalar(x, 0.0), Scalar.left(0), Scalar.right(1) + x)
    mapped = replace_args(expr, Vec[Scalar](y))
    shifted = shift_reduce_slots(expr, i64(2))
    graph = EGraph()
    graph.register(mapped, shifted)
    graph.run((scalar_replace_args + scalar_shift_slots).saturate())
    graph.check(eq(mapped).to(select(eq_scalar(y, 0.0), Scalar.left(0), Scalar.right(1) + y)))
    graph.check(eq(shifted).to(select(eq_scalar(x, 0.0), Scalar.left(2), Scalar.right(3) + x)))


# =============================================================================
# Part 5. Scalar inversion.
# =============================================================================


def test_affine_inverse_recovers_the_input() -> None:
    scale, value, bias, output = (Scalar.arg(i) for i in range(4))
    forward = bias - scale * value
    inverse = invert_scalar(forward, i64(1), output, Vec[i64](i64(1), i64(0), i64(0)))
    graph = EGraph()
    graph.register(inverse)
    graph.run(_INVERT)
    graph.check(eq(inverse).to((bias - output) / scale))

    samples = [torch.tensor(v, dtype=torch.float64) for v in ([2, -3], [5, 0], [1, 4])]
    result = _eval_scalar(forward, samples)
    torch.testing.assert_close(_eval_scalar(graph.extract(inverse), [*samples, result]), samples[1])


def test_invert_scalar_rejects_duplicate_target_and_zero_scale() -> None:
    """Refuses to invert duplicate target occurrences or multiplication by zero."""
    x, output = Scalar.arg(0), Scalar.arg(1)
    empty_flags = Vec[i64].empty()
    for expr, invalid in ((x + x, output - x), (x * Scalar(0.0), output / Scalar(0.0))):
        inverted = invert_scalar(expr, i64(0), output, empty_flags)
        egraph = EGraph()
        egraph.register(inverted, invalid)
        egraph.run(_INVERT)
        egraph.check_fail(eq(inverted).to(invalid))
        assert get_callable_args(egraph.extract(inverted), invert_scalar) is not None
