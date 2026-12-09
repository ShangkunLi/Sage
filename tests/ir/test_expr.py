"""Unit tests for SAGE-IR core expression nodes."""

from __future__ import annotations

import pytest
from egglog import EGraph, Vec, eq, f64, i64, ne, rewrite, ruleset, vars_

from sage.ir.expr import (
    Cond,
    Scalar,
    Tensor,
    eq_scalar,
    exp,
    maximum,
    select,
    sq,
    sqrt,
)


def test_scalar_construction_and_select() -> None:
    """Verifies Scalar arithmetic, reflected ops, math primitives, and select."""
    e = 2.0 * sq(Scalar.arg(0) - 1.0)
    s = maximum(exp(Scalar.arg(0) + 3.0), 0.0)
    z = Scalar.arg(0) / sqrt(Scalar.arg(1))
    guarded = select(eq_scalar(Scalar.arg(0), 0.0), Scalar.arg(1), z)

    assert isinstance(e, Scalar)
    assert isinstance(s, Scalar)
    assert isinstance(z, Scalar)
    assert isinstance(guarded, Scalar)
    assert isinstance(Cond.eq(Scalar(0.0), Scalar(0.0)), Cond)


def test_two_pass_and_welford_variance_roundtrip() -> None:
    """Verifies Two-Pass Variance and Welford IR expressions roundtrip in EGraph."""
    shape_2x4 = Vec[i64](i64(2), i64(4))
    empty_shape = Vec[i64].empty()
    x = Tensor.input("x", shape_2x4, "f64")

    # Builds Two-Pass Variance using unified Tensor.reduce and explicit broadcast.
    add_combine = Vec[Scalar](Scalar.left(0) + Scalar.right(0))
    total = Tensor.reduce(x, 1, empty_shape, Vec[Scalar](Scalar(0.0)), add_combine)
    mean = Tensor.map(Vec[Tensor](total), Vec[Scalar](Scalar.arg(0) / 4.0), empty_shape)
    mean_bcast = Tensor.broadcast(mean, shape_2x4, Vec[i64](i64(0)))
    squared = Tensor.map(
        Vec[Tensor](x, mean_bcast),
        Vec[Scalar](sq(Scalar.arg(0) - Scalar.arg(1))),
        empty_shape,
    )
    squared_total = Tensor.reduce(
        squared, 1, empty_shape, Vec[Scalar](Scalar(0.0)), add_combine
    )
    variance_two_pass = Tensor.map(
        Vec[Tensor](squared_total),
        Vec[Scalar](Scalar.arg(0) / 4.0),
        empty_shape,
    )

    # Builds Parallel Welford with 3-component state `(count, mean, m2)`.
    state_shape_3 = Vec[i64](i64(3))
    states = Tensor.map(
        Vec[Tensor](x),
        Vec[Scalar](Scalar(1.0), Scalar.arg(0), Scalar(0.0)),
        state_shape_3,
    )
    count_l, mean_l, m2_l = Scalar.left(0), Scalar.left(1), Scalar.left(2)
    count_r, mean_r, m2_r = Scalar.right(0), Scalar.right(1), Scalar.right(2)
    count_new = count_l + count_r
    delta = mean_r - mean_l
    mean_new = mean_l + delta * (count_r / count_new)
    m2_new = m2_l + m2_r + sq(delta) * (count_l * count_r / count_new)
    welford_combine = Vec[Scalar](
        count_new,
        select(
            eq_scalar(count_l, 0.0),
            mean_r,
            select(eq_scalar(count_r, 0.0), mean_l, mean_new),
        ),
        select(
            eq_scalar(count_l, 0.0),
            m2_r,
            select(eq_scalar(count_r, 0.0), m2_l, m2_new),
        ),
    )
    stats = Tensor.reduce(
        states,
        1,
        state_shape_3,
        Vec[Scalar](Scalar(0.0), Scalar(0.0), Scalar(0.0)),
        welford_combine,
    )
    variance_welford = Tensor.map(
        Vec[Tensor](Tensor.slice_index(stats, 1, 0), Tensor.slice_index(stats, 1, 2)),
        Vec[Scalar](Scalar.arg(1) / Scalar.arg(0)),
        empty_shape,
    )

    egraph = EGraph()
    ref_two_pass = egraph.let("variance_two_pass", variance_two_pass)
    ref_welford = egraph.let("variance_welford", variance_welford)

    assert isinstance(egraph.extract(ref_two_pass), Tensor)
    assert isinstance(egraph.extract(ref_welford), Tensor)


@pytest.fixture
def softmax_combine() -> Vec[Scalar]:
    """Builds a softmax combiner with an identity for empty partitions."""
    m_l, l_l = Scalar.left(0), Scalar.left(1)
    m_r, l_r = Scalar.right(0), Scalar.right(1)
    m_new = maximum(m_l, m_r)
    l_new = l_l * exp(m_l - m_new) + l_r * exp(m_r - m_new)
    return Vec[Scalar](
        select(eq_scalar(l_l, 0.0), m_r, select(eq_scalar(l_r, 0.0), m_l, m_new)),
        select(eq_scalar(l_l, 0.0), l_r, select(eq_scalar(l_r, 0.0), l_l, l_new)),
    )


def test_online_softmax_roundtrip(softmax_combine: Vec[Scalar]) -> None:
    """Verifies Online Softmax state reduction and normalization roundtrip in EGraph."""
    shape_2x4 = Vec[i64](i64(2), i64(4))
    empty_shape = Vec[i64].empty()
    state_shape_2 = Vec[i64](i64(2))
    x = Tensor.input("x", shape_2x4, "f64")

    states = Tensor.map(
        Vec[Tensor](x),
        Vec[Scalar](Scalar.arg(0), Scalar(1.0)),
        state_shape_2,
    )
    stats = Tensor.reduce(
        states,
        1,
        state_shape_2,
        Vec[Scalar](Scalar(float("-inf")), Scalar(0.0)),
        softmax_combine,
    )
    max_bcast = Tensor.broadcast(
        Tensor.slice_index(stats, 1, 0), shape_2x4, Vec[i64](i64(0))
    )
    denom_bcast = Tensor.broadcast(
        Tensor.slice_index(stats, 1, 1), shape_2x4, Vec[i64](i64(0))
    )
    softmax_out = Tensor.map(
        Vec[Tensor](x, max_bcast, denom_bcast),
        Vec[Scalar](exp(Scalar.arg(0) - Scalar.arg(1)) / Scalar.arg(2)),
        empty_shape,
    )

    egraph = EGraph()
    ref = egraph.let("softmax_out", softmax_out)
    assert isinstance(egraph.extract(ref), Tensor)


@pytest.mark.parametrize(
    ("left", "right", "expected"),
    [
        ((float("-inf"), 0.0), (float("-inf"), 0.0), (float("-inf"), 0.0)),
        ((float("-inf"), 0.0), (3.0, 1.0), (3.0, 1.0)),
        ((3.0, 1.0), (float("-inf"), 0.0), (3.0, 1.0)),
    ],
    ids=["both_empty", "left_empty", "right_empty"],
)
def test_online_softmax_identity(
    softmax_combine: Vec[Scalar],
    left: tuple[float, float],
    right: tuple[float, float],
    expected: tuple[float, float],
) -> None:
    """Verifies identity branches simplify to the surviving state without evaluating exp."""
    egraph = EGraph()
    egraph.register(softmax_combine)
    a, b = vars_("a b", f64)
    on_true, on_false = vars_("on_true on_false", Scalar)
    egraph.run(
        ruleset(
            rewrite(Scalar.left(0)).to(Scalar(left[0])),
            rewrite(Scalar.left(1)).to(Scalar(left[1])),
            rewrite(Scalar.right(0)).to(Scalar(right[0])),
            rewrite(Scalar.right(1)).to(Scalar(right[1])),
            rewrite(select(eq_scalar(Scalar(a), Scalar(b)), on_true, on_false)).to(
                on_true, eq(a).to(b)
            ),
            rewrite(select(eq_scalar(Scalar(a), Scalar(b)), on_true, on_false)).to(
                on_false, ne(a).to(b)
            ),
        )
        * 5
    )
    egraph.check(
        eq(softmax_combine).to(Vec[Scalar](Scalar(expected[0]), Scalar(expected[1])))
    )


def test_egraph_rewrites_scalar_inside_tensor_map() -> None:
    """Verifies egglog rewrite rules apply directly inside Tensor.map bodies."""
    x = Tensor.input("x", Vec[i64](i64(2), i64(4)), "f64")
    empty_shape = Vec[i64].empty()
    unfolded = Tensor.map(
        Vec[Tensor](x),
        Vec[Scalar](Scalar.arg(0) + (Scalar(2.0) + Scalar(3.0))),
        empty_shape,
    )
    folded = Tensor.map(
        Vec[Tensor](x),
        Vec[Scalar](Scalar.arg(0) + Scalar(5.0)),
        empty_shape,
    )

    egraph = EGraph()
    egraph.register(unfolded, folded)
    a, b = vars_("a b", f64)
    egraph.register(rewrite(Scalar(a) + Scalar(b)).to(Scalar(a + b)))
    egraph.run(5)

    egraph.check(eq(unfolded).to(folded))
