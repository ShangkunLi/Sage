"""Checks tensor rewrite rules, soundness guards, and end-to-end single-pass derivations."""

from __future__ import annotations

from functools import cache
from itertools import combinations
from typing import Any, cast

import torch
from egglog import (
    BaseExpr,
    DagCostModel,
    EGraph,
    Schedule,
    Vec,
    eq,
    get_callable_args,
    get_callable_fn,
    i64,
)

from sage.ir import Cond, Scalar, Tensor, eq_scalar, exp, maximum, select, sq
from sage.ir.eval import Evaluator
from sage.rules import (
    nonzero,
    promotion_analysis,
    scalar_ac,
    scalar_analysis,
    scalar_common_denom,
    scalar_expand,
    scalar_factor,
    scalar_invert,
    scalar_replace_args,
    scalar_shift_slots,
    scalar_simplify,
    shape_of,
    tensor_analysis,
    tensor_lift_extents,
    tensor_map_view,
    tensor_reduce_decompose,
    tensor_reduce_fuse,
    tensor_reduce_promote,
)
from sage.rules.tensor import field_slots, layout, marker, positive_fields

# =============================================================================
# Shared test helpers.
# =============================================================================


# IR construction. ------------------------------------------------------------


def _dims(*values: int) -> Vec[i64]:
    return Vec[i64](*(i64(value) for value in values)) if values else Vec[i64].empty()


def _input(name: str = "x", shape: tuple[int, ...] = (2, 4)) -> Tensor:
    return Tensor.input(name, _dims(*shape), "f64")


def _map(
    inputs: tuple[Tensor, ...], *body: Scalar, item: tuple[int, ...] = ()
) -> Tensor:
    return Tensor.map(Vec[Tensor](*inputs), Vec[Scalar](*body), _dims(*item))


def _sum(data: Tensor, axis: int = 1) -> Tensor:
    add = Scalar.left(0) + Scalar.right(0)
    return Tensor.reduce(
        data, axis, _dims(), Vec[Scalar](Scalar(0.0)), Vec[Scalar](add)
    )


def _max(data: Tensor, axis: int = 1) -> Tensor:
    init = Vec[Scalar](Scalar(float("-inf")))
    combine = Vec[Scalar](maximum(Scalar.left(0), Scalar.right(0)))
    return Tensor.reduce(data, axis, _dims(), init, combine)


def _vector_reduce(
    inputs: tuple[Tensor, ...],
    *lifts: Scalar,
    axis: int = 1,
    max_slot: int | None = None,
) -> Tensor:
    """Creates an independent multi-field Reduce with an optional maximum field."""
    n = len(lifts)
    init = [Scalar(0.0)] * n
    combine = [Scalar.left(i) + Scalar.right(i) for i in range(n)]
    if max_slot is not None:
        init[max_slot] = Scalar(float("-inf"))
        combine[max_slot] = maximum(Scalar.left(max_slot), Scalar.right(max_slot))
    return Tensor.reduce(
        _map(inputs, *lifts, item=(n,)),
        axis,
        _dims(n),
        Vec[Scalar](*init),
        Vec[Scalar](*combine),
    )


# Stages and search budgets. --------------------------------------------------

_VIEW_ROUNDS = 4
_ALGEBRA_ROUNDS = 3

# Finishes substitutions before consumers can inspect or extract the replacement.
_RESOLVE = (scalar_replace_args + scalar_shift_slots).saturate()
_ANALYZE = (scalar_analysis + tensor_analysis).saturate()
_SIMPLIFY = (scalar_simplify + scalar_analysis) * 6
_HELPERS = _RESOLVE + _SIMPLIFY + _ANALYZE

_VIEW_STEP = tensor_map_view + _HELPERS
_VIEWS = _HELPERS + _VIEW_STEP * _VIEW_ROUNDS
_LIFT = _HELPERS + tensor_lift_extents.saturate() + _HELPERS
_LINEAR_DECOMPOSE = _LIFT + (tensor_reduce_decompose + _VIEW_STEP) * _VIEW_ROUNDS

# Waits for each selected pair's field mapping before indexing the next Map.
_FUSE_PAIR = tensor_reduce_fuse.saturate() + _HELPERS
_PROMOTE_ONE = (
    (promotion_analysis.saturate() + scalar_invert + _HELPERS) * 6
    + tensor_reduce_promote
    + _HELPERS
)

# Inlines shared pointwise expressions before splitting reductions.
_DECOMPOSE = (
    _VIEWS
    + _LIFT
    + scalar_expand
    + _HELPERS
    + scalar_ac * 2
    + _HELPERS
    + (tensor_reduce_decompose + _HELPERS) * _VIEW_ROUNDS
    + _VIEW_STEP * _VIEW_ROUNDS
)
_FUSE = _HELPERS + _VIEW_STEP * 6 + _FUSE_PAIR * 3 + _VIEW_STEP * 3
_PROMOTE = (
    _HELPERS
    + _PROMOTE_ONE
    + _VIEW_STEP * 3
    + (scalar_ac + scalar_factor + _SIMPLIFY) * _ALGEBRA_ROUNDS
    + _VIEW_STEP * 2
)

# Extraction. -----------------------------------------------------------------


_NODE_COSTS: dict[object, int] = {
    Tensor.broadcast: 100_000,
    Tensor.reduce: 10_000,
    Tensor.map: 500,
    Scalar.exp: 50,
    Scalar.__truediv__: 40,
}


def _node_cost(_: EGraph, node: BaseExpr) -> int:
    return _NODE_COSTS.get(get_callable_fn(node), 1)


def _extract(source: Tensor, schedule: Schedule) -> Tensor:
    graph = EGraph()
    root = graph.let("source", source)
    graph.run(schedule + _RESOLVE)
    return graph.extract(
        root, extractor="greedy-dag", cost_model=DagCostModel[Any](_node_cost, 0)
    )


def _reductions(expr: BaseExpr) -> set[Tensor]:
    """Collects unique Tensor.reduce nodes reachable in a DAG expression."""
    reductions: set[Tensor] = set()

    @cache
    def visit(node: BaseExpr) -> None:
        if (
            isinstance(node, Tensor)
            and get_callable_args(node, Tensor.reduce) is not None
        ):
            reductions.add(node)
        for child in get_callable_args(node) or ():
            visit(child)

    visit(expr)
    return reductions


def _check_rewrite(
    lhs: Tensor, rhs: Tensor, schedule: Schedule, data: dict[str, torch.Tensor]
) -> None:
    """Checks the expected rewrite and evaluates both it and the extracted result."""
    egraph = EGraph()
    root = egraph.let("source", lhs)
    egraph.run(schedule + _RESOLVE)
    egraph.check(eq(root).to(rhs))

    evaluator = Evaluator()
    expected = evaluator.run(lhs, data)
    for candidate in (rhs, egraph.extract(root)):
        torch.testing.assert_close(
            evaluator.run(candidate, data), expected, atol=1e-7, rtol=1e-6
        )


# =============================================================================
# Part 1. Tensor analysis.
# =============================================================================


def test_shape_inference() -> None:
    """Checks all five primitives on a nonuniform shape."""
    shape = (2, 3, 4)
    x = _input(shape=shape)
    states = _map((x,), Scalar.arg(0), Scalar(1.0), item=(2,))
    reduced = _vector_reduce((x,), Scalar.arg(0), Scalar(1.0), axis=0)
    sliced = Tensor.slice_index(reduced, len(shape) - 1, 0)
    broadcasted = Tensor.broadcast(sliced, _dims(*shape), _dims(*range(1, len(shape))))

    egraph = EGraph()
    egraph.register(broadcasted)
    egraph.run(tensor_analysis.saturate())
    data = {"x": torch.ones(shape, dtype=torch.float64)}
    for node in (x, states, reduced, sliced, broadcasted):
        actual = Evaluator().run(node, data)
        egraph.check(eq(shape_of(node)).to(_dims(*actual.shape)))


# =============================================================================
# Part 2. Map, slice, and broadcast rewrites.
# =============================================================================


def test_identity_views() -> None:
    shape = (2, 4)
    x = _input(shape=shape)
    data = {"x": torch.ones(shape, dtype=torch.float64)}
    _check_rewrite(_map((x,), Scalar.arg(0)), x, _VIEWS, data)
    _check_rewrite(
        Tensor.broadcast(x, _dims(*shape), _dims(*range(len(shape)))), x, _VIEWS, data
    )


def test_broadcast_composition_and_slice_pushdown() -> None:
    """Simplifies nested broadcasts, sliced broadcasts, and sliced vector maps."""

    # Composes broadcasts and slices both batch and item axes.
    x_1d = _input(shape=(2,))
    data_1d = {"x": torch.tensor([2.0, 5.0], dtype=torch.float64)}
    nested = Tensor.broadcast(
        Tensor.broadcast(x_1d, _dims(3, 2), _dims(1)), _dims(4, 2, 3), _dims(2, 1)
    )
    _check_rewrite(
        nested, Tensor.broadcast(x_1d, _dims(4, 2, 3), _dims(1)), _VIEWS, data_1d
    )
    states = _map((x_1d,), Scalar.arg(0), sq(Scalar.arg(0)), item=(2,))
    _check_rewrite(
        Tensor.slice_index(states, 1, 1),
        _map((x_1d,), sq(Scalar.arg(0))),
        _VIEWS,
        data_1d,
    )
    _check_rewrite(
        Tensor.slice_index(states, 0, 1),
        _map(
            (Tensor.slice_index(x_1d, 0, 1),),
            Scalar.arg(0),
            sq(Scalar.arg(0)),
            item=(2,),
        ),
        _VIEWS,
        data_1d,
    )

    # Pushes slice_index through inserted and size-1 mapped broadcast axes.
    _check_rewrite(
        Tensor.slice_index(Tensor.broadcast(x_1d, _dims(2, 4), _dims(0)), 1, 3),
        x_1d,
        _VIEWS,
        data_1d,
    )
    x_unit = _input(shape=(2, 1))
    _check_rewrite(
        Tensor.slice_index(Tensor.broadcast(x_unit, _dims(2, 4), _dims(0, 1)), 1, 3),
        Tensor.slice_index(x_unit, 1, 0),
        _VIEWS,
        {"x": torch.tensor([[2.0], [5.0]], dtype=torch.float64)},
    )


def test_map_fusion_and_input_deduplication() -> None:
    """Fuses inner maps and merges duplicate slots without equating distinct inputs."""
    x, y, z = _input("x"), _input("y"), _input("z")
    data = {
        name: torch.arange(8, dtype=torch.float64).reshape(2, 4) + offset
        for offset, name in enumerate(("x", "y", "z"))
    }

    a, b, c = (Scalar.arg(i) for i in range(3))
    inner = _map((y, z), a - b)
    _check_rewrite(
        _map((x, inner), a * b, b + 1.0, item=(2,)),
        _map((x, y, z), a * (b - c), b - c + 1.0, item=(2,)),
        _VIEWS,
        data,
    )
    dedup_src = _map((x, y, x, z), a, b + c, item=(2,))
    _check_rewrite(dedup_src, _map((x, y), a, b + a, item=(2,)), _VIEWS, data)

    # Keeps distinct inputs separate.
    egraph = EGraph()
    ref_x, ref_y, ref_z = egraph.let("x", x), egraph.let("y", y), egraph.let("z", z)
    egraph.register(dedup_src)
    egraph.run(_VIEWS)
    egraph.check_fail(eq(ref_x).to(ref_y))
    egraph.check_fail(eq(ref_x).to(ref_z))


def test_map_pruning_finishes_deep_substitutions() -> None:
    """Extracts the pruned map even when its body exceeds the search budget."""
    x, y = _input(), _input("y")
    expr, expected = Scalar.arg(1), Scalar.arg(0)
    for _ in range(18):
        expr, expected = sq(expr), sq(expected)
    result = _extract(_map((x, y), expr), _VIEWS)
    graph = EGraph()
    graph.register(result)
    graph.check(eq(result).to(_map((y,), expected)))


# =============================================================================
# Part 3. Axis lengths and reduction decomposition.
# =============================================================================


def test_extent_substitution_only_changes_dependent_outputs() -> None:
    """Shares one count across two means while preserving an unrelated bias."""
    x, y, bias = _input(), _input("y"), _input("bias", (2,))
    a, b, c, n = (Scalar.arg(i) for i in range(4))
    inputs = (_sum(x), _sum(y), bias)
    count = _sum(_map((x,), Scalar(1.0)))
    source = _map(inputs, a * (Scalar(1.0) / 4.0), b / 4.0 + 1.0, c + 4.0, item=(3,))
    target = _map(
        (*inputs, count), a * (Scalar(1.0) / n), b / n + 1.0, c + 4.0, item=(3,)
    )
    data = {
        "x": torch.arange(8, dtype=torch.float64).reshape(2, 4),
        "y": torch.ones((2, 4), dtype=torch.float64),
        "bias": torch.tensor([1.0, 3.0], dtype=torch.float64),
    }
    _check_rewrite(source, target, _LIFT, data)


def test_extent_substitution_requires_an_exact_count() -> None:
    """Skips lifting axis length 512 in bf16 because bf16 only represents exact ints up to 256."""
    x = Tensor.input("x", _dims(2, 512), "bf16")
    graph = EGraph()
    graph.register(_map((_sum(x),), Scalar.arg(0) / 512.0))
    graph.run(_LIFT)
    assert graph.function_size(Tensor.reduce) == 1


def test_reduce_decompose_split_hoist_and_fold() -> None:
    x, y, c = _input("x"), _input("y"), _input("c", (2,))
    unit = _input("c_unit", (2, 1))
    expanded = Tensor.broadcast(c, _dims(2, 4), _dims(0))
    broadcast_unit = Tensor.broadcast(unit, _dims(2, 4), _dims(0, 1))
    a, b = Scalar.arg(0), Scalar.arg(1)
    count = _sum(_map((expanded,), Scalar(1.0)))

    pairs = [
        # Splits sums across addition, subtraction, and negation.
        (_sum(_map((x, y), a + b)), _map((_sum(x), _sum(y)), a + b)),
        (_sum(_map((x, y), a - b)), _map((_sum(x), _sum(y)), a - b)),
        (_sum(_map((x,), -a)), _map((_sum(x),), -a)),
        # Pulls constant factors out of sums.
        (_sum(_map((x, expanded), a * b)), _map((_sum(x), c), a * b)),
        (_sum(_map((x, expanded), b * a)), _map((c, _sum(x)), a * b)),
        (_sum(_map((x, expanded), a / b)), _map((_sum(x), c), a / b)),
        (
            _sum(_map((x, broadcast_unit), a * b)),
            _map((_sum(x), Tensor.slice_index(unit, 1, 0)), a * b),
        ),
        # Pulls constant shifts out of maxima.
        (_max(_map((x, expanded), a + b)), _map((_max(x), c), a + b)),
        (_max(_map((x, expanded), a - b)), _map((_max(x), c), a - b)),
        # Folds reductions with constant input along the axis.
        (_sum(_map((expanded,), sq(a))), _map((count, c), a * sq(b))),
        (_max(expanded), c),
    ]
    data = {
        "x": torch.arange(8, dtype=torch.float64).reshape(2, 4),
        "y": torch.arange(8, dtype=torch.float64).reshape(2, 4) + 1.0,
        "c": torch.tensor([2.0, -3.0], dtype=torch.float64),
        "c_unit": torch.tensor([[2.0], [-3.0]], dtype=torch.float64),
    }
    for source, target in pairs:
        _check_rewrite(source, target, _LINEAR_DECOMPOSE, data)


def test_decomposition_skips_slices_on_an_empty_axis() -> None:
    """Avoids reading the first element of an empty reduction."""
    x_empty = _input(shape=(2, 0))
    empty_src = _sum(_map((x_empty,), Scalar.arg(0) + 1.0))
    egraph = EGraph()
    root = egraph.let("source", empty_src)
    egraph.run(_LINEAR_DECOMPOSE)
    assert egraph.function_size(Tensor.slice_index) == 0
    actual = Evaluator().run(
        egraph.extract(root), {"x": torch.empty((2, 0), dtype=torch.float64)}
    )
    torch.testing.assert_close(actual, torch.zeros(2, dtype=torch.float64))


# =============================================================================
# Part 4. Reduction fusion.
# =============================================================================


def test_reduce_fuse_multiple_fields() -> None:
    arity = 8
    x = _input()
    lifts = tuple(Scalar.arg(0) * float(i + 1) for i in range(arity))
    source = _map(
        tuple(_sum(_map((x,), body)) for body in lifts),
        *(Scalar.arg(i) for i in range(arity)),
        item=(arity,),
    )
    target = _vector_reduce((x,), *lifts)
    # Allows one pairwise merge per additional reduction.
    stages = _HELPERS + _FUSE_PAIR * (arity - 1) + _VIEWS
    _check_rewrite(
        source,
        target,
        stages,
        {"x": torch.arange(8, dtype=torch.float64).reshape(2, 4)},
    )


def test_reduce_fuse_requires_matching_axes_and_lengths() -> None:
    """Rejects mismatched reductions even when their output shapes agree."""
    x, y = _input("x"), _input("y")
    x_sq = _input("x", (2, 2))
    a, b = Scalar.arg(0), Scalar.arg(1)
    z_wide = _input("z", (2, 5))
    for left, right, compatible in (
        (_sum(x), _sum(y), True),
        (_sum(x_sq, 0), _sum(x_sq, 1), False),
        (_sum(x, 1), _sum(z_wide, 1), False),
    ):
        graph = EGraph()
        graph.register(_map((left, right), a + b))
        graph.run(_HELPERS + _FUSE_PAIR + _VIEWS)
        assert graph.function_size(Tensor.reduce) == (3 if compatible else 2)


# =============================================================================
# Part 5. Reduction promotion.
# =============================================================================


# Invertibility and field mapping. --------------------------------------------


def test_identity_views_share_one_layout() -> None:
    """Resolves aliases only when a consumer needs a reduction layout."""
    width = 12
    x, a = _input(), Scalar.arg(0)
    graph = EGraph()
    reduction = _vector_reduce((x,), *(a + float(i + 2) for i in range(width)))
    stats = graph.let("stats", reduction)
    # Rotates the fields so the two directions of the mapping differ.
    order = [*range(1, width), 0]
    fields = tuple(
        Tensor.broadcast(Tensor.slice_index(stats, 1, i), _dims(2), _dims(0))
        for i in order
    )
    args = [Scalar.arg(i) for i in range(width)]
    source = _map(fields, args[0] - args[1], *args[2:], item=(width - 1,))
    graph.register(source)
    graph.run(_VIEWS)
    assert graph.function_size(layout) == 0
    graph.run(promotion_analysis.saturate())
    assert graph.function_size(layout) == 1
    inputs = graph.let("inputs", Vec[Tensor](*fields))
    graph.check(eq(layout(inputs, stats)).to(_dims(*order)))
    graph.check(eq(field_slots(inputs, stats)).to(_dims(width - 1, *range(width - 1))))


def test_promotion_keeps_an_unbounded_exponent_outside_the_reduction() -> None:
    """Avoids overflowing a partial sum that later cancels to zero."""
    x, y = _input("x", (1, 2)), _input("y", (1, 2))
    a, b = Scalar.arg(0), Scalar.arg(1)
    source = _map((_sum(x), _sum(y)), a * exp(b))
    result = _derive(source)
    assert get_callable_args(result, Tensor.map) is not None
    data = {
        "x": torch.ones((1, 2), dtype=torch.float64),
        "y": torch.tensor([[-1000.0, 1000.0]], dtype=torch.float64),
    }
    torch.testing.assert_close(
        Evaluator().run(result, data), torch.tensor([2.0], dtype=torch.float64)
    )


def test_promotion_rejects_partial_offsets() -> None:
    """Rejects a reciprocal whose denominator vanishes on a nonempty prefix."""
    shape = (2, 3)
    a, b = Scalar.arg(0), Scalar.arg(1)
    stats = _vector_reduce((_input("x", shape), _input("y", shape)), a, b, Scalar(1.0))
    source = _map(tuple(Tensor.slice_index(stats, 1, i) for i in range(2)), a + 1.0 / b)
    graph = EGraph()
    root = graph.let("source", source)
    graph.run(_PROMOTE)
    assert graph.function_size(Tensor.reduce) == 1
    data = {
        "x": torch.arange(1, 7, dtype=torch.float64).reshape(shape),
        "y": torch.tensor([[0.0, 1.0, 2.0], [1.0, -1.0, 3.0]], dtype=torch.float64),
    }
    actual = Evaluator().run(graph.extract(root), data)
    torch.testing.assert_close(actual, data["x"].sum(1) + 1 / data["y"].sum(1))


def test_promotion_preserves_aliased_fields() -> None:
    """Keeps a promoted difference separate from either unmodified input column."""
    a, b = Scalar.arg(0), Scalar.arg(1)
    stats = _vector_reduce((_input("x"), _input("y")), a, b)
    left, right = (Tensor.slice_index(stats, 1, i) for i in range(2))
    alias = Tensor.broadcast(_map((left,), a), _dims(2), _dims(0))
    source = _map((alias, right), a - b)
    graph = EGraph()
    root = graph.let("source", source)
    graph.run(_HELPERS + _VIEW_STEP * 2 + _PROMOTE_ONE + _VIEW_STEP * 3)
    graph.check_fail(eq(root).to(left))
    graph.check_fail(eq(root).to(right))
    result = graph.extract(root)
    assert get_callable_args(result, Tensor.slice_index) is not None
    data = {
        "x": torch.arange(8, dtype=torch.float64).reshape(2, 4),
        "y": torch.ones((2, 4), dtype=torch.float64),
    }
    torch.testing.assert_close(
        Evaluator().run(result, data), (data["x"] - data["y"]).sum(1)
    )


# Empty partitions. -----------------------------------------------------------


def test_empty_partitions_cannot_be_inferred_from_underflow_or_negative_infinity() -> (
    None
):
    """Keeps both samples when an exponential underflows or a maximum equals its identity."""
    x = _input(shape=(2, 2))
    a, b = Scalar.arg(0), Scalar.arg(1)
    stats = _vector_reduce((x,), Scalar(1.0), exp(a), a, max_slot=2)
    graph = EGraph()
    graph.register(stats)
    graph.run(_ANALYZE)
    graph.check(eq(marker(stats, i64(1))).to(i64(0)))
    graph.check(eq(marker(stats, i64(0))).to(i64(3)))

    source = _map(
        (Tensor.slice_index(stats, 1, 0), Tensor.slice_index(stats, 1, 1)), a + b
    )
    result = _extract(source, _PROMOTE)
    assert get_callable_args(result, Tensor.slice_index) is not None
    values = torch.tensor([[-1000.0, 0.0], [float("-inf"), 0.0]], dtype=torch.float64)
    torch.testing.assert_close(
        Evaluator().run(result, {"x": values}), values.new_full((2,), 3.0)
    )


# =============================================================================
# Part 6. End-to-end derivations.
# =============================================================================


# Derivation helpers. ---------------------------------------------------------


def _derive(source: Tensor, *, promotions: int = 1) -> Tensor:
    """Follows the test's chosen rewrite path without seeding a target expression."""
    decomposed = _extract(source, _DECOMPOSE)
    current = _extract(decomposed, _FUSE)
    for _ in range(promotions):
        current = _extract(current, _PROMOTE)

    @cache
    def normalize(node: Tensor) -> Tensor:
        if get_callable_args(node, Tensor.reduce) is not None:
            return _normalize_merge(node)
        if (projection := get_callable_args(node, Tensor.slice_index)) is not None:
            parent, axis, index = projection
            return Tensor.slice_index(normalize(parent), axis, index)
        if (mapped := get_callable_args(node, Tensor.map)) is not None:
            inputs, body, item = mapped
            return Tensor.map(Vec[Tensor](*(normalize(t) for t in inputs)), body, item)
        return node

    return normalize(current)


def _normalize_merge(reduction: Tensor) -> Tensor:
    """Simplifies only the nonempty branch of each extracted merge expression."""
    parts = get_callable_args(reduction, Tensor.reduce)
    assert parts is not None
    data, axis, item, init, combine = parts
    graph = EGraph()
    graph.register(reduction)
    graph.run(_HELPERS)

    def visit(expr: Scalar, nonzero_slots: frozenset[Scalar]) -> Scalar:
        choice = get_callable_args(expr, Scalar.select)
        if choice is None:
            if not nonzero_slots:
                return expr
            facts = tuple(
                Scalar.left(i) + Scalar.right(i)
                for i in range(len(init))
                if {Scalar.left(i), Scalar.right(i)} <= nonzero_slots
                and graph.check_bool(eq(positive_fields(reduction)[i64(i)]).to(i64(1)))
            )
            return _normalize_scalar(expr, facts)
        cond, yes, no = cast(tuple[Cond, Scalar, Scalar], choice)
        comparison = get_callable_args(cond, Cond.eq)
        if comparison is None or not bool(cast(Scalar, comparison[1]) == Scalar(0.0)):
            return expr
        slot = cast(Scalar, comparison[0])
        return select(cond, yes, visit(no, nonzero_slots | {slot}))

    return Tensor.reduce(
        data, axis, item, init, Vec[Scalar](*(visit(e, frozenset()) for e in combine))
    )


def _normalize_scalar(expr: Scalar, assumptions: tuple[Scalar, ...]) -> Scalar:
    """Runs algebra on one branch and keeps its facts out of the tensor graph."""

    def search(source: Scalar, schedule: Schedule) -> Scalar:
        graph = EGraph()
        root = graph.let("branch", source)
        for term in assumptions:
            graph.register(nonzero(term))
        graph.run(schedule)
        # Prefers a single exponential of a difference even when a count is positive.
        if graph.function_size(Scalar.exp):
            return graph.extract(root, cost_model=DagCostModel[Any](_node_cost, 0))
        return graph.extract(root)

    reorder = scalar_ac + _SIMPLIFY
    expand = scalar_expand + _SIMPLIFY
    factor = scalar_factor + _SIMPLIFY
    reduced = search(expr, reorder + expand * 3 + scalar_ac + scalar_expand + factor)
    return search(
        reduced,
        reorder * 2
        + scalar_common_denom
        + _SIMPLIFY
        + expand * 2
        + reorder * 3
        + factor
        + reorder
        + factor * 3,
    )


def _check_partition_merge(
    extracted: Tensor, inputs: dict[str, torch.Tensor], *, max_fields: int
) -> None:
    """Checks a single extracted reduction with uneven and empty partitions."""
    reductions = _reductions(extracted)
    assert len(reductions) == 1
    parts = get_callable_args(reductions.pop(), Tensor.reduce)
    assert parts is not None
    lift, axis, item, init, combine = parts
    assert len(init) <= max_fields
    evaluator = Evaluator()
    states = evaluator.run(lift, inputs)

    def fold(data: torch.Tensor) -> torch.Tensor:
        expr = Tensor.reduce(_input(shape=tuple(data.shape)), axis, item, init, combine)
        return evaluator.run(expr, {"x": data})

    dim = int(axis)
    left, right = states.tensor_split([states.size(dim) // 2], dim=dim)
    empty = states.narrow(dim, 0, 0)
    partials = torch.stack([fold(left), fold(empty), fold(right)], dim=dim)
    torch.testing.assert_close(fold(partials), fold(states), atol=1e-7, rtol=1e-6)


# End-to-end algorithm derivations. -------------------------------------------


def test_rewrite_stages_keep_moments_distinct() -> None:
    """Ensures multi-stage rewrites never collapse distinct moments or global constants."""
    x = _input()
    a, b, c = (Scalar.arg(i) for i in range(3))
    moments = (_sum(_map((x,), Scalar(1.0))), _sum(x), _sum(_map((x,), sq(a))))
    source = _map(moments, c - b * (b / a))
    graph = EGraph()
    graph.register(source, Scalar(0.0), Scalar(1.0))
    for stage in (_HELPERS, _FUSE, _PROMOTE):
        graph.run(stage)
        for first, second in combinations(moments, 2):
            graph.check_fail(eq(first).to(second))
        graph.check_fail(eq(Scalar(0.0)).to(Scalar(1.0)))


def test_end_to_end_online_softmax_derivation() -> None:
    """Derives one shared maximum and normalizer for all output probabilities."""
    shape, axis = (5, 2, 3), 0
    x = _input(shape=shape)
    a, b, c = Scalar.arg(0), Scalar.arg(1), Scalar.arg(2)

    def broadcast(stat: Tensor) -> Tensor:
        return Tensor.broadcast(stat, _dims(*shape), _dims(1, 2))

    row_max = _max(x, axis)
    weights = _map((x, broadcast(row_max)), exp(a - b))
    stats = _map((row_max, _sum(weights, axis)), a, b, item=(2,))
    online = _derive(stats)

    # Shares the extracted state across every element of the reduced axis.
    peak = broadcast(Tensor.slice_index(online, 2, 0))
    normalizer = broadcast(Tensor.slice_index(online, 2, 1))
    output = _map((x, peak, normalizer), exp(a - b) / c)

    evaluator = Evaluator()
    gen = torch.Generator().manual_seed(17)
    ramp = torch.arange(shape[axis], dtype=torch.float64)[:, None, None].expand(shape)
    _check_partition_merge(output, {"x": ramp + 1e9}, max_fields=3)
    for sample in (
        torch.randn(shape, generator=gen, dtype=torch.float64) * 2.0,
        ramp + 1e9,
        ramp - 1000.0,
        torch.full(shape, 1000.0, dtype=torch.float64),
    ):
        inputs = {"x": sample}
        torch.testing.assert_close(
            evaluator.run(online, inputs), evaluator.run(stats, inputs)
        )
        torch.testing.assert_close(
            evaluator.run(output, inputs), sample.softmax(dim=axis)
        )


def test_end_to_end_weighted_softmax_derivation() -> None:
    """Derives both channels of a normalized weighted sum in one reduction."""
    scores = _input("scores", (2, 5))
    values = _input("values", (2, 5, 2))
    a, b, c = Scalar.arg(0), Scalar.arg(1), Scalar.arg(2)
    shift = Tensor.broadcast(_max(scores), _dims(2, 5), _dims(0))
    weights = _map((scores, shift), exp(a - b))
    denominator = _sum(weights)
    channels = (Tensor.slice_index(values, 2, i) for i in range(2))
    numerators = tuple(_sum(_map((weights, value), a * b)) for value in channels)
    source = _map((denominator, *numerators), b / a, c / a, item=(2,))

    # Promotes the denominator and both weighted sums using the same maximum.
    output = _derive(source, promotions=3)

    evaluator = Evaluator()
    gen = torch.Generator().manual_seed(19)
    s = torch.randn((2, 5), generator=gen, dtype=torch.float64) * 2.0
    v = torch.randn((2, 5, 2), generator=gen, dtype=torch.float64)
    # Allows one validity field alongside the maximum, denominator, and two numerators.
    _check_partition_merge(output, {"scores": s + 1e9, "values": v}, max_fields=5)
    for sample in (s, s + 1000.0, s - 1000.0, s + 1e9, s * 1000.0, torch.zeros_like(s)):
        expected = (sample.softmax(dim=1).unsqueeze(-1) * v).sum(dim=1)
        for expr in (source, output):
            torch.testing.assert_close(
                evaluator.run(expr, {"scores": sample, "values": v}), expected
            )


def test_end_to_end_parallel_welford_derivation() -> None:
    """Derives population variance from the original two-pass expression."""
    shape = (2, 7)
    x = _input(shape=shape)
    a, b = Scalar.arg(0), Scalar.arg(1)
    length = shape[1]
    mean = _map((_sum(x),), a / float(length))
    centered = _map((x, Tensor.broadcast(mean, _dims(*shape), _dims(0))), sq(a - b))
    source = _map((_sum(centered),), a / float(length))
    # Promotes the mean first and the centered second moment next.
    extracted = _derive(source, promotions=2)
    evaluator = Evaluator()
    ramp = torch.arange(length, dtype=torch.float64).expand(shape)
    _check_partition_merge(extracted, {"x": ramp + 1e9}, max_fields=3)
    for sample in (
        torch.randn(
            shape, generator=torch.Generator().manual_seed(17), dtype=torch.float64
        ),
        ramp + 1e9,
        ramp - 1e9,
        torch.full_like(ramp, 1000.0),
        torch.full_like(ramp, -1000.0),
    ):
        expected = sample.var(dim=1, correction=0)
        for expr in (source, extracted):
            torch.testing.assert_close(
                evaluator.run(expr, {"x": sample}), expected, atol=1e-7, rtol=1e-6
            )
