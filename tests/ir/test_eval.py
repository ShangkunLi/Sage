"""Checks the reference evaluator, its extension points, and numerical results."""

from __future__ import annotations

import math
import subprocess
import sys
from collections.abc import Sequence

import pytest
import torch
from egglog import Vec, function, i64

from sage.ir import Cond, Scalar, Tensor, eq_scalar, exp, maximum, select, sq
from sage.ir.eval import CondEvaluator, Evaluator, ScalarEvaluator, TensorEvaluator


@function
def cube(value: Scalar) -> Scalar: ...


@function
def less_than(left: Scalar, right: Scalar) -> Cond: ...


@function
def both(left: Cond, right: Cond) -> Cond: ...


@function
def add_two(data: Tensor) -> Tensor: ...


@pytest.fixture
def evaluator() -> Evaluator:
    """Creates a reusable evaluator configuration."""
    return Evaluator()


def _shape(*dims: int) -> Vec[i64]:
    return Vec[i64](*(i64(dim) for dim in dims)) if dims else Vec[i64].empty()


def _input(data: torch.Tensor, name: str = "x") -> Tensor:
    dtype_name = next(
        k for k, v in TensorEvaluator.dtype_map.items() if v == data.dtype
    )
    return Tensor.input(name, _shape(*data.shape), dtype_name)


def _map(
    inputs: Sequence[Tensor], *body: Scalar, item_shape: tuple[int, ...] = ()
) -> Tensor:
    return Tensor.map(Vec[Tensor](*inputs), Vec[Scalar](*body), _shape(*item_shape))


def _reduce(
    data: Tensor,
    body: Sequence[Scalar],
    init: tuple[float, ...] = (0.0,),
    *,
    axis: int = 0,
    item_shape: tuple[int, ...] = (),
) -> Tensor:
    init_vec = Vec[Scalar](*(Scalar(v) for v in init))
    return Tensor.reduce(data, axis, _shape(*item_shape), init_vec, Vec[Scalar](*body))


sum_body = (Scalar.left(0) + Scalar.right(0),)


def _welford_body() -> tuple[Scalar, ...]:
    """Builds the Welford merge with empty-state guards."""
    count_l, mean_l, m2_l = (Scalar.left(i) for i in range(3))
    count_r, mean_r, m2_r = (Scalar.right(i) for i in range(3))
    count = count_l + count_r
    delta = mean_r - mean_l
    mean = mean_l + delta * (count_r / count)
    m2 = m2_l + m2_r + sq(delta) * (count_l * count_r / count)
    return (
        count,
        select(
            eq_scalar(count_l, 0.0),
            mean_r,
            select(eq_scalar(count_r, 0.0), mean_l, mean),
        ),
        select(
            eq_scalar(count_l, 0.0), m2_r, select(eq_scalar(count_r, 0.0), m2_l, m2)
        ),
    )


def _softmax_body() -> tuple[Scalar, ...]:
    """Builds the Online Softmax merge with empty-state guards."""
    max_l, norm_l = Scalar.left(0), Scalar.left(1)
    max_r, norm_r = Scalar.right(0), Scalar.right(1)
    max_new = maximum(max_l, max_r)
    normalizer = norm_l * exp(max_l - max_new) + norm_r * exp(max_r - max_new)
    return (
        select(
            eq_scalar(norm_l, 0.0),
            max_r,
            select(eq_scalar(norm_r, 0.0), max_l, max_new),
        ),
        select(
            eq_scalar(norm_l, 0.0),
            norm_r,
            select(eq_scalar(norm_r, 0.0), norm_l, normalizer),
        ),
    )


def _softmax_stats(x: Tensor) -> Tensor:
    states = _map((x,), Scalar.arg(0), Scalar(1.0), item_shape=(2,))
    return _reduce(
        states, _softmax_body(), (float("-inf"), 0.0), axis=1, item_shape=(2,)
    )


def _check_reduction_laws(
    evaluator: Evaluator,
    body: Sequence[Scalar],
    init: tuple[float, ...],
    item_shape: tuple[int, ...],
    samples: Sequence[torch.Tensor],
) -> None:
    """Checks left identity, right identity, and associativity through Evaluator.run."""

    def fold(data: torch.Tensor) -> torch.Tensor:
        return evaluator.run(
            _reduce(_input(data), body, init, item_shape=item_shape), {"x": data}
        )

    a, b, c = samples
    identity = fold(a.new_empty((0, *a.shape)))
    for value in (*samples, identity):
        torch.testing.assert_close(
            fold(value.unsqueeze(0)), value, atol=1e-6, rtol=1e-5
        )
        torch.testing.assert_close(
            fold(torch.stack((value, identity))), value, atol=1e-6, rtol=1e-5
        )
    ab = fold(torch.stack((a, b)))
    bc = fold(torch.stack((b, c)))
    torch.testing.assert_close(
        fold(torch.stack((ab, c))), fold(torch.stack((a, bc))), atol=1e-6, rtol=1e-5
    )


@pytest.mark.parametrize("kind", ["map", "sum", "broadcast", "transpose", "slice"])
def test_core_primitives(evaluator: Evaluator, kind: str) -> None:
    """Checks each tensor primitive against its PyTorch counterpart."""
    data = torch.tensor([[1.0, 3.0, 2.0], [4.0, 0.0, 2.0]], dtype=torch.float64)
    x = _input(data)
    total = _reduce(x, sum_body, axis=1)
    states = _map((x,), Scalar.arg(0), Scalar(1.0), item_shape=(2,))
    cases = {
        "map": (_map((x,), 2.0 * Scalar.arg(0) + 1.0), data * 2.0 + 1.0),
        "sum": (total, data.sum(dim=1)),
        "broadcast": (
            Tensor.broadcast(total, _shape(2, 3), _shape(0)),
            data.sum(1, keepdim=True).expand(2, 3),
        ),
        "transpose": (Tensor.broadcast(x, _shape(3, 2), _shape(1, 0)), data.T),
        "slice": (Tensor.slice_index(states, 2, 1), torch.ones_like(data)),
    }
    expr, expected = cases[kind]
    torch.testing.assert_close(evaluator.run(expr, {"x": data}), expected)


@pytest.mark.parametrize("kind", ["two_pass", "welford", "softmax"])
def test_algorithms_match_torch(evaluator: Evaluator, kind: str) -> None:
    """Checks both variance algorithms and shifted Online Softmax against PyTorch."""
    gen = torch.Generator().manual_seed(42)
    data = torch.randn((4, 16), generator=gen, dtype=torch.float64)
    data = data * 5.0 + (1000.0 if kind == "softmax" else 10.0)
    x = _input(data)
    value = Scalar.arg(0)
    if kind == "two_pass":
        mean = _map((_reduce(x, sum_body, axis=1),), value / 16.0)
        expanded = Tensor.broadcast(mean, _shape(*data.shape), _shape(0))
        squared = _map((x, expanded), sq(value - Scalar.arg(1)))
        expr = _map((_reduce(squared, sum_body, axis=1),), value / 16.0)
    elif kind == "welford":
        states = _map((x,), Scalar(1.0), value, Scalar(0.0), item_shape=(3,))
        stats = _reduce(
            states, _welford_body(), (0.0, 0.0, 0.0), axis=1, item_shape=(3,)
        )
        expr = _map(
            (Tensor.slice_index(stats, 1, 0), Tensor.slice_index(stats, 1, 2)),
            Scalar.arg(1) / value,
        )
    else:
        stats = _softmax_stats(x)
        max_bcast = Tensor.broadcast(
            Tensor.slice_index(stats, 1, 0), _shape(*data.shape), _shape(0)
        )
        norm_bcast = Tensor.broadcast(
            Tensor.slice_index(stats, 1, 1), _shape(*data.shape), _shape(0)
        )
        expr = _map(
            (x, max_bcast, norm_bcast), exp(value - Scalar.arg(1)) / Scalar.arg(2)
        )
    expected = (
        data.softmax(dim=1) if kind == "softmax" else data.var(dim=1, correction=0)
    )
    torch.testing.assert_close(
        evaluator.run(expr, {"x": data}), expected, atol=1e-6, rtol=1e-5
    )


@pytest.mark.parametrize("kind", ["sum", "welford", "softmax"])
def test_reduction_laws(evaluator: Evaluator, kind: str) -> None:
    """Checks identity and associativity on states from real input partitions."""
    gen = torch.Generator().manual_seed(11)
    samples = []
    for length in (1, 3, 8):
        data = torch.randn((16, length), generator=gen, dtype=torch.float64) * 3.0
        row_mean = data.mean(1)
        row_max = data.max(1).values
        samples.append(
            {
                "sum": data.sum(1),
                "welford": torch.stack(
                    (
                        torch.full_like(row_mean, length),
                        row_mean,
                        ((data - row_mean[:, None]) ** 2).sum(1),
                    ),
                    -1,
                ),
                "softmax": torch.stack(
                    (row_max, (data - row_max[:, None]).exp().sum(1)), -1
                ),
            }[kind]
        )
    cases = {
        "sum": (sum_body, (0.0,), ()),
        "welford": (_welford_body(), (0.0, 0.0, 0.0), (3,)),
        "softmax": (_softmax_body(), (float("-inf"), 0.0), (2,)),
    }
    body, init, item_shape = cases[kind]
    _check_reduction_laws(evaluator, body, init, item_shape, samples)


@pytest.mark.parametrize("item_shape", [(), (1,), (2, 2)])
def test_item_shapes(evaluator: Evaluator, item_shape: tuple[int, ...]) -> None:
    """Checks field ordering across scalar, singleton, and multi-dimensional items."""
    data = torch.tensor([1.0, 2.0, 4.0], dtype=torch.float64)
    width = math.prod(item_shape)
    states = _map(
        (_input(data),),
        *(Scalar.arg(0) + float(i) for i in range(width)),
        item_shape=item_shape,
    )
    expected = torch.stack([data + i for i in range(width)], -1).reshape(
        (3, *item_shape)
    )
    body = tuple(Scalar.left(i) + Scalar.right(i) for i in range(width))
    torch.testing.assert_close(evaluator.run(states, {"x": data}), expected)
    reduced = _reduce(states, body, (0.0,) * width, item_shape=item_shape)
    torch.testing.assert_close(evaluator.run(reduced, {"x": data}), expected.sum(0))


@pytest.mark.parametrize("dtype_name", ["f64", "f32", "f16", "bf16"])
def test_dtype_preservation(evaluator: Evaluator, dtype_name: str) -> None:
    """Checks that scalar constants follow the input tensor dtype."""
    data = torch.tensor([2.0, 4.0], dtype=TensorEvaluator.dtype_map[dtype_name])
    expr = _map((_input(data),), Scalar.arg(0) + 1.0)
    torch.testing.assert_close(evaluator.run(expr, {"x": data}), data + 1.0)


def test_empty_reduce_and_scalar_broadcast(evaluator: Evaluator) -> None:
    """Checks empty reductions and broadcasting into scalar, normal, and empty shapes."""
    empty = torch.empty((2, 0), dtype=torch.float64)
    actual = evaluator.run(
        _reduce(_input(empty), sum_body, (5.0,), axis=1), {"x": empty}
    )
    torch.testing.assert_close(actual, torch.full((2,), 5.0, dtype=torch.float64))
    data = torch.tensor(3.0, dtype=torch.float64)
    for target in ((), (2, 3), (2, 0)):
        expr = Tensor.broadcast(_input(data), _shape(*target), _shape())
        torch.testing.assert_close(
            evaluator.run(expr, {"x": data}), data.expand(target)
        )


@pytest.mark.parametrize("values", [[0.0, 0.0], [2.0, 4.0], [0.0, 2.0, 0.0], []])
def test_lazy_select(values: list[float]) -> None:
    """Checks that inactive select branches never execute."""
    seen: list[torch.Tensor] = []

    def divide(left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
        assert bool((right != 0).all())
        seen.append(right)
        return left / right

    data = torch.tensor(values, dtype=torch.float64)
    evaluator = Evaluator(scalar=ScalarEvaluator({Scalar.__truediv__: divide}))
    expr = _map(
        (_input(data),), select(eq_scalar(Scalar.arg(0), 0.0), 0.0, 1.0 / Scalar.arg(0))
    )
    expected = torch.zeros_like(data)
    expected[data != 0] = 1.0 / data[data != 0]
    torch.testing.assert_close(evaluator.run(expr, {"x": data}), expected)
    assert sum(value.numel() for value in seen) == int((data != 0).sum())


def test_cache_lifetime(evaluator: Evaluator) -> None:
    """Checks that changed inputs, mutated outputs, and errors leave no stale cache."""
    data = torch.tensor([1.0], dtype=torch.float64)
    expr = _map((_input(data),), Scalar.arg(0) + 1.0)
    inputs = {"x": data}
    first = evaluator.run(expr, inputs)
    torch.testing.assert_close(first, data + 1.0)
    data.fill_(10.0)
    torch.testing.assert_close(evaluator.run(expr, inputs), data + 1.0)
    inputs["x"] = torch.tensor([20.0], dtype=torch.float64)
    first.fill_(-99.0)
    torch.testing.assert_close(evaluator.run(expr, inputs), inputs["x"] + 1.0)
    with pytest.raises(ValueError, match="Missing input"):
        evaluator.run(expr, {})
    torch.testing.assert_close(evaluator.run(expr, inputs), inputs["x"] + 1.0)


def test_shared_nodes_execute_once_per_run() -> None:
    """Checks that shared subgraphs execute once per run and reset between runs."""

    class CountingTensorEvaluator(TensorEvaluator):
        reduce_calls = 0

        def _reduce(
            self,
            data_node: Tensor,
            axis: i64,
            item_shape: Vec[i64],
            init: Vec[Scalar],
            combine: Vec[Scalar],
        ) -> torch.Tensor:
            type(self).reduce_calls += 1
            return super()._reduce(data_node, axis, item_shape, init, combine)

    data = torch.randn((2, 4), dtype=torch.float64)
    stats = _softmax_stats(_input(data))
    expr = _map(
        (Tensor.slice_index(stats, 1, 0), Tensor.slice_index(stats, 1, 1)),
        Scalar.arg(0) + Scalar.arg(1),
    )
    evaluator = Evaluator(tensor=CountingTensorEvaluator())
    first = evaluator.run(expr, {"x": data})
    assert CountingTensorEvaluator.reduce_calls == 1
    torch.testing.assert_close(evaluator.run(expr, {"x": data}), first)
    assert CountingTensorEvaluator.reduce_calls == 2


@pytest.mark.parametrize("invalid_result", [False, True])
def test_scalar_extensions(invalid_result: bool) -> None:
    """Checks custom scalar operations in map and reduce, plus bad return dtypes."""
    handler = (
        (lambda value: value.long()) if invalid_result else (lambda value: value**3)
    )
    evaluator = Evaluator(scalar=ScalarEvaluator({cube: handler}))
    data = torch.tensor([0.0, 3.0], dtype=torch.float64)
    x = _input(data)
    expr = _map((x,), select(eq_scalar(Scalar.arg(0), 0.0), 0.0, cube(Scalar.arg(0))))
    if invalid_result:
        with pytest.raises(ValueError, match="must preserve"):
            evaluator.run(expr, {"x": data})
        return
    torch.testing.assert_close(evaluator.run(expr, {"x": data}), data**3)
    body = (Scalar.left(0) + Scalar.right(0) + cube(Scalar(0.0)),)
    torch.testing.assert_close(evaluator.run(_reduce(x, body), {"x": data}), data.sum())
    _check_reduction_laws(evaluator, body, (0.0,), (), (data, data + 1.0, data + 2.0))
    with pytest.raises(ValueError, match="Unsupported"):
        Evaluator().run(expr, {"x": data})


def test_condition_extensions() -> None:
    """Checks custom nested conditions without leaking branch bindings across outputs."""
    evaluator = Evaluator(
        conditions=CondEvaluator({less_than: torch.lt, both: torch.logical_and})
    )
    data = torch.tensor([-2.0, 0.0, 2.0], dtype=torch.float64)
    other = torch.tensor([1.0, 3.0, 4.0], dtype=torch.float64)
    value = Scalar.arg(0)
    divisor = Scalar.arg(1)
    condition = both(less_than(value, Scalar(0.0)), less_than(Scalar(-3.0), value))
    body = select(
        condition, -value, select(eq_scalar(value, 0.0), divisor, value / divisor)
    )
    expr = _map(
        (_input(data), _input(other, "y")), body, value + divisor, item_shape=(2,)
    )
    expected = torch.tensor([[2.0, -1.0], [3.0, 3.0], [0.5, 6.0]], dtype=torch.float64)
    torch.testing.assert_close(evaluator.run(expr, {"x": data, "y": other}), expected)
    with pytest.raises(ValueError, match="Unsupported condition"):
        Evaluator().run(expr, {"x": data, "y": other})


def test_tensor_extensions() -> None:
    """Checks custom tensor operations without modifying the base interpreter."""
    data = torch.tensor([1.0, 3.0], dtype=torch.float64)
    other = torch.tensor([5.0, 7.0], dtype=torch.float64)
    expr = add_two(_input(data))
    evaluator = Evaluator(
        tensor=TensorEvaluator({add_two: lambda ev, node: ev.eval(node) + 2.0})
    )
    torch.testing.assert_close(evaluator.run(expr, {"x": data}), data + 2.0)
    torch.testing.assert_close(evaluator.run(expr, {"x": other}), other + 2.0)
    with pytest.raises(ValueError, match="Unsupported tensor"):
        Evaluator().run(expr, {"x": data})


@pytest.mark.parametrize(
    "fault",
    [
        "input_shape",
        "slot",
        "item_axis",
        "zero_item",
        "negative_item",
        "slice",
        "map_shape",
        "map_dtype",
        "no_init",
        "extra_init",
        "body_width",
        "empty_body_width",
    ],
)
def test_rejects_invalid_ir(evaluator: Evaluator, fault: str) -> None:
    """Checks that malformed IR expressions raise descriptive ValueErrors."""
    data = torch.zeros((2, 4), dtype=torch.float64)
    x = _input(data)
    inputs = {"x": data, "y": data}
    states = _map((x,), Scalar.arg(0), Scalar(1.0), item_shape=(2,))
    cases = {
        "input_shape": (x, "expects shape"),
        "slot": (_map((x,), Scalar.arg(1)), "out of range"),
        "item_axis": (
            _reduce(
                states,
                (Scalar.left(0), Scalar.left(1)),
                (0.0, 0.0),
                axis=2,
                item_shape=(2,),
            ),
            "out of range",
        ),
        "zero_item": (_reduce(x, (), (), item_shape=(0,)), ">= 1"),
        "negative_item": (_reduce(x, (), (), item_shape=(-1,)), ">= 1"),
        "slice": (Tensor.slice_index(x, 1, 4), "out of range"),
        "map_shape": (
            _map((x, _input(data[:1], "y")), Scalar.arg(0)),
            "matching shapes",
        ),
        "map_dtype": (
            _map((x, _input(data.float(), "y")), Scalar.arg(0)),
            "matching dtype",
        ),
        "no_init": (_reduce(x, sum_body, (), axis=1), "Expected 1 scalar"),
        "extra_init": (_reduce(x, sum_body, (0.0, 0.0), axis=1), "Expected 1 scalar"),
        "body_width": (_reduce(x, (), axis=1), "Expected 1 combine"),
        "empty_body_width": (
            _reduce(_input(data[:, :0]), (), axis=1),
            "Expected 1 combine",
        ),
    }
    if fault in ("input_shape", "empty_body_width"):
        inputs["x"] = data[:1] if fault == "input_shape" else data[:, :0]
    if fault in ("map_shape", "map_dtype"):
        inputs["y"] = data[:1] if fault == "map_shape" else data.float()
    expr, message = cases[fault]
    with pytest.raises(ValueError, match=message):
        evaluator.run(expr, inputs)


def test_ir_import_without_torch() -> None:
    """Checks that symbolic IR imports do not load torch."""
    script = "import sys\nsys.modules['torch'] = None\nfrom sage.ir import Cond, Scalar, Tensor\n"
    result = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True
    )
    assert result.returncode == 0, result.stderr
