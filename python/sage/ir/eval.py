"""Interprets SAGE-IR expressions using PyTorch."""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from copy import copy
from typing import cast

import torch
from egglog import BaseExpr, String, Vec, f64, get_callable_args, get_callable_fn, i64

from sage.ir.expr import Cond, Scalar, Tensor

Operation = Callable[..., BaseExpr]
TensorFunction = Callable[..., torch.Tensor]


class Evaluator:
    """Coordinates the three interpreters and starts each run with a fresh cache."""

    def __init__(
        self,
        tensor: TensorEvaluator | None = None,
        scalar: ScalarEvaluator | None = None,
        conditions: CondEvaluator | None = None,
    ) -> None:
        self.tensor = tensor if tensor is not None else TensorEvaluator()
        self.scalar = scalar if scalar is not None else ScalarEvaluator()
        self.conditions = (
            conditions if conditions is not None else self.scalar.conditions
        )

    def run(self, expr: Tensor, inputs: Mapping[str, torch.Tensor]) -> torch.Tensor:
        """Executes a graph without retaining its inputs or intermediate results."""
        return self.tensor.bind(inputs, self.scalar, self.conditions).eval(expr)


class TensorEvaluator:
    """Evaluates tensor graphs and supports custom tensor operations."""

    dtype_map: Mapping[str, torch.dtype] = {
        "f64": torch.float64,
        "f32": torch.float32,
        "f16": torch.float16,
        "bf16": torch.bfloat16,
    }

    def __init__(self, ops: Mapping[Operation, TensorFunction] | None = None) -> None:
        self.ops: dict[Operation, TensorFunction] = {
            Tensor.input: type(self)._input,
            Tensor.map: type(self)._map,
            Tensor.reduce: type(self)._reduce,
            Tensor.broadcast: type(self)._broadcast,
            Tensor.slice_index: type(self)._slice_index,
            **(ops or {}),
        }
        self._inputs: dict[str, torch.Tensor] = {}
        self._cache: dict[Tensor, torch.Tensor] = {}
        self.scalar = ScalarEvaluator()
        self.conditions = self.scalar.conditions

    def bind(
        self,
        inputs: Mapping[str, torch.Tensor],
        scalar: ScalarEvaluator,
        conditions: CondEvaluator,
    ) -> TensorEvaluator:
        """Creates a local interpreter with fresh inputs and an empty cache."""
        bound = copy(self)
        bound._inputs = dict(inputs)
        bound._cache = {}
        bound.scalar = scalar
        bound.conditions = conditions
        return bound

    def eval(self, expr: Tensor) -> torch.Tensor:
        """Evaluates each shared node once using egglog's structural equality."""
        if expr not in self._cache:
            op = get_callable_fn(expr)
            args = get_callable_args(expr)
            if not callable(op) or op not in self.ops or args is None:
                raise ValueError(f"Unsupported tensor expression: {expr}")
            self._cache[expr] = self.ops[op](self, *args)
        return self._cache[expr]

    def _input(self, name: String, shape: Vec[i64], dtype: String) -> torch.Tensor:
        """Looks up an input and checks its declared shape and dtype."""
        if name.value not in self._inputs:
            raise ValueError(f"Missing input tensor {name.value!r}")
        value = self._inputs[name.value]
        expected_shape = tuple(dim.value for dim in shape)
        if tuple(value.shape) != expected_shape:
            raise ValueError(
                f"Input {name.value!r} expects shape {expected_shape}, got {tuple(value.shape)}"
            )
        if value.dtype != self.dtype_map.get(dtype.value):
            raise ValueError(
                f"Input {name.value!r} expects supported dtype {dtype.value!r}, got {value.dtype}"
            )
        return value

    def _map(
        self, inputs: Vec[Tensor], body: Vec[Scalar], item_shape: Vec[i64]
    ) -> torch.Tensor:
        """Applies a scalar body to aligned input tensors."""
        values = tuple(self.eval(node) for node in inputs)
        if not values:
            raise ValueError("Expected at least one input tensor")
        first = values[0]
        if first.dtype not in self.dtype_map.values():
            raise ValueError(f"Unsupported tensor dtype: {first.dtype}")
        if any(value.shape != first.shape for value in values[1:]):
            raise ValueError("Input tensors must have matching shapes")
        if any(
            value.dtype != first.dtype or value.device != first.device
            for value in values[1:]
        ):
            raise ValueError("Input tensors must have matching dtype and device")
        shape = tuple(dim.value for dim in item_shape)
        if any(dim < 1 for dim in shape):
            raise ValueError(f"Component dimensions must be >= 1, got {shape}")
        scalar = self.scalar.bind(first, {Scalar.arg: values}, self.conditions)
        outputs = self._eval_body(tuple(body), scalar, math.prod(shape))
        if not shape:
            return outputs[0]
        return torch.stack(outputs, dim=-1).reshape((*first.shape, *shape))

    def _reduce(
        self,
        data_node: Tensor,
        axis: i64,
        item_shape: Vec[i64],
        init: Vec[Scalar],
        combine: Vec[Scalar],
    ) -> torch.Tensor:
        """Folds item values in input order, returning init for an empty reduction."""
        data = self.eval(data_node)
        shape = tuple(dim.value for dim in item_shape)
        if any(dim < 1 for dim in shape):
            raise ValueError(f"Component dimensions must be >= 1, got {shape}")
        width = math.prod(shape)
        rank = data.ndim - len(shape)
        if rank < 0 or tuple(data.shape[rank:]) != shape:
            raise ValueError(
                f"Tensor shape {tuple(data.shape)} does not end with item_shape {shape}"
            )
        if not 0 <= axis.value < rank:
            raise ValueError(
                f"Reduction axis {axis.value} is out of range for data rank {rank}"
            )
        body = tuple(combine)
        if len(body) != width:
            raise ValueError(
                f"Expected {width} combine expressions for item_shape {shape}"
            )
        batch_shape = tuple(data.shape[:rank])
        output_shape = batch_shape[: axis.value] + batch_shape[axis.value + 1 :]
        fields = data.reshape((*batch_shape, width)).unbind(-1)
        scalar = self.scalar.bind(data, {}, self.conditions, shape=output_shape)
        accumulator = self._eval_body(tuple(init), scalar, width)
        for index in range(data.shape[axis.value]):
            scalar.slots = {
                Scalar.left: accumulator,
                Scalar.right: tuple(
                    field.select(axis.value, index) for field in fields
                ),
            }
            accumulator = self._eval_body(body, scalar, width)
        if not shape:
            return accumulator[0]
        return torch.stack(accumulator, dim=-1).reshape((*output_shape, *shape))

    def _broadcast(self, node: Tensor, shape: Vec[i64], dims: Vec[i64]) -> torch.Tensor:
        """Aligns source dimensions and expands them to the target shape."""
        data = self.eval(node)
        target = tuple(dim.value for dim in shape)
        axes = tuple(dim.value for dim in dims)
        if any(dim < 0 for dim in target):
            raise ValueError(f"Broadcast shape cannot be negative: {target}")
        if len(axes) != data.ndim or len(set(axes)) != len(axes):
            raise ValueError(f"Invalid broadcast dims: {axes}")
        aligned = [1] * len(target)
        for source, dest in enumerate(axes):
            if not 0 <= dest < len(target) or data.shape[source] not in (
                1,
                target[dest],
            ):
                raise ValueError(
                    f"Cannot broadcast source axis {source} to target axis {dest}"
                )
            aligned[dest] = data.shape[source]
        order = sorted(range(data.ndim), key=lambda index: axes[index])
        return data.permute(order).reshape(aligned).expand(target)

    def _slice_index(self, node: Tensor, axis: i64, index: i64) -> torch.Tensor:
        """Selects one index and removes its axis from the output shape."""
        data = self.eval(node)
        if not 0 <= axis.value < data.ndim:
            raise ValueError(f"Slice axis {axis.value} is out of range")
        if not 0 <= index.value < data.shape[axis.value]:
            raise ValueError(f"Slice index {index.value} is out of range")
        return data.select(axis.value, index.value)

    @staticmethod
    def _eval_body(
        body: Sequence[Scalar],
        scalar: ScalarEvaluator,
        width: int,
    ) -> tuple[torch.Tensor, ...]:
        """Evaluates the expected number of scalar outputs."""
        if len(body) != width:
            raise ValueError(f"Expected {width} scalar expressions, got {len(body)}")
        return tuple(scalar.eval(expr) for expr in body)


class ScalarEvaluator:
    """Evaluates scalar formulas with local bindings and pure operator handlers."""

    ops: Mapping[Operation, TensorFunction] = {
        Scalar.__neg__: torch.neg,
        Scalar.sq: torch.square,
        Scalar.exp: torch.exp,
        Scalar.sqrt: torch.sqrt,
        Scalar.__add__: torch.add,
        Scalar.__sub__: torch.sub,
        Scalar.__mul__: torch.mul,
        Scalar.__truediv__: torch.div,
        Scalar.maximum: torch.maximum,
    }

    def __init__(self, ops: Mapping[Operation, TensorFunction] | None = None) -> None:
        self.ops = {**self.ops, **(ops or {})}
        self.shape: tuple[int, ...] = ()
        self.dtype = torch.float64
        self.device = torch.device("cpu")
        self.slots: Mapping[Operation, tuple[torch.Tensor, ...]] = {}
        self.conditions = CondEvaluator()

    def bind(
        self,
        data: torch.Tensor,
        slots: Mapping[Operation, tuple[torch.Tensor, ...]],
        conditions: CondEvaluator,
        *,
        shape: tuple[int, ...] | None = None,
    ) -> ScalarEvaluator:
        """Creates a local interpreter using the input's dtype, device, and shape."""
        bound = copy(self)
        bound.shape = tuple(data.shape) if shape is None else shape
        bound.dtype = data.dtype
        bound.device = data.device
        bound.slots = dict(slots)
        bound.conditions = conditions
        return bound

    def eval(self, expr: BaseExpr) -> torch.Tensor:
        """Evaluates a scalar expression using the current parameter bindings."""
        if not isinstance(expr, Scalar):
            raise ValueError(f"Expected a scalar expression, got {expr}")
        op = get_callable_fn(expr)
        args = get_callable_args(expr)
        if not callable(op) or args is None:
            raise ValueError(f"Unsupported scalar expression: {expr}")
        if op == Scalar:
            return torch.full(
                self.shape,
                cast(f64, args[0]).value,
                dtype=self.dtype,
                device=self.device,
            )
        if op in self.slots:
            values = self.slots[op]
            index = cast(i64, args[0]).value
            if not 0 <= index < len(values):
                raise ValueError(f"Scalar parameter index {index} is out of range")
            return values[index]
        if op == Scalar.select:
            return self._select(*cast(tuple[Cond, Scalar, Scalar], args))
        if op not in self.ops:
            raise ValueError(f"Unsupported or unbound scalar expression: {expr}")
        result = self.ops[op](*(self.eval(arg) for arg in args))
        if (result.shape, result.dtype, result.device) != (
            self.shape,
            self.dtype,
            self.device,
        ):
            raise ValueError(
                f"Operation must preserve shape/device and return {self.dtype}"
            )
        return result

    def _select(
        self, condition: Cond, on_true: Scalar, on_false: Scalar
    ) -> torch.Tensor:
        """Evaluates each branch only at its selected positions."""
        mask = self.conditions.eval(condition, self)
        if mask.numel() == 0:
            return torch.empty(self.shape, dtype=self.dtype, device=self.device)
        if bool(mask.all()):
            return self.eval(on_true)
        if not bool(mask.any()):
            return self.eval(on_false)
        result = torch.empty(self.shape, dtype=self.dtype, device=self.device)
        for active, branch in ((mask, on_true), (~mask, on_false)):
            selected = copy(self)
            selected.shape = (int(active.count_nonzero()),)
            selected.slots = {
                op: tuple(value[active] for value in values)
                for op, values in self.slots.items()
            }
            result[active] = selected.eval(branch)
        return result


class CondEvaluator:
    """Evaluates comparisons and logical operations into boolean tensors."""

    ops: Mapping[Operation, TensorFunction] = {Cond.eq: torch.eq}

    def __init__(self, ops: Mapping[Operation, TensorFunction] | None = None) -> None:
        self.ops = {**self.ops, **(ops or {})}

    def eval(self, expr: Cond, scalar: ScalarEvaluator) -> torch.Tensor:
        """Evaluates condition operands and delegates scalar operands to their interpreter."""
        op = get_callable_fn(expr)
        args = get_callable_args(expr)
        if not callable(op) or op not in self.ops or args is None:
            raise ValueError(f"Unsupported condition expression: {expr}")
        values = (
            self.eval(arg, scalar) if isinstance(arg, Cond) else scalar.eval(arg)
            for arg in args
        )
        result = self.ops[op](*values)
        if (result.shape, result.dtype, result.device) != (
            scalar.shape,
            torch.bool,
            scalar.device,
        ):
            raise ValueError(
                f"Operation must preserve shape/device and return {torch.bool}"
            )
        return result
