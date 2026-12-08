"""Core SAGE-IR expression sorts built on egglog."""

from __future__ import annotations

from typing import TypeAlias

from egglog import Expr, StringLike, Vec, converter, f64, f64Like, i64, i64Like


class Cond(Expr):
    """Represents a symbolic boolean condition inside scalar expressions."""

    # Compares two scalar expressions for equality, e.g., Cond.eq(count, 0.0).
    @classmethod
    def eq(cls, lhs: ScalarLike, rhs: ScalarLike) -> Cond: ...


class Scalar(Expr):
    """Represents a scalar symbolic expression inside combinator bodies."""

    # Represents a numeric literal, e.g., Scalar(3.14).
    def __init__(self, value: f64Like) -> None: ...

    # References the idx-th scalar input bound by an enclosing Map.
    @classmethod
    def arg(cls, idx: i64Like) -> Scalar: ...

    # References the idx-th scalar field of the left or right state in an enclosing Reduce.
    @classmethod
    def left(cls, idx: i64Like) -> Scalar: ...

    @classmethod
    def right(cls, idx: i64Like) -> Scalar: ...

    # Defines arithmetic operators (`__r*__` handles Python floats on the left, e.g., `2.0 + x`).
    def __add__(self, other: ScalarLike) -> Scalar: ...
    def __radd__(self, other: ScalarLike) -> Scalar: ...
    def __sub__(self, other: ScalarLike) -> Scalar: ...
    def __rsub__(self, other: ScalarLike) -> Scalar: ...
    def __mul__(self, other: ScalarLike) -> Scalar: ...
    def __rmul__(self, other: ScalarLike) -> Scalar: ...
    def __truediv__(self, other: ScalarLike) -> Scalar: ...
    def __rtruediv__(self, other: ScalarLike) -> Scalar: ...
    def __neg__(self) -> Scalar: ...

    # Defines elementary math primitives used by Welford and Online Softmax.
    @classmethod
    def sq(cls, x: ScalarLike) -> Scalar: ...

    @classmethod
    def exp(cls, x: ScalarLike) -> Scalar: ...

    @classmethod
    def sqrt(cls, x: ScalarLike) -> Scalar: ...

    @classmethod
    def maximum(cls, a: ScalarLike, b: ScalarLike) -> Scalar: ...

    # Selects between two scalar branches without evaluating the unselected branch.
    @classmethod
    def select(
        cls, cond: Cond, on_true: ScalarLike, on_false: ScalarLike
    ) -> Scalar: ...


ScalarLike: TypeAlias = Scalar | f64Like

# Registers automatic upcasting from Python floats/ints (via f64) into Scalar.
converter(f64, Scalar, Scalar)

# Exposes module-level aliases for concise math-style expressions.
sq = Scalar.sq
exp = Scalar.exp
sqrt = Scalar.sqrt
maximum = Scalar.maximum
select = Scalar.select
eq_scalar = Cond.eq


class Tensor(Expr):
    """Represents a tensor combinator node with explicit shapes and state layout."""

    # Represents a named input tensor with explicit shape and dtype.
    @classmethod
    def input(cls, name: StringLike, shape: Vec[i64], dtype: StringLike) -> Tensor: ...

    # Applies `body` elementwise across same-shaped `inputs`, appending `item_shape` to the output shape.
    # Uses one scalar per output component (e.g., `item_shape=[]` for a scalar, `[3]` for 3 fields).
    @classmethod
    def map(
        cls, inputs: Vec[Tensor], body: Vec[Scalar], item_shape: Vec[i64]
    ) -> Tensor: ...

    # Reduces `data` along `axis` (before the trailing `state_shape` dims) using `init` and `combine`.
    # Binds the two incoming states in `combine` via `Scalar.left(i)` and `Scalar.right(i)`.
    @classmethod
    def reduce(
        cls,
        data: Tensor,
        axis: i64Like,
        state_shape: Vec[i64],
        init: Vec[Scalar],
        combine: Vec[Scalar],
    ) -> Tensor: ...

    # Broadcasts `data` to `shape`, placing each source axis at the target axis listed in `dims`.
    # Repeats unmapped axes (and size-1 axes) to match `shape`.
    @classmethod
    def broadcast(cls, data: Tensor, shape: Vec[i64], dims: Vec[i64]) -> Tensor: ...

    # Selects a single slice `index` along `axis` and drops that axis from the shape.
    @classmethod
    def slice_index(cls, data: Tensor, axis: i64Like, index: i64Like) -> Tensor: ...
