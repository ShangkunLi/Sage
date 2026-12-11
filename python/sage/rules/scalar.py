"""Defines scalar rewrite rules and expression helpers for SAGE-IR."""

from __future__ import annotations

import operator
from collections.abc import Callable

from egglog import (
    Vec,
    eq,
    f64,
    function,
    i64,
    ne,
    rewrite,
    rule,
    ruleset,
    set_,
    var,
    vars_,
)

from sage.ir import Cond, Scalar, eq_scalar, exp, maximum, select, sq, sqrt


@ruleset
def scalar_simplify():
    """Applies scalar simplifications and constant folding."""
    a, b = vars_("a b", Scalar)
    cond = var("cond", Cond)
    x, y = vars_("x y", f64)

    # Folds numeric constants while leaving division by zero symbolic.
    yield rewrite(-Scalar(x)).to(Scalar(-x))
    yield rewrite(Scalar(x) + Scalar(y)).to(Scalar(x + y))
    yield rewrite(Scalar(x) - Scalar(y)).to(Scalar(x - y))
    yield rewrite(Scalar(x) * Scalar(y)).to(Scalar(x * y))
    yield rewrite(Scalar(x) / Scalar(y)).to(Scalar(x / y), ne(y).to(f64(0.0)))
    yield rewrite(sq(Scalar(x))).to(Scalar(x * x))
    yield rewrite(maximum(Scalar(x), Scalar(y))).to(Scalar(x.max(y)))

    # Drops redundant zeros and self-canceling sums or differences.
    yield rewrite(a + Scalar(0.0)).to(a)
    yield rewrite(Scalar(0.0) + a).to(a)
    yield rewrite(a - Scalar(0.0)).to(a)
    yield rewrite(Scalar(0.0) - a).to(-a)
    yield rewrite(a - a).to(Scalar(0.0))
    yield rewrite(a + (-a)).to(Scalar(0.0))
    yield rewrite((-a) + a).to(Scalar(0.0))

    # Drops redundant ones, zeros, and nested negation signs.
    yield rewrite(a * Scalar(1.0)).to(a)
    yield rewrite(Scalar(1.0) * a).to(a)
    yield rewrite(a * Scalar(0.0)).to(Scalar(0.0))
    yield rewrite(Scalar(0.0) * a).to(Scalar(0.0))
    yield rewrite(a / Scalar(1.0)).to(a)
    yield rewrite(-(-a)).to(a)
    yield rewrite(a + (-b)).to(a - b)
    yield rewrite(a - (-b)).to(a + b)
    yield rewrite((-a) * b).to(-(a * b))
    yield rewrite(a * (-b)).to(-(a * b))
    yield rewrite((-a) * (-b)).to(a * b)
    yield rewrite((-a) / b).to(-(a / b))
    yield rewrite(Scalar(-1.0) * a).to(-a)

    # Simplifies exponentials, squares, max, and constant select branches.
    yield rewrite(exp(Scalar(0.0))).to(Scalar(1.0))
    yield rewrite(exp(a) * exp(-a)).to(Scalar(1.0))
    yield rewrite(exp(-a) * exp(a)).to(Scalar(1.0))
    yield rewrite(a / exp(b)).to(a * exp(-b))
    yield rewrite(a / exp(-b)).to(a * exp(b))
    yield rewrite(sq(-a)).to(sq(a))
    yield rewrite(maximum(a, a)).to(a)
    yield rewrite(select(cond, a, a)).to(a)
    yield rewrite(select(eq_scalar(Scalar(x), Scalar(x)), a, b)).to(a)
    yield rewrite(select(eq_scalar(Scalar(x), Scalar(y)), a, b)).to(b, ne(x).to(y))


@ruleset
def scalar_ac():
    """Reorders sums, products, and maxima via commutativity and associativity."""
    a, b, c = vars_("a b c", Scalar)

    # Reorders additions and multiplications so matching terms meet.
    yield rewrite(a + b).to(b + a)
    yield rewrite((a + b) + c).to(a + (b + c))
    yield rewrite(a + (b + c)).to((a + b) + c)
    yield rewrite(a * b).to(b * a)
    yield rewrite((a * b) * c).to(a * (b * c))
    yield rewrite(a * (b * c)).to((a * b) * c)

    # Turns subtraction into negated addition so terms can reorder freely.
    yield rewrite(a - b).to(a + (-b))
    yield rewrite(-(a + b)).to((-a) + (-b))

    # Reorders maximum expressions for Softmax and FlashAttention merges.
    yield rewrite(maximum(a, b)).to(maximum(b, a))
    yield rewrite(maximum(maximum(a, b), c)).to(maximum(a, maximum(b, c)))


@ruleset
def scalar_expand():
    """Expands products, squares, fractions, and exponentials for cancellation."""
    a, b, c, d = vars_("a b c d", Scalar)

    # Distributes multiplication over sums and differences.
    yield rewrite((a + b) * c).to(a * c + b * c)
    yield rewrite(c * (a + b)).to(c * a + c * b)
    yield rewrite((a - b) * c).to(a * c - b * c)
    yield rewrite(c * (a - b)).to(c * a - c * b)

    # Unfolds squares so algebraic cancellation can match expanded terms.
    yield rewrite(sq(a)).to(a * a)
    yield rewrite(sq(a * b)).to(sq(a) * sq(b))
    yield rewrite(sq(a / b)).to(sq(a) / sq(b))

    # Flattens nested fractions and cancels shared numerator/denominator factors.
    yield rewrite((a / c) * b).to((a * b) / c)
    yield rewrite(a * (b / c)).to((a * b) / c)
    yield rewrite((a / c) * (b / d)).to((a * b) / (c * d))
    yield rewrite((a / c) / d).to(a / (c * d))
    yield rewrite((a * b) / b).to(a)
    yield rewrite((a * c) / (b * c)).to(a / b)

    # Splits exponentials of sums and differences into products.
    yield rewrite(exp(a + b)).to(exp(a) * exp(b))
    yield rewrite(exp(a - b)).to(exp(a) * exp(-b))


@ruleset
def scalar_factor():
    """Factors shared terms, regroups fractions, and merges exponentials."""
    a, b, c = vars_("a b c", Scalar)

    # Pulls common multipliers out of sums and differences.
    yield rewrite(a * c + b * c).to((a + b) * c)
    yield rewrite(a * c - b * c).to((a - b) * c)
    yield rewrite(a * c + c).to((a + Scalar(1.0)) * c)
    yield rewrite(a * c - c).to((a - Scalar(1.0)) * c)
    yield rewrite(c - a * c).to((Scalar(1.0) - a) * c)

    # Restores compact doubled, squared, and scaled forms.
    yield rewrite(a + a).to(Scalar(2.0) * a)
    yield rewrite(a * a).to(sq(a))
    yield rewrite((a * b) / c).to(a * (b / c))

    # Combines or splits fractions sharing the same denominator.
    yield rewrite((a / c) + (b / c)).to((a + b) / c)
    yield rewrite((a / c) - (b / c)).to((a - b) / c)
    yield rewrite((a + b) / c).to((a / c) + (b / c))
    yield rewrite((a - b) / c).to((a / c) - (b / c))

    # Merges multiplied exponentials back into one exp call.
    yield rewrite(exp(a) * exp(b)).to(exp(a + b))


@ruleset
def scalar_common_denom():
    """Lifts sums and differences involving a fraction over one denominator."""
    a, b, c = vars_("a b c", Scalar)

    # Keeps rational lifting separate so callers enable it only when needed.
    yield rewrite(a + (b / c)).to((a * c + b) / c)
    yield rewrite(a - (b / c)).to((a * c - b) / c)


# Lists unary and binary scalar ops shared by the recursive expression helpers.
_UNARY_OPS: tuple[Callable[[Scalar], Scalar], ...] = (operator.neg, sq, exp, sqrt)
_BINARY_OPS: tuple[Callable[[Scalar, Scalar], Scalar], ...] = (
    operator.add,
    operator.sub,
    operator.mul,
    operator.truediv,
    maximum,
)


@function
def replace_args(expr: Scalar, args: Vec[Scalar]) -> Scalar:
    """Replaces each Map slot Scalar.arg(i) in expr with args[i]."""
    ...


@ruleset
def scalar_replace_args():
    """Inlines Map input expressions into a scalar body for Map fusion."""
    a, b, c, d = vars_("a b c d", Scalar)
    val = var("val", f64)
    idx = var("idx", i64)
    args = var("args", Vec[Scalar])

    # Replaces Map argument slots while leaving literals and Reduce slots intact.
    yield rewrite(replace_args(Scalar(val), args)).to(Scalar(val))
    yield rewrite(replace_args(Scalar.arg(idx), args)).to(
        args[idx], idx >= i64(0), idx < args.length()
    )
    yield rewrite(replace_args(Scalar.left(idx), args)).to(Scalar.left(idx))
    yield rewrite(replace_args(Scalar.right(idx), args)).to(Scalar.right(idx))

    # Pushes replacement recursively through arithmetic and select nodes.
    for op in _UNARY_OPS:
        yield rewrite(replace_args(op(a), args)).to(op(replace_args(a, args)))
    for op in _BINARY_OPS:
        yield rewrite(replace_args(op(a, b), args)).to(
            op(replace_args(a, args), replace_args(b, args))
        )
    yield rewrite(replace_args(select(eq_scalar(c, d), a, b), args)).to(
        select(
            eq_scalar(replace_args(c, args), replace_args(d, args)),
            replace_args(a, args),
            replace_args(b, args),
        )
    )


@function
def shift_reduce_slots(expr: Scalar, offset: i64) -> Scalar:
    """Shifts Reduce state indices left(i) and right(i) in expr by offset."""
    ...


@ruleset
def scalar_shift_slots():
    """Offsets Reduce state slots when merging two Reduce nodes horizontally."""
    a, b, c, d = vars_("a b c d", Scalar)
    val = var("val", f64)
    idx, offset = vars_("idx offset", i64)

    # Offsets Reduce left/right slots while leaving literals and Map slots intact.
    yield rewrite(shift_reduce_slots(Scalar(val), offset)).to(Scalar(val))
    yield rewrite(shift_reduce_slots(Scalar.arg(idx), offset)).to(Scalar.arg(idx))
    yield rewrite(shift_reduce_slots(Scalar.left(idx), offset)).to(
        Scalar.left(idx + offset)
    )
    yield rewrite(shift_reduce_slots(Scalar.right(idx), offset)).to(
        Scalar.right(idx + offset)
    )

    # Pushes slot shifting recursively through arithmetic and select nodes.
    for op in _UNARY_OPS:
        yield rewrite(shift_reduce_slots(op(a), offset)).to(
            op(shift_reduce_slots(a, offset))
        )
    for op in _BINARY_OPS:
        yield rewrite(shift_reduce_slots(op(a, b), offset)).to(
            op(shift_reduce_slots(a, offset), shift_reduce_slots(b, offset))
        )
    yield rewrite(shift_reduce_slots(select(eq_scalar(c, d), a, b), offset)).to(
        select(
            eq_scalar(shift_reduce_slots(c, offset), shift_reduce_slots(d, offset)),
            shift_reduce_slots(a, offset),
            shift_reduce_slots(b, offset),
        )
    )


@function
def invert_scalar(expr: Scalar, target_idx: i64, output: Scalar) -> Scalar:
    """Solves expr == output for Scalar.arg(target_idx) by peeling arithmetic ops."""
    ...


@function(merge=lambda old, new: old.min(new))
def uses_arg(expr: Scalar, target_idx: i64) -> i64:
    """Reports whether expr may depend on Scalar.arg(target_idx), with 0 meaning free."""
    ...


@ruleset
def scalar_invert():
    """Inverts elementary arithmetic maps for epilogue push-in rewrites."""
    a, b, c, d, output, target = vars_("a b c d output target", Scalar)
    val = var("val", f64)
    idx, target_idx, flag = vars_("idx target_idx flag", i64)

    # Computes on demand which subexpressions avoid Scalar.arg(target_idx).
    yield rule(eq(flag).to(uses_arg(Scalar(val), target_idx))).then(
        set_(uses_arg(Scalar(val), target_idx)).to(i64(0))
    )
    yield rule(
        eq(flag).to(uses_arg(Scalar.arg(idx), target_idx)), ne(idx).to(target_idx)
    ).then(set_(uses_arg(Scalar.arg(idx), target_idx)).to(i64(0)))
    yield rule(eq(flag).to(uses_arg(Scalar.left(idx), target_idx))).then(
        set_(uses_arg(Scalar.left(idx), target_idx)).to(i64(0))
    )
    yield rule(eq(flag).to(uses_arg(Scalar.right(idx), target_idx))).then(
        set_(uses_arg(Scalar.right(idx), target_idx)).to(i64(0))
    )
    for op in _UNARY_OPS:
        yield rule(eq(flag).to(uses_arg(op(a), target_idx))).then(
            set_(uses_arg(a, target_idx)).to(i64(1))
        )
        yield rule(
            eq(flag).to(uses_arg(op(a), target_idx)),
            eq(uses_arg(a, target_idx)).to(i64(0)),
        ).then(set_(uses_arg(op(a), target_idx)).to(i64(0)))
    for op in _BINARY_OPS:
        yield rule(eq(flag).to(uses_arg(op(a, b), target_idx))).then(
            set_(uses_arg(a, target_idx)).to(i64(1)),
            set_(uses_arg(b, target_idx)).to(i64(1)),
        )
        yield rule(
            eq(flag).to(uses_arg(op(a, b), target_idx)),
            eq(uses_arg(a, target_idx)).to(i64(0)),
            eq(uses_arg(b, target_idx)).to(i64(0)),
        ).then(set_(uses_arg(op(a, b), target_idx)).to(i64(0)))
    yield rule(eq(flag).to(uses_arg(select(eq_scalar(c, d), a, b), target_idx))).then(
        set_(uses_arg(c, target_idx)).to(i64(1)),
        set_(uses_arg(d, target_idx)).to(i64(1)),
        set_(uses_arg(a, target_idx)).to(i64(1)),
        set_(uses_arg(b, target_idx)).to(i64(1)),
    )
    yield rule(
        eq(flag).to(uses_arg(select(eq_scalar(c, d), a, b), target_idx)),
        eq(uses_arg(c, target_idx)).to(i64(0)),
        eq(uses_arg(d, target_idx)).to(i64(0)),
        eq(uses_arg(a, target_idx)).to(i64(0)),
        eq(uses_arg(b, target_idx)).to(i64(0)),
    ).then(set_(uses_arg(select(eq_scalar(c, d), a, b), target_idx)).to(i64(0)))

    # Stops once only the target slot remains and peels off unary negation.
    yield rewrite(invert_scalar(Scalar.arg(target_idx), target_idx, output)).to(output)
    yield rewrite(invert_scalar(-a, target_idx, output)).to(
        invert_scalar(a, target_idx, -output)
    )

    # Requests dependency checks on both operands of an invertible binary op.
    for op in (operator.add, operator.sub, operator.mul, operator.truediv):
        yield rule(eq(target).to(invert_scalar(op(a, b), target_idx, output))).then(
            set_(uses_arg(a, target_idx)).to(i64(1)),
            set_(uses_arg(b, target_idx)).to(i64(1)),
        )

    # Peels one binary op whenever the other operand does not depend on target_idx.
    yield rewrite(invert_scalar(a + b, target_idx, output)).to(
        invert_scalar(a, target_idx, output - b),
        eq(uses_arg(b, target_idx)).to(i64(0)),
    )
    yield rewrite(invert_scalar(a + b, target_idx, output)).to(
        invert_scalar(b, target_idx, output - a),
        eq(uses_arg(a, target_idx)).to(i64(0)),
    )
    yield rewrite(invert_scalar(a - b, target_idx, output)).to(
        invert_scalar(a, target_idx, output + b),
        eq(uses_arg(b, target_idx)).to(i64(0)),
    )
    yield rewrite(invert_scalar(a - b, target_idx, output)).to(
        invert_scalar(b, target_idx, a - output),
        eq(uses_arg(a, target_idx)).to(i64(0)),
    )
    yield rewrite(invert_scalar(a * b, target_idx, output)).to(
        invert_scalar(a, target_idx, output / b),
        eq(uses_arg(b, target_idx)).to(i64(0)),
    )
    yield rewrite(invert_scalar(a * b, target_idx, output)).to(
        invert_scalar(b, target_idx, output / a),
        eq(uses_arg(a, target_idx)).to(i64(0)),
    )
    yield rewrite(invert_scalar(a / b, target_idx, output)).to(
        invert_scalar(a, target_idx, output * b),
        eq(uses_arg(b, target_idx)).to(i64(0)),
    )
    yield rewrite(invert_scalar(a / b, target_idx, output)).to(
        invert_scalar(b, target_idx, a / output),
        eq(uses_arg(a, target_idx)).to(i64(0)),
    )
