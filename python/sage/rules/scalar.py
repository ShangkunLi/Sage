"""Rewrites finite real expressions with explicit premises for partial operations.

The algebra permits reassociation. Literal folding only introduces exact results.
A nonzero fact about a Map slot belongs in a local proof, never in a shared graph.
"""

from __future__ import annotations

import operator
from collections.abc import Callable, Iterator

from egglog import (
    Fact,
    Unit,
    Vec,
    eq,
    f64,
    function,
    i64,
    ne,
    relation,
    rewrite,
    rule,
    ruleset,
    set_,
    var,
    vars_,
)

from sage.ir import Cond, Scalar, eq_scalar, exp, maximum, select, sq, sqrt

# =============================================================================
# Shared scalar traversal.
# =============================================================================

UNARY_OPS: tuple[Callable[[Scalar], Scalar], ...] = (operator.neg, sq, exp, sqrt)
BINARY_OPS: tuple[Callable[[Scalar, Scalar], Scalar], ...] = (
    operator.add,
    operator.sub,
    operator.mul,
    operator.truediv,
    maximum,
)


def _select_equal(x: Scalar, y: Scalar, yes: Scalar, no: Scalar) -> Scalar:
    """Exposes both comparison operands to the scalar traversal."""
    return select(eq_scalar(x, y), yes, no)


def scalar_nodes(
    *, include_select: bool = True
) -> Iterator[tuple[Scalar, tuple[Scalar, ...], Callable[..., Scalar]]]:
    """Yields each scalar operator with its operands and a way to rebuild it."""
    a, b, c, d = vars_("a b c d", Scalar)
    for unary in UNARY_OPS:
        yield unary(a), (a,), unary
    for binary in BINARY_OPS:
        yield binary(a, b), (a, b), binary

    if include_select:
        yield _select_equal(c, d, a, b), (c, d, a, b), _select_equal


# =============================================================================
# Part 1. Scalar analysis.
# =============================================================================

scalar_analysis = ruleset(name="scalar_analysis")

# Global positivity/nonzero facts, symbolic exponent eligibility, and scoped domain proofs.
nonzero = relation("nonzero", Scalar)  # Proven != 0 globally (safe for any e-graph union).
positive = relation("positive", Scalar)  # Proven > 0 globally (used for empty-partition markers).
formal_exponent = relation("formal_exponent", Scalar)  # Safe exponent for exp(a)*exp(-a)=1 / inversion.
domain_query = relation("domain_query", Vec[i64], Scalar)  # Demand trigger for defined_in(flags, expr).
defined_in = relation("defined_in", Vec[i64], Scalar)  # Proven well-defined under positive-field flags.
contains_arg = relation("contains_arg", Scalar, i64)  # Syntactic presence of Scalar.arg(i).
contains_literal = relation("contains_literal", Scalar, f64)  # Syntactic presence of literal Scalar(v).


@function(merge=lambda old, new: old.min(new))
def scalar_depth(expr: Scalar) -> i64:
    """Measures the shortest concrete expression (0 for leaves; absent while substitutions are pending)."""
    ...


@function(merge=lambda old, new: old.min(new))
def uses_arg(expr: Scalar, target_idx: i64) -> i64:
    """Demand-driven independence check: 1 = check requested / may depend, 0 = proven independent."""
    ...


@function(merge=lambda old, new: old.max(new))
def nonzero_in(nonzero_args: Vec[i64], expr: Scalar) -> i64:
    """Scoped nonzero check under nonzero_args flags: 0 = check requested / unknown, 1 = proven nonzero."""
    ...


def independent_of(expr: Scalar, index: i64) -> Fact:
    """Checks whether at least one equivalent form is independent of this slot."""
    return eq(uses_arg(expr, index)).to(i64(0))


@scalar_analysis.register
def _scalar_analysis():
    """Derives structural facts, dependencies, and domain proofs."""
    expr, a, b = vars_("expr a b", Scalar)
    i, target = vars_("i target", i64)
    value = var("value", f64)
    flags = var("flags", Vec[i64])

    # Leaves have depth zero. Pending substitutions have no depth until they resolve.
    leaf = set_(scalar_depth(expr)).to(i64(0))
    yield rule(eq(expr).to(Scalar.arg(i))).then(leaf, contains_arg(expr, i))
    yield rule(eq(expr).to(Scalar(value))).then(leaf, contains_literal(expr, value))
    yield rule(eq(expr).to(Scalar.left(i))).then(leaf)
    yield rule(eq(expr).to(Scalar.right(i))).then(leaf)

    for node, children, _ in scalar_nodes():
        levels = tuple(var(f"level_{j}", i64) for j in range(len(children)))
        largest = levels[0]
        for level in levels[1:]:
            largest = largest.max(level)
        yield rule(
            eq(expr).to(node),
            *(
                eq(level).to(scalar_depth(child))
                for level, child in zip(levels, children)
            ),
        ).then(set_(scalar_depth(expr)).to(largest + 1))
        for child in children:
            yield rule(eq(expr).to(node), contains_arg(child, i)).then(
                contains_arg(expr, i)
            )
            yield rule(eq(expr).to(node), contains_literal(child, value)).then(
                contains_literal(expr, value)
            )

    # Proves independence only when every operand is independent.
    for leaf in (Scalar(value), Scalar.left(i), Scalar.right(i)):
        yield rule(eq(uses_arg(leaf, target)).to(i64(1))).then(
            set_(uses_arg(leaf, target)).to(i64(0))
        )
    yield rule(eq(uses_arg(Scalar.arg(i), target)).to(i64(1)), ne(i).to(target)).then(
        set_(uses_arg(Scalar.arg(i), target)).to(i64(0))
    )
    for node, children, _ in scalar_nodes():
        pending = eq(uses_arg(node, target)).to(i64(1))
        yield rule(pending).then(
            *(set_(uses_arg(child, target)).to(i64(1)) for child in children)
        )
        yield rule(
            pending, *(independent_of(child, target) for child in children)
        ).then(set_(uses_arg(node, target)).to(i64(0)))

    # Uses the normal range common to all supported input dtypes.
    min_normal, max_finite = 2.0**-14, 65504.0
    yield rule(
        eq(expr).to(Scalar(value)),
        value.is_finite(),
        abs(value) >= min_normal,
        abs(value) <= max_finite,
    ).then(nonzero(expr))
    yield rule(eq(expr).to(Scalar(value)), nonzero(expr), value > 0.0).then(
        positive(expr)
    )
    yield rule(eq(expr).to(-a), nonzero(a)).then(nonzero(expr))
    yield rule(eq(expr).to(maximum(a, b)), positive(a), positive(b)).then(
        positive(expr)
    )
    yield rule(eq(expr).to(a + b), positive(a), positive(b)).then(positive(expr))

    # Allows exp(a)*exp(-a) = 1 and symbolic exp inversion: constants must stay within
    # normal float range; symbolic args are checked for boundedness during promotion.
    yield rule(eq(expr).to(Scalar.arg(i))).then(formal_exponent(expr))
    yield rule(eq(expr).to(-a), formal_exponent(a)).then(formal_exponent(expr))
    yield rule(
        eq(expr).to(Scalar(value)),
        abs(value).exp() <= max_finite,
        (-abs(value)).exp() >= min_normal,
    ).then(formal_exponent(expr))

    # Scopes nonzero assumptions to the current reduction fields.
    pending = eq(nonzero_in(flags, expr)).to(i64(0))
    yield rule(pending, nonzero(expr)).then(set_(nonzero_in(flags, expr)).to(i64(1)))
    yield rule(
        pending,
        eq(expr).to(Scalar.arg(i)),
        i >= 0,
        i < flags.length(),
        eq(flags[i]).to(i64(1)),
    ).then(set_(nonzero_in(flags, expr)).to(i64(1)))
    yield rule(pending, eq(expr).to(-a)).then(set_(nonzero_in(flags, a)).to(i64(0)))
    yield rule(pending, eq(expr).to(-a), eq(nonzero_in(flags, a)).to(i64(1))).then(
        set_(nonzero_in(flags, expr)).to(i64(1))
    )

    # Visits only formulas requested by a promotion candidate.
    yield rule(domain_query(flags, Scalar(value)), value.is_finite()).then(
        defined_in(flags, Scalar(value))
    )
    yield rule(domain_query(flags, Scalar.arg(i)), i >= 0, i < flags.length()).then(
        defined_in(flags, Scalar.arg(i))
    )
    for node, children, op in scalar_nodes(include_select=False):
        # Requires a separate nonnegative proof before moving a square root.
        if op is sqrt:
            continue
        request = domain_query(flags, node)
        guards: list[Unit | Fact] = [defined_in(flags, child) for child in children]
        yield rule(request).then(*(domain_query(flags, child) for child in children))
        if op is operator.truediv:
            denominator = nonzero_in(flags, children[1])
            yield rule(request).then(set_(denominator).to(i64(0)))
            guards.append(eq(denominator).to(i64(1)))
        yield rule(request, *guards).then(defined_in(flags, node))


# =============================================================================
# Part 2. Constant folding and simplification.
# =============================================================================

scalar_simplify = ruleset(name="scalar_simplify")

exact_integer = relation("exact_integer", f64, i64)  # Small exact integer literals safe to fold.
has_select = relation("has_select", Scalar)  # Marks expressions containing a nested select.
branch_query = relation("branch_query", Scalar, Cond, i64)  # Demand trigger for branch_value.


@function(merge=lambda old, new: old)
def branch_value(expr: Scalar, cond: Cond, is_true: i64) -> Scalar:
    """Returns a simplified form of expr valid only where cond is true (1) or false (0)."""
    ...


@scalar_simplify.register
def _scalar_simplify():
    """Folds exact arithmetic and simplifies scalar identities and branches."""
    a, b, result = vars_("a b result", Scalar)
    x, y = vars_("x y", f64)
    i, j, is_true = vars_("i j is_true", i64)
    cond = var("cond", Cond)

    # Bounds each operand so even a product fits exactly in the f64 significand.
    limit = float(2**26)
    yield rule(
        eq(a).to(Scalar(x)),
        x.is_finite(),
        x >= -limit,
        x <= limit,
        eq(i).to(x.to_i64()),
        eq(f64.from_i64(i)).to(x),
    ).then(exact_integer(x, i))
    exact = exact_integer(x, i), exact_integer(y, j)
    yield rewrite(Scalar(x) + Scalar(y)).to(Scalar(f64.from_i64(i + j)), *exact)
    yield rewrite(Scalar(x) - Scalar(y)).to(Scalar(f64.from_i64(i - j)), *exact)
    yield rewrite(Scalar(x) * Scalar(y)).to(Scalar(f64.from_i64(i * j)), *exact)
    yield rewrite(Scalar(x) / Scalar(y)).to(
        Scalar(f64.from_i64(i / j)),
        *exact,
        ne(j).to(i64(0)),
        eq(i % j).to(i64(0)),
    )
    yield rewrite(sq(Scalar(x))).to(Scalar(f64.from_i64(i * i)), exact_integer(x, i))
    yield rewrite(-Scalar(x)).to(Scalar(-x), x.is_finite())
    yield rewrite(maximum(Scalar(x), Scalar(y))).to(Scalar(x.max(y)))

    # Drops redundant zeros and self-canceling sums or differences.
    yield rewrite(a + Scalar(0.0), subsume=True).to(a)
    yield rewrite(Scalar(0.0) + a, subsume=True).to(a)
    yield rewrite(a - Scalar(0.0), subsume=True).to(a)
    yield rewrite(Scalar(0.0) - a, subsume=True).to(-a)
    yield rewrite(a - a, subsume=True).to(Scalar(0.0))
    yield rewrite(a + (-a), subsume=True).to(Scalar(0.0))
    yield rewrite((-a) + a, subsume=True).to(Scalar(0.0))

    # Removes neutral factors and products with zero.
    yield rewrite(a * Scalar(1.0), subsume=True).to(a)
    yield rewrite(Scalar(1.0) * a, subsume=True).to(a)
    yield rewrite(a * Scalar(0.0), subsume=True).to(Scalar(0.0))
    yield rewrite(Scalar(0.0) * a, subsume=True).to(Scalar(0.0))
    yield rewrite(a / Scalar(1.0), subsume=True).to(a)

    # Simplifies signs.
    yield rewrite(-(-a)).to(a)
    yield rewrite(-(a - b)).to(b - a)
    yield rewrite(a + (-b)).to(a - b)
    yield rewrite(a - (-b)).to(a + b)
    yield rewrite((-a) * b).to(-(a * b))
    yield rewrite(a * (-b)).to(-(a * b))
    yield rewrite((-a) * (-b)).to(a * b)
    yield rewrite((-a) / b).to(-(a / b))
    yield rewrite(Scalar(-1.0) * a).to(-a)

    # Simplifies exponentials, squares, maxima, and constant branches.
    yield rewrite(exp(Scalar(0.0))).to(Scalar(1.0))
    yield rewrite(exp(a) * exp(-a)).to(Scalar(1.0), formal_exponent(a))
    yield rewrite(exp(-a) * exp(a)).to(Scalar(1.0), formal_exponent(a))
    yield rewrite(a / exp(b)).to(a * exp(-b), formal_exponent(b))
    yield rewrite(a / exp(-b)).to(a * exp(b), formal_exponent(b))
    yield rewrite(sq(-a)).to(sq(a))
    yield rewrite(sq(a - b)).to(sq(b - a))
    yield rewrite(maximum(a, a)).to(a)
    yield rewrite(select(cond, a, a)).to(a)
    yield rewrite(select(eq_scalar(Scalar(x), Scalar(x)), a, b)).to(a)
    yield rewrite(select(eq_scalar(Scalar(x), Scalar(y)), a, b)).to(b, ne(x).to(y))

    # Propagates known select conditions into nested selects via a lookup table (branch_value)
    # rather than unioning branch-specific simplifications globally, so unreachable branches
    # cannot merge distinct global constants.
    choice = select(cond, a, b)
    yield rule(eq(result).to(choice)).then(has_select(result))
    for node, children, _ in scalar_nodes():
        for child in children:
            yield rule(eq(result).to(node), has_select(child)).then(has_select(result))

    for branch_truth, branch, simplified in (
        (i64(1), a, select(cond, result, b)),
        (i64(0), b, select(cond, a, result)),
    ):
        yield rule(eq(result).to(choice), has_select(branch)).then(
            branch_query(branch, cond, branch_truth)
        )
        yield rewrite(choice).to(
            simplified,
            eq(result).to(branch_value(branch, cond, branch_truth)),
        )
        yield rule(branch_query(choice, cond, branch_truth)).then(
            branch_query(branch, cond, branch_truth)
        )
        yield rule(
            branch_query(choice, cond, branch_truth),
            eq(result).to(branch_value(branch, cond, branch_truth)),
        ).then(set_(branch_value(choice, cond, branch_truth)).to(result))
    for leaf in (Scalar(x), Scalar.arg(i), Scalar.left(i), Scalar.right(i)):
        yield rule(branch_query(leaf, cond, is_true)).then(
            set_(branch_value(leaf, cond, is_true)).to(leaf)
        )
    for node, children, rebuild in scalar_nodes():
        request: list[Unit | Fact] = [branch_query(node, cond, is_true)]
        if rebuild is _select_equal:
            request.append(ne(eq_scalar(*children[:2])).to(cond))
        yield rule(*request).then(
            *(branch_query(child, cond, is_true) for child in children)
        )
        outputs = tuple(var(f"out_{index}", Scalar) for index in range(len(children)))
        yield rule(
            *request,
            *(
                eq(out).to(branch_value(child, cond, is_true))
                for out, child in zip(outputs, children)
            ),
        ).then(set_(branch_value(node, cond, is_true)).to(rebuild(*outputs)))


# =============================================================================
# Part 3. Algebraic rewrites.
# =============================================================================

scalar_ac = ruleset(name="scalar_ac")
scalar_expand = ruleset(name="scalar_expand")
scalar_factor = ruleset(name="scalar_factor")
scalar_common_denom = ruleset(name="scalar_common_denom")


@scalar_ac.register
def _scalar_ac():
    """Reorders sums, products, and maxima via commutativity and associativity."""
    a, b, c = vars_("a b c", Scalar)

    yield rewrite(a + b).to(b + a)
    yield rewrite((a + b) + c).to(a + (b + c))
    yield rewrite(a + (b + c)).to((a + b) + c)

    yield rewrite(a * b).to(b * a)
    yield rewrite((a * b) * c).to(a * (b * c))
    yield rewrite(a * (b * c)).to((a * b) * c)

    # Turns subtraction into negated addition so terms can reorder freely.
    yield rewrite(a - b).to(a + (-b))
    yield rewrite(-(a + b)).to((-a) + (-b))

    # Reorders maximum expressions.
    yield rewrite(maximum(a, b)).to(maximum(b, a))
    yield rewrite(maximum(maximum(a, b), c)).to(maximum(a, maximum(b, c)))


@scalar_expand.register
def _scalar_expand():
    """Expands products, squares, fractions, and exponentials for cancellation."""
    a, b, c, d = vars_("a b c d", Scalar)

    yield rewrite((a + b) * c).to(a * c + b * c)
    yield rewrite(c * (a + b)).to(c * a + c * b)
    yield rewrite((a - b) * c).to(a * c - b * c)
    yield rewrite(c * (a - b)).to(c * a - c * b)

    # Shortens the search for binomials before distributing arbitrary products.
    yield rewrite(sq(a + b)).to(sq(a) + Scalar(2.0) * a * b + sq(b))
    yield rewrite(sq(a - b)).to(sq(a) - Scalar(2.0) * a * b + sq(b))
    yield rewrite(sq(a)).to(a * a)
    yield rewrite(sq(a * b)).to(sq(a) * sq(b))
    yield rewrite(sq(a / b)).to(sq(a) / sq(b))

    # Flattens nested fractions and cancels shared nonzero factors.
    yield rewrite((a / c) * b).to((a * b) / c, nonzero(c))
    yield rewrite(a * (b / c)).to((a * b) / c, nonzero(c))
    yield rewrite((a / c) * (b / d)).to((a * b) / (c * d), nonzero(c), nonzero(d))
    yield rewrite((a / c) / d).to(a / (c * d), nonzero(c), nonzero(d))
    yield rewrite((a * b) / b).to(a, nonzero(b))
    yield rewrite((a * c) / (b * c)).to(a / b, nonzero(c))

    # Splits exponentials of sums and differences into products.
    yield rewrite(exp(a + b)).to(exp(a) * exp(b))
    yield rewrite(exp(a - b)).to(exp(a) * exp(-b))


@scalar_factor.register
def _scalar_factor():
    """Factors shared terms, regroups fractions, and merges exponentials."""
    a, b, c = vars_("a b c", Scalar)

    # Pulls common multipliers out of sums and differences.
    yield rewrite(a * c + b * c).to((a + b) * c)
    yield rewrite(a * c - b * c).to((a - b) * c)
    yield rewrite(a * c + c).to((a + Scalar(1.0)) * c)
    yield rewrite(a * c - c).to((a - Scalar(1.0)) * c)
    yield rewrite(c - a * c).to((Scalar(1.0) - a) * c)

    # Restores compact doubled, squared, binomial, and scaled forms.
    yield rewrite(a + a).to(Scalar(2.0) * a)
    yield rewrite(a * a).to(sq(a))
    yield rewrite(sq(a) + Scalar(2.0) * a * b + sq(b)).to(sq(a + b))
    yield rewrite(sq(a) - Scalar(2.0) * a * b + sq(b)).to(sq(a - b))
    yield rewrite((a * b) / c).to(a * (b / c), nonzero(c))

    yield rewrite(a / c + b / c).to((a + b) / c, nonzero(c))
    yield rewrite((a + b) / c).to(a / c + b / c, nonzero(c))
    yield rewrite(a / c - b / c).to((a - b) / c, nonzero(c))
    yield rewrite((a - b) / c).to(a / c - b / c, nonzero(c))

    # Merges multiplied exponentials back into one exp call.
    yield rewrite(exp(a) * exp(b)).to(exp(a + b))


@scalar_common_denom.register
def _scalar_common_denom():
    """Lifts sums and differences involving a fraction over one denominator."""
    a, b, c = vars_("a b c", Scalar)

    yield rewrite(a + b / c).to((a * c + b) / c, nonzero(c))
    yield rewrite(a - b / c).to((a * c - b) / c, nonzero(c))


# =============================================================================
# Part 4. Slot substitution and shifting.
# =============================================================================

scalar_replace_args = ruleset(name="scalar_replace_args")
scalar_shift_slots = ruleset(name="scalar_shift_slots")


@function(unextractable=True)
def replace_args(expr: Scalar, args: Vec[Scalar]) -> Scalar:
    """Binds each Map argument to its corresponding expression."""
    ...


@function(unextractable=True)
def replace_reduce_slots(
    expr: Scalar, left_args: Vec[Scalar], right_args: Vec[Scalar]
) -> Scalar:
    """Replaces Reduce slots left(i) and right(i) in expr for state coordinate changes."""
    ...


@function(unextractable=True)
def substitute(expr: Scalar, pattern: Scalar, replacement: Scalar) -> Scalar:
    """Replaces a matching subexpression without changing unrelated slots."""
    ...


@function(unextractable=True)
def shift_reduce_slots(expr: Scalar, offset: i64) -> Scalar:
    """Shifts Reduce state indices left(i) and right(i) in expr by offset."""
    ...


def _walk_scalar(build, guards=lambda _: ()):
    """Distributes one substitution over every supported scalar operator."""
    for node, children, rebuild in scalar_nodes():
        yield rewrite(build(node), subsume=True).to(
            rebuild(*(build(child) for child in children)), *guards(node)
        )


@scalar_replace_args.register
def _scalar_replace_args():
    """Rebinds Map arguments, Reduce fields, or one chosen subexpression."""
    value = var("value", f64)
    idx = var("idx", i64)
    args, left_args, right_args = vars_("args left_args right_args", Vec[Scalar])

    # Substitutes Map slots Scalar.arg(i) with args[i].
    for leaf in (Scalar(value), Scalar.left(idx), Scalar.right(idx)):
        yield rewrite(replace_args(leaf, args), subsume=True).to(leaf)
    yield rewrite(replace_args(Scalar.arg(idx), args), subsume=True).to(
        args[idx], idx >= 0, idx < args.length()
    )
    yield from _walk_scalar(lambda e: replace_args(e, args))

    # Substitutes Reduce slots Scalar.left(i) and Scalar.right(i) inside combine bodies.
    for leaf in (Scalar(value), Scalar.arg(idx)):
        yield rewrite(
            replace_reduce_slots(leaf, left_args, right_args), subsume=True
        ).to(leaf)
    yield rewrite(
        replace_reduce_slots(Scalar.left(idx), left_args, right_args), subsume=True
    ).to(left_args[idx], idx >= 0, idx < left_args.length())
    yield rewrite(
        replace_reduce_slots(Scalar.right(idx), left_args, right_args), subsume=True
    ).to(right_args[idx], idx >= 0, idx < right_args.length())
    yield from _walk_scalar(lambda e: replace_reduce_slots(e, left_args, right_args))

    # Stops at a matching subtree so the replacement is never substituted again.
    pattern, replacement = vars_("pattern replacement", Scalar)
    yield rewrite(substitute(pattern, pattern, replacement), subsume=True).to(
        replacement
    )
    for leaf in (Scalar(value), Scalar.arg(idx), Scalar.left(idx), Scalar.right(idx)):
        yield rewrite(substitute(leaf, pattern, replacement), subsume=True).to(
            leaf, ne(leaf).to(pattern)
        )
    yield from _walk_scalar(
        lambda expr: substitute(expr, pattern, replacement),
        guards=lambda expr: (ne(expr).to(pattern),),
    )


@scalar_shift_slots.register
def _scalar_shift_slots():
    """Shifts both sides of the second reduction by the first reduction's width."""
    value = var("value", f64)
    idx, offset = vars_("idx offset", i64)

    yield rewrite(shift_reduce_slots(Scalar(value), offset), subsume=True).to(
        Scalar(value)
    )
    yield rewrite(shift_reduce_slots(Scalar.arg(idx), offset), subsume=True).to(
        Scalar.arg(idx)
    )
    yield rewrite(shift_reduce_slots(Scalar.left(idx), offset), subsume=True).to(
        Scalar.left(idx + offset)
    )
    yield rewrite(shift_reduce_slots(Scalar.right(idx), offset), subsume=True).to(
        Scalar.right(idx + offset)
    )

    yield from _walk_scalar(lambda expr: shift_reduce_slots(expr, offset))


# =============================================================================
# Part 5. Scalar inversion.
# =============================================================================

scalar_invert = ruleset(name="scalar_invert")


@function
def invert_scalar(
    expr: Scalar,
    target_idx: i64,
    output: Scalar,
    nonzero_args: Vec[i64] = Vec[i64].empty(),
) -> Scalar:
    """Solves expr == output for Scalar.arg(target_idx) under scoped nonzero_args flags."""
    ...


@scalar_invert.register
def _scalar_invert():
    """Solves for a single input by undoing one operation at a time."""
    a, b, output, target = vars_("a b output target", Scalar)
    target_idx = var("target_idx", i64)
    nonzero_args = var("nonzero_args", Vec[i64])

    check_a = set_(uses_arg(a, target_idx)).to(i64(1))
    check_b = set_(uses_arg(b, target_idx)).to(i64(1))
    a_independent = independent_of(a, target_idx)
    b_independent = independent_of(b, target_idx)

    # Solves exponential rescaling symbolically. Promotion checks the merge separately.
    unscaled = invert_scalar(a, target_idx, output * exp(-b), nonzero_args)
    yield rewrite(invert_scalar(a * exp(b), target_idx, output, nonzero_args)).to(
        unscaled, b_independent, formal_exponent(b)
    )
    yield rewrite(invert_scalar(exp(b) * a, target_idx, output, nonzero_args)).to(
        unscaled, b_independent, formal_exponent(b)
    )

    # Stops once only the target slot remains and peels off unary negation.
    yield rewrite(
        invert_scalar(Scalar.arg(target_idx), target_idx, output, nonzero_args)
    ).to(output)
    yield rewrite(invert_scalar(-a, target_idx, output, nonzero_args)).to(
        invert_scalar(a, target_idx, -output, nonzero_args)
    )

    # Requests a dependency check for each operand.
    for expression in (a + b, a - b, a * b, a / b):
        query = invert_scalar(expression, target_idx, output, nonzero_args)
        yield rule(eq(target).to(query)).then(check_a, check_b)

    # Peels off the operand that is independent of the target.
    yield rewrite(invert_scalar(a + b, target_idx, output, nonzero_args)).to(
        invert_scalar(a, target_idx, output - b, nonzero_args), b_independent
    )
    yield rewrite(invert_scalar(a + b, target_idx, output, nonzero_args)).to(
        invert_scalar(b, target_idx, output - a, nonzero_args), a_independent
    )
    yield rewrite(invert_scalar(a - b, target_idx, output, nonzero_args)).to(
        invert_scalar(a, target_idx, output + b, nonzero_args), b_independent
    )
    yield rewrite(invert_scalar(a - b, target_idx, output, nonzero_args)).to(
        invert_scalar(b, target_idx, a - output, nonzero_args), a_independent
    )

    # Requires a nonzero scale before introducing a division.
    yield rule(
        eq(target).to(invert_scalar(a * b, target_idx, output, nonzero_args))
    ).then(
        set_(nonzero_in(nonzero_args, a)).to(i64(0)),
        set_(nonzero_in(nonzero_args, b)).to(i64(0)),
    )
    yield rule(
        eq(target).to(invert_scalar(a / b, target_idx, output, nonzero_args))
    ).then(
        set_(nonzero_in(nonzero_args, a)).to(i64(0)),
        set_(nonzero_in(nonzero_args, b)).to(i64(0)),
        set_(nonzero_in(nonzero_args, output)).to(i64(0)),
    )
    yield rewrite(invert_scalar(a * b, target_idx, output, nonzero_args)).to(
        invert_scalar(a, target_idx, output / b, nonzero_args),
        b_independent,
        eq(nonzero_in(nonzero_args, b)).to(i64(1)),
    )
    yield rewrite(invert_scalar(a * b, target_idx, output, nonzero_args)).to(
        invert_scalar(b, target_idx, output / a, nonzero_args),
        a_independent,
        eq(nonzero_in(nonzero_args, a)).to(i64(1)),
    )
    yield rewrite(invert_scalar(a / b, target_idx, output, nonzero_args)).to(
        invert_scalar(a, target_idx, output * b, nonzero_args),
        b_independent,
        eq(nonzero_in(nonzero_args, b)).to(i64(1)),
    )
    yield rewrite(invert_scalar(a / b, target_idx, output, nonzero_args)).to(
        invert_scalar(b, target_idx, a / output, nonzero_args),
        a_independent,
        eq(nonzero_in(nonzero_args, a)).to(i64(1)),
        eq(nonzero_in(nonzero_args, output)).to(i64(1)),
    )
