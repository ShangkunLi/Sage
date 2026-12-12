"""Defines structural tensor rules and real-algebra reduction transformations.

Assumes well-formed IR and associative reductions with a two-sided identity.
The caller chooses a search budget and numerical policy.
"""

from __future__ import annotations

from egglog import (
    Set,
    String,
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

from sage.ir import Scalar, Tensor, eq_scalar, exp, maximum, select
from sage.rules.scalar import (
    contains_arg,
    contains_literal,
    defined_in,
    domain_query,
    independent_of,
    invert_scalar,
    positive,
    replace_args,
    replace_reduce_slots,
    scalar_depth,
    scalar_nodes,
    shift_reduce_slots,
    substitute,
    uses_arg,
)


# =============================================================================
# Part 1. Tensor analysis.
# =============================================================================

tensor_analysis = ruleset(name="tensor_analysis")

# Structural indexing and tracking relations populated by tensor_analysis.
input_at = relation("input_at", Vec[Tensor], i64, Tensor)  # (inputs, i, inputs[i]) for matching.
dim_slot = relation("dim_slot", Vec[i64], i64)  # Valid index i into a broadcast dims vector.
field_slot = relation("field_slot", Vec[Scalar], i64)  # Valid index i into a Map/Reduce body.
leaf_tensor = relation("leaf_tensor", Tensor)  # Non-Map tensor (input, broadcast, slice, reduce).
all_leaves = relation("all_leaves", Vec[Tensor], i64)  # Prefix 0..n-1 of inputs are leaf_tensors.
unused_prefix = relation("unused_prefix", Vec[Scalar], i64, i64)  # Outputs 0..n-1 ignore arg(i).
reduce_ref = relation("reduce_ref", Tensor, Tensor, i64)  # (node, r, k): node reads field k of r.


@function
def shape_of(tensor: Tensor) -> Vec[i64]:
    """Reports the logical shape of a tensor."""
    ...


@function(merge=lambda old, new: old.min(new))
def exact_count_limit(tensor: Tensor) -> i64:
    """Bounds consecutive integers representable in the tensor's floating dtype."""
    ...


@function
def packed_prefix(
    inputs: Vec[Tensor], body: Vec[Scalar], source: Tensor, axis: i64, count: i64
) -> Unit:
    """Marks that the first count Map outputs repack source slices 0..count-1 in order."""
    ...


@function(merge=lambda old, new: old.min(new))
def prune_slot(inputs: Vec[Tensor], body: Vec[Scalar]) -> i64:
    """Selects the smallest removable input index, or inputs.length() if none."""
    ...


@function(merge=lambda old, new: old.max(new))
def const_on_axis(inputs: Vec[Tensor], expr: Scalar, axis: i64) -> i64:
    """Marks an expression as constant only after proving axis invariance."""
    ...


@function
def reduce_spec(
    tensor: Tensor,
    inputs: Vec[Tensor],
    body: Vec[Scalar],
    axis: i64,
    src_shape: Vec[i64],
    init: Vec[Scalar],
    combine: Vec[Scalar],
) -> Unit:
    """Records a reduction's input tensors, lifted body, axis, source shape, and monoid."""
    ...


@function(merge=lambda old, new: old.length().range().map(lambda i: old[i].max(new[i])))
def positive_fields(r: Tensor) -> Vec[i64]:
    """Marks the fields proven positive in every nonempty partition."""
    ...


@function(merge=lambda old, new: old.min(new))
def marker(r: Tensor, target: i64) -> i64:
    """Picks a positive field != target to detect empty partitions, or width to append a flag."""
    ...


@tensor_analysis.register
def _tensor_analysis():
    """Infers shapes and identifies removable inputs and axis-invariant formulas."""
    t, data, src = vars_("t data src", Tensor)
    inputs, inner = vars_("inputs inner", Vec[Tensor])
    body, inner_body, init, combine = vars_("body inner_body init combine", Vec[Scalar])
    shape, dims, item, src_shape = vars_("shape dims item src_shape", Vec[i64])
    name, dtype = vars_("name dtype", String)
    axis, i, j, n, limit = vars_("axis i j n limit", i64)
    value = var("value", f64)
    empty = Vec[i64].empty()

    # Infers shapes and indexes Map inputs, fields, and broadcast axes.
    yield rule(eq(t).to(Tensor.input(name, shape, dtype))).then(
        set_(shape_of(t)).to(shape),
        leaf_tensor(t),
    )
    yield rule(eq(t).to(Tensor.broadcast(data, shape, dims))).then(
        set_(shape_of(t)).to(shape),
        leaf_tensor(t),
    )
    yield rule(eq(t).to(Tensor.broadcast(data, shape, dims)), dims.length() > 0).then(
        dim_slot(dims, i64(0))
    )
    yield rule(dim_slot(dims, i), i + 1 < dims.length()).then(dim_slot(dims, i + 1))
    yield rule(
        eq(t).to(Tensor.map(inputs, body, item)),
        inputs.length() > 0,
        eq(shape).to(shape_of(inputs[0])),
    ).then(
        set_(shape_of(t)).to(shape.append(item)),
        input_at(inputs, i64(0), inputs[0]),
        all_leaves(inputs, i64(0)),
        set_(prune_slot(inputs, body)).to(inputs.length()),
    )
    yield rule(
        eq(t).to(Tensor.map(inputs, body, item)),
        body.length() > 0,
    ).then(field_slot(body, i64(0)))
    yield rule(field_slot(body, i), i + 1 < body.length()).then(field_slot(body, i + 1))
    yield rule(
        eq(t).to(Tensor.reduce(data, axis, item, init, combine)),
        eq(shape).to(shape_of(data)),
        axis >= 0,
        axis < shape.length() - item.length(),
    ).then(
        set_(shape_of(t)).to(shape.remove(axis)),
        leaf_tensor(t),
    )
    yield rule(
        eq(t).to(Tensor.slice_index(data, axis, i)),
        eq(shape).to(shape_of(data)),
        axis >= 0,
        axis < shape.length(),
        i >= 0,
        i < shape[axis],
    ).then(
        set_(shape_of(t)).to(shape.remove(axis)),
        leaf_tensor(t),
    )

    # Limits exact counts to consecutive integers representable in the input dtype.
    for kind, bits in (("bf16", 8), ("f16", 11), ("f32", 24), ("f64", 53)):
        yield rule(eq(t).to(Tensor.input(name, shape, kind))).then(
            set_(exact_count_limit(t)).to(i64(2**bits))
        )
    for op in (
        Tensor.broadcast(data, shape, dims),
        Tensor.slice_index(data, axis, i),
        Tensor.reduce(data, axis, item, init, combine),
    ):
        yield rule(eq(t).to(op), eq(limit).to(exact_count_limit(data))).then(
            set_(exact_count_limit(t)).to(limit)
        )
    yield rule(
        eq(t).to(Tensor.map(inputs, body, item)),
        inputs.length() > 0,
        eq(limit).to(exact_count_limit(inputs[0])),
    ).then(set_(exact_count_limit(t)).to(limit))

    # Tracks when all inputs are leaves and when a Map reconstructs a sliced tensor.
    yield rule(input_at(inputs, i, data), i + 1 < inputs.length()).then(
        input_at(inputs, i + 1, inputs[i + 1])
    )
    yield rule(all_leaves(inputs, i), input_at(inputs, i, data), leaf_tensor(data)).then(
        all_leaves(inputs, i + 1)
    )
    yield rule(
        packed_prefix(inputs, body, data, axis, i),
        i < body.length(),
        input_at(inputs, i, src),
        eq(src).to(Tensor.slice_index(data, axis, i)),
        eq(body[i]).to(Scalar.arg(i)),
    ).then(packed_prefix(inputs, body, data, axis, i + 1))

    # Marks the smallest removable input slot (duplicate, constant Map, or dead input).
    candidate = (
        eq(t).to(Tensor.map(inputs, body, item)),
        input_at(inputs, i, data),
        inputs.length() > 1,
    )
    drop = set_(prune_slot(inputs, body)).to(i)
    yield rule(*candidate, input_at(inputs, j, data), j < i).then(drop)
    yield rule(
        *candidate,
        eq(data).to(Tensor.map(inner, inner_body, empty)),
        eq(inner_body.length()).to(i64(1)),
        eq(inner_body[0]).to(Scalar(value)),
    ).then(drop)
    yield rule(*candidate).then(unused_prefix(body, i, i64(0)))
    yield rule(unused_prefix(body, i, n), n < body.length()).then(
        set_(uses_arg(body[n], i)).to(i64(1))
    )
    yield rule(
        unused_prefix(body, i, n),
        n < body.length(),
        independent_of(body[n], i),
    ).then(unused_prefix(body, i, n + 1))
    yield rule(*candidate, unused_prefix(body, i, body.length())).then(drop)

    # Proves axis invariance through literals, broadcasts, and their compositions.
    yield rule(eq(i64(0)).to(const_on_axis(inputs, Scalar(value), axis))).then(
        set_(const_on_axis(inputs, Scalar(value), axis)).to(i64(1))
    )
    arg_constant = const_on_axis(inputs, Scalar.arg(i), axis)
    broadcast = (
        eq(arg_constant).to(i64(0)),
        i >= 0,
        i < inputs.length(),
        eq(inputs[i]).to(Tensor.broadcast(src, shape, dims)),
    )
    yield rule(*broadcast, dims.not_contains(axis)).then(set_(arg_constant).to(i64(1)))
    yield rule(
        *broadcast,
        eq(src_shape).to(shape_of(src)),
        dim_slot(dims, j),
        eq(dims[j]).to(axis),
        eq(src_shape[j]).to(i64(1)),
    ).then(set_(arg_constant).to(i64(1)))

    for node, children, _ in scalar_nodes():
        invariant = const_on_axis(inputs, node, axis)
        pending = eq(invariant).to(i64(0))
        facts = [const_on_axis(inputs, child, axis) for child in children]
        yield rule(pending).then(*(set_(fact).to(i64(0)) for fact in facts))
        yield rule(pending, *(eq(fact).to(i64(1)) for fact in facts)).then(
            set_(invariant).to(i64(1))
        )


@tensor_analysis.register
def _reduction_analysis():
    """Relates scalar and vector reductions to their input maps and output columns."""
    t, data, r = vars_("t data r", Tensor)
    inputs = var("inputs", Vec[Tensor])
    body, init, combine = vars_("body init combine", Vec[Scalar])
    src_shape, item = vars_("src_shape item", Vec[i64])
    axis, i, k, out_rank = vars_("axis i k out_rank", i64)
    empty = Vec[i64].empty()
    scalar_reduce = eq(init.length()).to(i64(1)), eq(combine.length()).to(i64(1))

    # Describes scalar and multi-field reductions with the same metadata.
    yield rule(
        eq(t).to(Tensor.reduce(data, axis, empty, init, combine)),
        leaf_tensor(data),
        eq(src_shape).to(shape_of(data)),
        *scalar_reduce,
    ).then(
        reduce_spec(
            t,
            Vec[Tensor](data),
            Vec[Scalar](Scalar.arg(0)),
            axis,
            src_shape,
            init,
            combine,
        ),
        reduce_ref(t, t, i64(0)),
    )
    spec = reduce_spec(t, inputs, body, axis, src_shape, init, combine)
    mapped_reduce = (inputs.length() > 0, eq(src_shape).to(shape_of(inputs[0])))
    yield rule(
        eq(t).to(Tensor.reduce(Tensor.map(inputs, body, empty), axis, empty, init, combine)),
        *mapped_reduce,
        *scalar_reduce,
        eq(body.length()).to(i64(1)),
    ).then(spec, reduce_ref(t, t, i64(0)))
    yield rule(
        eq(t).to(Tensor.reduce(Tensor.map(inputs, body, item), axis, item, init, combine)),
        *mapped_reduce,
        eq(item.length()).to(i64(1)),
        eq(body.length()).to(item[0]),
        eq(init.length()).to(item[0]),
        eq(combine.length()).to(item[0]),
    ).then(spec)
    yield rule(
        eq(t).to(Tensor.slice_index(r, out_rank, k)),
        reduce_spec(r, inputs, body, axis, src_shape, init, combine),
        eq(out_rank).to(src_shape.length() - 1),
        k >= 0,
        k < body.length(),
    ).then(reduce_ref(t, r, k))

    # Proves positivity on nonempty partitions and chooses a marker distinct from k.
    width = body.length()
    state = (
        reduce_spec(r, inputs, body, axis, src_shape, init, combine),
        width > 1,
        src_shape[axis] > 0,
    )
    unknown = width.range().map(lambda _: i64(0))
    yield rule(*state).then(set_(positive_fields(r)).to(unknown))
    positive_lift = (*state, field_slot(body, i), positive(body[i]), eq(init[i]).to(Scalar(0.0)))
    left, right = Scalar.left(i), Scalar.right(i)
    mark = set_(positive_fields(r)).to(unknown.set(i, i64(1)))
    yield rule(*positive_lift, eq(combine[i]).to(left + right)).then(mark)
    yield rule(*positive_lift, eq(combine[i]).to(right + left)).then(mark)

    # Reuses a validity field introduced by an earlier promotion.
    yield rule(*positive_lift, eq(combine[i]).to(maximum(left, right))).then(mark)
    yield rule(*positive_lift, eq(combine[i]).to(maximum(right, left))).then(mark)

    # Reserves a new validity field only when no other field tracks occupancy.
    yield rule(*state, field_slot(body, k)).then(set_(marker(r, k)).to(width))
    yield rule(
        *state,
        field_slot(body, k),
        field_slot(body, i),
        ne(i).to(k),
        eq(positive_fields(r)[i]).to(i64(1)),
    ).then(set_(marker(r, k)).to(i))


# =============================================================================
# Part 2. Map, slice, and broadcast rewrites.
# =============================================================================

tensor_map_view = ruleset(name="tensor_map_view")


@tensor_map_view.register
def _tensor_map_view():
    """Fuses pointwise maps, prunes inputs, and simplifies broadcasts and slices."""
    x, child, source = vars_("x child source", Tensor)
    inputs, inner = vars_("inputs inner", Vec[Tensor])
    body, inner_body = vars_("body inner_body", Vec[Scalar])
    item, shape, src_shape = vars_("item shape src_shape", Vec[i64])
    dims, inner_shape, inner_dims = vars_("dims inner_shape inner_dims", Vec[i64])
    i, j, axis, k = vars_("i j axis k", i64)
    value = var("value", f64)
    empty = Vec[i64].empty()
    root = Tensor.map(inputs, body, item)

    def _replace_slot(replacement: Scalar, insert: Vec[Tensor] | None = None) -> Tensor:
        """Splices the new inputs at i and shifts only the arguments to its right."""
        before = i.range()
        after = (inputs.length() - i - 1).range()
        if insert is None:
            new_inputs, width = inputs.remove(i), i64(0)
        else:
            prefix = before.map(lambda j: inputs[j])
            suffix = after.map(lambda j: inputs[i + 1 + j])
            new_inputs = prefix.append(insert).append(suffix)
            width = insert.length()

        shifted = after.map(lambda j: Scalar.arg(i + width + j))
        bindings = before.map(Scalar.arg).push(replacement).append(shifted)
        return Tensor.map(new_inputs, body.map(lambda expr: replace_args(expr, bindings)), item)

    # Inlines a Map once its inputs are distinct leaves.
    shifted_inner = replace_args(
        inner_body[0],
        inner.length().range().map(lambda idx: Scalar.arg(i + idx)),
    )
    yield rewrite(root).to(
        _replace_slot(shifted_inner, inner),
        input_at(inputs, i, child),
        eq(child).to(Tensor.map(inner, inner_body, empty)),
        eq(inner_body.length()).to(i64(1)),
        scalar_depth(inner_body[0]) > 0,
        all_leaves(inner, inner.length()),
        eq(prune_slot(inputs, body)).to(inputs.length()),
        eq(prune_slot(inner, inner_body)).to(inner.length()),
        ne(child).to(root),
    )

    # Removes one slot per round to avoid enumerating subsets of unused inputs.
    drop = eq(i).to(prune_slot(inputs, body))
    yield rewrite(root, subsume=True).to(
        _replace_slot(Scalar(value)),
        drop,
        input_at(inputs, i, child),
        eq(child).to(Tensor.map(inner, inner_body, empty)),
        eq(inner_body.length()).to(i64(1)),
        eq(inner_body[0]).to(Scalar(value)),
    )
    yield rewrite(root).to(
        Tensor.map(
            Vec[Tensor](inner[0]),
            body.map(lambda expr: replace_args(expr, Vec[Scalar](Scalar(value)))),
            item,
        ),
        eq(inputs.length()).to(i64(1)),
        eq(inputs[0]).to(Tensor.map(inner, inner_body, empty)),
        inner.length() > 0,
        eq(inner_body.length()).to(i64(1)),
        eq(inner_body[0]).to(Scalar(value)),
    )

    # Merges duplicate inputs and prunes inputs unused by every output field.
    yield rewrite(root, subsume=True).to(
        _replace_slot(Scalar.arg(j)),
        drop,
        input_at(inputs, i, child),
        input_at(inputs, j, child),
        j < i,
    )
    yield rewrite(root, subsume=True).to(
        _replace_slot(Scalar(1.0)),  # Dummy value: body never references slot i.
        drop,
        i < inputs.length(),
        unused_prefix(body, i, body.length()),
    )

    # Drops identity maps, identity broadcasts, and collapses nested broadcasts.
    yield rewrite(Tensor.map(inputs, body, empty), subsume=True).to(
        inputs[i],
        eq(body.length()).to(i64(1)),
        eq(body[0]).to(Scalar.arg(i)),
        i >= 0,
        i < inputs.length(),
    )
    yield rewrite(Tensor.broadcast(x, shape, dims)).to(
        x, eq(shape_of(x)).to(shape), eq(dims).to(shape.length().range())
    )
    yield rewrite(Tensor.broadcast(Tensor.broadcast(x, inner_shape, inner_dims), shape, dims)).to(
        Tensor.broadcast(x, shape, inner_dims.map(lambda idx: dims[idx]))
    )

    # Pushes slice_index through Broadcast on inserted, mapped, or size-1 axes.
    sliced_broadcast = Tensor.slice_index(Tensor.broadcast(x, shape, dims), axis, k)
    sliced_shape = shape.remove(axis)
    shifted_dims = dims.map(lambda dim: dim - (dim - axis).max(0).min(1))
    valid_slice = (axis >= 0, axis < shape.length(), k >= 0, k < shape[axis])
    yield rewrite(sliced_broadcast).to(
        Tensor.broadcast(x, sliced_shape, shifted_dims),
        *valid_slice,
        dims.not_contains(axis),
    )
    mapped_axis = (
        eq(src_shape).to(shape_of(x)),
        dim_slot(dims, j),
        eq(dims[j]).to(axis),
        *valid_slice,
    )
    remaining_dims = shifted_dims.remove(j)
    yield rewrite(sliced_broadcast).to(
        Tensor.broadcast(Tensor.slice_index(x, j, k), sliced_shape, remaining_dims),
        *mapped_axis,
        src_shape[j] > 1,
    )
    # Reads index zero when the source axis has size one.
    yield rewrite(sliced_broadcast).to(
        Tensor.broadcast(Tensor.slice_index(x, j, 0), sliced_shape, remaining_dims),
        *mapped_axis,
        eq(src_shape[j]).to(i64(1)),
    )

    # Pushes slice_index into a Map along its trailing item axis or a batch axis.
    yield rewrite(Tensor.slice_index(root, axis, k)).to(
        Tensor.map(inputs, Vec[Scalar](body[k]), empty),
        inputs.length() > 0,
        eq(src_shape).to(shape_of(inputs[0])),
        eq(item.length()).to(i64(1)),
        eq(axis).to(src_shape.length()),
        k >= 0,
        k < body.length(),
    )
    yield rewrite(Tensor.slice_index(root, axis, k)).to(
        Tensor.map(inputs.map(lambda node: Tensor.slice_index(node, axis, k)), body, item),
        inputs.length() > 0,
        eq(src_shape).to(shape_of(inputs[0])),
        axis >= 0,
        axis < src_shape.length(),
        k >= 0,
        k < src_shape[axis],
    )

    # Drops a Map that merely repacks every sliced field of one tensor in order.
    yield rule(
        eq(x).to(root),
        inputs.length() > 0,
        eq(body.length()).to(inputs.length()),
        input_at(inputs, i64(0), child),
        eq(child).to(Tensor.slice_index(source, axis, i64(0))),
        eq(shape).to(shape_of(source)),
        eq(axis).to(shape.length() - 1),
        eq(item).to(Vec[i64](inputs.length())),
        eq(shape[axis]).to(inputs.length()),
    ).then(packed_prefix(inputs, body, source, axis, i64(0)))
    yield rewrite(root).to(
        source,
        packed_prefix(inputs, body, source, axis, inputs.length()),
        eq(item).to(Vec[i64](inputs.length())),
    )


# =============================================================================
# Part 3. Axis lengths and reduction decomposition.
# =============================================================================

tensor_lift_extents = ruleset(name="tensor_lift_extents")
tensor_reduce_decompose = ruleset(name="tensor_reduce_decompose")


def _sum(data: Tensor, axis: i64) -> Tensor:
    return Tensor.reduce(
        data,
        axis,
        Vec[i64].empty(),
        Vec[Scalar](Scalar(0.0)),
        Vec[Scalar](Scalar.left(0) + Scalar.right(0)),
    )


def _maximum(data: Tensor, axis: i64) -> Tensor:
    return Tensor.reduce(
        data,
        axis,
        Vec[i64].empty(),
        Vec[Scalar](Scalar(float("-inf"))),
        Vec[Scalar](maximum(Scalar.left(0), Scalar.right(0))),
    )


def _count(data: Tensor, axis: i64) -> Tensor:
    return _sum(Tensor.map(Vec[Tensor](data), Vec[Scalar](Scalar(1.0)), Vec[i64].empty()), axis)


@function(merge=lambda old, new: old | new)
def extent_outputs(inputs: Vec[Tensor], body: Vec[Scalar], literal: f64) -> Set[Scalar]:
    """Collects outputs that reference both a reduction and its exact extent."""
    ...


@function(unextractable=True)
def lift_output(expr: Scalar, targets: Set[Scalar], pattern: Scalar, replacement: Scalar) -> Scalar:
    """Restricts substitution to the selected outputs of a multi-output Map."""
    ...


@tensor_lift_extents.register
def _tensor_lift_extents():
    """Replaces an exact axis length with the count of each partition."""
    inputs, base = vars_("inputs base", Vec[Tensor])
    body, lift, init, combine = vars_("body lift init combine", Vec[Scalar])
    shape, item = vars_("shape item", Vec[i64])
    axis, slot, k, i = vars_("axis slot k i", i64)
    r, ref = vars_("r ref", Tensor)
    length = shape[axis]
    extent = f64.from_i64(length)
    count = _count(base[0], axis)
    count_arg = Scalar.arg(inputs.length())
    expr, pattern, value = vars_("expr pattern value", Scalar)
    targets = var("targets", Set[Scalar])
    output = lift_output(expr, targets, pattern, value)
    yield rewrite(output, subsume=True).to(substitute(expr, pattern, value), targets.contains(expr))
    yield rewrite(output, subsume=True).to(expr, targets.not_contains(expr))

    guard = (
        input_at(inputs, slot, ref),
        reduce_ref(ref, r, k),
        reduce_spec(r, base, lift, axis, shape, init, combine),
        field_slot(body, i),
        contains_arg(body[i], slot),
        axis >= 0,
        axis < shape.length(),
        length > 1,
        base.length() > 0,
        length <= exact_count_limit(r),
    )
    # Lifts a reciprocal literal only when its binary representation is exact.
    for literal, replacement, extra in (
        (extent, count_arg, ()),
        (
            f64(1.0) / extent,
            Scalar(1.0) / count_arg,
            (eq(length & (length - 1)).to(i64(0)),),
        ),
    ):
        # Shares one count across all dependent outputs, leaving other literals intact.
        affected = extent_outputs(inputs, body, literal)
        matches = (*guard, contains_literal(body[i], literal), *extra)
        yield rule(*matches).then(set_(affected).to(Set[Scalar](body[i])))
        new_body = body.map(lambda expr: lift_output(expr, targets, Scalar(literal), replacement))
        yield rewrite(Tensor.map(inputs, body, item), subsume=True).to(
            Tensor.map(inputs.push(count), new_body, item), *matches, eq(targets).to(affected)
        )


@tensor_reduce_decompose.register
def _tensor_reduce_decompose():
    """Splits sums and moves constant factors and shifts outside the reduction."""
    t, data = vars_("t data", Tensor)
    inputs = var("inputs", Vec[Tensor])
    body = var("body", Vec[Scalar])
    shape = var("shape", Vec[i64])
    axis, slot = vars_("axis slot", i64)
    a, b = vars_("a b", Scalar)
    empty = Vec[i64].empty()
    x, y = Scalar.arg(0), Scalar.arg(1)
    mapped = Tensor.map(inputs, body, empty)

    left = Tensor.map(inputs, Vec[Scalar](a), empty)
    right = Tensor.map(inputs, Vec[Scalar](b), empty)
    sum_a, sum_b = _sum(left, axis), _sum(right, axis)
    max_a, max_b = _maximum(left, axis), _maximum(right, axis)
    total, largest = _sum(mapped, axis), _maximum(mapped, axis)
    element = body[0]

    # Prevents a split from reproducing the same sum.
    compound = (eq(body.length()).to(i64(1)), scalar_depth(element) > 0)
    split = (*compound, ne(a).to(element), ne(b).to(element))
    sums = Vec[Tensor](sum_a, sum_b)
    yield rewrite(total).to(
        Tensor.map(sums, Vec[Scalar](x + y), empty), *split, eq(element).to(a + b)
    )
    yield rewrite(total).to(
        Tensor.map(sums, Vec[Scalar](x - y), empty), *split, eq(element).to(a - b)
    )
    yield rewrite(total).to(
        Tensor.map(Vec[Tensor](sum_a), Vec[Scalar](-x), empty),
        *compound,
        ne(a).to(element),
        eq(element).to(-a),
    )

    # Requires a nonempty axis before reading a representative element.
    valid_axis = (axis >= 0, axis < shape.length(), shape[axis] > 0)
    mapped_guard = (
        eq(body.length()).to(i64(1)),
        inputs.length() > 0,
        eq(shape).to(shape_of(inputs[0])),
        *valid_axis,
    )
    bare_guard = (eq(shape).to(shape_of(data)), *valid_axis)
    mapped_constant = const_on_axis(inputs, body[0], axis)
    bare_constant = const_on_axis(Vec[Tensor](data), x, axis)
    yield rule(eq(t).to(total), *mapped_guard).then(set_(mapped_constant).to(i64(0)))
    yield rule(eq(t).to(largest), *mapped_guard).then(set_(mapped_constant).to(i64(0)))
    yield rule(eq(t).to(_sum(data, axis)), *bare_guard).then(set_(bare_constant).to(i64(0)))
    yield rule(eq(t).to(_maximum(data, axis)), *bare_guard).then(set_(bare_constant).to(i64(0)))

    # Moves only an axis-invariant operand outside the reduction.
    first_a = Tensor.slice_index(left, axis, 0)
    first_b = Tensor.slice_index(right, axis, 0)
    common = (*mapped_guard, scalar_depth(element) > 0)
    fixed_a = (*common, ne(b).to(element), eq(const_on_axis(inputs, a, axis)).to(i64(1)))
    fixed_b = (*common, ne(a).to(element), eq(const_on_axis(inputs, b, axis)).to(i64(1)))

    yield rewrite(total).to(
        Tensor.map(Vec[Tensor](sum_a, first_b), Vec[Scalar](x * y), empty),
        *fixed_b,
        eq(element).to(a * b),
    )
    yield rewrite(total).to(
        Tensor.map(Vec[Tensor](first_a, sum_b), Vec[Scalar](x * y), empty),
        *fixed_a,
        eq(element).to(a * b),
    )
    yield rewrite(total).to(
        Tensor.map(Vec[Tensor](sum_a, first_b), Vec[Scalar](x / y), empty),
        *fixed_b,
        eq(element).to(a / b),
    )

    yield rewrite(largest).to(
        Tensor.map(Vec[Tensor](max_a, first_b), Vec[Scalar](x + y), empty),
        *fixed_b,
        eq(element).to(a + b),
    )
    yield rewrite(largest).to(
        Tensor.map(Vec[Tensor](first_a, max_b), Vec[Scalar](x + y), empty),
        *fixed_a,
        eq(element).to(a + b),
    )
    yield rewrite(largest).to(
        Tensor.map(Vec[Tensor](max_a, first_b), Vec[Scalar](x - y), empty),
        *fixed_b,
        eq(element).to(a - b),
    )

    # Ensures Scalar(1.0) exists in the e-graph so ne(element).to(Scalar(1.0)) below can match.
    yield rule(eq(t).to(_sum(data, axis))).then(Scalar(1.0))
    count = _count(data, axis)
    first = Tensor.slice_index(data, axis, 0)
    constant = (*bare_guard, eq(bare_constant).to(i64(1)))
    exact_count = shape[axis] <= exact_count_limit(data)
    yield rewrite(_maximum(data, axis)).to(first, *constant)
    yield rewrite(_sum(data, axis)).to(
        Tensor.map(Vec[Tensor](count, first), Vec[Scalar](x * y), empty), *constant, exact_count
    )

    first = Tensor.slice_index(mapped, axis, 0)
    constant = (*mapped_guard, eq(mapped_constant).to(i64(1)))
    yield rewrite(largest).to(first, *constant)
    yield rewrite(total).to(
        Tensor.map(Vec[Tensor](count, first), Vec[Scalar](x * y), empty),
        *constant,
        input_at(inputs, slot, data),
        ne(element).to(Scalar(1.0)),
        exact_count,
    )


# =============================================================================
# Part 4. Reduction fusion.
# =============================================================================

tensor_reduce_fuse = ruleset(name="tensor_reduce_fuse")


# Consumer input <-> reduction field mappings. --------------------------------
#
# For a reduction `source` of width W and consumer `inputs` of length M:
# - layout[s]       = field k (0..W-1) if inputs[s] reads field k, else W + s.
# - field_slots[k]  = first consumer slot s reading field k, else M.
# Example (W=2, inputs=[r[:, 1], extra, r[:, 0]]):
#   layout = [1, 3, 0],  field_slots = [2, 0].

layout_request = relation("layout_request", Vec[Tensor], Tensor, i64)


def _merge_indices(left: Vec[i64], right: Vec[i64]) -> Vec[i64]:
    """Keeps the lowest known index for each position, regardless of discovery order."""
    return left.length().range().map(lambda i: left[i].min(right[i]))


@function(merge=_merge_indices)
def layout(inputs: Vec[Tensor], source: Tensor) -> Vec[i64]:
    """Maps each consumer slot s to its reduction field k (0..W-1), or W + s if unrelated."""
    ...


@function(merge=_merge_indices)
def field_slots(inputs: Vec[Tensor], source: Tensor) -> Vec[i64]:
    """Maps each reduction field k back to its first consumer slot s, or len(inputs) if unread."""
    ...


def _column_layouts():
    """Populates both mapping directions on demand without enumerating equivalent views."""
    inputs = var("inputs", Vec[Tensor])
    source, node = vars_("source node", Tensor)
    width, slot, field = vars_("width slot field", i64)

    # Disjoint indices W + s preserve unrelated inputs when indexing columns.append(inputs).
    original = inputs.length().range().map(lambda i: width + i)
    unread = width.range().map(lambda _: inputs.length())
    yield rule(
        layout_request(inputs, source, width),
        input_at(inputs, slot, node),
        reduce_ref(node, source, field),
    ).then(
        set_(layout(inputs, source)).to(original.set(slot, field)),
        set_(field_slots(inputs, source)).to(unread.set(field, slot)),
    )


def _project(
    inputs: Vec[Tensor],
    input_fields: Vec[i64],
    source: Tensor,
    axis: i64,
    start: i64,
    width: i64,
) -> Vec[Tensor]:
    """Rebinds reduction slots to slices of source[start..start+width-1], keeping other inputs."""
    columns = width.range().map(lambda i: Tensor.slice_index(source, axis, start + i))
    available = columns.append(inputs)
    return input_fields.map(lambda index: available[index])


@function(merge=lambda old, new: old.min(new))
def first_reduce_slot(inputs: Vec[Tensor], axis: i64, src_shape: Vec[i64]) -> i64:
    """Finds the smallest input slot holding a reduction on axis and src_shape."""
    ...


@function(merge=lambda old, new: old.min(new))
def second_reduce_slot(
    inputs: Vec[Tensor], first_reduce: Tensor, axis: i64, src_shape: Vec[i64]
) -> i64:
    """Finds the smallest input slot holding a reduction distinct from first_reduce."""
    ...


@tensor_reduce_fuse.register
def _tensor_reduce_fuse():
    """Fuses aligned reductions and preserves every consumer input position."""
    inputs, left_inputs, right_inputs = vars_("inputs left_inputs right_inputs", Vec[Tensor])
    outer_body = var("outer_body", Vec[Scalar])
    left_lift, left_init, left_merge = vars_("left_lift left_init left_merge", Vec[Scalar])
    right_lift, right_init, right_merge = vars_("right_lift right_init right_merge", Vec[Scalar])
    out_item, src_shape = vars_("out_item src_shape", Vec[i64])
    t1, t2, left_reduce, right_reduce = vars_("t1 t2 left_reduce right_reduce", Tensor)
    i, j, k1, k2, axis, out_rank = vars_("i j k1 k2 axis out_rank", i64)

    yield from _column_layouts()

    # Chooses the first compatible pair in consumer order.
    left = (
        input_at(inputs, i, t1),
        reduce_ref(t1, left_reduce, k1),
        reduce_spec(left_reduce, left_inputs, left_lift, axis, src_shape, left_init, left_merge),
    )
    right = (
        input_at(inputs, j, t2),
        reduce_ref(t2, right_reduce, k2),
        reduce_spec(
            right_reduce,
            right_inputs,
            right_lift,
            axis,
            src_shape,
            right_init,
            right_merge,
        ),
    )
    first = first_reduce_slot(inputs, axis, src_shape)
    second = second_reduce_slot(inputs, left_reduce, axis, src_shape)
    yield rule(*left).then(set_(first).to(i))
    pair = (*left, eq(first).to(i), *right, j > i, ne(left_reduce).to(right_reduce))
    yield rule(*pair).then(set_(second).to(j))
    pair_guard = (*pair, eq(second).to(j), eq(out_rank).to(src_shape.length() - 1))

    yield rule(*pair_guard).then(
        layout_request(inputs, left_reduce, left_lift.length()),
        layout_request(inputs, right_reduce, right_lift.length()),
    )
    left_layout, right_layout = vars_("left_layout right_layout", Vec[i64])
    pair_guard += (
        eq(left_layout).to(layout(inputs, left_reduce)),
        eq(right_layout).to(layout(inputs, right_reduce)),
        eq(left_layout[i]).to(k1),
        eq(right_layout[j]).to(k2),
    )

    def _fused_map(sources: Vec[Tensor], right_body: Vec[Scalar]) -> Tensor:
        left_width, right_width = left_lift.length(), right_lift.length()
        state = Vec[i64](left_width + right_width)
        data = Tensor.map(sources, left_lift.append(right_body), state)
        shifted_merge = right_merge.map(lambda expr: shift_reduce_slots(expr, left_width))
        fused = Tensor.reduce(
            data, axis, state, left_init.append(right_init), left_merge.append(shifted_merge)
        )

        fields = _project(inputs, left_layout, fused, out_rank, i64(0), left_width)
        fields = _project(fields, right_layout, fused, out_rank, left_width, right_width)
        return Tensor.map(fields, outer_body, out_item)

    # Reuses slots when both bodies read the same inputs.
    yield rewrite(Tensor.map(inputs, outer_body, out_item)).to(
        _fused_map(left_inputs, right_lift),
        *pair_guard,
        eq(left_inputs).to(right_inputs),
    )

    # Offsets the second body when appending its inputs.
    right_args = right_inputs.length().range().map(lambda i: Scalar.arg(left_inputs.length() + i))
    shifted_right = right_lift.map(lambda expr: replace_args(expr, right_args))
    yield rewrite(Tensor.map(inputs, outer_body, out_item)).to(
        _fused_map(left_inputs.append(right_inputs), shifted_right),
        *pair_guard,
        ne(left_inputs).to(right_inputs),
    )


# =============================================================================
# Part 5. Reduction promotion.
# =============================================================================

promotion_analysis = ruleset(name="promotion_analysis")
tensor_reduce_promote = ruleset(name="tensor_reduce_promote")

# Promotion candidate discovery and exponential-scale safety relations.
map_subexpr = relation("map_subexpr", Vec[Scalar], Scalar)  # Subexpressions of a consumer Map body.
check_scales = relation("check_scales", Vec[Scalar], Scalar)  # Demand trigger for bounded_scales.
# Checks merge corrections only. It cannot rule out overflow in the initial lift.
bounded_scales = relation("bounded_scales", Vec[Scalar], Scalar)


@function
def promote_candidate(
    r: Tensor, input_fields: Vec[i64], part: Scalar, formula: Scalar, field: i64
) -> Unit:
    """Relates a consumer subexpression to its formula in reduction field coordinates."""
    ...


@function
def promote_solved(
    r: Tensor,
    input_fields: Vec[i64],
    part: Scalar,
    formula: Scalar,
    field: i64,
    inverse: Scalar,
) -> Unit:
    """Records a coordinate change proven well-defined in both directions on nonempty states."""
    ...


@function(merge=lambda old, new: old.min(new))
def min_candidate_depth(r: Tensor, input_fields: Vec[i64], body: Vec[Scalar]) -> i64:
    """Picks the smallest AST depth among solvable promotion candidates in this consumer."""
    ...


@promotion_analysis.register
def _promotion_analysis():
    """Finds coupled fields and proves a change of coordinates in both directions."""
    t, r, ref = vars_("t r ref", Tensor)
    inputs, base = vars_("inputs base", Vec[Tensor])
    body, lift, init, combine = vars_("body lift init combine", Vec[Scalar])
    item, shape, input_fields, flags = vars_("item shape input_fields flags", Vec[i64])
    axis, slot, k, j, i = vars_("axis slot k j i", i64)
    other, value_depth = vars_("other value_depth", i64)
    part, forward, inverse = vars_("part forward inverse", Scalar)
    value = var("value", f64)
    yield from _column_layouts()

    # Maps a coupled expression to the reduction fields that supply its inputs.
    consumer = (
        eq(t).to(Tensor.map(inputs, body, item)),
        eq(prune_slot(inputs, body)).to(inputs.length()),
        input_at(inputs, slot, ref),
        reduce_ref(ref, r, k),
        reduce_spec(r, base, lift, axis, shape, init, combine),
        lift.length() > 1,
        shape[axis] > 0,
    )
    yield rule(*consumer, field_slot(body, i)).then(map_subexpr(body, body[i]))
    # Stops at select so a candidate never moves out of its guarding branch.
    for node, children, _ in scalar_nodes(include_select=False):
        yield rule(map_subexpr(body, node)).then(*(map_subexpr(body, c) for c in children))
    coupled = (
        *consumer,
        map_subexpr(body, part),
        scalar_depth(part) > 0,
        contains_arg(part, slot),
        contains_arg(part, j),
        j >= 0,
        j < inputs.length(),
        reduce_ref(inputs[j], r, other),
        ne(other).to(k),
    )
    yield rule(*coupled).then(layout_request(inputs, r, lift.length()))
    yield rule(
        *coupled,
        eq(input_fields).to(layout(inputs, r)),
        eq(input_fields[slot]).to(k),
        eq(input_fields[j]).to(other),
    ).then(
        promote_candidate(
            r, input_fields, part, replace_args(part, input_fields.map(Scalar.arg)), k
        )
    )

    # Requires every exponential correction to be bounded across partitions.
    for leaf in (Scalar(value), Scalar.arg(i)):
        yield rule(check_scales(combine, leaf)).then(bounded_scales(combine, leaf))

    for node, children, op in scalar_nodes(include_select=False):
        if op is exp:
            continue
        request = check_scales(combine, node)
        yield rule(request).then(*(check_scales(combine, child) for child in children))
        yield rule(request, *(bounded_scales(combine, child) for child in children)).then(
            bounded_scales(combine, node)
        )

    # Bounds each correction exp(old - merged) by one because merged >= old.
    scale = exp(-Scalar.arg(i))
    left, right = Scalar.left(i), Scalar.right(i)
    check = check_scales(combine, scale), i >= 0, i < combine.length()
    yield rule(*check, eq(combine[i]).to(maximum(left, right))).then(bounded_scales(combine, scale))
    yield rule(*check, eq(combine[i]).to(maximum(right, left))).then(bounded_scales(combine, scale))

    # Checks the forward and inverse formulas under their respective assumptions.
    request = (
        promote_candidate(r, input_fields, part, forward, k),
        reduce_spec(r, inputs, lift, axis, shape, init, combine),
        eq(flags).to(positive_fields(r)),
    )
    # Drops the old target's positivity premise when reasoning about its new value.
    new_flags = flags.set(k, i64(0))
    yield rule(*request).then(domain_query(flags, forward), check_scales(combine, forward))
    valid = (*request, defined_in(flags, forward), bounded_scales(combine, forward))
    solve = invert_scalar(forward, k, Scalar.arg(k), new_flags)
    yield rule(*valid).then(solve)
    found = (*valid, eq(inverse).to(solve))
    yield rule(*found).then(domain_query(new_flags, inverse))
    yield rule(*found, defined_in(new_flags, inverse)).then(
        promote_solved(r, input_fields, part, forward, k, inverse)
    )

    # Prefers the innermost solvable expression when several changes are possible.
    yield rule(
        promote_solved(r, input_fields, part, forward, i, inverse),
        map_subexpr(body, part),
        eq(value_depth).to(scalar_depth(part)),
    ).then(set_(min_candidate_depth(r, input_fields, body)).to(value_depth))


@tensor_reduce_promote.register
def _tensor_reduce_promote():
    """Updates the lift, merge, and consumer for the chosen reduction field."""
    r = var("r", Tensor)
    inputs, base = vars_("inputs base", Vec[Tensor])
    body, lift, init, combine = vars_("body lift init combine", Vec[Scalar])
    slots = var("slots", Vec[i64])
    item, shape, input_fields = vars_("item shape input_fields", Vec[i64])
    axis, k, marker_index, slot = vars_("axis k marker_index slot", i64)
    part, forward, inverse = vars_("part forward inverse", Scalar)
    width = lift.length()
    guard = (
        reduce_spec(r, base, lift, axis, shape, init, combine),
        eq(input_fields).to(layout(inputs, r)),
        promote_solved(r, input_fields, part, forward, k, inverse),
        eq(scalar_depth(part)).to(min_candidate_depth(r, input_fields, body)),
        map_subexpr(body, part),
        eq(slots).to(field_slots(inputs, r)),
        eq(slot).to(slots[k]),
        slot >= 0,
        slot < inputs.length(),
        eq(input_fields[slot]).to(k),
        eq(marker(r, k)).to(marker_index),
    )

    # Computes the new field at each input position.
    new_lift = lift.set(k, replace_args(forward, lift))

    # Restores the original identity on empty partitions without evaluating the inverse.
    left = width.range().map(Scalar.left)
    right = width.range().map(Scalar.right)
    left_empty = eq_scalar(Scalar.left(marker_index), 0.0)
    right_empty = eq_scalar(Scalar.right(marker_index), 0.0)
    old_left = left.set(k, select(left_empty, init[k], replace_args(inverse, left)))
    old_right = right.set(k, select(right_empty, init[k], replace_args(inverse, right)))

    # Guards only the promoted field so independent merges remain visible to later rewrites.
    merged = combine.map(lambda expr: replace_reduce_slots(expr, old_left, old_right))
    new_value = select(
        left_empty, right[k], select(right_empty, left[k], replace_args(forward, merged))
    )
    new_combine = merged.set(k, new_value)

    # Temporarily rewrites `part` to a fresh slot at index len(inputs) so the following
    # replace_args can expand remaining reads of `slot` via `inverse` without rewriting `part`.
    original_field = replace_args(inverse, slots.map(Scalar.arg))
    promoted_field = Scalar.arg(slot)
    bindings = inputs.length().range().map(Scalar.arg).set(slot, original_field)
    result_slot = Scalar.arg(bindings.length())
    bindings = bindings.push(promoted_field)
    new_body = body.map(lambda expr: replace_args(substitute(expr, part, result_slot), bindings))

    def consumer(items, identity, merge):
        state = Vec[i64](items.length())
        promoted = Tensor.reduce(Tensor.map(base, items, state), axis, state, identity, merge)
        fields = _project(inputs, input_fields, promoted, shape.length() - 1, i64(0), width)
        return Tensor.map(fields, new_body, item)

    root = Tensor.map(inputs, body, item)
    yield rewrite(root, subsume=True).to(
        consumer(new_lift, init, new_combine),
        *guard,
        marker_index < width,
    )

    # Uses an explicit validity bit when no field reliably distinguishes empty states.
    yield rewrite(root, subsume=True).to(
        consumer(
            new_lift.push(Scalar(1.0)),
            init.push(Scalar(0.0)),
            new_combine.push(maximum(Scalar.left(width), Scalar.right(width))),
        ),
        *guard,
        eq(marker_index).to(width),
    )
