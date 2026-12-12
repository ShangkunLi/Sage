"""Exposes SAGE rewrite rulesets and expression helpers."""

from sage.rules.scalar import (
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
    uses_arg,
)
from sage.rules.tensor import (
    promotion_analysis,
    shape_of,
    tensor_analysis,
    tensor_lift_extents,
    tensor_map_view,
    tensor_reduce_decompose,
    tensor_reduce_fuse,
    tensor_reduce_promote,
)

__all__ = [
    # Scalar rulesets.
    "scalar_analysis",
    "scalar_simplify",
    "scalar_ac",
    "scalar_expand",
    "scalar_factor",
    "scalar_common_denom",
    "scalar_replace_args",
    "scalar_shift_slots",
    "scalar_invert",
    # Tensor rulesets.
    "tensor_analysis",
    "tensor_map_view",
    "tensor_lift_extents",
    "tensor_reduce_decompose",
    "tensor_reduce_fuse",
    "promotion_analysis",
    "tensor_reduce_promote",
    # Expression helpers and analysis queries.
    "invert_scalar",
    "nonzero",
    "replace_args",
    "shape_of",
    "shift_reduce_slots",
    "substitute",
    "uses_arg",
]
