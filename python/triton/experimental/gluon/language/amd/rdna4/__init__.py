from ..._core import builtin
from .._ops import _wmma
from ..cdna3 import buffer_load, buffer_store
from .. import slice as _slice_module
from .. import warp_pipeline as _warp_pipeline_module
from . import async_copy

__all__ = [
    "wmma",
    "buffer_load",
    "buffer_store",
    "async_copy",
    "slice",
    "warp_pipeline_stage",
]

slice = _slice_module.slice
warp_pipeline_stage = _warp_pipeline_module.warp_pipeline_stage


@builtin
def wmma(a, b, acc, _semantic=None):
    """
    Computes matrix-multiplication of a * b + acc using AMD WMMA instruction.

    Args:
        a (tensor): The operand a to be multiplied.
        b (tensor): The operand b to be multiplied.
        acc (tensor): The accumulator tensor.
    """
    return _wmma(2, a, b, acc, _semantic)
