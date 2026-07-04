from ..._core import builtin, _unwrap_if_constexpr
from ..cdna3 import buffer_load
from ..cdna4.async_copy import load_shared_relaxed

__all__ = [
    "global_load_to_shared",
    "buffer_load_to_shared",
    "commit_group",
    "wait_group",
    "load_shared_relaxed",
]


@builtin
def global_load_to_shared(dest, ptr, mask=None, other=None, cache_modifier="", _semantic=None):
    """
    Emulate global-to-shared async copy on RDNA4 by performing a synchronous
    global load followed by a shared store. RDNA4 has no direct-to-LDS hardware
    async copy, so this wrapper keeps the same API surface as cdna4.async_copy
    while lowering to register-mediated load+store.

    Args:
        dest (shared_memory_descriptor): Destination shared memory descriptor.
        ptr (pointer tensor): Tensor of pointers to global memory to load from.
        mask (tensor, optional): Mask tensor for predicated loads. Defaults to None.
        other (tensor or scalar, optional): Default values for masked elements. Defaults to None.
        cache_modifier (str): Cache modifier specifier. Defaults to "".
    """
    from ..._core import load as _gl_load

    data = _gl_load(ptr, mask=mask, other=other, cache_modifier=cache_modifier, _semantic=_semantic)
    dest.store(data, _semantic=_semantic)


@builtin
def buffer_load_to_shared(dest, ptr, offsets, mask=None, other=None, cache_modifier="", _semantic=None):
    """
    Emulate buffer-load-to-shared on RDNA4 by performing a synchronous buffer
    load into registers followed by a shared store.

    Args:
        dest (shared_memory_descriptor): Destination shared memory descriptor.
        ptr (pointer to scalar): Global memory scalar base pointer to load from.
        offsets (tensor): Offsets tensor for the load operation.
        mask (tensor, optional): Mask tensor for predicated loads. Defaults to None.
        other (tensor or scalar, optional): Default values for masked elements. Defaults to None.
        cache_modifier (str): Cache modifier specifier. Defaults to "".
    """
    data = buffer_load(ptr, offsets, mask=mask, other=other, cache=cache_modifier, _semantic=_semantic)
    dest.store(data, _semantic=_semantic)


@builtin
def commit_group(_semantic=None):
    """
    No-op on RDNA4. There is no hardware async copy commit group.
    """
    pass


@builtin
def wait_group(num_outstanding=0, _semantic=None):
    """
    No-op on RDNA4. There is no hardware async copy wait group.
    """
    pass
