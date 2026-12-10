"""Verified generic Spark-Attn dispatch for native Krea 2.

Krea 2 materializes Q/K/V and never enters the stateful chunked producer.
The generic Spark override only accumulates log-once keys; its output does
not depend on previous evaluations. Do not qualify VSA, SLA, or Sol modes
through this contract, or arbitrary wrapped attention implementations.
"""
import sys
from types import FunctionType


def _closure(fn, factory, names):
    if (not isinstance(fn, FunctionType) or not isinstance(factory, FunctionType)
            or fn.__globals__ is not factory.__globals__
            or not any(code is fn.__code__ for code in factory.__code__.co_consts)
            or fn.__code__.co_freevars != names):
        return None
    try:
        return tuple(cell.cell_contents for cell in fn.__closure__)
    except (TypeError, ValueError):
        return None


def sparse_provider(override):
    """Recognize the actual loaded core or standalone sparse node module."""
    module = sys.modules.get(getattr(override, "__module__", None))
    if module is None:
        return None
    if ((module.__name__.replace("\\", "/").rsplit("/", 1)[-1] in ("nodes_sparse_attention", "comfy_extras.nodes_sparse_attention")
             and getattr(module, "BlockSparseAttention", None) is not None)
            or (module.__name__.endswith(".nodes")
                and getattr(module, "SparkAttnPatch", None) is not None
                and getattr(module, "SparkAttnExtension", None) is not None)):
        return module
    return None


def spark_owner(override, dense_supported):
    module = sparse_provider(override)
    if module is None or getattr(override, "__globals__", None) is not vars(module):
        return None
    cells = _closure(override, getattr(module, "make_attention_override", None), ("patch", "previous"))
    if cells is None:
        return None
    patch, previous = cells
    if (type(patch) is not getattr(module, "SparseAttnPatch", None)
            or getattr(patch, "spark_attn", None) is not True
            or getattr(patch, "vsa", None) is not False
            or getattr(patch, "extra_tokens", None) != 0
            or type(getattr(patch, "installed", None)) is not set
            or override not in patch.installed
            or (previous is not None and not dense_supported(previous))):
        return None
    return patch


def spark_options_owner(trans, dense_supported):
    override = trans.get("optimized_attention_override")
    owner = spark_owner(override, dense_supported)
    if owner is None:
        return None
    chunked = trans.get("chunked_attention_override")
    if chunked is not None:
        module = sparse_provider(override)
        cells = _closure(chunked, getattr(module, "make_chunked_override", None), ("patch",))
        if cells is None or cells[0] is not owner:
            return None
    return owner


def _callbacks(model_patcher):
    callbacks = getattr(model_patcher, "callbacks", {}) or {}
    prepare = (callbacks.get("on_prepare_state", {}) or {}).get("block_sparse_attention", ())
    cleanup = (callbacks.get("on_cleanup", {}) or {}).get("block_sparse_attention", ())
    return prepare, cleanup


def _callbacks_belong_to(prepare, cleanup, module, owner):
    if len(prepare) != 1 or len(cleanup) != 1:
        return False
    factory = getattr(module, "apply_block_sparse_attention", None)
    if not isinstance(factory, FunctionType):
        return False
    # Distinguish the two lambdas by their positional arity as well as ownership.
    for fn, arity in ((prepare[0], 3), (cleanup[0], 1)):
        cells = _closure(fn, factory, ("patch",))
        if cells is None or cells[0] is not owner or fn.__code__.co_argcount != arity:
            return False
    return True


def spark_callbacks_match(model_patcher, trans, dense_supported):
    """Check that the per-evaluation reinstaller belongs to the admitted override."""
    prepare, cleanup = _callbacks(model_patcher)
    owner = spark_options_owner(trans, dense_supported)
    if owner is None:
        return not prepare and not cleanup
    module = sparse_provider(trans["optimized_attention_override"])
    return _callbacks_belong_to(prepare, cleanup, module, owner)


def rebind_after_dense_selector(model, dense_supported):
    """Promote one verified Spark reinstaller over a later dense selector on a clone.

    The provider would perform the same installation at ON_PREPARE_STATE.
    Doing it before companion validation also gives downstream samplers a
    consistent dispatcher identity from setup through the first evaluation.
    """
    trans = model.model_options.get("transformer_options", {})
    current = trans.get("optimized_attention_override")
    chunked = trans.get("chunked_attention_override")
    if current is None or not dense_supported(current) or chunked is None:
        return model
    module = sparse_provider(chunked)
    if module is None:
        return model
    cells = _closure(chunked, getattr(module, "make_chunked_override", None), ("patch",))
    if cells is None:
        return model
    owner, = cells
    if (type(owner) is not getattr(module, "SparseAttnPatch", None)
            or owner.spark_attn is not True or owner.vsa is not False or owner.extra_tokens != 0
            or not _callbacks_belong_to(*_callbacks(model), module, owner)):
        return model
    clone = model.clone()
    state = clone.model_options["transformer_options"]
    module.install_override(owner, state)
    if not spark_callbacks_match(clone, state, dense_supported):
        raise RuntimeError("ModeExplorer could not restore the verified Spark-Attn dispatcher over the dense selector.")
    return clone
