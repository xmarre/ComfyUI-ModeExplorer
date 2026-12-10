"""Spark ownership regression tests, independent of CUDA and optional custom nodes."""
import sys
from types import ModuleType

import pytest

from mode_explorer.spark_attention import spark_owner, spark_options_owner, spark_callbacks_match


@pytest.fixture
def provider(monkeypatch):
    module = ModuleType("test_spark.nodes")
    monkeypatch.setitem(sys.modules, module.__name__, module)
    exec("""
class SparkAttnPatch: pass
class SparkAttnExtension: pass
class SparseAttnPatch:
    def __init__(self):
        self.spark_attn = True
        self.vsa = False
        self.extra_tokens = 0
        self.installed = set()
    def reset(self): pass
def make_attention_override(patch, previous):
    def override(func, *args, **kwargs):
        assert patch.spark_attn
        return (previous or func)(*args, **kwargs)
    return override
def make_chunked_override(patch):
    def override(*args):
        return patch
    return override
def install_override(patch, options):
    current = options.get("optimized_attention_override")
    if current not in patch.installed:
        fn = make_attention_override(patch, current)
        patch.installed.add(fn)
        options["optimized_attention_override"] = fn
def apply_block_sparse_attention(patch, options):
    install_override(patch, options)
    return (lambda model_patcher, timestep, model_options: install_override(patch, model_options),
            lambda model_patcher: patch.reset())
""", vars(module))
    return module


def test_spark_installed_owner_and_dense_fallback(provider):
    patch = provider.SparseAttnPatch()
    dense = lambda *a: None
    supported = lambda fn: fn is dense
    trans = {"optimized_attention_override": dense}
    prepare, cleanup = provider.apply_block_sparse_attention(patch, trans)
    trans["chunked_attention_override"] = provider.make_chunked_override(patch)
    override = trans["optimized_attention_override"]
    assert spark_owner(override, supported) is patch
    assert spark_options_owner(trans, supported) is patch
    assert spark_owner(override, lambda fn: False) is None
    class Patcher:
        callbacks = {"on_prepare_state": {"block_sparse_attention": [prepare]},
                     "on_cleanup": {"block_sparse_attention": [cleanup]}}
    assert spark_callbacks_match(Patcher(), trans, supported)
    prepare(None, None, trans)
    assert trans["optimized_attention_override"] is override
    trans["chunked_attention_override"] = provider.make_chunked_override(provider.SparseAttnPatch())
    assert spark_options_owner(trans, supported) is None
    assert not spark_callbacks_match(Patcher(), trans, supported)


def test_other_modes_uninstalled_and_nested_override_fail_closed(provider):
    patch = provider.SparseAttnPatch()
    supported = lambda fn: False
    uninstalled = provider.make_attention_override(patch, None)
    assert spark_owner(uninstalled, supported) is None
    trans = {}
    provider.install_override(patch, trans)
    override = trans["optimized_attention_override"]
    assert spark_owner(override, supported) is patch
    patch.spark_attn = False
    assert spark_owner(override, supported) is None
    patch.spark_attn = True
    second = provider.SparseAttnPatch()
    provider.install_override(second, trans)
    assert spark_owner(trans["optimized_attention_override"], supported) is None


def test_rebind_reuses_verified_dispatcher_on_private_options(provider):
    from mode_explorer.spark_attention import rebind_sampling_options
    patch = provider.SparseAttnPatch()
    dense = lambda *a: None
    trans = {}
    prepare, cleanup = provider.apply_block_sparse_attention(patch, trans)
    trans["chunked_attention_override"] = provider.make_chunked_override(patch)
    trans["optimized_attention_override"] = dense

    class Patcher:
        callbacks = {"on_prepare_state": {"block_sparse_attention": [prepare]},
                     "on_cleanup": {"block_sparse_attention": [cleanup]}}

    first, second = {"transformer_options": dict(trans)}, {"transformer_options": dict(trans)}
    for options in (first, second):
        rebind_sampling_options(Patcher(), options, lambda fn: fn is dense)
    override = first["transformer_options"]["optimized_attention_override"]
    assert second["transformer_options"]["optimized_attention_override"] is override
    assert trans["optimized_attention_override"] is dense
    assert spark_owner(override, lambda fn: fn is dense) is patch
    assert len(patch.installed) == 2
