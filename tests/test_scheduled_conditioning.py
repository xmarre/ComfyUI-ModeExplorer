"""Native timed positive conditioning: preserve dispatch and reference ownership."""

import logging

import pytest
import torch

from test_comfy_integration import conditions, draw, model, traces
from mode_explorer import runtime
from mode_explorer.nodes import ModeExplorer


def timed_positive(model, *, batch=1, split_percent=.2):
    p, _ = conditions(batch)
    clean = p[0][0]
    noisy = clean + .1 * torch.randn(clean.shape, generator=torch.Generator().manual_seed(123))
    split = float(model.get_model_object("model_sampling").percent_to_sigma(split_percent))
    positive = [[noisy, {"start_percent": 0., "end_percent": split_percent}],
                [clean, {"start_percent": split_percent, "end_percent": 1.}]]
    sigmas = torch.tensor([1., (1. + split) / 2., split, (split + .5) / 2., 0.])
    return positive, sigmas


@pytest.mark.parametrize("continuation", ["first_estimate", "rolling_euler"])
@pytest.mark.parametrize("batch", [1, 2])
def test_scheduled_positive_native_guidance(model, caplog, monkeypatch, continuation, batch):
    positive, sigmas = timed_positive(model, batch=batch)
    original = runtime.shadow_forward
    observed = []

    def spy(executor, run, frame, *args, **kwargs):
        context = args[2][frame.offset:frame.offset + 1]
        observed.append((frame.sigma, bool(run.shadows), context.detach().clone()))
        return original(executor, run, frame, *args, **kwargs)

    monkeypatch.setattr(runtime, "shadow_forward", spy)
    guided, = ModeExplorer().apply(model, adaptive=False, diagnostics=True, strength=.1,
                                   min_sigma=.5, reference_budget=4,
                                   reference_continuation=continuation)
    caplog.set_level(logging.INFO, logger="ModeExplorer")
    kwargs = dict(batch=batch, sigmas=sigmas, positive=positive, cfg=2., split_cfg=True)
    baseline = draw(model, **kwargs)
    result = draw(guided, **kwargs)
    trace = traces(caplog)[-1]
    assert torch.isfinite(result).all() and not torch.equal(result, baseline)
    assert trace["completed"] and trace["feature_attempts"] == 3, trace
    assert "unsupported_conditioning" not in trace["reasons"]
    assert "ambiguous_scheduled_conditioning" in trace["reasons"]
    assert trace["feature_reference_dit_calls"] == (3 if batch == 1 else 0)
    if batch == 1:
        assert [x[0] for x in observed] == [float(sigmas[i]) for i in (0, 1, 3)]
        # Shadow latent state continues under the native schedule. The auxiliary
        # feature forward must use the *current* positive embedding, not a cached
        # embedding from the opening regime.
        assert [x[1] for x in observed] == [False, True, True]
        assert torch.equal(observed[0][2], observed[1][2])
        assert torch.equal(observed[0][2], positive[0][0])
        assert torch.equal(observed[2][2], positive[1][0])
    assert torch.equal(result, draw(guided, **kwargs))


def test_scheduled_conditioning_uses_native_inclusive_dtype_bounds():
    split = .876543219
    intervals = (("early", 1., split), ("late", split, 0.))
    for dtype in (torch.float32, torch.float64, torch.float16):
        sigma = torch.tensor(split, dtype=dtype)
        above = torch.nextafter(sigma, torch.tensor(1., dtype=dtype))
        below = torch.nextafter(sigma, torch.tensor(0., dtype=dtype))
        assert runtime.scheduled_condition_identity(intervals, float(sigma), dtype) is None
        assert runtime.scheduled_condition_identity(intervals, float(above), dtype) == "early"
        assert runtime.scheduled_condition_identity(intervals, float(below), dtype) == "late"


@pytest.mark.parametrize("defect", ["gap", "overlap", "regional", "negative", "duplicate_id",
                                    "weighted", "hooks", "clip_schedule", "partial"])
def test_scheduled_conditioning_rejects_unqualified_layouts(defect):
    early = {"uuid": "early", "timestep_start": 1., "timestep_end": .8}
    late = {"uuid": "late", "timestep_start": .8, "timestep_end": 0.}
    negative = {"uuid": "negative"}
    conds = {"positive": [early, late], "negative": [negative]}
    assert runtime.scheduled_positive_conditions(conds) == (
        ("early", 1., .8), ("late", .8, 0.))
    if defect == "gap":
        late["timestep_start"] = .7
    elif defect == "overlap":
        late["timestep_start"] = .9
    elif defect == "regional":
        early["area"] = (1, 1, 0, 0)
    elif defect == "negative":
        negative["timestep_start"] = .9
    elif defect == "duplicate_id":
        late["uuid"] = "early"
    elif defect == "weighted":
        early["strength"] = .5
    elif defect == "hooks":
        late["hooks"] = object()
    elif defect == "clip_schedule":
        early["clip_end_percent"] = .2
    elif defect == "partial":
        early["timestep_start"] = .99
    assert runtime.scheduled_positive_conditions(conds) is None


def test_scheduled_conditioning_native_initialization(model, caplog):
    positive, sigmas = timed_positive(model)
    guided, = ModeExplorer().apply(model, feature="native", initialization=True,
                                   diagnostics=True, adaptive=False)
    caplog.set_level(logging.INFO, logger="ModeExplorer")
    result = draw(guided, sigmas=sigmas, positive=positive)
    trace = traces(caplog)[-1]
    assert torch.isfinite(result).all()
    assert trace["initialization_dit_calls"] >= 4
    assert "unsupported_conditioning" not in trace["reasons"]


@pytest.mark.parametrize("noise_insert", ["noise on beginning steps", "noise on ending steps"])
def test_scale_locked_seed_variance(model, caplog, monkeypatch, noise_insert):
    """Exercise the actual semantic variance, ASAG/token nodes and SLRD sampler."""
    import asyncio
    import os
    from pathlib import Path
    import sys

    import nodes

    root = os.environ.get("MODEEXPLORER_SEED_VARIANCE")
    if not root:
        pytest.skip("Scale-Locked seed variance overlay is optional")
    assert asyncio.run(nodes.load_custom_node(root))
    classes = nodes.NODE_CLASS_MAPPINGS
    variance = classes["Krea2SemanticSeedVariance"]()
    package_name = type(variance).__module__.rsplit(".", 1)[0]
    package = sys.modules[package_name]
    monkeypatch.syspath_prepend(str(Path(root) / "tests"))
    from smoke_krea2_semantic import FakeKrea2Clip, _token_defaults

    inner = model.get_model_object("diffusion_model")
    clip = FakeKrea2Clip(torch, inner.txtlayers * inner.txtdim)
    clip.package = package_name
    encode = classes["Krea2SemanticTextEncode"]()
    cond, reference, _ = encode.encode(clip, "photo of a red car in soft light", "subject: red car",
                                       True, True, "all", "remove", "", counterfactual_groups="subject")
    positive, _, matched = variance.apply(
        cond, randomize_percent=50, auto_strength_factor=1, strength=20,
        noise_insert=noise_insert, steps_switchover_percent=25, seed=123,
        mask_starts_at="beginning", mask_percent=0, log_to_console=False,
        matched_counterfactual=reference,
    )
    asag = classes["Krea2ASAGSettings"]()
    defaults = {k: v[1]["default"] for k, v in asag.INPUT_TYPES()["required"].items()}
    settings = asag.build(**dict(defaults, preset="advanced", strength=1.0,
                            reference_mode="provided_conditioning", execution="partitioned",
                            stage_scope="all"), reference_conditioning=matched)[0]
    token = classes["Krea2TokenGuidance"]()
    guidance = token.apply(positive, **dict(_token_defaults(package), gain=2.,
                               mode="selective_log_odds", execution="partitioned",
                               stage_scope="all"), asag=settings)[0]
    negative = [[torch.zeros_like(cond[0][0]), {}]]
    guided, = ModeExplorer().apply(model, mode="Early Structural (B1)", strength=.1,
                                   min_sigma=.5, diagnostics=True)
    node = classes["Krea2TurboFlowAlignedRegenerate"]()

    def sample(patched):
        with torch.inference_mode():
            return node.sample(
                patched, positive, negative, {"samples": torch.zeros(1, 4, 24, 28)},
                42, .01, 0., 0., steps=6, sampler_name="euler",
                regeneration_mode="trajectory_auto", stage_planning="auto_two_passes",
                composition_lock_sigma=.4, latent_upscale_method="interpolate", asag=guidance,
            )

    caplog.set_level(logging.INFO, logger="ModeExplorer")
    base_output, base_planner, _ = sample(model)
    output, planner, _ = sample(guided)
    trace, = traces(caplog)
    assert trace["stage"] == "planner" and trace["completed"]
    assert trace["feature_reference_dit_calls"] > 0 and trace["feature_attempts"] > 0, trace
    assert "unsupported_conditioning" not in trace["reasons"]
    assert any(p.get("edit_applied") and any(v > 0 for v in p["applied_pooled_shift_rms"])
               for p in trace["points"])
    assert torch.isfinite(output["samples"]).all()
    assert output["samples"].shape == base_output["samples"].shape
    assert not torch.equal(planner["samples"], base_planner["samples"])
