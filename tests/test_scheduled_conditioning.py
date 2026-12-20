"""Native timed positive conditioning: preserve dispatch and reference ownership."""

import logging
import math

import pytest
import torch

from test_comfy_integration import conditions, draw, model, traces
import comfy.model_base
import comfy.samplers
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


def native_identity(intervals, sigma):
    x = torch.zeros(1, 16, 1, 2, 2)
    active = [identity for identity, start, end in intervals if comfy.samplers.get_area_and_mult(
        {"model_conds": {}, "uuid": identity, "timestep_start": start, "timestep_end": end}, x, sigma) is not None]
    return active[0] if len(active) == 1 else None


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64, torch.float16, torch.bfloat16])
def test_scheduled_conditioning_matches_native_bounds(model, dtype):
    sampling = model.get_model_object("model_sampling")
    bits = {2: torch.int16, 4: torch.int32, 8: torch.int64}[torch.empty((), dtype=dtype).element_size()]
    for percent in (.01, .2, .25, .5, .876543219, .99):
        split = sampling.percent_to_sigma(percent)
        intervals = (("early", sampling.percent_to_sigma(0.), split), ("late", split, sampling.percent_to_sigma(1.)))
        bound = torch.tensor([split], dtype=dtype).view(bits)
        neighbours = (bound + torch.arange(-3, 4, dtype=bits)).view(dtype)
        for sigma in (*neighbours.split(1), *torch.tensor([[1.], [0.], [.5]], dtype=dtype)):
            native = native_identity(intervals, sigma)
            assert runtime.scheduled_condition_identity(intervals, float(sigma[0]), dtype) == native, (
                percent, float(sigma[0]))
        assert native_identity(intervals, neighbours[3:4]) is None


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


def dispatch_log(monkeypatch):
    """Record each actual positive forward with the UUIDs native selected for it."""
    log = []
    original = runtime._diffusion

    def spy(executor, x, timesteps, context, mask, refs, options, run, **kwargs):
        if run is None or run.phase != "sample":
            return original(executor, x, timesteps, context, mask, refs, options, run, **kwargs)
        branches = list(options.get("cond_or_uncond", ()))
        before = run.reference_calls
        result = original(executor, x, timesteps, context, mask, refs, options, run, **kwargs)
        if 0 in branches:
            sigma = options["sigmas"]
            log.append((float(sigma[0]), [u for b, u in zip(branches, options["uuids"]) if b == 0],
                        runtime.scheduled_condition_identity(run.scheduled_positive, float(sigma[0]), sigma.dtype),
                        run.reference_calls - before))
        return result

    monkeypatch.setattr(runtime, "_diffusion", spy)
    return log


@pytest.mark.parametrize("sampler", ["euler", "heun", "dpmpp_2m", "dpmpp_2s_ancestral"])
def test_scheduled_identity_follows_native_dispatch_across_solvers(model, caplog, monkeypatch, sampler):
    positive, sigmas = timed_positive(model)
    guided, = ModeExplorer().apply(model, adaptive=False, diagnostics=True, strength=.1,
                                   min_sigma=.5, reference_budget=4)
    log = dispatch_log(monkeypatch)
    caplog.set_level(logging.INFO, logger="ModeExplorer")
    result = draw(guided, sigmas=sigmas, positive=positive, cfg=2., split_cfg=True, sampler=sampler)
    trace = traces(caplog)[-1]
    assert torch.isfinite(result).all() and trace["completed"] and trace["feature_attempts"] > 0
    endpoint = [entry for entry in log if len(entry[1]) == 2]
    assert endpoint and all(identity is None and spent == 0 for _, _, identity, spent in endpoint)
    assert all(uuids == [identity] for _, uuids, identity, _ in log if len(uuids) == 1)


def test_scheduled_endpoint_split_across_native_forwards(model, caplog, monkeypatch):
    positive, sigmas = timed_positive(model)
    guided, = ModeExplorer().apply(model, adaptive=False, diagnostics=True, strength=.1,
                                   min_sigma=.5, reference_budget=4)
    caplog.set_level(logging.INFO, logger="ModeExplorer")
    kwargs = dict(sigmas=sigmas, positive=positive, cfg=2., split_cfg=True)
    batched_result = draw(guided, **kwargs)
    batched = traces(caplog)[-1]
    # Without memory for a combined batch, native runs each active positive alone.
    # Each forward then looks like an ordinary single-positive dispatch.
    monkeypatch.setattr(comfy.model_base.BaseModel, "memory_required", lambda self, *args, **kwargs: math.inf)
    log = dispatch_log(monkeypatch)
    result = draw(guided, **kwargs)
    split = traces(caplog)[-1]
    endpoint = [entry for entry in log if entry[2] is None]
    assert len(endpoint) == 2 and len({uuids[0] for _, uuids, _, _ in endpoint}) == 2
    assert all(len(uuids) == 1 and spent == 0 for _, uuids, _, spent in endpoint)
    assert "ambiguous_scheduled_conditioning" in split["reasons"]
    for key in ("feature_attempts", "feature_reference_dit_calls"):
        assert split[key] == batched[key]
    assert torch.isfinite(result).all() and torch.allclose(result, batched_result, atol=1e-5)


def test_scheduled_reference_interruption_recovers(model, monkeypatch):
    positive, sigmas = timed_positive(model)
    guided, = ModeExplorer().apply(model, adaptive=False, strength=.1, min_sigma=.5, reference_budget=4)
    kwargs = dict(sigmas=sigmas, positive=positive, cfg=2., split_cfg=True)
    expected = draw(guided, **kwargs)
    original = runtime.shadow_forward
    sigmas_seen = []

    def interrupted(executor, run, frame, *args, **kwargs):
        sigmas_seen.append(frame.sigma)
        if frame.sigma < float(sigmas[2]):
            raise comfy.model_management.InterruptProcessingException()
        return original(executor, run, frame, *args, **kwargs)

    monkeypatch.setattr(runtime, "shadow_forward", interrupted)
    with pytest.raises(comfy.model_management.InterruptProcessingException):
        draw(guided, **kwargs)
    assert sigmas_seen[-1] == float(sigmas[3])
    monkeypatch.setattr(runtime, "shadow_forward", original)
    assert torch.equal(draw(guided, **kwargs), expected)
