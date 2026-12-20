"""Native ComfyUI smoke tests using the real Krea 2 implementation at tiny width."""

import asyncio
import copy
import json
import logging
from pathlib import Path

import pytest
import torch

comfy = pytest.importorskip("comfy")
from comfy.cli_args import args
args.cpu = True

import comfy.model_management
import comfy.model_patcher
import comfy.sample
import comfy.samplers
import comfy.supported_models
import nodes
from comfy_extras.nodes_custom_sampler import Guider_Basic

from mode_explorer.nodes import ModeExplorer
from mode_explorer.runtime import KEY, RUN, STAGE


@pytest.fixture
def model():
    torch.set_num_threads(1)
    device = torch.device("cpu")
    config = comfy.supported_models.Krea2({
        "image_model": "krea2", "features": 64, "tdim": 32, "txtdim": 32,
        "heads": 2, "kvheads": 1, "multiplier": 2, "layers": 3, "patch": 2,
        "channels": 16, "txtlayers": 2, "txtheads": 2, "txtkvheads": 1,
        "default_ref_method": "index_timestep_zero", "dtype": torch.float32,
    })
    base = config.get_model({}, device=device)
    generator = torch.Generator().manual_seed(4096)
    with torch.no_grad():
        for key, p in base.diffusion_model.named_parameters():
            std = 0.18 if key.endswith("mod.lin") else 0.08
            p.copy_(torch.randn(p.shape, generator=generator) * std)
    return comfy.model_patcher.ModelPatcher(base, device, device)


def conditions(batch=1, *, mixed=False, reference=False, split_cfg=False):
    context = torch.randn(1, 5, 64, generator=torch.Generator().manual_seed(74))
    context = torch.cat((context, context * -1), dim=0) if mixed else context
    meta = {"reference_latents": [torch.ones(1, 16, 1, 4, 6)]} if reference else {}
    negative = torch.zeros_like(context[:, :3] if split_cfg else context)
    return [[context, meta]], [[negative, {}]]


def schedule():
    return torch.tensor([1.0, 0.93, 0.83, 0.62, 0.2, 0.0])


@torch.inference_mode()
def draw(model, seed=55, *, batch=1, cfg=1.0, sigmas=None, mixed=False, reference=False, stage=None,
         zero_noise=False, latent=None, mask=None, guider_basic=False, split_cfg=False, sampler="euler",
         positive=None):
    x = torch.zeros(batch, 16, 1, 7, 11) if latent is None else latent
    p, n = conditions(batch, mixed=mixed, reference=reference, split_cfg=split_cfg)
    if positive is not None:
        p = positive
    guider = Guider_Basic(model) if guider_basic else comfy.samplers.CFGGuider(model)
    if guider_basic:
        guider.set_conds(p)
    else:
        guider.set_conds(p, n)
        guider.set_cfg(cfg)
    if stage:
        guider.model_options = {**guider.model_options, STAGE: stage}
    noise = torch.zeros_like(x) if zero_noise else comfy.sample.prepare_noise(x, seed)
    return guider.sample(noise, x, comfy.samplers.ksampler(sampler), schedule() if sigmas is None else sigmas,
                         denoise_mask=mask, disable_pbar=True, seed=seed)


def traces(caplog):
    return [json.loads(r.message.partition("MODEEXPLORER_TRACE ")[2])
            for r in caplog.records if "MODEEXPLORER_TRACE " in r.message]


def test_discovery_and_clone_ownership(model):
    path = str(Path(__file__).resolve().parents[1])
    assert asyncio.run(nodes.load_custom_node(path))
    assert nodes.NODE_CLASS_MAPPINGS["ModeExplorerKrea2"].RETURN_TYPES == ("MODEL",)
    node = ModeExplorer()
    assert node.INPUT_TYPES()["required"]["model"] == ("MODEL",)
    assert node.INPUT_TYPES()["required"]["full_spectrum"][1]["default"] is False
    assert node.apply(model, enabled=False)[0] is model
    assert node.apply(model, feature="native")[0] is model
    patched, = node.apply(model)
    reattached, = node.apply(patched, feature="feature_volume")
    disabled, = node.apply(reattached, enabled=False)
    assert not model.wrappers
    assert all(len(by_key[KEY]) == 1 for by_key in reattached.wrappers.values())
    assert all(KEY not in by_key for by_key in disabled.wrappers.values())
    assert run_key_absent(patched)
    assert torch.equal(draw(model), draw(disabled))


def test_milli_strength_widget_and_runtime(model, caplog):
    from comfy.patcher_extension import WrappersMP

    node = ModeExplorer()
    kind, spec = node.INPUT_TYPES()["required"]["strength"]
    assert kind == "FLOAT"
    assert spec == {"default": 0.45, "min": 0.0, "max": 1.0, "step": 0.001}

    caplog.set_level(logging.INFO, logger="ModeExplorer")
    shifts = []
    for strength in (0.022, 0.024):
        patched, = node.apply(model, strength=strength, adaptive=False, diagnostics=True)
        sampler, = patched.get_wrappers(WrappersMP.SAMPLER_SAMPLE, KEY)
        assert sampler.settings.strength == strength
        draw(patched)
        points = [p for p in traces(caplog)[-1]["points"] if "shift_rms" in p]
        assert points[0]["edit_applied"]
        shifts.append(points[0]["shift_rms"][0])
    assert 0 < shifts[0] < shifts[1]


@pytest.mark.parametrize("mode,block,schedule", [
    ("Original", 6, "all"), ("Early Structural (B0)", 0, "first_only"),
    ("Early Structural (B1)", 1, "first_only"), ("Early Structural (B2)", 2, "first_only"),
    ("Amplified Structural (B5)", 5, "first_only"), ("Middle Refinement", 3, "first_only"),
    ("Custom", 6, "second_only"),
])
def test_production_modes_keep_strength_and_resolve_against_loaded_depth(model, mode, block, schedule):
    from comfy.patcher_extension import WrappersMP

    blocks = model.get_model_object("diffusion_model").blocks
    blocks.extend(copy.deepcopy(blocks[0]) for _ in range(4))
    kwargs = dict(feature_block=6, strength=.037, fidelity=.71, reference_budget=3,
                  feature_application="second_only")
    if mode != "Original":
        kwargs["ablation_route"] = "AAFA"  # Only Original consumes the research route.
    patched, = ModeExplorer().apply(model, mode=mode, **kwargs)
    sampler, = patched.get_wrappers(WrappersMP.SAMPLER_SAMPLE, KEY)
    assert (sampler.settings.feature_block, sampler.settings.feature_application) == (block, schedule)
    assert (sampler.settings.strength, sampler.settings.fidelity, sampler.settings.reference_budget) == (.037, .71, 3)
    assert sampler.settings.adaptive is (mode in ("Original", "Custom"))
    assert not (sampler.settings.diagnostics or sampler.settings.trajectory_label or sampler.settings.ablation_route)


def test_production_modes_validate_depth_and_bypass_disabled_strength(model):
    node = ModeExplorer()
    for kwargs in (
        {"mode": "Custom", "feature_block": 3},
        {"mode": "Custom", "feature_block": -2},
        {"mode": "Amplified Structural (B5)"},
    ):
        with pytest.raises(ValueError, match="outside the native single-stream range"):
            node.apply(model, **kwargs)
    with pytest.raises(ValueError, match="Enable the ModeExplorer node"):
        node.apply(model, enabled=False, ablation_route="AAFA")
    assert node.apply(model, mode="Amplified Structural (B5)", enabled=False)[0] is model
    assert node.apply(model, mode="Amplified Structural (B5)", strength=0)[0] is model


def test_structural_preset_bypasses_closed_adaptive_gate(model, caplog):
    caplog.set_level(logging.INFO, logger="ModeExplorer")
    node = ModeExplorer()
    options = dict(strength=.03, fidelity=.70, diagnostics=True)
    custom = dict(mode="Custom", feature_block=1, feature_application="first_only")

    gated, = node.apply(model, **custom, **options)
    assert torch.equal(draw(gated), draw(model))
    trace = traces(caplog)[-1]
    points = [p for p in trace["points"] if "shift_rms" in p]
    assert points[0]["nearest_cosine"][0] < .70
    assert points[0]["shift_rms"] == [0.0]

    preset, = node.apply(model, mode="Early Structural (B1)", **options)
    result = draw(preset)
    trace = traces(caplog)[-1]
    points = [p for p in trace["points"] if "shift_rms" in p]
    assert trace["feature_attempts"] == trace["feature_reference_dit_calls"] == 2
    assert [p["edit_applied"] for p in points] == [True, False]
    assert points[0]["applied_pooled_shift_rms"][0] > 0
    assert not torch.equal(result, draw(model))

    fixed, = node.apply(model, adaptive=False, **custom, **options)
    assert torch.equal(result, draw(fixed))


@pytest.mark.parametrize("mode,application,applied", [
    ("Original", "all", [True, True]),
    ("Early Structural (B1)", "all", [True, False]),
    ("Custom", "second_only", [False, True]),
])
@pytest.mark.parametrize("continuation", ["first_estimate", "rolling_euler"])
def test_production_edit_only_gates_application(model, caplog, mode, application, applied, continuation):
    caplog.set_level(logging.INFO, logger="ModeExplorer")
    node = ModeExplorer()
    options = dict(mode=mode, feature_application=application, reference_continuation=continuation,
                   adaptive=False, strength=.03)
    plain, = node.apply(model, **options)
    traced, = node.apply(plain, diagnostics=True, **options)
    # Different context lengths force separate positive and negative forwards.
    sample = dict(cfg=3.5, split_cfg=True, sampler="er_sde")
    first = draw(plain, **sample)
    assert not traces(caplog)
    assert torch.equal(first, draw(traced, **sample))
    stats = traces(caplog)[-1]
    assert stats["feature_attempts"] == stats["feature_reference_dit_calls"] == 2
    assert stats["initialization_dit_calls"] == 0 and "trajectory" not in stats
    assert [p["edit_applied"] for p in stats["points"] if "shift_rms" in p] == applied
    assert torch.equal(first, draw(plain, **sample))
    assert torch.equal(draw(model, **sample), draw(plain, stage="highres", **sample))
    assert run_key_absent(plain) and run_key_absent(traced)


def run_key_absent(model):
    return RUN not in model.model_options.get("transformer_options", {})


def test_native_trace_parity_and_native_seed(caplog, model):
    caplog.set_level(logging.INFO, logger="ModeExplorer")
    observed, = ModeExplorer().apply(model, feature="native", diagnostics=True)
    first, second = draw(model), draw(model, 56)
    assert not torch.equal(first, second)
    assert torch.equal(first, draw(observed))
    assert traces(caplog)[-1]["native_dit_calls"] == 5
    assert len(traces(caplog)[-1]["points"]) == 6
    state = torch.random.get_rng_state()
    latent = torch.zeros(3, 16, 1, 7, 11)
    noise = comfy.sample.prepare_noise(latent, 7)
    different = comfy.sample.prepare_noise(latent, 8)
    repeated = comfy.sample.prepare_noise(latent, 7, [0, 0, 1])
    assert not torch.equal(noise, different)
    assert torch.equal(noise, comfy.sample.prepare_noise(latent, 7))
    assert torch.equal(repeated[0], repeated[1]) and not torch.equal(repeated[1], repeated[2])
    torch.random.set_rng_state(state)


@pytest.mark.parametrize("feature", ["feature_cosine", "feature_volume"])
@pytest.mark.parametrize("cfg", [1.0, 3.5])
def test_single_native_flow_changes_is_reproducible_and_bounded(caplog, model, cfg, feature):
    caplog.set_level(logging.INFO, logger="ModeExplorer")
    patched, = ModeExplorer().apply(model, feature=feature, adaptive=False, diagnostics=True)
    native = draw(model, cfg=cfg, reference=True)
    first = draw(patched, cfg=cfg, reference=True)
    other = draw(patched, 56, cfg=cfg, reference=True)
    again = draw(patched, cfg=cfg, reference=True)
    assert torch.equal(first, again)
    assert not torch.equal(first, native) and not torch.equal(other, first)
    stats = traces(caplog)[-1]
    assert stats["feature_attempts"] == stats["feature_reference_dit_calls"] == 2
    assert stats["initialization_dit_calls"] == 0
    points = [p for p in stats["points"] if "shift_rms" in p]
    assert len(points) == 2 and min(p["sigma"] for p in points) >= 0.82
    assert torch.equal(native, draw(model, cfg=cfg, reference=True))
    assert run_key_absent(patched)


def test_causal_direction_controls_native_sampling(caplog, model):
    caplog.set_level(logging.INFO, logger="ModeExplorer")
    outputs = {}
    reports = {}
    for direction, sham in (("repel", False), ("reverse", False), ("channel_sign", False), ("repel", True)):
        patched, = ModeExplorer().apply(model, adaptive=False, diagnostics=True,
                                         strength=0.2, feature_direction=direction, sham=sham)
        key = "sham" if sham else direction
        outputs[key] = draw(patched)
        reports[key] = traces(caplog)[-1]
        assert reports[key]["feature_direction"] == direction
        assert reports[key]["feature_reference_dit_calls"] == 2
        assert reports[key]["native_dit_calls"] == 5
        assert torch.equal(outputs[key], draw(patched))
    assert torch.equal(outputs["sham"], draw(model))
    assert not torch.equal(outputs["repel"], outputs["reverse"])
    assert not torch.equal(outputs["repel"], outputs["channel_sign"])
    first = {key: next(p for p in report["points"] if "shift_rms" in p) for key, report in reports.items()}
    assert first["repel"]["shift_rms"] == first["reverse"]["shift_rms"] == first["channel_sign"]["shift_rms"]
    assert first["sham"]["applied_pooled_shift_rms"] == [0.0]
    assert first["repel"]["reference_slots"] == first["channel_sign"]["reference_slots"]
    assert first["repel"]["nearest_cosine"] == first["reverse"]["nearest_cosine"]


def test_same_condition_batch_guidance_and_distinct_prompt_isolation(caplog, model):
    caplog.set_level(logging.INFO, logger="ModeExplorer")
    patched, = ModeExplorer().apply(model, operation="batch", adaptive=False, diagnostics=True)
    assert not torch.equal(draw(model, batch=2), draw(patched, batch=2))
    stats = traces(caplog)[-1]
    assert stats["feature_attempts"] == 3 and stats["feature_reference_dit_calls"] == 0
    assert torch.equal(draw(model, batch=2, mixed=True), draw(patched, batch=2, mixed=True))
    # Distinct prompts form no eligible pair, so no proposal or schedule slot is used.
    assert traces(caplog)[-1]["feature_attempts"] == 0
    first, = ModeExplorer().apply(model, operation="batch", adaptive=False, mode="Custom",
                                  feature_block=1, feature_application="first_only", diagnostics=True)
    assert torch.equal(draw(model, batch=2, mixed=True), draw(first, batch=2, mixed=True))
    assert traces(caplog)[-1]["feature_attempts"] == 0
    assert torch.equal(draw(model), draw(patched))


def test_initialization_budget_and_native_basic_guider(caplog, model):
    caplog.set_level(logging.INFO, logger="ModeExplorer")
    patched, = ModeExplorer().apply(model, feature="native", initialization=True, diagnostics=True)
    first = draw(patched, batch=2, cfg=3.5, mixed=True)
    assert torch.equal(first, draw(patched, batch=2, cfg=3.5, mixed=True))
    stats = traces(caplog)[-1]
    assert stats["initialization_guider_calls"] == stats["initialization_dit_calls"] == 4
    assert stats["feature_attempts"] == 0
    assert len([p for p in stats["points"] if p["kind"] == "initialization"][0]["accepted"]) == 2
    basic = draw(patched, guider_basic=True)
    assert torch.isfinite(basic).all()
    assert traces(caplog)[-1]["initialization_guider_calls"] == 4


@pytest.mark.parametrize("case", ["partial", "highres", "nonempty", "mask", "no_noise"])
def test_skipped_stages_remain_native(case, model):
    patched, = ModeExplorer().apply(model, initialization=True)
    kwargs = {
        "partial": {"sigmas": schedule()[1:]}, "highres": {"stage": "highres"},
        "nonempty": {"latent": torch.ones(1, 16, 1, 7, 11)}, "mask": {"mask": torch.ones(7, 11)},
        "no_noise": {"zero_noise": True},
    }[case]
    assert torch.equal(draw(model, **kwargs), draw(patched, **kwargs))


def test_unsupported_architecture_and_patch_fail_closed(model):
    model.model.diffusion_model = torch.nn.Identity()
    with pytest.raises(RuntimeError, match="transformer contract"):
        ModeExplorer().apply(model)
    assert ModeExplorer().apply(model, enabled=False)[0] is model


def test_cancellation_does_not_leave_references_or_hooks(caplog, model, monkeypatch):
    caplog.set_level(logging.INFO, logger="ModeExplorer")
    patched, = ModeExplorer().apply(model, initialization=True, diagnostics=True)
    native_interrupt = comfy.model_management.throw_exception_if_processing_interrupted

    def interrupt():
        raise comfy.model_management.InterruptProcessingException()

    with monkeypatch.context() as scoped:
        scoped.setattr(comfy.model_management, "throw_exception_if_processing_interrupted", interrupt)
        with pytest.raises(comfy.model_management.InterruptProcessingException):
            draw(patched)
    assert comfy.model_management.throw_exception_if_processing_interrupted is native_interrupt
    assert traces(caplog)[-1]["completed"] is False
    assert run_key_absent(patched)
    assert torch.isfinite(draw(patched)).all()


@pytest.mark.parametrize("entry", ["ksampler", "advanced", "modular"])
@torch.inference_mode()
def test_public_sampler_nodes_fix_standard_empty_latent(entry, model):
    from comfy_extras.nodes_custom_sampler import Noise_RandomNoise, SamplerCustomAdvanced

    p, n = conditions()
    latent = nodes.EmptyLatentImage().generate(80, 64)[0]
    patched, = ModeExplorer().apply(model, adaptive=False)
    def execute(candidate):
        if entry == "ksampler":
            result, = nodes.KSampler().sample(candidate, 55, 5, 1.0, "euler", "simple", p, n, latent)
        elif entry == "advanced":
            result, = nodes.KSamplerAdvanced().sample(
                candidate, "enable", 55, 5, 1.0, "euler", "simple", p, n, latent, 0, 5, "disable",
            )
        else:
            guider = Guider_Basic(candidate)
            guider.set_conds(p)
            output = SamplerCustomAdvanced.execute(
                Noise_RandomNoise(55), guider, comfy.samplers.ksampler("euler"), schedule(), latent,
            )
            result = output[0]
        return result["samples"]

    first = execute(patched)
    assert first.shape == (1, 16, 1, 8, 10)
    assert not torch.equal(first, execute(model))
    assert torch.equal(first, execute(patched))


def test_audit_examples_against_installed_node_schemas(model, monkeypatch):
    import execution
    import folder_paths
    import os
    from importlib.util import find_spec

    installed = {
        "diffusion_models": ["krea2_turbo_fp8_scaled.safetensors", "krea2_int8_convrot.safetensors",
                             "krea2_raw_bf16.safetensors"],
        "text_encoders": ["qwen3vl_4b_fp8_scaled.safetensors"],
        "vae": ["qwen_image_vae.safetensors"],
        "loras": ["krea-2-rediverse-comfy.safetensors"],
    }
    monkeypatch.setattr(folder_paths, "get_filename_list", lambda key: installed.get(key, []))
    root = Path(__file__).resolve().parents[1]
    assert asyncio.run(nodes.load_custom_node(str(root)))
    spectrum_available = find_spec("comfyui_spectrum_krea2") is not None
    if spectrum_available:
        from comfyui_spectrum_krea2.nodes import NODE_CLASS_MAPPINGS
        monkeypatch.setitem(nodes.NODE_CLASS_MAPPINGS, "SpectrumApplyKrea2", NODE_CLASS_MAPPINGS["SpectrumApplyKrea2"])
    scale_locked = os.environ.get("MODEEXPLORER_SCALE_LOCKED")
    if scale_locked:
        assert asyncio.run(nodes.load_custom_node(scale_locked))
    for path in sorted((root / "examples").glob("*.json")):
        if path.name in ("spectrum_ab.json", "response_spectrum.json") and not spectrum_available:
            continue
        if (path.name.startswith(("projection_", "structural_discovery_")) or path.name in ("scale_locked_spectrum.json", "response_scale_locked.json",
                                                                  "conditioning_contrast.json", "rediverse_scale_locked.json")) and not (
            scale_locked and spectrum_available
        ):
            continue
        graph = json.loads(path.read_text())
        node_map = {node["id"]: node for node in graph["nodes"]}
        assert len(node_map) == len(graph["nodes"])
        api = {}
        for item in node_map.values():
            schema = nodes.NODE_CLASS_MAPPINGS[item["type"]].INPUT_TYPES()
            inputs = schema.get("required", {}) | schema.get("optional", {})
            for port in item["inputs"]:
                assert port["name"] in inputs and inputs[port["name"]][0] == port["type"]
            ports = {port["name"] for port in item["inputs"]}
            values = iter(item.get("widgets_values", []))
            missing = object()
            widget_inputs = {}
            for name, spec in inputs.items():
                if name not in ports:
                    value = next(values, missing)
                    if value is missing:
                        assert name in schema.get("optional", {}) and len(spec) > 1 and "default" in spec[1], (
                            path.name, item["type"], name,
                        )
                        continue
                    widget_inputs[name] = value
                    if name in ("seed", "noise_seed") or (len(spec) > 1 and spec[1].get("control_after_generate")):
                        next(values)
            assert next(values, None) is None, (path.name, item["type"])
            api[str(item["id"])] = {"class_type": item["type"], "inputs": widget_inputs}
        for ident, src, source_slot, dst, dest_slot, value in graph["links"]:
            output = node_map[src]["outputs"][source_slot]
            port = node_map[dst]["inputs"][dest_slot]
            assert port["link"] == ident and ident in output["links"]
            assert value == output["type"] == port["type"]
            api[str(dst)]["inputs"][port["name"]] = [str(src), source_slot]
        if path.name.startswith("structural_discovery_"):
            from tools.structural_workflows import validate

            arm = "factorial_downstream_first" if path.stem.endswith("_factorial") else "native"
            validate(graph, "detail", arm)
        elif path.name.startswith("projection_guidance_"):
            planner, = [item["inputs"] for item in api.values()
                        if item["class_type"] == "Krea2TurboFlowAlignedRegenerate"]
            configured, = [item["inputs"] for item in api.values()
                           if item["class_type"] == "ModeExplorerProjectionGuidanceKrea2"]
            decoder, = [item["inputs"] for item in api.values() if item["class_type"] == "VAEDecode"]
            assert planner["regeneration_mode"] == "planner_final_upscale_only"
            assert planner["steps"] == 13 and planner["sampler_name"] == "er_sde"
            assert decoder["samples"][1] == 1  # Native planner latent, not the target output.
            assert configured["enabled"] and configured["block"] == 5 and configured["evaluations"] == 2
            assert configured["scope"] == "planner" and not configured["export_clean"]
        elif path.name.startswith("projection_"):
            planner, = [item["inputs"] for item in api.values()
                        if item["class_type"] == "Krea2TurboFlowAlignedRegenerate"]
            research, = [item["inputs"] for item in api.values()
                         if item["class_type"] == "ModeExplorerMechanisticKrea2"]
            assert "VAEDecode" not in {item["class_type"] for item in api.values()}
            assert planner["regeneration_mode"] == "planner_final_upscale_only" and planner["handoff_diagnostics"] == "off"
            assert research["analysis_device"] == "cuda" and research["projection_study"] == "observe"
            assert research["projection_activation_check"] is True
            # The published profile must describe the same numerical work as its workflow.
            profile = json.loads((root / "tools" / "mechanistic_profiles.json").read_text())["profiles"][path.stem]
            for key, expected in profile["settings"].items():
                assert research[key] == expected, (path.name, key)
            for key in ("projection_cast_check", "projection_symmetric_check", "amplitude_check"):
                assert research[key] == profile["settings"].get(key, False), (path.name, key)
            if path.name == "projection_conditioning.json":
                assert research["alternate"] != planner["positive"]
        elif path.name == "conditioning_contrast.json":
            planner, = [item["inputs"] for item in api.values()
                        if item["class_type"] == "Krea2TurboFlowAlignedRegenerate"]
            research, = [item["inputs"] for item in api.values()
                         if item["class_type"] == "ModeExplorerMechanisticKrea2"]
            protocol = json.loads((root / "tools" / "conditioning_contrast_prompts.json").read_text())
            case = protocol["cases"][0]
            assert planner["regeneration_mode"] == "planner_final_upscale_only"
            assert planner["cfg"] == 1 and planner["seed"] == case["seed"]
            assert research["experiment"] == "conditioning_contrast" and research["component"] == "contrast"
            assert research["sites"] == "clean" and research["band"] == "all"
            assert research["projection_study"] == "off" and research["export"] and research["all_actual"]
            assert research["evaluation"] == protocol["actual_evaluation"]
            for key in ("states", "candidate_gain", "candidate_target_rms", "clean_limit", "repeat_baseline", "auxiliary_budget"):
                assert research[key] == protocol[key]
            assert research["alternate"] != planner["positive"]
            assert api[research["alternate"][0]]["inputs"]["text"] == case["alternate"]
            assert api[planner["positive"][0]]["inputs"]["text"] == case["prompt"]
        valid, error, *_ = asyncio.run(execution.validate_prompt(path.name, api, None))
        assert valid, (path.name, error)


def test_spectrum_and_other_numerical_wrappers_are_rejected(model):
    from comfy.patcher_extension import WrappersMP
    for key, match in [("spectrum_krea2", "Spectrum"), ("unknown", "diffusion_model")]:
        alternate = model.clone()
        alternate.add_wrapper_with_key(WrappersMP.DIFFUSION_MODEL, key, lambda *a: None)
        with pytest.raises(RuntimeError, match=match):
            ModeExplorer().apply(alternate)


def test_native_lora_patch_ownership_is_preserved(model):
    delta = torch.full_like(model.model.diffusion_model.first.weight, 0.02)
    key = "diffusion_model.first.weight"
    lora = model.clone()
    assert key in lora.add_patches({key: (delta,)}, 0.8)
    patched, = ModeExplorer().apply(lora, adaptive=False)
    assert len(patched.patches[key]) == len(lora.patches[key]) == 1
    assert key not in model.patches
    first = draw(patched)
    assert not torch.equal(first, draw(lora))
    assert not torch.equal(draw(lora), draw(model))
    assert torch.equal(first, draw(patched))


def test_split_cfg_accounting_and_combined_path(caplog, model):
    caplog.set_level(logging.INFO, logger="ModeExplorer")
    patched, = ModeExplorer().apply(model, initialization=True, adaptive=False, diagnostics=True)
    native = draw(model, cfg=3.5, split_cfg=True)
    result = draw(patched, cfg=3.5, split_cfg=True)
    assert torch.isfinite(result).all() and not torch.equal(result, native)
    assert torch.equal(result, draw(patched, cfg=3.5, split_cfg=True))
    stats = traces(caplog)[-1]
    assert stats["native_dit_calls"] == 10
    assert stats["feature_reference_dit_calls"] == 2
    assert stats["initialization_guider_calls"] == 4
    assert stats["initialization_dit_calls"] == 8
    assert not stats["reasons"]


def test_full_spectrum_is_an_opt_in_noop_without_spectrum(model):
    node = ModeExplorer()
    native, = node.apply(model, feature="feature_cosine", adaptive=False)
    opted, = node.apply(model, feature="feature_cosine", adaptive=False, full_spectrum=True)
    assert torch.equal(draw(native), draw(opted))
    assert not torch.equal(draw(model), draw(opted))
    with pytest.raises(ValueError, match="full_spectrum must be a boolean"):
        node.apply(model, full_spectrum=1)


@pytest.mark.parametrize("block", [0, 2])
def test_optional_blocks_and_multiple_scoped_references(caplog, model, block):
    caplog.set_level(logging.INFO, logger="ModeExplorer")
    guided, = ModeExplorer().apply(
        model, adaptive=False, diagnostics=True, feature_block=block,
        feature_grid="6", reference_trajectories=2, reference_budget=4,
        reference_source="per_seed", reference_selection="closest",
        reference_continuation="rolling_euler", feature_update="verified",
    )
    result = draw(guided, cfg=3.5, split_cfg=True, reference=True)
    assert torch.equal(result, draw(guided, cfg=3.5, split_cfg=True, reference=True))
    assert not torch.equal(draw(model, cfg=3.5, split_cfg=True, reference=True), result)
    report = traces(caplog)[-1]
    assert report["feature_reference_dit_calls"] == 4
    points = [p for p in report["points"] if "shift_rms" in p]
    assert len(points) == 2 and {p["block"] for p in points} == {block}
    assert len(set(points[0]["reference_slots"])) == 2
    assert points[0]["reference_slots"] == points[1]["reference_slots"]
    with pytest.raises(ValueError, match="native single-stream range"):
        ModeExplorer().apply(model, feature_block=3)
    assert ModeExplorer().apply(model, enabled=False, feature_block=64)[0] is model


def test_optional_sol_isolation(caplog, model):
    sol = pytest.importorskip("sol_h3.krea2")

    caplog.set_level(logging.INFO)
    guided, = ModeExplorer().apply(model, adaptive=False, diagnostics=True, initialization=True)
    joint = sol.install(guided, sol.Settings(), verbose=True)
    assert torch.isfinite(draw(joint)).all()
    last = traces(caplog)[-1]
    assert last["feature_reference_dit_calls"] == 2
    assert last["initialization_dit_calls"] >= 4
    assert any("Sol-Krea2: model_evaluations=5 " in record.message for record in caplog.records)
    assert sol._ACTIVE.get() is None and sol._EXECUTION.get() is None
    with pytest.raises(RuntimeError, match="before the verified Sol"):
        ModeExplorer().apply(sol.install(model, sol.Settings()))


@pytest.mark.parametrize("split_cfg", [False, True])
def test_projection_guidance_native_calls_cfg_batch_and_rng(model, caplog, split_cfg):
    from mode_explorer.nodes import ModeExplorerProjectionGuidance

    node = ModeExplorerProjectionGuidance()
    amp_widget = node.INPUT_TYPES()["required"]["amplitude"][1]
    assert amp_widget["default"] == .000303 and amp_widget["round"] is False
    assert node.apply(model)[0] is model
    assert node.apply(model, enabled=True, amplitude=0)[0] is model
    guided, = node.apply(model, enabled=True, block=2, scope="standalone", amplitude=.009)
    original = model.get_model_object("diffusion_model")
    projection = original.blocks[2].attn.wo
    calls = []
    handle = projection.register_forward_pre_hook(lambda *args: calls.append(1))
    try:
        initial = torch.random.get_rng_state()
        kwargs = dict(cfg=2., batch=2, mixed=True, reference=True, split_cfg=split_cfg, sampler="er_sde")
        with caplog.at_level(logging.INFO):
            baseline = draw(model, **kwargs)
            baseline_rng = torch.random.get_rng_state()
            base_calls = len(calls)
            torch.random.set_rng_state(initial)
            edited = draw(guided, **kwargs)
            assert torch.equal(torch.random.get_rng_state(), baseline_rng)
            assert len(calls) == 2 * base_calls
            torch.random.set_rng_state(initial)
            repeated = draw(guided, **kwargs)
    finally:
        handle.remove()
    assert torch.equal(edited, repeated)
    assert not torch.equal(edited, baseline)
    trace = traces(caplog)[-1]["projection_guidance"]
    assert trace["auxiliary_dit_calls"] == trace["auxiliary_projection_calls"] == 0
    first, second = trace["points"]
    assert [first["evaluation"], second["evaluation"]] == [0, 1]
    assert first["stream_seeds"] != second["stream_seeds"]
    assert first["stream_seeds"][0] != first["stream_seeds"][1]
    assert all(point["status"] == "applied" and point["generated_image_tokens"] == 24 for point in trace["points"])
    assert not projection._forward_hooks and not original.blocks[2]._forward_pre_hooks
    assert node.apply(guided, enabled=False)[0].get_wrappers("diffusion_model", KEY) == []
    with pytest.raises(ValueError, match="separate MODEL"):
        ModeExplorer().apply(guided)


def test_projection_guidance_stage_retry_and_local_oom(model, caplog, monkeypatch):
    from mode_explorer import projection_guidance
    from mode_explorer.nodes import ModeExplorerProjectionGuidance

    node = ModeExplorerProjectionGuidance()
    guided, = node.apply(model, enabled=True, block=0, scope="planner", evaluations=1)
    settings = dict(sigmas=torch.tensor([1., .99, .99, .85, 0.]))
    baseline = draw(model, **settings)
    with caplog.at_level(logging.INFO):
        assert torch.equal(draw(guided, **settings), baseline)
        assert torch.equal(draw(guided, stage="highres", **settings), baseline)
    skipped = traces(caplog)[-2:]
    assert [entry["stage"] for entry in skipped] == ["standalone", "highres"]
    for entry in skipped:
        guidance = entry["projection_guidance"]
        assert guidance["scope"] == "planner" and guidance["reason"] == "stage_scope_mismatch"
        assert guidance["points"] == []
    with caplog.at_level(logging.INFO):
        assert not torch.equal(draw(guided, stage="planner", **settings), baseline)
    assert len(traces(caplog)[-1]["projection_guidance"]["points"]) == 1
    guided, = node.apply(guided, enabled=True, block=1, scope="planner", evaluations=0)

    def oom(*args, **kwargs):
        raise torch.OutOfMemoryError("fixture")

    monkeypatch.setattr(projection_guidance, "perturb", oom)
    with caplog.at_level(logging.INFO):
        assert torch.equal(draw(guided, stage="planner", **settings), baseline)
    evidence = traces(caplog)[-1]["projection_guidance"]["points"]
    assert [p["evaluation"] for p in evidence] == [0, 1, 2, 3]
    assert evidence[1]["sigma"] == evidence[2]["sigma"] and evidence[1]["stream_seeds"] != evidence[2]["stream_seeds"]
    assert {p["reason"] for p in evidence} == {"projection_workspace_oom"}
    block = model.get_model_object("diffusion_model").blocks[1]
    assert not block._forward_pre_hooks and not block.attn.wo._forward_hooks

    def fail(*args, **kwargs):
        raise RuntimeError("native forward failed")

    monkeypatch.setattr(block.attn.wo, "forward", fail)
    with pytest.raises(RuntimeError, match="native forward failed"):
        draw(guided, stage="planner", **settings)
    assert not block._forward_pre_hooks and not block.attn.wo._forward_hooks
    assert projection_guidance._ACTIVE.get() is None


def test_benchmark_original_feature_copies_published_low_strength_arm(tmp_path):
    from tools.projection_guidance_benchmark import ROOT, build

    output = tmp_path / "benchmark"
    build(output, "screening", ["original_feature"], "fixture")
    example = json.loads((ROOT / "examples" / "causal_directions.json").read_text())
    original = next(n["widgets_values"] for n in example["nodes"] if n["type"] == "ModeExplorerKrea2")
    assert original[3] == .025 and original[-2] == "repel"
    cases = json.loads((output / "private_allocation.json").read_text())
    assert len(cases) == 6
    for case in cases:
        workflow = json.loads((output / (case["code"] + ".json")).read_text())
        comparator, = (node for node in workflow["nodes"] if node["type"] == "ModeExplorerKrea2")
        assert comparator["widgets_values"] == original


def test_benchmark_generations_save_to_distinct_recorded_paths(tmp_path):
    from tools.projection_guidance_benchmark import build

    paths = {}
    for arm in ("native", "weak_gaussian"):
        build(tmp_path / arm, "screening", [arm], "fixture")
        allocation = json.loads((tmp_path / arm / "private_allocation.json").read_text())
        generation, = {entry["generation"] for entry in allocation}
        for entry in allocation:
            workflow = json.loads((tmp_path / arm / (entry["code"] + ".json")).read_text())
            save, = (n for n in workflow["nodes"] if n["type"] == "SaveImage")
            prefix = save["widgets_values"][0]
            assert prefix == f"modeexplorer/benchmark/screening/{generation}/{entry['code']}"
            assert arm not in prefix and "fixture" not in prefix
            paths[prefix] = arm
    assert len(paths) == 12


def test_projection_guidance_clean_export_has_single_native_conversion(model, caplog, monkeypatch, tmp_path):
    import folder_paths
    from safetensors.torch import load_file

    from mode_explorer.nodes import ModeExplorerProjectionGuidance

    monkeypatch.setattr(folder_paths, "get_output_directory", lambda: str(tmp_path))
    process = model.model.process_latent_out
    transformed = []

    def convert(clean):
        transformed.append(clean.detach().clone())
        return process(clean)

    monkeypatch.setattr(model.model, "process_latent_out", convert)
    guided, = ModeExplorerProjectionGuidance().apply(model, enabled=True, block=1, scope="standalone",
                                                    evaluations=1, export_clean=True, amplitude=.01)
    with caplog.at_level(logging.INFO):
        draw(guided, guider_basic=True)
    point, = traces(caplog)[-1]["projection_guidance"]["points"]
    assert point["export_status"] == "completed"
    destination = tmp_path / "modeexplorer_response" / point["export_id"]
    manifest = json.loads((destination / "manifest.json").read_text())
    assert manifest["native_input_fp32_sha256"] and manifest["native_condition_values"]["context"]
    assert len(transformed) == 2  # The selected clean prediction and the final sampled latent.
    assert torch.equal(load_file(destination / "predictions.safetensors")["guided_clean"], process(transformed[0]))


@pytest.mark.parametrize("mechanistic", [False, True])
def test_compare_guidance_exports_from_combined_cfg(model, caplog, monkeypatch, tmp_path, mechanistic):
    import folder_paths

    from mode_explorer.nodes import ModeExplorerMechanistic, ModeExplorerProjectionGuidance, ModeExplorerResponse
    from tools.analyze_guidance import compare

    monkeypatch.setattr(type(model), "get_free_memory", lambda *_: 2**30)
    monkeypatch.setattr(folder_paths, "get_output_directory", lambda: str(tmp_path))
    guided, = ModeExplorerProjectionGuidance().apply(model, enabled=True, block=1, scope="standalone",
                                                    evaluations=1, export_clean=True, amplitude=.01)
    if mechanistic:
        baseline, = ModeExplorerMechanistic().apply(
            model, feature_block=1, blocks="1", sites="clean", evaluation=0, export=True, analysis_device="cpu",
        )
    else:
        baseline, = ModeExplorerResponse().apply(model, evaluation=0, max_sigma=1., directions=1,
                                                 calibration="off", export=True)
    with caplog.at_level(logging.INFO, logger="ModeExplorer"):
        draw(guided, cfg=2)
        draw(baseline, cfg=2)

    guided_trace, baseline_trace = traces(caplog)[-2:]
    guided_point, = guided_trace["projection_guidance"]["points"]
    baseline_point, = baseline_trace["response"]["points"]
    assert guided_point["export_status"] == baseline_point["export_status"] == "completed"
    assert guided_point["branches"] == baseline_point["branches"]
    assert sorted(guided_point["branches"]) == [0, 1]
    if mechanistic:
        assert not baseline_point["mechanistic"]["baseline_reused"]
    else:
        assert baseline_point["baseline_reused"]
    root = tmp_path / "modeexplorer_response"
    guided_export, baseline_export = (root / point["export_id"] for point in (guided_point, baseline_point))
    controls = [("mechanistic", baseline_export, "D01_clean")] if mechanistic else []
    result = compare(guided_export, baseline_export, controls)
    assert result["match_scope"] == "input_state"
    assert result["model_equivalence"] == "requires_external_verification"
    assert result["clean_displacement_rms"] > 0
    if mechanistic:
        assert -1 <= result["direction_alignment"]["mechanistic"] <= 1

    manifest_path = baseline_export / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    for field, value in (("native_condition_values", None), ("branches", list(reversed(baseline_point["branches"])))):
        manifest_path.write_text(json.dumps({**manifest, field: value}))
        with pytest.raises(ValueError, match=field):
            compare(guided_export, baseline_export, controls)


def test_guidance_alignment_uses_each_control_exports_own_baseline(tmp_path):
    from safetensors.torch import save_file
    from tools.analyze_guidance import compare

    shape = (1, 16, 1, 4, 4)
    native = torch.zeros(shape)
    unit = torch.zeros(shape)
    unit[:, 1] = 1
    shifted = torch.zeros(shape)
    shifted[:, 0] = 1
    point = {"schema": 1, "sigma": .9, "stage": "planner", "branches": [0], "native_input_fp32_sha256": "same",
             "native_condition_values": {"context": "same"}, "rows": [{"realized_rms": .01}]}
    for name, tensors in (("guided", {"guided_clean": native + unit}), ("baseline", {"baseline_clean": native}),
                          ("control", {"baseline_clean": native + shifted, "D01_clean": native + shifted + unit})):
        (tmp_path / name).mkdir()
        save_file(tensors, tmp_path / name / "predictions.safetensors")
        (tmp_path / name / "manifest.json").write_text(json.dumps(point))
    result = compare(tmp_path / "guided", tmp_path / "baseline", [("control", tmp_path / "control", "D01_clean")])
    assert result["direction_alignment"]["control"] == pytest.approx(1)


def test_projection_guidance_native_kitchen_int8_projection(model, caplog, monkeypatch):
    import comfy_kitchen as kitchen
    from comfy import ops
    from comfy.quant_ops import QuantizedTensor

    from mode_explorer.nodes import ModeExplorerProjectionGuidance

    block = model.get_model_object("diffusion_model").blocks[1]
    original = block.attn.wo
    quantized = ops.mixed_precision_ops(compute_dtype=torch.float32).Linear(
        original.in_features, original.out_features, bias=original.bias is not None, device="cpu",
    ).eval()
    with kitchen.use_backend("eager"), torch.inference_mode():
        quantized.weight = torch.nn.Parameter(QuantizedTensor.from_float(
            original.weight.detach(), "TensorWiseINT8Layout", convrot=True, convrot_groupsize=16,
            per_channel=True,
        ), requires_grad=False)
        quantized.quant_format = "int8_tensorwise"
        quantized.layout_type = "TensorWiseINT8Layout"
        if original.bias is not None:
            quantized.bias.copy_(original.bias)
        monkeypatch.setattr(block.attn, "wo", quantized)
        guarded, = ModeExplorerProjectionGuidance().apply(model, enabled=True, block=1, amplitude=.01,
                                                          scope="standalone", evaluations=1)
        calls = []
        handle = quantized.register_forward_pre_hook(lambda *args: calls.append(1))
        try:
            baseline = draw(model)
            native_count = len(calls)
            with caplog.at_level(logging.INFO):
                edited = draw(guarded)
        finally:
            handle.remove()
    assert native_count > 0 and len(calls) == 2 * native_count
    assert not torch.equal(baseline, edited)
    point, = traces(caplog)[-1]["projection_guidance"]["points"]
    assert point["status"] == "applied" and point["rows"][0]["realized_rms"] == pytest.approx(.01, rel=1e-5)


@pytest.mark.parametrize("dense_after", [False, True])
def test_spark_attn_native_cpu_composition(model, monkeypatch, caplog, dense_after):
    """Run the pinned standalone provider's actual full-QKV closure and callbacks.

    Only the H3-specific imports and the GPU kernel are not needed on this CPU
    native Krea 2 model. Extract the generic definitions from the pinned source
    so an older ComfyUI CI pin need not import the provider's newer H3 APIs.
    """
    import ast
    import sys
    from types import ModuleType, SimpleNamespace
    from mode_explorer.runtime import verify_patch_graph, Settings
    source = Path(__file__).resolve().parents[1] / ".spark-attn" / "nodes.py"
    if not source.is_file():
        pytest.skip("pinned Spark-Attn source not installed")
    provider = ModuleType("test_real_spark.nodes")
    monkeypatch.setitem(sys.modules, provider.__name__, provider)
    provider.__dict__.update(comfy=comfy, torch=torch, logging=logging,
                             MiniMaxH3Model=(), HEAD_DIM=128, BLOCK_SIZE=64,
                             SparkAttnPatch=object, SparkAttnExtension=object,
                             ck=SimpleNamespace(sol_attn_is_available=lambda device: False))
    names = {"SparseAttnPatch", "make_attention_override", "install_override",
             "make_chunked_override", "apply_block_sparse_attention", "_ineligible"}
    tree = ast.parse(source.read_text())
    body = [node for node in tree.body if getattr(node, "name", None) in names]
    assert {node.name for node in body} == names
    exec(compile(ast.Module(body=body, type_ignores=[]), str(source), "exec"), vars(provider))
    spark = provider.apply_block_sparse_attention(
        model, tau=1.3, topk_ratio=0.2, vsa=False, spark_attn=True,
        start_percent=0.0, end_percent=1.0, min_tokens=0, dense_blocks=set(),
        sink_conditioning="off", extra_tokens=0, verbose=False)
    from comfy.ldm.modules.attention import attention_pytorch
    from mode_explorer.spark_attention import spark_owner
    from mode_explorer.runtime import _dense_override

    if dense_after:
        spark = spark.clone()
        spark.set_model_optimized_attention(attention_pytorch)
        model = model.clone()
        model.set_model_optimized_attention(attention_pytorch)
        with pytest.raises(RuntimeError, match="block-sparse attention callback owner"):
            verify_patch_graph(spark.model_options, Settings(feature="native"), spark.wrappers, spark)
    else:
        assert verify_patch_graph(spark.model_options, Settings(feature="native"), spark.wrappers, spark) == (None, None)
    original = spark.model_options["transformer_options"]["optimized_attention_override"]
    baseline, = ModeExplorer().apply(model, adaptive=False, diagnostics=True)
    composed, = ModeExplorer().apply(spark, adaptive=False, diagnostics=True)
    assert spark_owner(composed.model_options["transformer_options"]["optimized_attention_override"], _dense_override)
    assert spark.model_options["transformer_options"]["optimized_attention_override"] is original
    caplog.set_level(logging.INFO, logger="ModeExplorer")
    expected = draw(baseline)
    actual = draw(composed)
    assert torch.equal(actual, expected)
    assert traces(caplog)[-1]["feature_reference_dit_calls"] > 0
    assert torch.equal(draw(composed), actual)
    override = composed.model_options["transformer_options"]["optimized_attention_override"]
    assert (override is original) is not dense_after
