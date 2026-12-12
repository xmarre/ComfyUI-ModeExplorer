"""ComfyUI registration and clone ownership."""

from .runtime import (
    BLOCK, FEATURES, FEATURE_APPLICATIONS, FEATURE_DIRECTIONS, FEATURE_GRIDS, FEATURE_UPDATES, KEY, OPERATIONS, REFERENCE_CONTINUATIONS,
    REFERENCE_SELECTIONS, REFERENCE_SOURCES, SamplerWrapper, Settings, attention_feature,
    diffusion_wrapper, has_spectrum, normalize_spark_dispatch, verify_patch_graph,
)

STRUCTURAL_MODES = {
    "Early Structural (B0)": 0,
    "Early Structural (B1)": 1,
    "Early Structural (B2)": 2,
    "Amplified Structural (B5)": 5,
    "Middle Refinement": -1,
}
MODES = ("Original", *STRUCTURAL_MODES, "Custom")


def check_rediverse_settings(initialization, full_spectrum, ablation):
    if initialization:
        raise ValueError("ReDiverse cannot be combined with ModeExplorer initialization; use a separate MODEL branch.")
    if full_spectrum:
        raise ValueError("ReDiverse requires guarded Spectrum. Disable Full Spectrum on the ModeExplorer node.")
    if ablation:
        raise ValueError("Temporal ablation routes do not support ReDiverse.")


def _remove_modeexplorer_wrappers(clone):
    from comfy.patcher_extension import WrappersMP

    for kind in (WrappersMP.SAMPLER_SAMPLE, WrappersMP.DIFFUSION_MODEL):
        clone.remove_wrappers_with_key(kind, KEY)
    options = clone.model_options["transformer_options"]
    patches = options.get("patches", {})
    remaining = [fn for fn in patches.get("attn1_output_patch", ()) if fn is not attention_feature]
    if remaining:
        patches["attn1_output_patch"] = remaining
    else:
        patches.pop("attn1_output_patch", None)
        if not patches:
            options.pop("patches", None)


class ModeExplorer:
    CATEGORY = "model_patches/ModeExplorer"
    RETURN_TYPES = ("MODEL",)
    FUNCTION = "apply"
    DESCRIPTION = "Selectable early-flow feature guidance and optional initial-noise optimization for native Krea 2."

    @classmethod
    def INPUT_TYPES(cls):
        inputs = {"required": {
            "model": ("MODEL",),
            "enabled": ("BOOLEAN", {"default": True}),
            "feature": (list(FEATURES), {"default": Settings.feature}),
            "initialization": ("BOOLEAN", {"default": Settings.initialization, "tooltip": "Scores up to three noise proposals. Maximum six extra guider calls and twelve actual transformer forwards."}),
            "strength": ("FLOAT", {"default": Settings.strength, "min": 0.0, "max": 1.0, "step": 0.001}),
            "fidelity": ("FLOAT", {"default": Settings.fidelity, "min": 0.0, "max": 1.0, "step": 0.01}),
            "min_sigma": ("FLOAT", {"default": Settings.min_sigma, "min": 0.5, "max": 1.0, "step": 0.01, "tooltip": "Absolute flow sigma. Only the initial empty-latent pass is eligible."}),
            "adaptive": ("BOOLEAN", {"default": Settings.adaptive, "tooltip": "Original and Custom: scale the feature edit by redundancy above the similarity threshold."}),
            "similarity": ("FLOAT", {"default": Settings.similarity, "min": 0.0, "max": 0.99, "step": 0.01, "tooltip": "Used by Adaptive in Original and Custom."}),
            "operation": (list(OPERATIONS), {"default": Settings.operation}),
            "reference_budget": ("INT", {"default": Settings.reference_budget, "min": 0, "max": 4, "tooltip": "Maximum extra positive transformer forwards for a single image. Batch guidance uses none."}),
            "diagnostics": ("BOOLEAN", {"default": Settings.diagnostics}),
            "full_spectrum": ("BOOLEAN", {"default": Settings.full_spectrum,
                "tooltip": "Experimental: leave Spectrum's forecast policy/history untouched. Forecasted steps cannot receive guidance; cross-regime extrapolation is unvalidated."}),
        }, "optional": {
            "feature_block": ("INT", {"default": Settings.feature_block, "min": -1, "max": 0x7fffffff, "tooltip": "Original and Custom: zero-based native single-stream block. -1 resolves to floor(block count / 2) on the loaded Krea 2 model."}),
            "feature_grid": ([str(grid) for grid in FEATURE_GRIDS], {"default": str(Settings.feature_grid), "tooltip": "Maximum spatial cells on each axis."}),
            "cosine_temperature": ("FLOAT", {"default": Settings.cosine_temperature, "min": 0.1, "max": 2.0, "step": 0.05, "tooltip": "Cosine objective only. Changes the weighting for cohorts of at least three valid members."}),
            "volume_bandwidth": ("FLOAT", {"default": Settings.volume_bandwidth, "min": 0.25, "max": 1.25, "step": 0.05, "tooltip": "RBF objective only, for cohorts of at least three. Ignored when median bandwidth is enabled."}),
            "volume_median": ("BOOLEAN", {"default": Settings.volume_median, "tooltip": "Derive collective RBF bandwidth from eligible normalized feature distances."}),
            "reference_source": (list(REFERENCE_SOURCES), {"default": Settings.reference_source}),
            "reference_bank_size": ("INT", {"default": Settings.reference_bank_size, "min": 2, "max": 256, "tooltip": "Bank strategy only. Entries are derived on demand."}),
            "reference_trajectories": ("INT", {"default": Settings.reference_trajectories, "min": 1, "max": 3, "tooltip": "Maximum reference forwards at one actual evaluation, within the total reference budget."}),
            "reference_selection": (list(REFERENCE_SELECTIONS), {"default": Settings.reference_selection, "tooltip": "Use all measured references jointly, or the highest cosine match."}),
            "reference_continuation": (list(REFERENCE_CONTINUATIONS), {"default": Settings.reference_continuation, "tooltip": "Rolling Euler updates the reference with its own latest velocity. Skipped evaluations produce a larger Euler interval."}),
            "feature_update": (list(FEATURE_UPDATES), {"default": Settings.feature_update, "tooltip": "Verified adds an area-weighted mean constraint, an 8% global RMS cap, and pooled objective backtracking."}),
            "sham": ("BOOLEAN", {"default": False, "tooltip": "Measure feature proposals and reference cost without editing attention. Initialization is skipped."}),
            "initialization_trials": ("INT", {"default": Settings.initialization_trials, "min": 1, "max": 3, "tooltip": "Maximum noise proposals after three baseline/reference guider predictions."}),
            "feature_direction": (list(FEATURE_DIRECTIONS), {"default": Settings.feature_direction, "tooltip": "Causal experiment: repel is normal; reverse negates the bounded edit; channel_sign randomizes channel signs at identical pre-rounding cell norms. Controls require bounded update."}),
            "direction_trial": ("INT", {"default": Settings.direction_trial, "min": 0, "max": 31, "tooltip": "Independent deterministic channel-sign mask for the same seed; used only by channel_sign."}),
            "trajectory_label": ("STRING", {"default": "", "tooltip": "Optional local planner trajectory export. A new label also gives repeats distinct sampling inputs."}),
            "trajectory_roi": ("STRING", {"default": "", "tooltip": "Optional pre-gate token ROI at the feature block, y0,y1,x0,x1 in patch-grid coordinates. At most 64 tokens."}),
            "feature_application": (list(FEATURE_APPLICATIONS), {"default": "all", "tooltip": "Custom: apply all, the first or the second eligible proposal. Original uses all unless a research ablation route is supplied."}),
            "ablation_route": ("STRING", {"default": "", "tooltip": "Original only: expected actual/forecast route (A/F) for research ablation. Leave empty for production."}),
            # Preserve the positional widget indices of archived workflows.
            "mode": (list(MODES), {"default": "Original", "tooltip": "Structural presets apply the first eligible proposal with Adaptive off. Start at strength 0.03 and fidelity 0.70. Custom uses the block, application and Adaptive controls."}),
        }}
        for name, (_, options) in inputs["optional"].items():
            if name not in ("feature_block", "feature_application", "mode"):
                options["advanced"] = True
        return inputs

    def apply(self, model, enabled=True, feature=Settings.feature, initialization=Settings.initialization,
              strength=Settings.strength, fidelity=Settings.fidelity, min_sigma=Settings.min_sigma,
              adaptive=Settings.adaptive, similarity=Settings.similarity, operation=Settings.operation,
              reference_budget=Settings.reference_budget, diagnostics=Settings.diagnostics,
              full_spectrum=Settings.full_spectrum, mode="Original", **advanced):
        from comfy.patcher_extension import WrappersMP

        if mode not in MODES:
            raise ValueError(f"Unknown ModeExplorer mode: {mode!r}.")
        if mode != "Original":
            advanced.pop("ablation_route", None)
        ablation = advanced.get("ablation_route", "")
        if ablation and not enabled:
            raise ValueError("Enable the ModeExplorer node to run a temporal ablation.")
        if mode == "Original" and not ablation:
            advanced["feature_application"] = "all"
        if mode in STRUCTURAL_MODES:
            advanced.update(feature_block=STRUCTURAL_MODES[mode], feature_application="first_only")
            adaptive = False

        base_options = model.model_options
        wrapper_types = (WrappersMP.SAMPLER_SAMPLE, WrappersMP.DIFFUSION_MODEL)
        samplers = model.get_wrappers(WrappersMP.SAMPLER_SAMPLE, KEY)
        response = next((wrapper.response for wrapper in samplers
                         if type(wrapper) is SamplerWrapper and wrapper.response is not None), None)
        guidance = next((wrapper.guidance for wrapper in samplers if type(wrapper) is SamplerWrapper), None)
        rediverse = next((wrapper.rediverse for wrapper in samplers
                          if type(wrapper) is SamplerWrapper and wrapper.rediverse is not None), None)
        attached = bool(samplers or model.get_wrappers(wrapper_types[1], KEY))
        active = enabled and (diagnostics or advanced.get("trajectory_label") or advanced.get("trajectory_roi")
                              or ablation or (strength != 0 and (feature != "native" or initialization)))
        if guidance is not None:
            if active:
                raise ValueError("Use separate MODEL branches for feature guidance and projection guidance.")
            return (model,)
        if not active and not attached:
            return (model,)
        if rediverse is not None and active:
            check_rediverse_settings(initialization and strength != 0, full_spectrum, ablation)
        settings = Settings(feature="native")
        if active:
            if "feature_grid" in advanced and isinstance(advanced["feature_grid"], str):
                advanced["feature_grid"] = int(advanced["feature_grid"])
            block = self.verify_model(model, advanced.get("feature_block", Settings.feature_block))
            advanced["feature_block"] = block
            settings = Settings(feature, initialization, strength, fidelity, min_sigma,
                                adaptive, similarity, operation, reference_budget, diagnostics,
                                full_spectrum, **advanced)
        if active or response is not None:
            if has_spectrum(base_options, model.wrappers):
                raise RuntimeError("Apply ModeExplorer before Spectrum: noise optimization must precede Spectrum's sampling session.")
            model = normalize_spark_dispatch(model)
            _, sol = verify_patch_graph(model.model_options, settings, model.wrappers, model)
            if sol is not None:
                raise RuntimeError("Apply ModeExplorer before the verified Sol-Krea2 patch.")

        clone = model.clone()
        if attached:
            _remove_modeexplorer_wrappers(clone)
        if active or response is not None or rediverse is not None:
            clone.add_wrapper_with_key(WrappersMP.SAMPLER_SAMPLE, KEY, SamplerWrapper(settings, response, rediverse=rediverse))
            clone.add_wrapper_with_key(WrappersMP.DIFFUSION_MODEL, KEY, diffusion_wrapper)
            clone.set_model_attn1_output_patch(attention_feature)
        return (clone,)

    @staticmethod
    def verify_model(patcher, block=Settings.feature_block):
        from comfy.ldm.krea2.model import SingleStreamBlock, SingleStreamDiT
        from comfy.model_base import Krea2

        if not isinstance(patcher.model, Krea2):
            raise RuntimeError("ModeExplorer requires a native Krea 2 Raw or Turbo MODEL.")
        dit = patcher.get_model_object("diffusion_model")
        if (
            type(dit) is not SingleStreamDiT or dit.patch != 2 or dit.channels != 16
        ):
            raise RuntimeError("ModeExplorer could not verify the native Krea 2 transformer contract.")
        if type(block) is not int:
            raise ValueError("ModeExplorer feature block must be an integer index.")
        if block == -1:
            block = len(dit.blocks) // 2
        if not 0 <= block < len(dit.blocks) or type(dit.blocks[block]) is not SingleStreamBlock:
            raise ValueError(f"ModeExplorer block {block} is outside the native single-stream range [0, {len(dit.blocks) - 1}].")
        return block


class ModeExplorerResponse:
    CATEGORY = ModeExplorer.CATEGORY
    RETURN_TYPES = ("MODEL",)
    FUNCTION = "apply"
    DESCRIPTION = "Measure frozen-state Krea 2 response or enable bounded experimental steering."

    @classmethod
    def INPUT_TYPES(cls):
        from .response import BASES, LOCALIZATIONS, MAX_WORKSPACE_MIB, MODES, POLICIES, REPLAY_DIRECTIONS, ResponseSettings

        defaults = ResponseSettings()

        def choice(name, options, tooltip):
            return (list(options), {"default": getattr(defaults, name), "tooltip": tooltip})

        def number(kind, name, minimum, maximum, tooltip, **extra):
            return (kind, {"default": getattr(defaults, name), "min": minimum, "max": maximum,
                           "tooltip": tooltip, **extra})

        return {"required": {
            "model": ("MODEL",),
            "enabled": ("BOOLEAN", {"default": True}),
            "mode": choice("mode", MODES, "Diagnostics leave the sampler result unchanged. Steering is experimental."),
            "basis": choice("basis", BASES, "Reference uses independent deterministic unit-noise minus the current latent."),
            "probe_grid": number("INT", "probe_grid", 1, 16, "Maximum probe grid extent per axis."),
            "directions": number("INT", "directions", 1, 4, "Rank of the requested local probe; two forwards per direction."),
            "trial": number("INT", "trial", 0, 65535, "Deterministic probe or feature-control draw."),
            "displacement": number("FLOAT", "displacement", 0.00001, 0.25, "Requested displacement in diffusion-input coordinates.", step=0.00001),
            "norm": choice("norm", ("rms", "l2"), "RMS is dimension-normalized. L2 is the norm over the entire image latent."),
            "calibration": choice("calibration", ("off", "repeat_and_half"), "Repeat the baseline and repeat the first valid direction at half amplitude."),
            "min_sigma": number("FLOAT", "min_sigma", 0.0, 1.0, "Inclusive lower actual flow sigma.", step=0.00001),
            "max_sigma": number("FLOAT", "max_sigma", 0.0, 1.0, "Inclusive upper actual flow sigma.", step=0.00001),
            "evaluation": number("INT", "evaluation", -1, 127, "-1 selects by sigma. Other values select a zero-based actual positive dispatch."),
            "states": number("INT", "states", 1, 2, "Maximum distinct matched states per sampler invocation."),
            "auxiliary_budget": number("INT", "auxiliary_budget", 0, 48, "Hard limit on extra DiT calls across matched states."),
            "memory_mb": number("INT", "memory_mb", 16, MAX_WORKSPACE_MIB, "Maximum estimated research tensor workspace, excluding the ordinary native forward."),
        }, "optional": {
            "clean_limit": number("FLOAT", "clean_limit", 0.00001, 0.25, "RMS trust bound for a clean-prediction correction.", step=0.00001),
            "candidate_gain": number("FLOAT", "candidate_gain", 0.01, 1.0, "Fraction of each measured clean displacement to propose.", step=0.01),
            "candidate_target_rms": number("FLOAT", "candidate_target_rms", 0, 0.25, "Optional matched clean RMS. Zero uses the gain directly. Other values must be within reach and within 10% after native rounding.", step=0.00001),
            "selection": choice("selection", POLICIES, "Numerical policies rank only displacements. External requires a local validated scorer."),
            "response_direction": choice("response_direction", ("singular", "symmetric"), "Projected right singular vector or top eigenvector of the symmetric component."),
            "all_actual": ("BOOLEAN", {"default": False, "tooltip": "Use Spectrum's scoped all-native path for this eligible pass. Steering uses this path."}),
            "feature_block": number("INT", "feature_block", 0, 63, "Zero-based native single-stream block."),
            "feature_grid": (["2", "4", "6", "8"], {"default": str(defaults.feature_grid), "tooltip": "Maximum feature cells per axis."}),
            "feature_strength": number("FLOAT", "feature_strength", 0, 1, "Frozen feature replay strength at fidelity 0.70 and adaptive off.", step=0.001),
            "feature_references": number("INT", "feature_references", 1, 3, "Number of shadow references per feature state, inside the shared forward limit."),
            "feature_pair": ("BOOLEAN", {"default": True, "tooltip": "Evaluate both repel and reverse in feature steering. Off isolates the selected sign."}),
            "feature_direction": choice("feature_direction", REPLAY_DIRECTIONS, "Structured direction or a deterministic causal control."),
            "localization": choice("localization", LOCALIZATIONS, "Component-only or component-removal. Matched preserves the full proposal L2 before rounding."),
            "head": number("INT", "head", -1, 255, "Native output-query head index, or -1 for all."),
            "cell": number("INT", "cell", -1, 255, "Row-major pooled cell index, or -1 for all."),
            "export": ("BOOLEAN", {"default": False, "tooltip": "Write bounded local predicted-clean latents for VAE decoding and offline review."}),
            "checkpoint_label": ("STRING", {"default": "", "tooltip": "Experiment label for checkpoint and applied weight variants."}),
            "frozen_state": ("STRING", {"default": "", "tooltip": "Optional local response export ID. Exact sigma, conditioning and representable input are required."}),
            "downstream": ("BOOLEAN", {"default": False, "tooltip": "Measure pooled pre-gate attention differences at later blocks. Costs one matched baseline forward."}),
            "input_limit": number("FLOAT", "input_limit", 0.00001, 0.25, "Maximum realized input displacement RMS across the full latent.", step=0.00001),
            "calibration_max_change": number("FLOAT", "calibration_max_change", 0.01, 2.0, "Flag a calibrated derivative when the half-amplitude comparison exceeds this relative change.", step=0.01),
            "latent_cell": number("INT", "latent_cell", -1, 255, "Localize the latent direction to a row-major cell of the probe grid. -1 uses the full latent."),
            "feature_sites": ("STRING", {"default": "", "tooltip": "Optional comparison of up to four block:head pairs. Example 4:0,5:1."}),
            "feature_projection": choice("feature_projection", ("native", "response_subspace"), "Project the measured feature-induced clean displacement onto the measured latent-output basis."),
            "require_conditioning": ("BOOLEAN", {"default": False, "tooltip": "Require an external conditioning metric that does not regress against baseline."}),
            "require_fidelity": ("BOOLEAN", {"default": False, "tooltip": "Require an external fidelity metric that does not regress against baseline."}),
            "reference_min_sigma": number("FLOAT", "reference_min_sigma", -1, 1, "Reference eligibility floor. -1 inherits the ModeExplorer floor. On a native branch the default is 0.82.", step=0.000001),
            "reference_start_sigma": number("FLOAT", "reference_start_sigma", -1, 1.00001, "Match this observed actual sigma for the reference start. -1 uses the eligibility floor.", step=0.0000001),
            "probe_precision": choice("probe_precision", ("auto", "fixed"), "Auto chooses one reduced-precision measurement amplitude for the state within the input trust bound. Fixed keeps the requested displacement."),
            "scorer": ("MODEEXPLORER_LOCAL_SCORER", {"tooltip": "Optional local clean-latent scorer. Higher must mean better under its documented metric."}),
        }}

    def apply(self, model, enabled=True, **options):
        from comfy.patcher_extension import WrappersMP
        from .response import ResponseSettings

        samplers = model.get_wrappers(WrappersMP.SAMPLER_SAMPLE, KEY)
        if not enabled and not any(getattr(wrapper, "response", None) is not None for wrapper in samplers):
            return (model,)
        if any(getattr(wrapper, "guidance", None) is not None for wrapper in samplers):
            raise ValueError("Use separate MODEL branches for projection guidance and Response or Mechanistic.")
        if "feature_grid" in options:
            options["feature_grid"] = int(options["feature_grid"])
        config = ResponseSettings(**options) if enabled else None
        if has_spectrum(model.model_options, model.wrappers):
            raise RuntimeError("Apply the ModeExplorer Response node before Spectrum.")
        if enabled:
            block = BLOCK if config.mode in ("latent_probe", "latent_steer") else config.sites[0][0]
            ModeExplorer.verify_model(model, block)
            if config.feature_sites:
                blocks = model.get_model_object("diffusion_model").blocks
                for site_block, site_head in config.sites:
                    ModeExplorer.verify_model(model, site_block)
                    if site_head >= blocks[site_block].attn.heads:
                        raise ValueError(f"Head {site_head} is outside native block {site_block}.")
            model = normalize_spark_dispatch(model)
            verify_patch_graph(model.model_options, Settings(feature="native"), model.wrappers, model)
        rediverse = samplers[0].rediverse if samplers else None
        if not samplers:
            clone, = ModeExplorer().apply(model, feature="native", diagnostics=True)
            settings = Settings(feature="native", diagnostics=False)
        else:
            settings = samplers[0].settings
            if not enabled and settings.feature == "native" and rediverse is None and not (
                    settings.diagnostics or settings.initialization or settings.trajectory_label):
                clone = model.clone()
                _remove_modeexplorer_wrappers(clone)
                return (clone,)
            clone = model.clone()
        clone.remove_wrappers_with_key(WrappersMP.SAMPLER_SAMPLE, KEY)
        clone.add_wrapper_with_key(WrappersMP.SAMPLER_SAMPLE, KEY, SamplerWrapper(settings, config, rediverse=rediverse))
        return (clone,)



class ModeExplorerMechanistic:
    CATEGORY = ModeExplorer.CATEGORY
    RETURN_TYPES = ("MODEL",)
    FUNCTION = "apply"
    DESCRIPTION = "Measure signed or conditioning-dependent Krea 2 feature response at native image sites."

    @classmethod
    def INPUT_TYPES(cls):
        from .mechanism import COMPONENTS, FILTERS, MODES, MechanisticSettings

        common = ModeExplorerResponse.INPUT_TYPES()
        defaults = MechanisticSettings()

        def number(kind, name, lo, hi, **extra):
            return (kind, {"default": getattr(defaults, name), "min": lo, "max": hi, **extra})

        optional = {key: common["optional"][key] for key in (
            "clean_limit", "candidate_gain", "candidate_target_rms", "feature_block", "feature_grid",
            "feature_strength", "feature_references", "export", "checkpoint_label", "frozen_state",
            "require_conditioning", "require_fidelity", "reference_min_sigma", "reference_start_sigma", "scorer",
        )}
        return {"required": {
            "model": ("MODEL",), "enabled": ("BOOLEAN", {"default": True}),
            "experiment": (list(MODES), {"default": defaults.mode}),
            "blocks": ("STRING", {"default": defaults.blocks, "tooltip": "Comma-separated blocks or inclusive ranges."}),
            "sites": ("STRING", {"default": defaults.sites, "tooltip": "See the mechanistic research guide for exact native sites."}),
            "component": (list(COMPONENTS), {"default": defaults.component}),
            "band": (list(FILTERS), {"default": defaults.band}),
            "treatment": (["export_only", "minimum_change", "external"], {"default": "export_only"}),
            "evaluation": common["required"]["evaluation"],
            "states": ("INT", {"default": 1, "min": 1, "max": 3}),
            "min_sigma": ("FLOAT", {"default": .82, "min": 0., "max": 1., "step": .00001}),
            "max_sigma": ("FLOAT", {"default": 1., "min": 0., "max": 1., "step": .00001}),
            "auxiliary_budget": ("INT", {"default": 24, "min": 0, "max": 48}),
            "memory_mb": ("INT", {"default": 768, "min": 16, "max": 1024}),
            "capture_mib": number("INT", "capture_mib", 16, 8192, tooltip="Capture and spectral workspace limit for explicit CPU analysis."),
        }, "optional": {
            **optional,
            "alternate": ("CONDITIONING",),
            "chunk": number("INT", "chunk", 1, 64),
            "cell": number("INT", "cell", -1, 255),
            "low_cut": number("FLOAT", "low_cut", .0005, .3535, step=.0005, tooltip="Cycles per latent pixel."),
            "high_cut": number("FLOAT", "high_cut", .0005, .3535, step=.0005, tooltip="Cycles per latent pixel."),
            "transition": number("FLOAT", "transition", 0., .25, step=.001),
            "symmetry_limit": number("FLOAT", "symmetry_limit", 0., 1., step=.001),
            "amplitude_check": ("BOOLEAN", {"default": False}),
            "repeat_baseline": ("BOOLEAN", {"default": False}),
            "all_actual": common["optional"]["all_actual"],
            "match_cross_dtype": ("BOOLEAN", {"default": False, "tooltip": "Allow frozen replay across execution dtypes when the saved latent and conditioning values are exactly representable."}),
            "checkpoint_provenance": (["", "same_execution", "alternate_execution", "dequantized_approximation",
                                       "original_weights", "different_weights"], {"default": ""}),
            "trial": common["required"]["trial"],
            "analysis_device": (["cuda", "cpu"], {"default": defaults.analysis_device, "tooltip": "CUDA uses the inference GPU. CPU is an explicit diagnostic fallback."}),
            "capture_vram_mib": number("INT", "capture_vram_mib", 16, 32768, tooltip="CUDA capture and spectral workspace budget, separate from ordinary DiT memory."),
            "cuda_chunk": number("INT", "cuda_chunk", 1, 128, tooltip="Channels processed together per CUDA spectral batch."),
            "projection_study": (["off", "observe", "linear", "residual", "executed", "control", "activation_factorial"],
                                 {"default": defaults.projection_study, "tooltip": "Diagnose or apply an isolated displacement at the feature block's native projection."}),
            "projection_effect": (["even", "positive", "odd", "conditioning_interaction"], {"default": defaults.projection_effect}),
            "projection_replay_fraction": number("FLOAT", "projection_replay_fraction", 0., .1, step=.005),
            "projection_token_chunk": number("INT", "projection_token_chunk", 16, 512, step=16),
            "projection_cast_check": ("BOOLEAN", {"default": False, "tooltip": "Separately measure one output cast of the reconstructed affine map."}),
            "projection_symmetric_check": ("BOOLEAN", {"default": False, "tooltip": "Run two packed projection calls with exactly opposing representable image-token deltas."}),
            "projection_activation_check": ("BOOLEAN", {"default": False, "tooltip": "Isolate INT8 activation quantization, rotation rounding and epilogue after packed bitwise qualification."}),
            "projection_block": number("INT", "projection_block", -1, 63, tooltip="Activation factorial target. -1 uses the feature intervention block."),
            "projection_layers": ("STRING", {"default": "", "tooltip": "Frozen factorial only. Enter downstream or explicit names, e.g. b1.attn.wo,b1.mlp.down. Empty uses one projection."}),
            "factorial_feature_source": ("STRING", {"default": "", "tooltip": "Optional active trajectory state ID. Validate and reuse its exact evaluated feature settings."}),
        }}

    def apply(self, model, enabled=True, experiment="signed", treatment="export_only", repeat_baseline=False,
              all_actual=False, **options):
        from .mechanism import MechanisticSettings

        if not enabled:
            return ModeExplorerResponse().apply(model, enabled=False)
        spec_fields = MechanisticSettings.__dataclass_fields__.keys() - {"mode"}
        spec = MechanisticSettings(mode=experiment, **{key: options.pop(key) for key in spec_fields & options.keys()})
        for block in (*spec.block_ids, *((spec.projection_block,) if spec.projection_block >= 0 else ())):
            ModeExplorer.verify_model(model, block)
        if (spec.component == "observe" or spec.projection_study in ("observe", "activation_factorial")) and treatment != "export_only":
            raise ValueError("Select a component for active mechanistic steering.")
        return ModeExplorerResponse().apply(
            model, mode="feature_replay" if treatment == "export_only" else "feature_steer",
            selection=treatment, mechanistic=spec, all_actual=all_actual,
            calibration="repeat_and_half" if repeat_baseline else "off",
            **{"min_sigma": .82, "max_sigma": 1., "auxiliary_budget": 24, "memory_mb": 768, **options},
        )


class ModeExplorerProjectionGuidance:
    CATEGORY = ModeExplorer.CATEGORY
    RETURN_TYPES = ("MODEL",)
    FUNCTION = "apply"
    DESCRIPTION = "Experimental Krea 2 image-token perturbation at the native attention output projection."

    @classmethod
    def INPUT_TYPES(cls):
        from .projection_guidance import Guidance, MODES, SCHEDULES, SCOPES, UNITS

        def number(kind, name, minimum, maximum, step=1):
            options = {"default": getattr(Guidance, name), "min": minimum, "max": maximum, "step": step}
            if kind == "FLOAT":
                options["round"] = False
            return (kind, options)

        return {"required": {
            "model": ("MODEL",),
            "enabled": ("BOOLEAN", {"default": False}),
            "mode": (list(MODES), {"default": Guidance.mode}),
            "units": (list(UNITS), {"default": Guidance.units}),
            "amplitude": number("FLOAT", "amplitude", 0., 1., .000001),
            "block": number("INT", "block", 0, 63),
            "evaluations": ("INT", {"default": 2, "min": 0, "max": 64, "tooltip": "First N actual positive evaluations. 0 uses only the sigma window."}),
            "min_sigma": number("FLOAT", "min_sigma", 0., 1.00001, .00001),
            "max_sigma": number("FLOAT", "max_sigma", 0., 1.00001, .00001),
            "schedule": (list(SCHEDULES), {"default": Guidance.schedule}),
            "scope": (list(SCOPES), {"default": Guidance.scope}),
            "trial": number("INT", "trial", 0, 2**31 - 1),
            "max_absolute_rms": number("FLOAT", "max_absolute_rms", .000001, 1., .000001),
            "max_relative_rms": ("FLOAT", {"default": 0., "min": 0., "max": 1., "step": .000001, "round": False,
                                           "tooltip": "Optional additional limit relative to native projection RMS. 0 disables this limit."}),
            "export_clean": ("BOOLEAN", {"default": False, "tooltip": "Save clean predictions at selected evaluations for matched diagnostic comparisons. Adds device-to-host work."}),
        }}

    def apply(self, model, enabled=False, **options):
        from comfy.patcher_extension import WrappersMP

        from .projection_guidance import Guidance

        samplers = model.get_wrappers(WrappersMP.SAMPLER_SAMPLE, KEY)
        attached = any(getattr(wrapper, "guidance", None) is not None for wrapper in samplers)
        config = Guidance(**options) if enabled and options.get("amplitude", Guidance.amplitude) != 0 else None
        if config is None and not attached:
            return (model,)
        if config is not None:
            if any(getattr(wrapper, "rediverse", None) is not None for wrapper in samplers):
                raise ValueError("Use separate MODEL branches for projection guidance and ReDiverse.")
            if samplers and not attached:
                raise ValueError("Use a separate MODEL branch for projection guidance.")
            if has_spectrum(model.model_options, model.wrappers):
                raise ValueError("Apply ModeExplorer Projection Guidance before Spectrum.")
            ModeExplorer.verify_model(model, config.block)
            model = normalize_spark_dispatch(model)
            _, sol = verify_patch_graph(model.model_options, Settings(feature="native"), model.wrappers, model)
            if sol is not None:
                raise ValueError("Apply ModeExplorer Projection Guidance before Sol-Krea2.")
        clone = model.clone()
        if attached:
            _remove_modeexplorer_wrappers(clone)
        if config is not None:
            clone.add_wrapper_with_key(WrappersMP.SAMPLER_SAMPLE, KEY, SamplerWrapper(Settings(feature="native"), guidance=config))
            clone.add_wrapper_with_key(WrappersMP.DIFFUSION_MODEL, KEY, diffusion_wrapper)
            # Spectrum's verified ModeExplorer contract requires this marker.
            # Projection guidance installs no feature frame, so it is inert.
            clone.set_model_attn1_output_patch(attention_feature)
        return (clone,)


class ModeExplorerLoadResponse:
    CATEGORY = ModeExplorer.CATEGORY
    RETURN_TYPES = ("LATENT", "SIGMAS")
    RETURN_NAMES = ("predicted_clean", "matched_sigma_schedule")
    FUNCTION = "load"
    DESCRIPTION = "Load a private response export for ordinary VAE Decode and frozen-state replay."

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "export_id": ("STRING", {"default": ""}),
            "prediction": ("STRING", {"default": "baseline_clean", "tooltip": "Clean tensor name in the local export."}),
        }}

    def load(self, export_id, prediction):
        import torch
        from safetensors import safe_open
        from .response import MAX_FLOW_SIGMA
        from .response_runtime import read_export

        info, path = read_export(export_id)
        sigma = info.get("sigma")
        if type(sigma) not in (int, float) or not 0 < sigma <= MAX_FLOW_SIGMA:
            raise ValueError("The exported evaluation has no usable flow sigma.")
        with safe_open(path, framework="pt", device="cpu") as package:
            if not prediction.endswith("_clean") or prediction not in package.keys():
                raise ValueError("Choose an exported predicted-clean tensor.")
            latent = package.get_tensor(prediction)
        sigmas = torch.tensor([1.0, sigma, 0.0] if sigma < 1 else [sigma, 0.0])
        return ({"samples": latent}, sigmas)
