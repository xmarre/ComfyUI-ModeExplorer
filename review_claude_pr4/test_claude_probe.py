import logging
import pytest
import torch
from test_comfy_integration import draw, model, traces  # noqa: F401
import comfy.model_base
from test_scheduled_conditioning import timed_positive
from mode_explorer import runtime
from mode_explorer.nodes import ModeExplorer


def spy_dispatch(monkeypatch, run_conds):
    log = []
    original = runtime._diffusion

    def wrapped(executor, x, timesteps, context, mask, refs, options, run, **kw):
        if run is not None and run.phase == "sample" and run.scheduled_positive is not None:
            br = list(options.get("cond_or_uncond", ()))
            sig = options["sigmas"]
            ident = runtime.scheduled_condition_identity(run.scheduled_positive, float(sig[0]), sig.dtype)
            pos_uuids = [u for b, u in zip(br, options.get("uuids", ())) if b == 0]
            log.append((float(sig[0]), br, pos_uuids, ident, run.reference_calls))
        return original(executor, x, timesteps, context, mask, refs, options, run, **kw)

    monkeypatch.setattr(runtime, "_diffusion", wrapped)
    return log


@pytest.mark.parametrize("sampler", ["euler", "heun", "dpmpp_2m", "dpmpp_2s_ancestral"])
def test_native_choice_matches_identity(model, caplog, monkeypatch, sampler):
    positive, sigmas = timed_positive(model)
    log = spy_dispatch(monkeypatch, None)
    guided, = ModeExplorer().apply(model, adaptive=False, diagnostics=True, strength=.1,
                                   min_sigma=.5, reference_budget=4)
    caplog.set_level(logging.INFO, logger="ModeExplorer")
    out = draw(guided, sigmas=sigmas, positive=positive, cfg=2., split_cfg=True, sampler=sampler)
    trace = traces(caplog)[-1]
    assert torch.isfinite(out).all() and trace["completed"]
    for sigma, br, pos, ident, _ in log:
        if len(pos) == 1:
            assert pos[0] == ident, (sigma, pos, ident)
        elif len(pos) == 2:
            assert ident is None
    print(sampler, [(round(s, 4), br, ident is None) for s, br, _, ident, _ in log], trace["feature_attempts"],
          trace["feature_reference_dit_calls"], sorted(trace["reasons"]))


def test_endpoint_split_into_separate_native_forwards(model, caplog, monkeypatch):
    positive, sigmas = timed_positive(model)
    guided, = ModeExplorer().apply(model, adaptive=False, diagnostics=True, strength=.1,
                                   min_sigma=.5, reference_budget=4)
    caplog.set_level(logging.INFO, logger="ModeExplorer")
    kw = dict(sigmas=sigmas, positive=positive, cfg=2., split_cfg=True)
    draw(guided, **kw)
    batched = traces(caplog)[-1]
    monkeypatch.setattr(comfy.model_base.BaseModel, "memory_required", lambda self, *a, **k: 1e30)
    log = spy_dispatch(monkeypatch, None)
    out = draw(guided, **kw)
    split = traces(caplog)[-1]
    endpoint = [e for e in log if e[3] is None]
    print("endpoint forwards", [(e[1], e[2]) for e in endpoint])
    assert len(endpoint) >= 2 and all(e[1].count(0) <= 1 for e in endpoint)
    # no reference spent at endpoint forwards
    refs_at = [e[4] for e in log]
    assert torch.isfinite(out).all()
    for key in ("feature_attempts", "feature_reference_dit_calls"):
        assert split[key] == batched[key], (key, split[key], batched[key])
    assert "ambiguous_scheduled_conditioning" in split["reasons"]


def test_interrupted_reference_then_recovery(model, caplog, monkeypatch):
    positive, sigmas = timed_positive(model)
    guided, = ModeExplorer().apply(model, adaptive=False, strength=.1, min_sigma=.5, reference_budget=4)
    kw = dict(sigmas=sigmas, positive=positive, cfg=2., split_cfg=True)
    clean = draw(guided, **kw)
    original = runtime.shadow_forward
    calls = []

    def failing(executor, run, frame, *a, **k):
        calls.append(frame.sigma)
        if len(calls) == 3:  # first post-switch reference
            raise KeyboardInterrupt("simulated interruption")
        return original(executor, run, frame, *a, **k)

    monkeypatch.setattr(runtime, "shadow_forward", failing)
    with pytest.raises(KeyboardInterrupt):
        draw(guided, **kw)
    monkeypatch.setattr(runtime, "shadow_forward", original)
    assert torch.equal(draw(guided, **kw), clean)
