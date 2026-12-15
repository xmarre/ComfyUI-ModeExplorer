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
        observed.append((frame.sigma, bool(run.shadows), run.condition_identity))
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
        assert [x[1] for x in observed] == [False, True, False]
        assert observed[0][2] == observed[1][2] != observed[2][2]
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
