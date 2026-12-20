# Independent review probes: PR #4 (scheduled positive conditioning)

Pinned revision: ae041c83c646fd440a44cadd8d70bd5f13f6fe3e. Review artifacts only; not for merge.

Environment: Linux, Python 3.12, torch 2.8.0 (PyPI cu128 build, CPU execution),
ComfyUI c8abeb00ad2736b649ca2fceb8395e25072c7ea3, Scale-Locked 70511f69cda371d5ddb6ae6fbdf09c5a76eb2d47.

- `dtype_probe.py`: native `comfy.samplers.get_area_and_mult` against
  `scheduled_condition_identity` for 101 splits, float32/float64/float16/bfloat16,
  shared bound and ±4 representable neighbours. Result: 5656 points, 0 mismatches.
- `test_claude_probe.py`: native-selected UUID equals ModeExplorer identity for every
  single-positive forward (euler, heun, dpmpp_2m, dpmpp_2s_ancestral); endpoint split into
  separate native forwards spends no reference or proposal; interrupted reference forward
  followed by a bit-identical rerun. Result: 6 passed.

Commands (from the repository root):

    PYTHONPATH=<comfyui>:. python review_claude_pr4/dtype_probe.py
    PYTHONPATH=<comfyui>:.:tests python -m pytest -q -s review_claude_pr4/test_claude_probe.py
