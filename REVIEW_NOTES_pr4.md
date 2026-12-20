# Review record — PR #4 (scheduled seed-variance conditioning)

Mirror branch: review-qwen4-modeexplorer-pr4-c7e41a
Reviewed PR head: ae041c83c646fd440a44cadd8d70bd5f13f6fe3e (work/seed-variance-compat)
Base: 26291aeb57765ff181ccca5aa02ff17f3fed5161 (main)
Dependency: xmarre/ComfyUI-ScaleLockedResidualDiffusion PR #31 head 70511f69cda371d5ddb6ae6fbdf09c5a76eb2d47
CI pins: ComfyUI c8abeb00ad2736b649ca2fceb8395e25072c7ea3, torch 2.8.0+cpu, pytest 9.2.0

## Verified
- Native contract: get_area_and_mult active iff timestep_end <= t <= timestep_start (float32-cast bounds).
  scheduled_condition_identity matches for production float32 sigmas (527-point probe, 0 mismatches).
- Real CFGGuider probe: endpoint step branches=[1,0,0], x_rows=3, both positive uuids; non-endpoint
  branches=[1,0], x_rows=2, uuids[branches.index(0)]==active uuid. Matches _diffusion assumptions.
- New tests: 17/17 pass (incl. 2 scale_locked_seed_variance with SLRD overlay).
- Full cpu suite: 374 passed, 18 skipped, 1 failed — failure is pre-existing Windows-only
  safetensors reopen OSError, identical on base 26291ae; not PR-induced.
- Cross-repo: krea2_seed_variance.py exists only on SLRD PR #31 head, not SLRD main; CI pin matches.
  PR #31 only adds the node (import + registration); no existing-node behavior change.

## Findings
- No P0/P1 defects found. Interval recognition, identity matching, uuid dispatch, endpoint
  ambiguity, shadow continuation, initialization gate, and backward compatibility all hold.
- Theoretical (not production): non-float32 sigma dtypes diverge from native float32 comparison;
  production timestep is always float32.
- Unvalidated regimes: ReDiverse FT-only + scheduled conditioning; NAG + scheduled conditioning
  (no test covers the combination). ReDiverse steering + 2 positives raises (pre-existing constraint).

This file is a review checkpoint only; it does not modify the PR or its source branch.
