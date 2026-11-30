# Vendored libraries

## hj_reachability

- Upstream: https://github.com/StanfordASL/hj_reachability (MIT, (c) Ed Schmerling)
- Vendored from tag `v0.7.0`, commit `9aebaf9` ("Bump version to 0.7.0"), unmodified at import.
- Installed editable via `[tool.uv.sources]` in `pyproject.toml`, so `uv sync` gives every
  collaborator this exact copy, including any local changes committed here.

Record local modifications below (what and why), so they can be diffed against upstream:

- _none yet_

## grad_free_reach

- Upstream: https://github.com/TheZeyuanFeng/grad_free_reach (paper: Feng, Sahin, Thorup, Bansal, CoRL 2026)
- Vendored from commit `559cdf5` ("Update README.md"), with the local modifications below.
- Not a package: scripts run from `libraries/grad_free_reach/` (top-level `configs`, `reachability`, `utils`).
  Our system lives in `src/toy_example/grad_free/`; run it with `src/toy_example/scripts/train_grad_free.sh`.

Local modifications (all backward compatible: upstream systems give identical results):

- **State-dependent disturbance bounds.** `Dynamics.disturb_bounds(x) -> (lo, hi)` (default: the constant
  `d_min`/`d_max`) and the flag `state_dependent_disturbance`. Used by the disturbance probe (one shared
  `_probe_disturbance` in `training/functional.py` for double- and triple-sided probing) and by
  `utils.decode_actions(out, dyn, x)`; its callers in `training/strategy.py`, `data/anchor.py` and
  `eval/rollout.py` pass `x`. Why: our turn rate is the adversary within the RoVer-CoRe control bounds
  [lo(x), hi(x)], which depend on the state.
- **VQ disturbance label = endpoint** (`training/trainer.py`): with state-dependent bounds the teacher's
  disturbance is labeled +1 (upper end) / −1 (lower end) instead of its sign, which is the same at both ends
  of a box like [0.2, 0.8].
- **Dotted dynamics class** (`utils.make_dynamics`): `DYNAMICS.CLASS` may be `package.module.Class`, so the
  system can live outside the toolbox.
- **Value-slice aspect** (`reachability/plotting.py`, `vis_val_fn`): `plot_config()["aspect"]` (default
  `"equal"`) sets the world-frame axes aspect, so wide domains are not squeezed in the wandb figures.
