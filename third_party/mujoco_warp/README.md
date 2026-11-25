# mujoco_warp 3.15.0+pivotfloor.hfprism

MuJoCo Warp v3.15.0 with two patches. `scripts/setup/setup_env.sh` installs this wheel, and every released model was
trained and evaluated with it.

- `0001`: a floor on the pivots of the block Cholesky factorization, so a float32 Hessian that is not quite positive
  definite no longer turns the solve into NaN (upstream PR #1488, issue #1415). Nothing changes while the pivots stay
  positive. This is the only patch that acts in SOLE's simulation.
- `0002`: heightfield prisms collide in a frame centred on the other geom and reach a fixed depth
  (`MJW_HFIELD_PRISM_DEPTH`, default 0.2 m) below their lowest top vertex. It applies only to MuJoCo Warp's own
  heightfield contacts. SOLE takes its contacts from Newton and does not use them.

To install the wheel by hand (undo with `mujoco-warp==3.15.0`):

```sh
uv pip install --python .venv/bin/python --no-deps \
  third_party/mujoco_warp/mujoco_warp-3.15.0+pivotfloor.hfprism-py3-none-any.whl
```

To rebuild it (the patches set the version):

```sh
git clone https://github.com/google-deepmind/mujoco_warp && cd mujoco_warp
git checkout v3.15.0 && git am /path/to/000*.patch && uv build --wheel
```
