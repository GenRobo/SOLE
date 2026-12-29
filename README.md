# SOLE Searching: Simulated Foot Drops for Perceptive Humanoid Locomotion

[Paper](https://arxiv.org/abs/2612.01397) | [Website](https://genrobo.github.io/SOLE/)

<p align="center">
  <img src="docs/media/hardware.gif" width="720" alt="A Unitree G1 running SOLE walks up a running escalator, crosses stairs and equipment cases, and climbs a grass bank outdoors">
</p>

Perception for a legged robot usually gives the policy a height map and leaves the policy to discover, by trial and
error, which footholds will hold. SOLE predicts this in simulation before any policy is trained. We drop the robot's
foot across simulated terrain and fit a model that gives, at every point of a terrain, the probability that the foot
holds there: the foothold affordance. These labels train an encoder that maps onboard LiDAR and depth to terrain
heights and affordance, and they steer the policy toward safe footholds in reinforcement learning. Everything is
trained in simulation and runs zero-shot on a Unitree G1.

## How it works

<p align="center">
  <img src="docs/media/overview.png" width="100%" alt="The three stages of SOLE: foot drops and the label model, the SOLE encoder, and policy training on the frozen encoder">
</p>

1. **Foot drops and the label model.** We drop the G1's foot and ankle under a pushed load, at random positions, tilts
   and touchdown velocities on 21 terrain kinds, and record whether the foot holds. A small MLP fitted to 8 M drops
   gives the affordance label at any point of any terrain.
2. **The SOLE encoder.** A recurrent network turns the head LiDAR and depth camera into a map of terrain height, its
   uncertainty and the predicted affordance. It is trained on simulated scans and runs at 10 Hz on the robot.
3. **The policy.** The policy trains on the frozen encoder's maps with the first-order model-based RL of
   [SuperMimic](https://arxiv.org/abs/2610.28480). A touchdown on low affordance ends the episode, and a penalty pushes
   a standing foot toward higher affordance.

<p align="center">
  <img src="docs/media/foot_drops.gif" width="49%" alt="Foot drops on stepping stones, each marked as holding, tipping, slipping or falling">
  <img src="docs/media/encoder.gif" width="49%" alt="A G1 on stepping stones in simulation, with the SOLE encoder's map colored by predicted affordance and its depth and LiDAR inputs">
  <br>
  <sub>Left: foot drops, each holding, tipping, slipping or falling. Right: the encoder's map, colored by predicted
  affordance, with its depth and LiDAR inputs.</sub>
</p>

<p align="center">
  <img src="docs/media/dynamics_model.gif" width="32%" alt="A simulated G1 on stepping stones with ghosts of the dynamics model's predicted poses over the next 0.64 s">
  <img src="docs/media/termination.gif" width="32%" alt="A training episode that ends when a foot touches down where the affordance label is below 0.5">
  <img src="docs/media/potential_field.gif" width="32%" alt="Terrain colored by affordance label, with a standing foot pushed toward higher affordance">
  <br>
  <sub>Left to right: the dynamics model's predicted poses over the next 0.64 s, an episode that ends at a touchdown on
  low affordance, and the penalty moving a standing foot toward higher affordance.</sub>
</p>

## Videos

<p align="center">
  <img src="docs/media/sole_vs_heights.gif" width="49%" alt="SOLE and the heights-only policy side by side on slats at difficulty level 10, each over the map it reads">
  <img src="docs/media/simulation.gif" width="49%" alt="Many simulated G1 robots walking on the 34 benchmark terrain kinds">
  <br>
  <sub>Left: SOLE and the heights-only policy on slats at the highest difficulty level, each over the map it reads.
  Right: SOLE on the 34 benchmark terrain kinds.</sub>
</p>

<p align="center">
  <img src="docs/media/escalator.gif" width="49%" alt="The G1 walking onto and up a running escalator, next to the SOLE encoder's map">
  <img src="docs/media/course.gif" width="49%" alt="The G1 crossing a course of stairs, boxes, a platform and a ramp, with the SOLE encoder's map and its depth and LiDAR inputs">
  <br>
  <sub>The G1 with its onboard sensors only, next to the encoder's map. Left: up a running escalator. Right: across
  stairs, boxes, a platform and a ramp.</sub>
</p>

## Installation

Linux with an NVIDIA GPU and a CUDA 13 driver. The setup installs Isaac Lab 3 (without Isaac Sim), Newton and MuJoCo
Warp into `.venv` with [uv](https://docs.astral.sh/uv/), about 9 GB. The released models take 430 MB.

```sh
git clone https://github.com/GenRobo/SOLE.git && cd SOLE
bash scripts/setup/setup_env.sh    # Isaac Lab (fixed commit), patched MuJoCo Warp, SOLE
bash scripts/setup/get_assets.sh   # G1 description, LiDAR scan pattern, collision models
bash scripts/download_models.sh    # released models into data/models/
source .venv/bin/activate
```

| File in `data/models/` | Contents |
|---|---|
| `label_model.pt` | the label model |
| `encoder_sole.pt` | the SOLE encoder |
| `policy_sole.pt` | the SOLE policy of the paper |
| `policy_sole_g1.pt` | the policy on the G1, a short fine-tune of `policy_sole.pt` for a smoother gait |
| `bundle_sole_g1/` | `policy_sole_g1.pt` and its encoder, exported for the robot |
| `policy_heights_only.pt` | the heights-only policy, trained without affordance |
| `encoder_heights_only.pt` | the encoder of the heights-only policy |

## Watching a policy

```sh
python scripts/play.py data/models/policy_sole.pt   # then open http://localhost:8080
```

The viewer replays the policy on every terrain kind with the encoder's map, the policy's lookups and the dynamics
model's predictions. It needs about 20 GB of host memory, as does the benchmark.

## Benchmark

The benchmark runs a policy with the encoder on simulated sensors over 34 terrain kinds (21 seen in training, 13 held
out), at six difficulty levels and on two unseen terrain seeds, with nominal dynamics and under two sets of domain
randomization. A trial succeeds when the robot crosses its terrain along the commanded line without falling.

```sh
# a few minutes: 20 kinds, nominal dynamics
python scripts/evaluate.py data/models/policy_sole.pt --quick

# the full benchmark, then its success rates
bash scripts/benchmark.sh data/models/policy_sole.pt sole
python scripts/benchmark_table.py sole
```

The released policies give these success rates (%). Every policy starts from the same poses with the same randomized
dynamics, but a rerun still differs by about one point, up to two on `hard`, since the GPU physics is not
bit-reproducible.

| Policy | all | light | full | held | hard |
|---|---|---|---|---|---|
| `policy_sole.pt` | 95.6 | 94.5 | 93.2 | 93.5 | 76.3 |
| `policy_heights_only.pt` | 88.9 | 87.8 | 84.5 | 85.7 | 46.4 |

`all`: the 34 kinds, nominal dynamics. `light`, `full`: the same under domain randomization. `held`: the 13 held-out
kinds. `hard`: the top two levels of the 12 kinds where footholds matter most (stones, rocks, pallets, beams, slats,
climbs, hurdles).

## Training

Every script reads the released upstream models in `data/models/` and defaults to the settings of the released models,
except for the optimizer (below). To chain your own models, pass `--label_model` and `--encoder`.

```sh
# foot drops (seeds 1000-1007 train, 2000 validates), then the label model
for s in 1000 1001 1002 1003 1004 1005 1006 1007 2000; do
  python scripts/drop_feet.py --terrain_set realistic --seed $s \
    --out data/drops/realistic_s$s.npz
  python scripts/drop_feet.py --terrain_set complex_only --seed $s \
    --out data/drops/complex_s$s.npz
done
python scripts/train_label_model.py --out runs/label_model.pt

# the encoder: scans from one pose, then scans smeared by the robot's motion
# (the heights-only encoder: add --w_s 0)
python scripts/train_encoder.py --name sole_s1 --stage 1
python scripts/train_encoder.py --name sole --stage 2 --init runs/encoder/sole_s1/model.pt

# the policy: 26k iterations, about 7 h on one 96 GB GPU (RTX PRO 6000)
python scripts/train_policy.py --log_dir runs/sole
python scripts/train_policy.py --preset heights_only --log_dir runs/heights_only

# the G1 fine-tune
python scripts/train_policy.py --preset natural_gait --init runs/sole/ckpt_026000.pt \
  --log_dir runs/sole_g1

# or a smooth walk from scratch in one run: soft landings and a steady upper body
python scripts/train_policy.py --preset smooth --log_dir runs/smooth
```

The `smooth` preset lands about half as hard as `policy_sole_g1.pt` in simulation, at a similar success rate, but climbs
stairs with steps above about 21 cm less reliably. We have not run it on the robot yet.

Since the paper, we train the policy and the dynamics model with the Muon optimizer instead of Adam. The released models
were trained with Adam; pass `--adam` to train as in the paper.

Checkpoints hold the full training state, and `--resume` continues from any of them.

## Running on the G1

```sh
# the robot bundle: policy.onnx, perception.onnx and meta.json
python scripts/export_bundle.py data/models/policy_sole_g1.pt --out deploy/sole_g1

# the bundle in MuJoCo on the CPU, with the code the robot runs
python scripts/sim2sim.py deploy/sole_g1
```

The bundle needs no PyTorch on the robot. [onrobot/README.md](onrobot/README.md) covers the robot's setup (Orin NX,
MID-360 driver, D435, Unitree SDK), a check of the encoder on the robot's own sensors, and deployment.

## Repository layout

```text
sole/
  affordance/   foot-drop simulation and the label model
  encoder/      sensor simulation, the SOLE encoder, its training data, online use
  policy/       MDP, simulator wrapper, policy inputs, networks, replay buffer
  terrain/      the 34 terrain kinds, height queries, terrain sampler, crossability
  robot/        the G1: joints, gains, collision soles, kinematics
  deploy/       the runtime the robot uses, ONNX export, MuJoCo sim-to-sim
  viz/          the browser viewer's scene
scripts/        entry points for every stage, and setup
onrobot/        runs on the G1: sensor drivers, the control loop, recording
tests/          unit tests (python -m pytest)
tools/          packaging of the released models
```

## Citation

```bibtex
@article{sood2026sole,
  title   = {SOLE Searching: Simulated Foot Drops for Perceptive Humanoid Locomotion},
  author  = {Sood, Shivam and N, Viswesh and Sendhil Kumar, Somnath and Kwak, Sangkyung and
             Lew, Jeric and Deolasee, Srujan and Kim, JungEun and He, Chengyang and
             Huang, Jonathan and Sartoretti, Guillaume Adrien},
  journal = {arXiv preprint arXiv:2612.01397},
  year    = {2026}
}
```

## Acknowledgements

- The trainer follows [SuperMimic](https://arxiv.org/abs/2610.28480) and adapts code from Chong Zhang's
  [supermimic_vibed](https://github.com/zita-ch/supermimic_vibed) (MIT License, `third_party/supermimic_vibed_LICENSE`).
- Simulation runs on [Isaac Lab](https://github.com/isaac-sim/IsaacLab),
  [Newton](https://github.com/newton-physics/newton) and [MuJoCo Warp](https://github.com/google-deepmind/mujoco_warp),
  with the patches in `third_party/mujoco_warp`.
- The 13 held-out terrain kinds re-implement terrains of [AME-2](https://arxiv.org/abs/2601.08485) and
  [Watch Your Step](https://arxiv.org/abs/2610.29612).
- The MID-360 scan pattern is Livox's, from their
  [livox_laser_simulation](https://github.com/Livox-SDK/livox_laser_simulation) (MIT License); we took it from
  [Omni-Perception](https://github.com/aCodeDog/OmniPerception).

## License

The code and the released models are under the [MIT License](LICENSE). Code adapted from supermimic_vibed keeps its own
MIT notice (`third_party/supermimic_vibed_LICENSE`), and the MuJoCo Warp wheel and patches in `third_party/mujoco_warp`
keep MuJoCo Warp's Apache 2.0 license. The G1 description that `scripts/setup/get_assets.sh` downloads is Unitree's
(BSD-3-Clause).
