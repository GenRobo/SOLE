# Foot drops and the label model

The first step of SOLE: simulated foot drops label footholds, and a small network, the label model, learns the
foothold affordance A from them.

- `foot_drops.py` simulates the drops (`FootDropSim`). A virtual G1 leg (a load body, the ankle's pitch and roll
  joints with the robot's PD gains and limits, the robot's flat sole of seven capsules) falls onto the training terrain
  in 8192 parallel worlds. Each drop draws a foot position and yaw, a stance point 0.25-0.4 m behind it whose ground
  height is the reference `z_ref`, a touchdown velocity, sole tilt, friction, a load of 0.5-1.5 times the robot's weight
  and a sideways push. After 0.6 s the drop is labelled stable, slip, tip or unsupported.
- `label_model.py` holds `LabelModel`, an MLP with 29k parameters. Its inputs are a 7 x 4 grid of terrain heights
  under the sole (4 cm apart, relative to `z_ref`) and the six touchdown conditions; its output is the logit of
  P(stable). The same file has the helpers the policy, the encoder and the crossable-tile filter call
  (`load_label_model`, `patch_features`, `nominal_affordance`).

## Reproducing the released label model

`data/models/label_model.pt` is fitted to 8 M drops on the 21
training terrain kinds: the `realistic` set (12 kinds on 10 x 26 tiles) and the `complex_only` set (9 kinds on
10 x 19 tiles), terrain seeds 1000-1007, 500k drops per set and seed. Seed 2000 gives the 1 M validation drops.

```bash
# the virtual leg, once: data/g1_leg_usd_capsules7
.venv/bin/python scripts/setup/make_leg_usd.py
# 18 drop files of 500k drops, about a minute each on one GPU
for s in 1000 1001 1002 1003 1004 1005 1006 1007 2000; do
  .venv/bin/python scripts/drop_feet.py --terrain_set realistic --seed $s --out data/drops/realistic_s$s.npz
  .venv/bin/python scripts/drop_feet.py --terrain_set complex_only --seed $s --out data/drops/complex_s$s.npz
done
# 30 epochs, batch 8192, Adam at 1e-3 with a cosine schedule
.venv/bin/python scripts/train_label_model.py --out runs/label_model.pt
```

The defaults of both scripts are the released settings. The positive label is "stable". Friction is marginal: it is
not observable on the robot, so the model is trained with its friction input held at 0.6. Every training patch is
shifted by a stance-ground error drawn from U(-5, 5) cm (`--zref_jitter 0.05`): at run time `z_ref` is the pelvis
height minus a nominal 0.75 m, and a few centimetres of pelvis error would otherwise turn a step down into a hole.
Patch heights are clipped at +-0.5 m. The released model reaches a validation AUROC of 0.985.

A fresh run gives drops of the same kinds, not copies of the released files. The released files come from an earlier
version of the terrain generator, so their tiles differ in detail (on the complex kinds, 71 % of the released drops are
stable against 74 % in a fresh run), and they store patch heights clipped at +-0.5 m where this code stores up to
+-1 m (the label model clips at 0.5 m either way). On the GPU the simulator is not bit-reproducible: two runs with the
same seed agree on 99 % of the labels.

The drop files also train the encoder: `scripts/train_encoder.py` renders sensor scans at the stored drop sites over
the terrain saved next to each file (`.hm.pt`).
