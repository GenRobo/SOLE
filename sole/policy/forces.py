"""How hard each foot lands (``--w_foot_force``): measured in the simulator, estimated in imagination.

The dynamics model predicts where the body goes, not the forces under the feet, so imagination cannot tell a soft landing
from a hard one. ``FootForces`` records what the simulator's contact solver applied: the largest net force on each foot over
the physics substeps of a control step (net: a foot that sinks a little into a heightfield also meets the sides of its
triangles, whose forces cancel; their sizes added up reach a hundred times the robot's weight). ``ForceEstimator`` learns
it from the dynamics model's own inputs and the motion of the step (a body that decelerates sharply is being pushed), and
in imagination it reads the predicted motion, so the policy receives the gradient of a landing's force with respect to its
actions. Forces are in units of the robot's weight."""

from __future__ import annotations

import torch
import torch.nn as nn
import warp as wp

from sole.policy.networks import WM_OUT, mlp, run_mlp

FOOT_BODIES = ("left_ankle_roll_link", "right_ankle_roll_link")
NUM_FEET = len(FOOT_BODIES)
WEIGHT = 9.81 * 33.3  # [N] the G1's
FORCE_FREE = 1.2  # robot weights on one foot that cost nothing: standing on it takes 1
FORCE_MAX = 10.0  # the estimator's targets stop here: a fall's impact is not a landing


@wp.kernel
def _clear(now: wp.array2d(dtype=wp.vec3)):
    w, f = wp.tid()
    now[w, f] = wp.vec3(0.0, 0.0, 0.0)


@wp.kernel
def _add(
    count: wp.array(dtype=wp.int32),
    geom: wp.array(dtype=wp.vec2i),
    world: wp.array(dtype=wp.int32),
    frame: wp.array(dtype=wp.mat33),
    dim: wp.array(dtype=wp.int32),
    row: wp.array2d(dtype=wp.int32),
    force: wp.array2d(dtype=wp.float32),
    foot: wp.array(dtype=wp.int32),
    now: wp.array2d(dtype=wp.vec3),
):
    c = wp.tid()
    if c >= count[0]:
        return
    if row[c, 0] < 0 or geom[c][0] < 0 or geom[c][1] < 0:
        return
    f0, f1 = foot[geom[c][0]], foot[geom[c][1]]
    if f0 < 0 and f1 < 0:
        return
    w = world[c]
    total = wp.vec3(0.0, 0.0, 0.0)
    for j in range(wp.min(dim[c], 3)):  # the normal and the two friction directions (elliptic cone: a row each)
        r = row[c, j]
        if r >= 0 and r < force.shape[1]:
            total += force[w, r] * wp.vec3(frame[c][j, 0], frame[c][j, 1], frame[c][j, 2])
    if f1 >= 0:  # the contact's frame points from the first shape to the second, and so does its force
        wp.atomic_add(now, w, f1, total)
    if f0 >= 0:
        wp.atomic_add(now, w, f0, -total)


@wp.kernel
def _peak(now: wp.array2d(dtype=wp.vec3), peak: wp.array2d(dtype=wp.float32)):
    w, f = wp.tid()
    peak[w, f] = wp.max(peak[w, f], wp.length(now[w, f]))


class FootForces:
    """Each foot's largest net contact force over the substeps since ``clear``, read from the solver after every
    substep (inside the simulator's CUDA graph: make this before the first step)."""

    def __init__(self, manager, N: int, device: str):
        solver, model = manager._solver, manager.get_model()
        d = solver.mjw_data
        assert int(solver.mjw_model.opt.cone) == 1, "FootForces reads the elliptic cone's rows"
        # every collision shape of MuJoCo-Warp's: whose foot it is on, if any (each world has the same)
        shapes, body = solver.mjc_geom_to_newton_shape.numpy()[0], model.shape_body.numpy()
        links = [model.body_label[body[i]].split("/")[-1] if i >= 0 and body[i] >= 0 else "" for i in shapes]
        foot = [FOOT_BODIES.index(n) if n in FOOT_BODIES else -1 for n in links]
        assert set(range(NUM_FEET)) <= set(foot), f"no shapes on some of {FOOT_BODIES}: {sorted(set(links))}"
        self.foot = wp.array(foot, dtype=wp.int32, device=device)
        self.now = wp.zeros((N, NUM_FEET), dtype=wp.vec3, device=device)
        self.peak = wp.zeros((N, NUM_FEET), dtype=wp.float32, device=device)
        self.peak_t = wp.to_torch(self.peak)
        step = solver.step

        def step_and_read(*a, **kw):
            step(*a, **kw)
            c = d.contact
            wp.launch(_clear, self.now.shape, outputs=[self.now], device=device)
            wp.launch(
                _add,
                c.geom.shape[0],
                inputs=[d.nacon, c.geom, c.worldid, c.frame, c.dim, c.efc_address, d.efc.force, self.foot],
                outputs=[self.now],
                device=device,
            )
            wp.launch(_peak, self.now.shape, inputs=[self.now], outputs=[self.peak], device=device)

        solver.step = step_and_read
        manager._invalidate_graph()

    def clear(self):
        self.peak_t.zero_()

    def read(self) -> torch.Tensor:
        """(N, NUM_FEET) in robot weights."""
        return self.peak_t / WEIGHT


class ForceEstimator(nn.Module):
    """Each foot's peak force over a step [robot weights] from the dynamics model's inputs ``x`` and the state's
    ``increments`` over it, both in that model's scales."""

    def __init__(self, in_dim: int, hidden=(512, 512)):
        super().__init__()
        self.net = mlp(in_dim + WM_OUT, list(hidden), NUM_FEET, act=nn.SiLU, layer_norm=True)

    def forward(self, wm, x, increments):
        f = run_mlp(self.net, torch.cat((wm.in_norm(x), wm.out_norm(increments)), -1))
        return nn.functional.softplus(f.float())

    @staticmethod
    def loss(f, true, mask) -> tuple[torch.Tensor, torch.Tensor]:
        """(the loss, (3,) its curves: the RMS error; the share of the variance explained; the mean error where a foot
        carries over FORCE_FREE, all in robot weights). ``true`` (B, NUM_FEET), ``mask`` (B,)."""
        true = true.clamp(max=FORCE_MAX)
        w = mask[:, None].expand_as(true)
        n = w.sum().clamp(min=1)
        loss = (nn.functional.smooth_l1_loss(f, true, beta=0.5, reduction="none") * w).sum() / n
        with torch.no_grad():
            e2 = ((f - true) ** 2 * w).sum() / n
            mean = (true * w).sum() / n
            var = ((true - mean) ** 2 * w).sum() / n
            hard = w * (true > FORCE_FREE)
            bias = ((f - true) * hard).sum() / hard.sum().clamp(min=1)
            curves = torch.stack((e2.sqrt(), 1 - e2 / var.clamp(min=1e-6), bias))
        return loss, curves


class LandingStats:
    """How hard and how smoothly robots walk, over groups of ``per`` robots: every landing's peak force (over LAND_STEPS
    steps from the touchdown; histogrammed) and the joints' mean squared acceleration."""

    LAND_STEPS, BINS, TOP = 5, 400, 10.0  # 0.1 s; 0.025 robot weights a bin

    def __init__(self, N: int, per: int, device: str):
        self.per, self.left = per, torch.zeros(N, NUM_FEET, dtype=torch.long, device=device)
        self.peak = torch.zeros(N, NUM_FEET, device=device)
        self.hist = torch.zeros(N // per, self.BINS, device=device)
        self.acc, self.steps = torch.zeros(N, device=device), torch.zeros(N, device=device)

    def add(self, force, touchdown, qdd, live):
        """One step: forces (N, NUM_FEET), touchdowns, joint accelerations (N, 29), who still counts (N,)."""
        self.left = torch.where(touchdown, self.LAND_STEPS, self.left)
        self.peak = torch.where(touchdown, force, torch.maximum(self.peak, force * (self.left > 0)))
        done = (self.left == 1) & live[:, None]
        group = torch.arange(len(force), device=force.device)[:, None].div(self.per, rounding_mode="floor")
        cell = (self.peak / self.TOP * self.BINS).long().clamp(0, self.BINS - 1)
        self.hist.view(-1).index_add_(0, (group * self.BINS + cell).view(-1), done.float().view(-1))
        self.left = (self.left - 1).clamp(min=0)
        self.acc += (qdd**2).mean(-1) * live
        self.steps += live

    def summary(self, group: int) -> dict:
        h = self.hist[group]
        c, sl = h.cumsum(0) / h.sum().clamp(min=1), slice(group * self.per, (group + 1) * self.per)
        at = lambda q: float((c < q).sum() + 0.5) * self.TOP / self.BINS  # noqa: E731
        rms = (self.acc[sl].sum() / self.steps[sl].sum().clamp(min=1)).sqrt()
        return {"landings": float(h.sum()), "force_p50": at(0.5), "force_p95": at(0.95), "qdd_rms": float(rms)}


def landing_cost(f: torch.Tensor) -> torch.Tensor:
    """(...,) the cost of the feet's forces ``f`` (..., NUM_FEET) [robot weights]: nothing up to FORCE_FREE, then e^2 /
    (1 + e) of the excess e: gentle at first, in proportion for a hard landing, and never flat."""
    e = torch.relu(f - FORCE_FREE)
    return (e * e / (1 + e)).sum(-1)


class SwayStats:
    """How much the upper body sways, over groups of ``per`` robots (evaluate.py --gait_stats): the torso's roll and pitch on
    the pelvis (the waist's share of the sway: each robot's standard deviation over its walk, then the mean) [deg], the
    torso's roll and pitch rate in its own frame (the whole sway, pelvis included: RMS) [rad/s], and the waist's and the
    arms' joints away from the default pose (mean |q - q0| per joint) [deg]."""

    def __init__(self, N: int, per: int, device, waist_idx: torch.Tensor, arm_idx: torch.Tensor, q0: torch.Tensor):
        self.per, self.waist_idx, self.arm_idx, self.q0 = per, waist_idx, arm_idx, q0
        self.sums = torch.zeros(N, 9, device=device)  # n, roll, roll^2, pitch, pitch^2, n_rate, rate^2, waist, arm
        self.R_prev = None

    def add(self, R_pelvis: torch.Tensor, R_torso: torch.Tensor, q: torch.Tensor, live: torch.Tensor, dt: float):
        """One step: the pelvis' and the torso's world rotations (N, 3, 3), the joints (N, 29), who still counts (N,)."""
        Rr = R_pelvis.transpose(-1, -2) @ R_torso
        roll, pitch = torch.atan2(Rr[:, 2, 1], Rr[:, 2, 2]), torch.asin((-Rr[:, 2, 0]).clamp(-1.0, 1.0))
        w = live.float()
        dev = (q - self.q0).abs()
        waist = dev[:, self.waist_idx].mean(-1) if len(self.waist_idx) else torch.zeros_like(w)
        arm = dev[:, self.arm_idx].mean(-1) if len(self.arm_idx) else torch.zeros_like(w)
        rate2, wr = torch.zeros_like(w), torch.zeros_like(w)
        if self.R_prev is not None:  # the step's rotation in the torso's frame, its skew part over dt
            dR = self.R_prev.transpose(-1, -2) @ R_torso
            wx, wy = (dR[:, 2, 1] - dR[:, 1, 2]) / (2 * dt), (dR[:, 0, 2] - dR[:, 2, 0]) / (2 * dt)
            rate2, wr = wx**2 + wy**2, w
        self.R_prev = R_torso.clone()
        self.sums += torch.stack(
            (w, roll * w, roll**2 * w, pitch * w, pitch**2 * w, wr, rate2 * wr, waist * w, arm * w), -1
        )

    def summary(self, group: int) -> dict:
        s = self.sums[group * self.per : (group + 1) * self.per]
        n = s[:, 0].clamp(min=1)
        std = lambda a, b: (s[:, b] / n - (s[:, a] / n) ** 2).clamp(min=0).sqrt()  # noqa: E731
        ok = s[:, 0] >= 10  # robots that walked at least 10 steps
        m = lambda x: float(torch.rad2deg(x[ok]).mean()) if ok.any() else float("nan")  # noqa: E731
        return {
            "torso_roll_std": m(std(1, 2)),
            "torso_pitch_std": m(std(3, 4)),
            "torso_rate_rms": float((s[:, 6].sum() / s[:, 5].sum().clamp(min=1)).sqrt()),
            "waist_dev": float(torch.rad2deg(s[:, 7].sum() / s[:, 0].sum().clamp(min=1))),
            "arm_dev": float(torch.rad2deg(s[:, 8].sum() / s[:, 0].sum().clamp(min=1))),
        }
