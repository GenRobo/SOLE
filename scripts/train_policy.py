"""Train a SOLE locomotion policy for the Unitree G1 (paper Sec. 3.3).

The policy walks over stairs, gaps, stepping stones and the other training terrains from the frozen SOLE encoder's map.
It trains with first-order model-based RL as in SuperMimic (Algorithm A.1 of arXiv 2610.28480), one iteration being:

    collect    the simulator (Isaac Lab on Newton) steps the robots with the deterministic policy plus action noise;
               the encoder scans every 0.1 s and the policy reads its map, aged by the scan's latency
    dynamics   the world model is fitted on 8-step windows of the replay buffer
    policy     returns are backpropagated through 32-step (0.64 s) imagined rollouts of the frozen world model, with the
               terrain queried at the imagined poses and a critic beyond the horizon; the query head learns where to
               look from the same returns and from the touchdowns that followed in the replay buffer

The affordance labels shape training twice: an episode ends at a touchdown whose label is below 0.5 (the threshold
rises from 0.2 early in training), and every standing foot pays for low-affordance ground.

Configurations (--preset):
    sole            the paper's policy (default)
    heights_only    the baseline: the heights-only encoder, no touchdown patch, no affordance anywhere in training
    natural_gait    the fine-tune that runs on the G1: from a SOLE checkpoint (--init), with smoothness and upper-body
                    terms and mirrored imagination starts
    smooth          a smooth walk from scratch in one run: soft landings and a steady upper body

Since the paper, Muon trains the hidden matrices of the policy and the dynamics model; --adam trains everything with Adam,
as the paper's runs did.

Examples:
    python scripts/train_policy.py --log_dir runs/sole
    python scripts/train_policy.py --preset heights_only --log_dir runs/heights_only
    python scripts/train_policy.py --preset natural_gait --init runs/sole/ckpt_026000.pt --log_dir runs/sole_g1
    python scripts/train_policy.py --preset smooth --log_dir runs/smooth
"""

from __future__ import annotations

import gc
import hashlib
import json
import math
import os
import socket
import subprocess
import sys
import time

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

from isaaclab.app import launch_simulation

from sole.policy.config import parse_args

args = parse_args(description=__doc__)

import torch
import torch.nn as nn

import sole.policy.inputs as inputs
import sole.policy.mirror as mirror
import sole.policy.networks as networks
import sole.policy.replay as replay
import sole.policy.task as task
from sole.affordance.label_model import NOMINAL_PELVIS, load_label_model
from sole.encoder.online import OnlinePerception, PerceivedMap
from sole.policy.forces import NUM_FEET, ForceEstimator, landing_cost
from sole.policy.mdp import (
    CONTROL_DT,
    CRITIC_DIM,
    INV_DIM,
    PROPRIO_DIM,
    S2R_WM_EXTRA,
    WM_TERRAIN_DIM,
    XI2_DIM,
    XI_DIM,
    LocoMDP,
    critic_features,
    head_grid,
    heading,
    normalize_xi,
    normalize_xi2,
    unflatten_state,
)
from sole.policy.muon import Muon, hidden_matrices, muon_step
from sole.policy.networks import Critic, Policy, QueryHead, WorldModel
from sole.policy.replay import ReplayBuffer
from sole.policy.sim import LocoSim, make_sim
from sole.robot.kinematics import G1Kinematics
from sole.terrain.terrain import TILE_LOG, kind_tile_map, log_tiles
from sole.utils.rng import rng_state, set_rng_state
from sole.utils.rotations import quat_to_mat

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
torch.manual_seed(args.seed)
networks.AMP_DTYPE = torch.bfloat16 if args.amp == "bf16" else None
dev = args.device or "cuda:0"
os.makedirs(args.log_dir, exist_ok=True)
assert not (args.resume and args.init), "--resume continues a run, --init starts a new one from it: pick one"
SRC = args.resume or args.init
ck = torch.load(SRC, map_location=dev) if SRC else None
if args.resume and args.muon != ck["args"].get("muon", False):  # runs before Muon trained with Adam
    args.muon = not args.muon
    print(f"--resume: the run trains with {'Muon' if args.muon else 'Adam'}, and goes on with it", flush=True)
with open(os.path.join(args.log_dir, "args.json"), "w") as f:
    json.dump(vars(args), f, indent=2)

K = args.k_queries
N_SUP = 4  # lookups that regress footholds: (next, next-next) touchdown x (left, right) foot
Hh, HZ = args.hist, args.horizon
TERM_UNSAFE = args.term_unsafe > 0
# --unsafe_imag_only: the touchdown rule ends imagined rollouts only; the simulator ends episodes on falls alone
UNSAFE_IMAG = args.unsafe_imag_only
assert not UNSAFE_IMAG or TERM_UNSAFE, "--unsafe_imag_only moves --term_unsafe's rule into imagination: set it"


def ramp_at(it: int, ramp: str) -> float:
    """The share of its weight a term has at iteration ``it``: 0 until A, then linearly to 1 at B (``ramp`` "A,B")."""
    lo, hi = (int(v) for v in ramp.split(","))
    return min(max(it - lo, 0) / max(hi - lo, 1), 1.0)


LEAD = args.w_lead_sym != 0
GOAL_DIM = inputs.goal_dim(K, sigma=args.q_sigma, patch=args.q_patch)
WM_IN = INV_DIM + 29 + XI_DIM + S2R_WM_EXTRA + WM_TERRAIN_DIM
HEAD_GRID = head_grid(vars(args))  # the query head's coarse map points (17 x 11)
CRITIC_IN = CRITIC_DIM + XI2_DIM
GRAD_SIGMAS = [float(w) for w in args.q_grad_blur.split(",")]
SIG_SCALE = (0.7, 1.5)  # per-episode scale of the sigma input: a miscalibrated sigma on the robot stays in range
SETTLE_STEPS = 20  # control steps the robots settle after spawning together, acted but not stored
Q_PRE_MAX = 1.5  # lookups past tanh(1.5) of the query box pay a penalty: a saturated lookup gets no gradient

# ------------------------------------------------------------------------------------------- networks, optimizers
# created in this order: their initialization draws from the seeded generator
kin = G1Kinematics(dev)
wm = WorldModel(WM_IN).to(dev)
pi = Policy(PROPRIO_DIM, GOAL_DIM, hist=Hh, dec_hidden=[int(x) for x in args.dec_hidden.split(",")]).to(dev)
critic = Critic(CRITIC_IN).to(dev)
qhead = QueryHead(PROPRIO_DIM, Hh, K, map_dim=HEAD_GRID.shape[0], x_range=(-args.q_back, 1.2), extra=1).to(dev)
MUON_WM = hidden_matrices(wm.net) if args.muon else []
MUON_PI = hidden_matrices(pi.enc, pi.dec) if args.muon else []
_mu = {id(p) for p in MUON_WM + MUON_PI}  # Adam trains the rest
opt_wm = torch.optim.Adam([p for p in wm.parameters() if id(p) not in _mu], lr=args.lr)
opt_pi = torch.optim.Adam([p for p in pi.parameters() if id(p) not in _mu], lr=args.lr, betas=(0.9, 0.95))
opt_wm_mu = Muon(MUON_WM, lr=args.lr) if args.muon else None
opt_pi_mu = Muon(MUON_PI, lr=args.lr) if args.muon else None
MUONS = {"opt_wm_mu": opt_wm_mu, "opt_pi_mu": opt_pi_mu} if args.muon else {}
opt_v = torch.optim.Adam(critic.parameters(), lr=args.lr)
opt_q = torch.optim.Adam(qhead.parameters(), lr=args.q_lr, betas=(0.9, 0.95))
NETS = {
    "wm": (wm, opt_wm, "opt_wm"),
    "pi": (pi, opt_pi, "opt_pi"),
    "critic": (critic, opt_v, "opt_v"),
    "qhead": (qhead, opt_q, "opt_q"),
}
FORCE = args.w_foot_force != 0  # the feet's peak forces, estimated from the motion
if FORCE:
    ff = ForceEstimator(WM_IN).to(dev)
    opt_ff = torch.optim.Adam(ff.parameters(), lr=5e-4)  # its own rate, never decayed: it follows the policy's gait
    NETS["ff"] = (ff, opt_ff, "opt_ff")
FORCE_W = torch.zeros((), device=dev)  # its weight now (a tensor: the learner's graphs read it)

start_it, wall_offset, sim_steps = 0, 0.0, 0
if SRC:
    # a run started from one that trained with the other optimizer takes its networks, not these optimizers' states
    same_opt = args.muon == ck["args"].get("muon", False)
    for name, (net, opt, opt_key) in NETS.items():
        if name == "ff" and args.init and name not in ck:  # from a run without the estimator: it starts afresh
            continue
        net.load_state_dict(ck[name])
        if same_opt or name not in ("wm", "pi"):
            opt.load_state_dict(ck[opt_key])
    if same_opt:
        for opt_key, opt in MUONS.items():
            opt.load_state_dict(ck[opt_key])
    else:
        print(
            f"{SRC} trained with the other optimizer (--muon, --adam): the policy's and the dynamics model's start afresh"
        )
    if args.resume:
        start_it, wall_offset, sim_steps = ck["iteration"], ck["wall_time"], ck["sim_steps"]
# a fine-tune (and a resumed one) starts without the world-model-only phase
WM_ONLY = 0 if args.init or (args.resume and ck["args"].get("init")) else args.wm_only_iters
if args.resume and "rng" in ck:  # the replay buffer, the simulator's and the encoder's streams start anew
    set_rng_state(ck["rng"])


def _sha256(path: str) -> str:
    if not path or not os.path.exists(path):
        return ""
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def _git(*a: str) -> str:
    r = subprocess.run(["git", "-C", REPO, *a], capture_output=True, text=True)
    return r.stdout.strip() if r.returncode == 0 else ""


# what each checkpoint was trained from: the code and the model files it read
PROVENANCE = {
    "commit": _git("rev-parse", "HEAD"),
    "dirty": bool(_git("status", "--porcelain", "--untracked-files=no")),
    "host": socket.gethostname(),
    "perception_model": args.perception_model,
    "perception_sha256": _sha256(args.perception_model),
    "stability": args.stability,
    "stability_sha256": _sha256(args.stability),
}

# floor of the world-model loss's per-channel scale: position, rotation, velocity, angular velocity, joints, joint rates
ERR_FLOOR = torch.cat(
    (
        torch.full((3,), 3e-3),
        torch.full((3,), 5e-3),
        torch.full((3,), 2e-2),
        torch.full((3,), 5e-2),
        torch.full((29,), 3e-3),
        torch.full((29,), 5e-2),
    )
).to(dev)
_WM_SPLIT = (3, 3, 3, 3, 29, 29)
WM_PARTS = ("pos", "rot", "vel", "angvel", "q", "qd")
mdp: LocoMDP = None  # set once the simulator (and its terrain) exists
perc: OnlinePerception = None
MWORLD = None  # --mirror_starts: the mirrored world's terrain lookups


# ----------------------------------------------------------------------------------------- inputs and imagination
def wm_inputs(S, g, a, xi_n, extra):
    return inputs.wm_inputs(mdp, S, g, a, xi_n, extra)


def critic_in(S, g, cmd, xi_n, xi2_n):
    return torch.cat((critic_features(mdp, S, g, cmd, xi_n), xi2_n), -1)


def policy_goal(S, cmd, o_hist, grad_queries: bool, pm, age):
    """The goal vector and the lookups. ``pm``: (mu, S, xy, psi, zr, sig) of a batch of encoder maps
    (sole.encoder.online.PerceivedMap), optionally followed by its heights blurred at 5 cm and at GRAD_SIGMAS
    (start_maps), which imagination shares across its steps."""
    pmap = PerceivedMap(*pm[:6])
    blurs = None
    if len(pm) > 6:
        blurs = [PerceivedMap(pm[6], *pm[1:6])] + [PerceivedMap(mu, *pm[1:6]) for mu in pm[7 : 7 + len(GRAD_SIGMAS)]]
    return inputs.policy_goal(
        mdp,
        S,
        cmd,
        o_hist,
        qhead,
        pmap,
        age,
        grad_queries=grad_queries,
        grad_sigmas=GRAD_SIGMAS,
        pmap_blurs=blurs,
        patch=args.q_patch,
    )


def believed_maps(pm, S, b):
    """The maps ``pm`` shifted so that lookups made from the pose ``S`` land where lookups made from the believed position
    ``b`` (B, 3) would: the robot reads each map from where it was at the scan and does not know how far it has moved
    since (sole.encoder.online.OnlinePerception)."""
    p = S[0]
    return (pm[0], pm[1], pm[2] + (p[:, :2] - b[:, :2]), pm[3], pm[4] + (p[:, 2] - b[:, 2]), *pm[5:])


def start_maps(s: dict, blurs: bool = True):
    """The encoder maps the replay starts ``s`` acted on, with their blurs made once (``blurs``): blurring inside every
    imagined step would keep a copy per step for the backward pass. The query head's update reads only the maps."""
    m = perc.gather(s["map_slot"].long(), s["env"], s["map_pose"])
    sig = None if m.sig is None else m.sig * s["sig_scale"][:, None, None]  # the scale of the episode it acted in
    return (m.mu, m.S, m.xy, m.psi, m.zr, sig, *((m.blurred(sg).mu for sg in (0.05, *GRAD_SIGMAS)) if blurs else ()))


def start_ok(s: dict) -> torch.Tensor:
    """(B,) 1 for replay starts whose stored map is still the one they acted on. A later scan can overwrite a start's
    map slot; such a start would see another episode's map and is weighted out."""
    return perc.gather_valid(s["map_slot"], s["env"], s["map_gen"]).float()


def obs_history(h):
    with torch.no_grad():
        return mdp.add_noise(mdp.proprio(unflatten_state(h["s"]), h["a_prev"], h["xi"]))


def _wm_rollout(s, a, xi, a_prev, a_prev2, xi2, push):
    S = unflatten_state(s[:, 0])
    preds = []
    for j in range(args.wm_window):
        g = mdp.geometry(S)
        ex = inputs.s2r_extra(S, a_prev[:, j], a_prev2[:, j], normalize_xi2(xi2[:, j]), push[:, j])
        S = wm.step(S, wm_inputs(S, g, a[:, j], normalize_xi(xi[:, j]), ex))
        preds.append(S)
    return tuple(torch.stack([P[i] for P in preds], 1) for i in range(6))


def _wm_err(S_hat, s1, mask):
    std = torch.maximum(wm.err_std(), ERR_FLOOR)
    err = wm.state_error(S_hat, unflatten_state(s1))
    e = (err / std) ** 2
    m = mask.unsqueeze(-1)
    n = mask.sum().clamp(min=1)
    # per part: the normalized squared error (as in the loss) and the RMS error in m, rad, m/s, rad/s
    parts = torch.stack(
        [(ep.mean(-1) * mask).sum() / n for ep in e.split(_WM_SPLIT, -1)]
        + [((ea**2).mean(-1) * mask).sum().div(n).sqrt() for ea in (err * m).split(_WM_SPLIT, -1)]
    ).detach()
    e = e.mean(-1)
    return (e * mask).sum() / s1.shape[0], e[:, -1], parts


def _force_loss(s, s1, a, xi, a_prev, a_prev2, xi2, push, true, mask):
    """The force estimator on single transitions: the feet's peak forces ``true`` from the true motion."""
    with torch.no_grad():
        S, S1 = unflatten_state(s), unflatten_state(s1)
        ex = inputs.s2r_extra(S, a_prev, a_prev2, normalize_xi2(xi2), push)
        x = wm_inputs(S, mdp.geometry(S), a, normalize_xi(xi), ex)
        d = wm.increments(S, S1)
    return ff.loss(ff(wm, x, d), true, mask)


def _imag_step(S, g, o_hist, a_prev, xi, xi_n, cmd, a_prev2, xi2, xi2_n, push_w, pm, age, unsafe=None):
    """One imagined step from state ``S``. ``pm``: the encoder maps at the rollout's start, held over the horizon.
    ``unsafe`` (TERM_UNSAFE): the logit of the touchdown threshold; the rollout then also ends softly at an imagined
    touchdown below it, and that end is returned with it. Last, the feet's estimated peak forces (--w_foot_force)."""
    goal, _ = policy_goal(S, cmd, o_hist, grad_queries=True, pm=pm, age=age)
    a = pi(o_hist, goal)
    ex = inputs.s2r_extra(S, a_prev, a_prev2, xi2_n, push_w)
    x = wm_inputs(S, g, a, xi_n, ex)
    S1 = wm.step(S, x)
    force = ff(wm, x, wm.increments(S, S1)) if FORCE else None
    g1 = mdp.geometry(S1)
    fl = None if mdp.stab is None else mdp.foot_logit(S1, g1, xi)  # once, for the hazard and the unsafe end
    r = mdp.reward(S, S1, g1, a, a_prev, cmd, xi, xi2=xi2, g0=g, a_prev2=a_prev2, push=push_w, logit=fl)
    d = mdp.soft_termination(S1, g1)
    du = None
    if unsafe is not None:  # an end of its own besides the soft falls, combined as soft_termination combines its parts
        du = mdp.soft_unsafe_touchdown(S1, g, g1, xi, unsafe, logit=fl)
        d = 1 - (1 - d) * (1 - du)
    o1 = mdp.add_noise(mdp.proprio(S1, a, xi))
    o_hist = torch.cat((o_hist[:, 1:], o1.unsqueeze(1)), 1)
    return S1, g1, a, o_hist, r, d, du, force


wm_rollout = torch.compile(_wm_rollout) if args.compile else _wm_rollout
wm_err = torch.compile(_wm_err) if args.compile else _wm_err
force_loss = torch.compile(_force_loss) if args.compile else _force_loss
imag_step = torch.compile(_imag_step) if args.compile else _imag_step


# ------------------------------------------------------------------------------------------------- optimization
LR_DECAY = args.lr_decay_iters or args.iterations


def lr_at(it: int) -> float:
    """Cosine decay to 3 % of --lr over LR_DECAY iterations."""
    if it >= LR_DECAY:
        return args.lr * 0.03
    return args.lr * (0.03 + 0.97 * 0.5 * (1 + math.cos(math.pi * it / LR_DECAY)))


def set_requires_grad(m: nn.Module, flag: bool):
    for p in m.parameters():
        p.requires_grad_(flag)


V_MAX = None


def vclip(x):
    """The critic's values and targets clipped to +-V_MAX (--v_clip; 0: the largest step reward / (1 - gamma))."""
    global V_MAX
    if V_MAX is None:
        V_MAX = args.v_clip if args.v_clip > 0 else LocoMDP.max_step_reward(mdp.cfg) / (1 - args.gamma)
        print(f"critic value clip +-{V_MAX:.2f}", flush=True)
    return x.clamp(-V_MAX, V_MAX)


def adam_step(opt: torch.optim.Optimizer, gn: torch.Tensor):
    """``opt.step()`` unless the gradient norm ``gn`` is non-finite, without a host sync: fused Adam told by ``found_inf``
    (as GradScaler tells it) leaves the parameters, both moments and the step count unchanged. Turns ``opt`` (also one
    loaded from a checkpoint) into fused, capturable Adam: one kernel, its step count on the GPU."""
    if not opt.param_groups[0]["fused"]:
        cuda = opt.param_groups[0]["params"][0].is_cuda
        for g in opt.param_groups:
            g["fused"], g["capturable"], g["foreach"] = True, cuda, False
        for p_, st in opt.state.items():
            if "step" in st:
                st["step"] = st["step"].to(device=p_.device, dtype=torch.float32)
        opt._step_supports_amp_scaling = True
    opt.found_inf = (~torch.isfinite(gn)).float()
    opt.step()


def running_prod(x: torch.Tensor) -> torch.Tensor:
    """torch.cumprod(x, 0) as running products: the same values, and a backward pass without cumprod_backward's host
    sync (it checks the input for zeros)."""
    out = [x[0]]
    for t in range(1, x.shape[0]):
        out.append(out[-1] * x[t])
    return torch.stack(out)


def _wm_fit(w: dict):
    """One world-model fit on the windows ``w``: rollout, loss, backward pass, clipping and the optimizers' steps; with
    --w_foot_force also one of the force estimator, on each window's first transition."""
    S_hat = wm_rollout(w["s"], w["a"], w["xi"], w["a_prev"], w["a_prev2"], w["xi2"], w["push"])
    loss, e_last, parts = wm_err(S_hat, w["s1"], w["mask"])
    wm.zero_grad(set_to_none=True)
    loss.backward()
    gn = nn.utils.clip_grad_norm_(wm.parameters(), 1.0)
    adam_step(opt_wm, gn)
    muon_step(opt_wm_mu, gn)
    curves = [parts, gn.detach()[None]]
    if FORCE:
        first = [w[k][:, 0] for k in ("s", "s1", "a", "xi", "a_prev", "a_prev2", "xi2", "push", "ff", "mask")]
        f_loss, f_curves = force_loss(*first)
        ff.zero_grad(set_to_none=True)
        f_loss.backward()
        adam_step(opt_ff, nn.utils.clip_grad_norm_(ff.parameters(), 1.0))
        curves.append(f_curves.detach())
    m = w["mask"][:, -1]
    return (
        loss.detach() / args.wm_window,
        (e_last.detach() * m).sum() / m.sum().clamp(min=1),
        torch.cat(curves),
    )


# CUDA graphs for the learner: a world-model fit is ~4000 kernel launches, launch-bound at ~35 ms; replayed as one graph
# the GPU runs them back to back. The replay buffer is sampled eagerly (the same random draws) into static inputs, and
# the learning rates are read from tensors.
LEARNER_GRAPHS = args.cuda_graphs and args.compile and dev.startswith("cuda")
GRAPH_WARMUP = 3  # eager calls before a capture (compilation, lazy optimizer state)


class Graphed:
    """``fn(*static)`` captured as a CUDA graph after GRAPH_WARMUP eager calls (each a real call, on a side stream),
    replayed after. Returns ``fn``'s outputs, the same static tensors at every replay (clone what is kept). The
    optimizers' learning rates are tensors while capturing, refreshed before every replay from the float the training
    loop sets. ``lists``: lists ``fn`` appends to (curves); the capture's appends are re-appended, cloned, per replay."""

    def __init__(self, fn, opts, lists=()):
        self.fn, self.opts, self.lists, self.calls, self.graph, self.out = fn, list(opts), lists, 0, None, None
        self.lr_t = [torch.zeros((), device=dev) for _ in self.opts]
        self.appends: list = []

    def __call__(self, *static):
        self.calls += 1
        if self.graph is None and self.calls <= GRAPH_WARMUP:
            s_ = torch.cuda.Stream()
            s_.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(s_):
                out = self.fn(*static)
            torch.cuda.current_stream().wait_stream(s_)
            return out
        lrs = [o.param_groups[0]["lr"] for o in self.opts]
        for t, lr in zip(self.lr_t, lrs):
            t.fill_(float(lr))
        if self.graph is None:
            for o, t in zip(self.opts, self.lr_t):
                for gp in o.param_groups:
                    gp["lr"] = t
            n0 = [len(lst) for lst in self.lists]
            self.graph = torch.cuda.CUDAGraph()
            try:
                with torch.cuda.graph(self.graph):
                    self.out = self.fn(*static)
            finally:
                for o, lr in zip(self.opts, lrs):
                    for gp in o.param_groups:
                        gp["lr"] = lr
            for lst, n in zip(self.lists, n0):
                self.appends += [(lst, x) for x in lst[n:]]
                del lst[n:]
            gc.freeze()  # the objects compilation and capture made: out of the garbage collector's scans for good
        self.graph.replay()
        for lst, x in self.appends:
            lst.append(x.clone())
        return self.out


_wm_opts = [o for o in (opt_wm, opt_wm_mu, opt_ff if FORCE else None) if o is not None]
_wm_graph = Graphed(_wm_fit, _wm_opts) if LEARNER_GRAPHS else None
_wm_win: dict | None = None  # the static windows the world model's graph reads
_gc_frozen = False


def wm_update():
    global _wm_win, _gc_frozen
    if not _gc_frozen:  # set-up done (simulator, networks, compiled code): the collector stops rescanning those objects
        gc.freeze()
        _gc_frozen = True
    if _wm_graph is None:
        return _wm_fit(buffer.sample_windows(args.wm_batch, args.wm_window))
    _wm_win = buffer.sample_windows(args.wm_batch, args.wm_window, out=_wm_win)
    return tuple(x.clone() for x in _wm_graph(_wm_win))


# ------------------------------------------------------------------------------------------------- policy update
imag_unsafe: list = []  # per update: the imagined rollouts' chance of ending at an unsafe touchdown
mirror_stats: list = []  # per update (--mirror_starts): imagined return and survival of the mirrored and plain halves
lead_pen: list = []  # per update: mean step-lead penalty kernel per gated imagined touchdown
lead_dev: list = []  # per update: mean |lead - the other foot's last lead| [m] per gated imagined touchdown
lead_tds: list = []  # per update: gated imagined touchdowns per rollout
force_stats: list = []  # per update (--w_foot_force): the imagined steps' mean landing cost and force on a loaded foot
SIDE_LISTS = (imag_unsafe, mirror_stats, lead_pen, lead_dev, lead_tds, force_stats)
UNSAFE_LOGIT = torch.full(
    (), -math.inf, device=dev
)  # logit of the current touchdown threshold (a tensor: no recompiles)


def _pi_starts():
    """The policy update's replay starts, their observation history, their encoder maps and whether each map is still
    the one acted on. Sampled eagerly (the same random draws with and without CUDA graphs)."""
    s, h = buffer.sample_starts(args.pi_batch, Hh)
    if LEAD:  # each foot's lead at its last touchdown before the start: the rollout's memory of the previous step
        s["lead_mem"], ok = buffer.last_touchdown_leads(s["age"], s["env"], args.lead_back)
        s["lead_ok"] = ok.float()
    pm, ok = start_maps(s), start_ok(s)
    if (
        args.mirror_starts
    ):  # every other start imagined in the mirrored world (its maps, state, command, context, history)
        flip = mirror.alternate(args.pi_batch, dev)
        s, h = mirror.starts(s, h, flip)
        pm = mirror.maps(pm, flip, 1 + len(GRAD_SIGMAS))
    return s, h, pm, ok


def _q_starts():
    s, h = buffer.sample_starts(args.pi_batch, Hh, lookahead=75)
    return s, h, start_maps(s, blurs=False), start_ok(s)


def _pi_core(s: dict, h: dict, pm, w: torch.Tensor, step_pi: bool):
    if MWORLD is None:
        return _pi_core_body(s, h, pm, w, step_pi)
    with MWORLD(s["ysign"]):  # the mirrored starts' terrain lookups at (x, -y)
        return _pi_core_body(s, h, pm, w, step_pi)


def _pi_core_body(s: dict, h: dict, pm, w: torch.Tensor, step_pi: bool):
    """Imagination from the replay starts, the actor's loss, backward pass and step. Returns the update's curves and
    (critic inputs along the rollouts, rewards, ends, weights) for the critic fit."""
    S = unflatten_state(s["s"])
    xi, a_prev, cmd = s["xi"], s["a_prev"], s["cmd"]
    xi_n = normalize_xi(xi)
    a_prev2, xi2 = s["a_prev2"], s["xi2"]
    xi2_n = normalize_xi2(xi2)
    B = args.pi_batch
    # imagined pushes: known world-model inputs, so the policy learns to recover through the model
    pushes = torch.zeros(HZ, B, 3, device=dev)
    on = torch.rand(B, device=dev) < args.imag_push_prob
    t0 = torch.randint(0, max(HZ - 8, 1), (B,), device=dev)
    ang, mag = torch.rand(B, device=dev) * 2 * math.pi, torch.rand(B, device=dev) * 200.0
    f = torch.stack((mag * torch.cos(ang), mag * torch.sin(ang), torch.zeros_like(mag)), -1)
    tt = torch.arange(HZ, device=dev).unsqueeze(-1)
    window = (tt >= t0) & (tt < t0 + 8) & on
    pushes = torch.where(window.unsqueeze(-1), f.unsqueeze(0), pushes)
    o_hist = obs_history(h)
    set_requires_grad(wm, False)
    set_requires_grad(critic, False)
    if FORCE:
        set_requires_grad(ff, False)
    g = mdp.geometry(S)
    S0, g0 = S, g
    Ss, Gs, rs, ds, dus, fs = [], [], [], [], [], []
    # each robot's map refreshes every perception period, its latency late; the believed position is where the robot was
    # at that scan
    age, lat = s["map_age"].long(), s["map_lat"].long()
    b = torch.cat((pm[2], (pm[4] + NOMINAL_PELVIS)[:, None]), -1)  # the start map's scan position
    p0, v0, hist_p = S[0], S[2], [S[0]]
    rows = torch.arange(B, device=dev)
    if LEAD:
        mem, mem_ok = s["lead_mem"], s["lead_ok"]
        lead_sums = torch.zeros(3, device=dev)  # gated touchdowns, their kernel and |mismatch| sums (curves)
    for t in range(HZ):
        a_before = a_prev
        con_before = mdp.foot_contact(g) if LEAD else None
        S, g, a_prev, o_hist, r, d, du, force = imag_step(
            S,
            g,
            o_hist,
            a_prev,
            xi,
            xi_n,
            cmd,
            a_prev2,
            xi2,
            xi2_n,
            pushes[t],
            believed_maps(pm, S, b),
            age,
            UNSAFE_LOGIT if TERM_UNSAFE else None,
        )
        if TERM_UNSAFE:
            dus.append(du)
        if FORCE:
            r = r + FORCE_W * CONTROL_DT * landing_cost(force)
            fs.append(force.detach())
        if LEAD:
            # step-lead symmetry: at each soft touchdown while walking straight, how far the landing foot leads the other
            # foot, against how far the other foot led at its own last touchdown. No step length or cadence is prescribed.
            td = torch.relu(mdp.foot_contact(g) - con_before)  # (B, 2)
            psi = heading(S[1])
            hd = torch.stack((torch.cos(psi), torch.sin(psi)), -1)
            df = ((g["fcen"][:, 0, :2] - g["fcen"][:, 1, :2]) * hd).sum(-1)
            lead = torch.stack((df, -df), -1)  # (B, 2): each foot ahead of the other
            other = mem.flip(-1)
            gate = (
                ((cmd[:, 0].abs() > args.lead_vmin) & (mdp.yaw_rate_cmd(S, cmd).abs() < args.lead_wmax))
                .float()
                .detach()
            )
            gate = gate * (mdp.lead_tiles.nearest(g["fcen"][:, :, :2].detach()) > 0.5).all(-1).float()
            wt = td * mem_ok.flip(-1) * gate.unsqueeze(-1)  # (B, 2)
            miss = lead - other
            kern = 1 - torch.exp(-((miss / args.lead_sigma) ** 2))
            r = r + args.w_lead_sym * (wt * kern).sum(-1)  # an event, not a rate: no dt
            lead_sums = lead_sums + torch.stack((wt.sum(), (wt * kern).sum(), (wt * miss.abs()).sum())).detach()
            mem = mem + td.detach() * (lead.detach() - mem)  # the landing foot's lead becomes its memory
            mem_ok = mem_ok + td.detach() * (1 - mem_ok)
        hist_p.append(S[0])
        age = age + 1
        ref = age >= lat + args.perception_period  # the next scan arrives
        age = torch.where(ref, age - args.perception_period, age)
        j = (t + 1) - age  # its scan, in imagined steps from the start; before the start: the start's velocity back
        H = torch.stack(hist_p)
        b_new = torch.where((j >= 0)[:, None], H[j.clamp(min=0), rows], p0 + v0 * (j.float() * CONTROL_DT)[:, None])
        b = torch.where(ref[:, None], b_new, b)
        a_prev2 = a_before
        Ss.append(S), Gs.append(g), rs.append(r), ds.append(d)
    r, d = torch.stack(rs), torch.stack(ds)  # (H, B)
    alive = running_prod(1 - d)
    c_t = torch.cat((torch.ones(1, B, device=dev), alive[:-1]), 0)
    disc = args.gamma ** torch.arange(HZ, device=dev, dtype=torch.float32).unsqueeze(-1)
    J = (disc * c_t * r).sum(0)
    c = alive[-1]
    J = J + (args.gamma**HZ) * c * vclip(critic(critic_in(S, g, cmd, xi_n, xi2_n)))
    loss = -(J * w).sum() / w.sum().clamp(min=1)
    if LEAD:
        lead_pen.append(lead_sums[1] / lead_sums[0].clamp(min=1e-6))
        lead_dev.append(lead_sums[2] / lead_sums[0].clamp(min=1e-6))
        lead_tds.append(lead_sums[0] / B)
    if FORCE:
        f = torch.stack(fs)
        force_stats.append(torch.stack((landing_cost(f).mean(), (f * (f > 0.2)).sum() / (f > 0.2).sum().clamp(min=1))))
    if TERM_UNSAFE:
        imag_unsafe.append(((c_t * torch.stack(dus)).detach().sum(0) * w).sum() / w.sum().clamp(min=1))
    pi.zero_grad(set_to_none=True)
    opt_q.zero_grad(set_to_none=True)
    if step_pi:
        loss.backward()  # also reaches the query head through the lookups (its step follows in _q_core)
        gn = nn.utils.clip_grad_norm_(pi.parameters(), 1.0)
        nn.utils.clip_grad_value_(pi.parameters(), 0.1)
        adam_step(opt_pi, gn)
        muon_step(opt_pi_mu, gn)
    else:  # critic warm-up: a critic fitted to other rewards would steer the first policy steps
        gn = torch.zeros((), device=dev)
    # the critic's inputs along the rollouts (no random draws: computed here, fitted after the query head's step)
    with torch.no_grad():
        S_all = [S0] + [tuple(x.detach() for x in St) for St in Ss]
        G_all = [g0] + [{k: v.detach() for k, v in gt.items()} for gt in Gs]
        X = torch.stack([critic_in(St, gt, cmd, xi_n, xi2_n) for St, gt in zip(S_all, G_all)])  # (H+1, B, D)
    r_norm = (c_t * r).detach().sum(0) / HZ / LocoMDP.max_step_reward(mdp.cfg)
    if MWORLD is not None:
        halves = [((s["ysign"] < 0) & (w > 0)).float(), ((s["ysign"] > 0) & (w > 0)).float()]
        mirror_stats.append(
            torch.stack([(x * f).sum() / f.sum().clamp(min=1) for x in (r_norm, c.detach()) for f in halves])
        )
    return (loss.detach(), r_norm.mean(), gn.detach(), c.mean().detach(), 1 - w.mean()), (X, r.detach(), d.detach(), w)


def _query_aux(s: dict, h: dict, pm, ok: torch.Tensor):
    """The query head's own losses: the first N_SUP lookups regress each foot's next two touchdowns, taken in hindsight
    from the replay buffer, and every lookup pays for leaving the box."""
    S = unflatten_state(s["s"])
    o_hist = obs_history(h)
    # the head looks from where the robot was at the scan, so its targets move into that frame
    b0 = torch.cat((pm[2], (pm[4] + NOMINAL_PELVIS)[:, None]), -1)
    pmap_q = PerceivedMap(*believed_maps(pm, S, b0))
    af = (s["map_age"].float() / inputs.AGE_SCALE)[:, None]
    psi = heading(S[1])
    dxy = S[0][:, :2] - b0[:, :2]
    shift = torch.stack(
        (psi.cos() * dxy[:, 0] + psi.sin() * dxy[:, 1], -psi.sin() * dxy[:, 0] + psi.cos() * dxy[:, 1]), -1
    )
    pre = qhead.pre(o_hist, mdp.cmd_obs(S, s["cmd"]), inputs.query_map(mdp, S, pmap_q), af)
    loss = torch.relu(pre.abs() - Q_PRE_MAX).pow(2).sum(-1).mean()
    lab, valid = buffer.hindsight_footholds(s["age"], s["env"], horizon=75, n_steps=2)[:2]  # (B,2,2,2), (B,2,2)
    lab = lab + shift[:, None, None]
    q = qhead.squash(pre)[:, :N_SUP].view(-1, 2, 2, 2)
    m = valid.float().unsqueeze(-1) * ok[:, None, None, None]
    loss = loss + ((q - lab) ** 2 * m).sum() / m.sum().clamp(min=1)
    err = (((q - lab).norm(dim=-1) * valid).sum() / valid.sum().clamp(min=1)).detach()
    return loss, err, valid.float().mean()


def _q_core(s: dict, h: dict, pm, w: torch.Tensor):
    """The query head's step: its own losses' gradient added to the return's share from _pi_core."""
    ql, q_err, q_valid = _query_aux(s, h, pm, w)
    if ql.requires_grad:
        ql.backward()
    gq = nn.utils.clip_grad_norm_(qhead.parameters(), 1.0)
    adam_step(opt_q, gq)
    return q_err, q_valid


def _critic_fit(X: torch.Tensor, rews: torch.Tensor, dones: torch.Tensor, w: torch.Tensor):
    """The critic: GAE(lambda) targets over the imagined transitions, --critic_epochs x --critic_minibatches steps."""
    set_requires_grad(wm, True)
    set_requires_grad(critic, True)
    critic.norm.update(torch.where((w > 0)[None, :, None], X, torch.nan))  # NaN rows are left out, without a host sync
    with torch.no_grad():
        Vv = vclip(critic(X))
        R = Vv[-1]
        targets = []
        for t in range(HZ - 1, -1, -1):
            R = rews[t] + args.gamma * (1 - dones[t]) * ((1 - args.lam) * Vv[t + 1] + args.lam * R)
            targets.append(R)
        targets = vclip(torch.stack(targets[::-1]))
    Xf, Yf = X[:-1].reshape(-1, X.shape[-1]), targets.reshape(-1)
    ok = torch.isfinite(Xf).all(-1) & torch.isfinite(Yf)  # a non-finite imagined state must not reach the critic
    ok &= (w > 0)[None].expand(HZ, -1).reshape(-1)  # nor a start imagined on another episode's map
    # fixed shapes without a host sync: rows that are not ok stay in the shuffle, zeroed and weighted out of each
    # minibatch's mean
    okf = ok.float()
    Xf, Yf = torch.where(ok[:, None], Xf, 0.0), torch.where(ok, Yf, 0.0)
    n = Xf.shape[0]
    mb = n // args.critic_minibatches
    v_loss = torch.zeros((), device=dev)
    for _ in range(args.critic_epochs):
        perm = torch.randperm(n, device=dev)
        for i in range(args.critic_minibatches):
            idx = perm[i * mb : (i + 1) * mb]
            wi = okf[idx]
            v_loss = (wi * (critic(Xf[idx]) - Yf[idx]) ** 2).sum() / wi.sum().clamp(min=1)
            opt_v.zero_grad(set_to_none=True)
            v_loss.backward()
            gn_v = nn.utils.clip_grad_norm_(critic.parameters(), 1.0)
            adam_step(opt_v, gn_v)  # skipped on a non-finite gradient
    return v_loss.detach()


def _q_crit_core(s, h, pm, w_q, X, rews, dones, w):
    q_err, q_valid = _q_core(s, h, pm, w_q)
    return _critic_fit(X, rews, dones, w), q_err, q_valid


def _clone_tree(x):
    if isinstance(x, torch.Tensor):
        return x.clone()
    if isinstance(x, dict):
        return {k: _clone_tree(v) for k, v in x.items()}
    if isinstance(x, (tuple, list)):
        return type(x)(_clone_tree(v) for v in x)
    return x


def _copy_tree(dst, src):
    if isinstance(dst, torch.Tensor):
        dst.copy_(src)
    elif isinstance(dst, dict):
        for k in dst:
            _copy_tree(dst[k], src[k])
    elif isinstance(dst, (tuple, list)):
        for a_, b_ in zip(dst, src):
            _copy_tree(a_, b_)


_pi_graphs: dict = {}  # step_pi -> (graphed policy core, graphed query head + critic)
_pi_static: dict = {}  # the starts and maps the graphs read


def _static(key: str, tree):
    """Copy ``tree`` (tuples / dicts of tensors) into the static inputs ``key`` (made from it on first use)."""
    if key not in _pi_static:
        _pi_static[key] = _clone_tree(tree)
    else:
        _copy_tree(_pi_static[key], tree)
    return _pi_static[key]


def policy_update(step_pi: bool):
    """One policy update: imagination and the actor's step, then the query head's step, then the critic's fit.
    Returns (actor loss, critic loss, imagined return, actor gradient norm, survival, lookup error, valid lookups,
    starts weighted out)."""
    if LEARNER_GRAPHS:
        if step_pi not in _pi_graphs:
            _pi_graphs[step_pi] = (
                Graphed(
                    lambda s_, h_, pm_, w_: _pi_core(s_, h_, pm_, w_, step_pi),
                    [o for o in (opt_pi, opt_pi_mu) if o is not None],
                    SIDE_LISTS,
                ),
                Graphed(_q_crit_core, [opt_q, opt_v], SIDE_LISTS),
            )
        g_pi, g_q = _pi_graphs[step_pi]
        (loss, ir, gn, surv, stale), crit = g_pi(*_static("pi", _pi_starts()))
        v_loss, q_err, q_valid = g_q(*_static("q", _q_starts()), *crit)
        out = tuple(x.clone() for x in (loss, v_loss, ir, gn, surv, q_err, q_valid, stale))
    else:
        (loss, ir, gn, surv, stale), crit = _pi_core(*_pi_starts(), step_pi)
        q_err, q_valid = _q_core(*_q_starts())
        out = (loss, _critic_fit(*crit), ir, gn, surv, q_err, q_valid, stale)
    # _pi_core freezes the world model and the critic for imagination; thaw them for the next world-model fit
    set_requires_grad(wm, True)
    set_requires_grad(critic, True)
    if FORCE:
        set_requires_grad(ff, True)
    return out


# ------------------------------------------------------------------------------------------------- simulation
REW_LOG = (
    "lin",
    "yaw",
    "upright",
    "angxy",
    "vz",
    "rate",
    "lim",
    "post_u",
    "post_h",
    "tau",
    "slip",
    "swing",
    "close",
    "low",
    "stand",
    "contact",
    "hazard",
    "jreg",
    "bacc",
    "cforce",
    "fcom",
    "sway",
    "waist",
    "arm",
)
DBG_STEP = ("torque_sat", "act_abs", "base_h")
TERM_WHY = ("height", "tilt", "pit") + (("unsafe",) if TERM_UNSAFE and not UNSAFE_IMAG else ())
GAIT_J = [0, 6, 3, 9]  # left / right hip pitch, left / right knee (sole.robot.g1.G1_JOINT_NAMES)
REW_PRESENT: list | None = None  # the reward terms the simulator reports (set at the first step)

task.check(vars(args))  # refuses settings this release does not implement
task.apply_interp(vars(args))
make_mdp = task.mdp_factory(vars(args), kin, HEAD_GRID)
env_kw = task.env_kwargs(vars(args))
sim_cfg = make_sim(dev, **task.sim_kwargs(vars(args)))
with launch_simulation(sim_cfg, args):
    env = LocoSim(sim_cfg, args.num_envs, make_mdp, **env_kw, foot_forces=FORCE)
    log_tiles(TILE_LOG)
    if SRC:  # the terrain sampler continues (--resume) or starts from the source run's (--init)
        sgs_state = ck.get("sgs")
        assert sgs_state is not None or args.init, "--resume needs a checkpoint that saved the terrain sampler"
        if sgs_state is not None and sgs_state["trials"].shape != env.sgs.trials.shape:
            assert args.init, "--resume with a different terrain set"
            sgs_state = None
        if sgs_state is not None:
            env.sgs.load_state_dict(sgs_state)
            print(f"terrain sampler from {SRC}: {float(env.sgs.trials.sum()):.1f} trials", flush=True)
            env.reset(torch.arange(env.N, device=dev))  # the first tiles were drawn by a fresh sampler
    mdp = env.mdp
    # the step-lead term applies only with both feet on these tiles: on sparse footholds equal steps fight the terrain
    mdp.lead_tiles = kind_tile_map(
        env.hm,
        env.terrain.terrain_origins,
        env._col_kind(),
        env.kind_names,
        [k for k in args.lead_kinds.split(",") if k],
    )
    mdp.set_stability(load_label_model(args.stability, dev))
    if args.mirror_starts:
        MWORLD = mirror.MirrorWorld(mdp, args.pi_batch, dev)
    TASK = task.resolved(vars(args), mdp)  # the configuration as built, saved with every checkpoint
    if FORCE:
        replay.FIELDS["ff"] = ((NUM_FEET,), torch.float32)
    # every transition keeps the ring slot, pose and age of the map the policy acted on
    replay.FIELDS["map_slot"] = ((), torch.int32)
    replay.FIELDS["map_pose"] = ((4,), torch.float32)
    replay.FIELDS["map_gen"] = ((), torch.int32)
    replay.FIELDS["map_age"] = ((), torch.int32)
    replay.FIELDS["map_lat"] = ((), torch.int32)
    if args.q_sigma:
        replay.FIELDS["sig_scale"] = ((), torch.float32)
    perc = OnlinePerception(
        args.perception_model,
        args.num_envs,
        args.buffer_steps,
        dev,
        args.perception_period,
        args.seed,
        sigma=args.q_sigma,
        latency=tuple(int(v) for v in args.perc_latency.split(",")),
        reg="none",
        compile=args.compile,
    )
    assert perc.orient, "the encoder must predict the affordance per sole yaw (scripts/train_encoder.py --yaw_cond)"
    print(
        f"encoder {args.perception_model}: scan every {args.perception_period} steps, {perc.L} map slots per robot",
        flush=True,
    )
    buffer = ReplayBuffer(args.buffer_steps, args.num_envs, dev)
    obs_hist = torch.zeros(args.num_envs, Hh, PROPRIO_DIM, device=dev)
    prev_con = torch.ones(args.num_envs, 2, dtype=torch.bool, device=dev)  # foot contact before the step
    sig_scale = torch.ones(args.num_envs, device=dev)
    # gait curves, per robot over the log window: its current stance length per foot, the sum and count of its finished
    # stances, the landing foot's lead over the other at each touchdown (sum, count per foot), the hip-pitch and knee
    # extremes since the window began or the robot reset
    st_run = torch.zeros(args.num_envs, 2, device=dev)
    st_sum, st_cnt = torch.zeros(args.num_envs, 2, device=dev), torch.zeros(args.num_envs, 2, device=dev)
    ld_sum, ld_cnt = torch.zeros(args.num_envs, 2, device=dev), torch.zeros(args.num_envs, 2, device=dev)
    j_hi = torch.full((args.num_envs, 4), -math.inf, device=dev)
    j_lo = torch.full((args.num_envs, 4), math.inf, device=dev)
    gait_last = None
    print(
        f"goal dim {GOAL_DIM}, {K} lookups ({N_SUP} supervised), world-model input {WM_IN}, critic input {CRITIC_IN}, "
        f"terrain kinds {env.kind_names}",
        flush=True,
    )

    @torch.no_grad()
    def collect(n_steps: int, stats: dict, store: bool = True):
        """Step the simulator ``n_steps`` times with the policy; ``store``: add the transitions to the replay buffer."""
        global obs_hist, sim_steps, prev_con, sig_scale, st_run, st_sum, st_cnt, ld_sum, ld_cnt, j_hi, j_lo, REW_PRESENT
        for _ in range(n_steps):
            S = env.state()
            o = mdp.add_noise(mdp.proprio(S, env.a_prev, env.xi))
            fresh = env.ep_step == 0
            obs_hist = torch.where(
                fresh[:, None, None],
                o.unsqueeze(1).expand_as(obs_hist),
                torch.cat((obs_hist[:, 1:], o.unsqueeze(1)), 1),
            )
            tp = env.robot.data.body_link_pose_w.torch[:, env.torso_id]
            R_torso = quat_to_mat(torch.cat((tp[:, 6:7], tp[:, 3:6]), -1))
            perc.step(env.hm, S[0], R_torso, heading(S[1]), fresh)
            cur = perc.current()
            if args.q_sigma:
                sig_scale = torch.where(
                    fresh, SIG_SCALE[0] + (SIG_SCALE[1] - SIG_SCALE[0]) * torch.rand_like(sig_scale), sig_scale
                )
            pm = (
                cur.mu,
                cur.S,
                cur.xy,
                cur.psi,
                cur.zr,
                None if cur.sig is None else cur.sig * sig_scale[:, None, None],
            )
            age = perc.age()
            goal, _ = policy_goal(S, env.cmd, obs_hist, grad_queries=False, pm=pm, age=age)
            pi.obs_norm.update(o)
            pi.goal_norm.update(goal)
            qhead.obs_norm.update(o)
            a = pi(obs_hist, goal)
            a = torch.clamp(a + args.action_noise * torch.randn_like(a), -20, 20)
            g = mdp.geometry(S)
            out = env.step(a)
            # the scan's true pose: imagination places the map there and the robot at its believed position
            out["map_slot"], out["map_pose"], out["map_gen"] = perc.slots().int(), perc.pose.clone(), perc.gens().int()
            out["map_age"], out["map_lat"] = age.int(), perc.lat.int()
            if args.q_sigma:
                out["sig_scale"] = sig_scale
            td = out["contact1"] & ~prev_con
            out["bad_td"] = (td & (out["terms"]["hazard_feet"] > 0.25)).any(-1)
            if store:
                buffer.add(out)
            if FORCE:  # how hard the feet land: the cost, a loaded foot's mean force and how often it is over 2 weights
                f, on = out["ff"], out["ff"] > 0.2
                n_on = on.sum().clamp(min=1)
                stats["force"].append(
                    torch.stack((landing_cost(f).mean(), (f * on).sum() / n_on, (f > 2).sum() / n_on))
                )
            stats["hazard"].append(out["terms"]["hazard"].mean())
            stats["bad_td"].append((td & (out["terms"]["hazard_feet"] > 0.25)).sum())
            stats["td"].append(td.sum())
            live = ~out["done"][:, None]
            lift = (prev_con & ~out["contact1"] & live).float()
            st_sum += lift * st_run
            st_cnt += lift
            st_run = torch.where(out["contact1"] & live, st_run + 1, 0.0)
            Sg = unflatten_state(out["s1"])
            psi = heading(Sg[1])
            hd = torch.stack((psi.cos(), psi.sin()), -1)
            f1 = out["foot1"]
            lead = torch.stack((((f1[:, 0] - f1[:, 1]) * hd).sum(-1), ((f1[:, 1] - f1[:, 0]) * hd).sum(-1)), -1)
            tdl = (out["contact1"] & ~prev_con & live).float()
            ld_sum += tdl * torch.nan_to_num(lead)
            ld_cnt += tdl
            qg = Sg[4][:, GAIT_J]
            j_hi = torch.where(live, torch.maximum(j_hi, qg), qg)
            j_lo = torch.where(live, torch.minimum(j_lo, qg), qg)
            prev_con = torch.where(out["done"][:, None], True, out["contact1"])
            S1 = unflatten_state(out["s1"])
            ok = ~out["nonfinite"]
            ex = inputs.s2r_extra(S, out["a_prev"], out["a_prev2"], normalize_xi2(out["xi2"]), out["push"])
            x = wm_inputs(S, g, out["a"], normalize_xi(out["xi"]), ex)
            wm.in_norm.update(x[ok])
            wm.update_norms(S, S1, ok)
            sim_steps += args.num_envs
            if REW_PRESENT is None:
                REW_PRESENT = [k for k in REW_LOG if k in out["terms"]]
            stats["r"].append(out["r"].mean() / LocoMDP.max_step_reward(mdp.cfg))
            stats["dbg"].append(
                torch.stack(
                    [out["terms"][k].float().mean() for k in REW_PRESENT]
                    + [td.float().sum(-1).mean() / CONTROL_DT]
                    + [out["dbg"][k].float().mean() for k in DBG_STEP]
                )
            )
            stats["term_why"].append(torch.stack([out["dbg"][f"term_{k}"].float().sum() for k in TERM_WHY]))
            stats["lin"].append(out["terms"]["lin"].mean())
            stats["nonfinite"].append(out["nonfinite"].float().sum())
            stats["oob"].append(out["oob"].float().sum())
            if "ep_len" in out:
                stats["ep_len"].append(out["ep_len"].mean())
                stats["ep_ret"].append(out["ep_ret"].mean())
                stats["term"].append(out["term"].float().sum())
                stats["done"].append(out["done"].float().sum())

    def new_stats() -> dict:
        return {
            k: []
            for k in (
                "r",
                "lin",
                "nonfinite",
                "oob",
                "ep_len",
                "ep_ret",
                "term",
                "done",
                "hazard",
                "bad_td",
                "td",
                "dbg",
                "term_why",
                "force",
            )
        }

    unsafe_thr = nan = float("nan")  # the touchdown threshold now

    def set_schedules(it: int):
        """What changes with the iteration ``it``: the touchdown threshold, in the simulator and in imagination alike
        (--unsafe_imag_only: in imagination, while the simulator counts its touchdowns), and the shares of their weights
        that the upper-body terms and the landing cost have."""
        global unsafe_thr
        if TERM_UNSAFE:
            unsafe_thr = task.unsafe_threshold(vars(args), it)
            env.term_unsafe, env.unsafe_watch = (None, unsafe_thr) if UNSAFE_IMAG else (unsafe_thr, None)
            UNSAFE_LOGIT.fill_(float(torch.logit(torch.tensor(unsafe_thr, dtype=torch.float64))))
        if args.upper_ramp:
            mdp.upper_scale.fill_(ramp_at(it, args.upper_ramp))
        if FORCE:
            FORCE_W.fill_(args.w_foot_force * ramp_at(it, args.foot_force_ramp))

    def gait_values() -> tuple:
        """Over robots with >= 3 finished stances per foot: the left/right stance-time asymmetry; over robots with >= 3
        touchdowns per foot: the landing-lead difference [m], the share above 8 cm (a step-to gait) and the hip and knee
        range differences [rad]."""
        both = (st_cnt >= 3).all(-1)
        mst = st_sum / st_cnt.clamp(min=1)
        si = (mst[:, 0] - mst[:, 1]).abs() / (0.5 * mst.sum(-1)).clamp(min=1e-6)
        lb = (ld_cnt >= 3).all(-1)
        ld = (ld_sum[:, 0] / ld_cnt[:, 0].clamp(min=1) - ld_sum[:, 1] / ld_cnt[:, 1].clamp(min=1)).abs()
        rng = (j_hi - j_lo).nan_to_num(0.0, 0.0, 0.0)
        s = [
            float(v)
            for v in (
                (si * both).sum(),
                both.sum().float(),
                (ld * lb).sum(),
                lb.sum().float(),
                ((ld > 0.08) & lb).sum().float(),
                ((rng[:, 0] - rng[:, 1]).abs() * lb).sum(),
                ((rng[:, 2] - rng[:, 3]).abs() * lb).sum(),
            )
        ]
        nan = float("nan")
        return tuple(
            x / n if n else nan for x, n in ((s[0], s[1]), (s[2], s[3]), (s[4], s[3]), (s[5], s[3]), (s[6], s[3]))
        )

    def gait_reset():
        st_sum.zero_(), st_cnt.zero_(), ld_sum.zero_(), ld_cnt.zero_()
        j_hi.fill_(-math.inf), j_lo.fill_(math.inf)

    # --------------------------------------------------------------------------------------------- training loop
    stats = new_stats()
    set_schedules(start_it)
    # every robot spawns at once and settles first: those steps are acted but not stored
    collect(SETTLE_STEPS, new_stats(), store=False)
    # a resumed or fine-tuned run starts with an empty replay buffer and no world-model-only phase: fill the world-model
    # windows and the hindsight lookahead first
    collect(max(args.warmup_steps, 76 + args.wm_window if (SRC or WM_ONLY == 0) else args.wm_window), stats)

    log_f = open(os.path.join(args.log_dir, "train_log.csv"), "a")
    cols = (
        [
            "iteration",
            "wall_h",
            "sim_steps",
            "wm_loss",
            "wm_err8",
            "pi_loss",
            "v_loss",
            "imag_rew",
            "pi_gradnorm",
            "imag_survival",
            "q_err",
            "q_valid",
            "sim_rew",
            "lin_track",
            "ep_len",
            "ep_ret_norm",
            "term_frac",
            "nonfinite",
            "level_mean",
            "it_per_s",
            "lr",
            "oob_frac",
            "sim_hazard",
            "pi_skip",
            "bad_td",
            "map_stale",
            "unsafe_spared",
        ]
        + [f"level_{k}" for k in env.kind_names]
        + [f"{c}_{k}" for c in ("share", "solved") for k in env.kind_names]
        + ["sgs_warmup"]
        + [f"wm_e_{k}" for k in WM_PARTS]
        + [f"wm_rms_{k}" for k in WM_PARTS]
        + ["wm_gradnorm"]
        + (["ff_rmse", "ff_r2", "ff_bias_hard"] if FORCE else [])
        + [f"rew_{k}" for k in REW_PRESENT]
        + ["td_rate", *DBG_STEP]
        + [f"fall_{k}" for k in TERM_WHY]
        + ["gait_si", "gait_lead", "gait_limp", "gait_hip", "gait_knee", "lead_pen", "lead_dev", "lead_tds"]
        + (["unsafe_ep_frac", "unsafe_thr", "imag_unsafe"] if TERM_UNSAFE else [])
        + (["unsafe_td"] if UNSAFE_IMAG else [])
        + (["upper_scale"] if args.upper_ramp else [])
        + (["imag_r_mirror", "imag_r_orig", "imag_surv_mirror", "imag_surv_orig"] if args.mirror_starts else [])
        + (["ff_cost", "ff_load", "ff_hard", "imag_ff_cost", "imag_ff_load", "ff_w"] if FORCE else [])
    )
    if start_it == 0:
        log_f.write(",".join(cols) + "\n")
    t_start, t_log, step_acc = time.time() - wall_offset, time.time(), 0.0
    agg = {k: [] for k in ("wm", "wm8", "wmc", "pi", "v", "ir", "gn", "surv", "qe", "qv", "skip", "stale")}

    def mean(x) -> float:
        return float(sum(float(v) for v in x) / max(len(x), 1)) if x else nan

    for it in range(start_it, args.iterations):
        set_schedules(it)
        lr = lr_at(it)
        for o in (opt_wm, opt_pi, opt_v, *MUONS.values()):
            for gp in o.param_groups:
                gp["lr"] = lr
        for gp in opt_q.param_groups:
            gp["lr"] = args.q_lr * lr / args.lr
        step_acc += 1.0 / args.utd
        n = int(step_acc)
        step_acc -= n
        collect(n, stats)
        for _ in range(args.wm_batches):
            wm_loss, e8, wmc = wm_update()
        agg["wm"].append(wm_loss), agg["wm8"].append(e8), agg["wmc"].append(wmc)
        if it >= WM_ONLY:
            for _ in range(args.pi_updates):
                pl, vl, ir, gn, surv, qe, qv, stale = policy_update(step_pi=it >= WM_ONLY + args.critic_warmup)
                for k, v in zip(
                    ("pi", "v", "ir", "gn", "surv", "qe", "qv", "stale"), (pl, vl, ir, gn, surv, qe, qv, stale)
                ):
                    agg[k].append(v)
                agg["skip"].append(~torch.isfinite(gn))  # an update skipped for a non-finite gradient

        if (it + 1) % args.log_every == 0:
            ips = args.log_every / (time.time() - t_log)
            t_log = time.time()
            wall_h = (time.time() - t_start) / 3600
            n_done = max(sum(float(v) for v in stats["done"]), 1)
            term_frac = sum(float(v) for v in stats["term"]) / n_done
            bad_td = sum(float(v) for v in stats["bad_td"]) / max(sum(float(v) for v in stats["td"]), 1)
            ts = env.terrain_stats()
            if (it + 1) % args.gait_window < args.log_every or gait_last is None:
                gait_last = gait_values()
                if (it + 1) % args.gait_window < args.log_every:  # the window's end: start the next
                    gait_reset()
            row = [
                it + 1,
                wall_h,
                sim_steps,
                mean(agg["wm"]),
                mean(agg["wm8"]),
                mean(agg["pi"]),
                mean(agg["v"]),
                mean(agg["ir"]),
                mean(agg["gn"]),
                mean(agg["surv"]),
                mean(agg["qe"]),
                mean(agg["qv"]),
                mean(stats["r"]),
                mean(stats["lin"]),
                mean(stats["ep_len"]),
                mean(stats["ep_ret"]),
                term_frac,
                sum(float(v) for v in stats["nonfinite"]),
                ts["level_mean"],
                ips,
                lr,
                sum(float(v) for v in stats["oob"]) / n_done,
                mean(stats["hazard"]),
                mean(agg["skip"]),
                bad_td,
                mean(agg["stale"]),
                ts.get("unsafe_spared", nan),
            ]
            row += [ts.get(c, nan) for c in cols[len(row) : len(row) + 3 * len(env.kind_names) + 1]]
            row += torch.stack(agg["wmc"]).mean(0).tolist()
            row += torch.stack(stats["dbg"]).mean(0).tolist()
            row += (torch.stack(stats["term_why"]).sum(0) / max(sum(float(v) for v in stats["term"]), 1)).tolist()
            row += [*gait_last, mean(lead_pen), mean(lead_dev), mean(lead_tds)]
            if TERM_UNSAFE:
                ends = [
                    float(torch.stack(stats["term_why"])[:, i].sum()) for i, k in enumerate(TERM_WHY) if k == "unsafe"
                ]
                row += [sum(ends) / n_done, unsafe_thr, mean(imag_unsafe)]
            if UNSAFE_IMAG:
                row += [ts["unsafe_td"]]
            if args.upper_ramp:
                row += [float(mdp.upper_scale)]
            if args.mirror_starts:
                row += torch.stack(mirror_stats).mean(0).tolist() if mirror_stats else [nan] * 4
            if FORCE:  # in the simulator, in imagination, and the weight now
                row += torch.stack(stats["force"]).mean(0).tolist()
                row += torch.stack(force_stats).mean(0).tolist() if force_stats else [nan] * 2
                row += [float(FORCE_W)]
            for lst in SIDE_LISTS:
                lst.clear()
            log_f.write(",".join(f"{x:.6g}" if isinstance(x, float) else str(x) for x in row) + "\n")
            log_f.flush()
            lv = " ".join(f"{k}={ts.get(f'level_{k}', nan):.2f}" for k in env.kind_names)
            print(
                f"it {it + 1} | {wall_h:.3f} h | wm {row[3]:.4f} e8 {row[4]:.4f} | pi {row[5]:.3f} v {row[6]:.4f} "
                f"imag_r {row[7]:.3f} surv {row[9]:.3f} q_err {row[10]:.3f} | sim_r {row[12]:.3f} lin {row[13]:.3f} "
                f"ep_len {row[14]:.0f} term {term_frac:.2f} | hazard {row[22]:.3f} bad_td {bad_td:.3f} | gait limp "
                f"{gait_last[2]:.2f} | levels {lv} | {ips:.2f} it/s",
                flush=True,
            )
            stats = new_stats()
            agg = {k: [] for k in agg}

        if (it + 1) % args.ckpt_every == 0 or it + 1 == args.iterations:
            # every checkpoint keeps the full state (optimizers, sampler, random streams): a run resumes from any of them
            ckpt = {
                "wm": wm.state_dict(),
                "pi": pi.state_dict(),
                "critic": critic.state_dict(),
                "qhead": qhead.state_dict(),
                "opt_wm": opt_wm.state_dict(),
                "opt_pi": opt_pi.state_dict(),
                "opt_v": opt_v.state_dict(),
                "opt_q": opt_q.state_dict(),
                **{k: o.state_dict() for k, o in MUONS.items()},
                **({"ff": ff.state_dict(), "opt_ff": opt_ff.state_dict()} if FORCE else {}),
                "iteration": it + 1,
                "wall_time": time.time() - t_start,
                "sim_steps": sim_steps,
                "args": vars(args),
                "saved_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                "provenance": PROVENANCE,
                "rng": rng_state(),
                "task": TASK,
                "stab": mdp.stab.state_dict(),
                "sgs": env.sgs.state_dict(),
            }
            for path in (os.path.join(args.log_dir, "last.pt"), os.path.join(args.log_dir, f"ckpt_{it + 1:06d}.pt")):
                torch.save(ckpt, path + ".tmp")
                os.replace(path + ".tmp", path)
