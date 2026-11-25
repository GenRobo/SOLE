"""The policy and the SOLE encoder as they run on the robot, in torch: the modules the ONNX bundle is exported from.

PolicyRuntime takes what the robot has, in its own frames, and returns joint targets. Inputs per robot (batch B):
  obs_hist (B, H, PROPRIO_DIM)  proprioception, oldest first (q - q0, qd, gyro, gravity, previous action)
  cmd_obs (B, 3)                (vx, vy, yaw command)
  mu (B, CX, CY), S (B, 4, CX, CY), sig (B, CX, CY) or None: the newest map of the encoder, in the heading frame of its
                                scan (cells over CROP_X x CROP_Y around the scan's pelvis); S is the foothold affordance
                                at the S_YAWS sole yaws, sig the heights' sigma
  map_pose (B, 4)               the scan's pelvis: x, y, heading and the stance ground zr = pelvis z - NOMINAL_PELVIS
  pose (B, 4)                   the pelvis now: x, y, heading, z. The robot has no position estimate: it passes the
                                scan's x, y and z with the IMU's heading now
  age (B,)                      control steps since the map's scan
The query head places the lookups from proprioception, the command and the heights on its map; at each lookup the policy
takes a glimpse (heights on a five-point stencil, a 5 cm blurred height, sigma, coverage; no affordance), and the
touchdown patch reads heights, the affordance and sigma around the two predicted touchdowns. The inputs are those of
sole.policy.inputs, computed from the robot's frames. The dynamics model, critic and true terrain stay in training.

PerceptionRuntime and PerceptionStep are the SOLE encoder's step on one scan: sensor points in, the quantized map out.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from sole.affordance.label_model import NOMINAL_COND
from sole.encoder.grid import CELL, GRID_X0, GRID_Y0, H_CLAMP, NX, NY
from sole.encoder.model import TD_DIM, SoleEncoder, check_encoder_layout, yaw_interp
from sole.encoder.online import (
    CROP_X,
    CROP_Y,
    CX,
    CY,
    EDGE,
    SIG_Q,
    decode_map,
    encode_scan,
    quantize_map,
    quantize_sigma,
)
from sole.encoder.sensors import DEPTH_PITCH, DEPTH_POS, LIDAR_PITCH, LIDAR_POS, lift_points
from sole.encoder.sensors import mount as _mount
from sole.policy.inputs import AGE_SCALE, CAND_OFF, PATCH_K, PATCH_LAMBDA, PATCH_OFF, PATCH_SEP, QUERY_STENCIL
from sole.policy.mdp import MAP_GRID, NOMINAL_PELVIS, PROPRIO_DIM
from sole.policy.networks import Policy, QueryHead

# The MID-360 is mounted upside down. The rotation applies to the raw sensor-frame cloud, so livox_ros_driver2 must
# publish it unrotated (MID360_config.json extrinsic_parameter all 0); onrobot/robot_loop.py ground_check refuses a
# cloud turned twice.
LIDAR_MOUNT = (LIDAR_POS, (torch.pi, LIDAR_PITCH, 0.0))
DEPTH_MOUNT = (DEPTH_POS, (0.0, DEPTH_PITCH, 0.0))  # the D435

CMD_DIM = 3
LOOKUP_FEAT = 2 + len(QUERY_STENCIL) + 1  # per glimpse: (x, y), the stencil's heights, a 5 cm blurred height

# Training arguments of the policies PolicyRuntime runs: name -> (the value it needs, the value when a checkpoint lacks
# the key).
RUNTIME_ARGS = {
    "variant": ("query_ab", None),
    "q_no_safety": (True, False),  # no affordance at the lookups
    "q_coverage": (True, False),
    "q_map": ("full", "none"),  # the query head reads the height map
    "q_safety_map": (False, False),
    "map_back": (0.6, 0.6),
    "q_map_cell": (0.0, 0.0),
    "stencil_heading": (False, False),  # the lookup stencil along the odometry axes
    "no_reg": (True, False),  # no position estimate: the map's age is an input
    "q_patch_no_safety": (False, False),
    "cmd_vel_robot": (False, False),
    "ahead_rule": (False, False),
    "plan": (False, False),
    "q_pointer": (False, False),
    "foot_hint": (False, False),
    "q_oracle_safety": (False, False),
    "q_no_heights": (False, False),
}


def runtime_unsupported(ck: dict) -> list[str]:
    """Why PolicyRuntime (and the onrobot/ runtime) cannot run a checkpoint's policy; empty if it can."""
    a = ck["args"]
    why = [
        f"--{k} {a.get(k, default)!r} (the runtime needs {want!r})"
        for k, (want, default) in RUNTIME_ARGS.items()
        if a.get(k, default) != want
    ]
    if not a.get("perception_model"):
        why.append("no --perception_model: the runtime reads the SOLE encoder's map")
    return why


def touchdown_patch_dim(sigma: bool) -> int:
    """The touchdown patch's inputs per robot: per foot 25 heights, 25 affordances [, 25 sigmas], PATCH_K candidates."""
    return 2 * (len(PATCH_OFF) * (2 + int(sigma)) + 3 * PATCH_K)


def policy_input_dim(k: int, sigma: bool, patch: bool) -> int:
    """The policy network's goal input: the command, k glimpses (with sigma, coverage), the touchdown patch, the age."""
    return CMD_DIM + k * (LOOKUP_FEAT + int(sigma) + 1) + (touchdown_patch_dim(sigma) if patch else 0) + 1


# Scores within PATCH_TIE of the largest count as tied and the first of them is picked (torch.argmax's rule). On
# uniformly holding ground the second and third picks tie three or four ways, and bilinear lookups on a uniform map are
# exact only to an ulp, in a pattern set by each backend's arithmetic (onnxruntime's GridSample picked another tied
# candidate than torch for ~3 % of feet). Float rounding of the scores is ~1e-7; distinct candidates differ by far more
# (affordance steps of 1/15, distances of 0.025).
PATCH_TIE = 1e-6


def _place(pose: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
    """Heading-frame points q (B, n, 2) of a robot at pose (B, >= 3: x, y, heading) -> odometry frame."""
    c, s = pose[:, 2].cos()[:, None], pose[:, 2].sin()[:, None]
    return pose[:, None, :2] + torch.stack((c * q[..., 0] - s * q[..., 1], s * q[..., 0] + c * q[..., 1]), -1)


class PolicyRuntime(nn.Module):
    """The deployable policy: the query head, the glimpses, the touchdown patch (``patch``) and the policy network.
    ``sigma``: the glimpses and the patch also read the heights' sigma."""

    def __init__(self, pi: Policy, qhead: QueryHead, sigma: bool, patch: bool, blur_sigma: float = 0.05):
        super().__init__()
        self.pi, self.qhead = pi, qhead
        self.sigma, self.patch = sigma, patch
        self.patch_no_s = False  # the patch always reads the affordance (scripts/evaluate.py's patch parity asks)
        # the touchdown patch's constants, made as training makes them
        self.register_buffer("patch_off", PATCH_OFF.clone())
        self.register_buffer("cand_off", CAND_OFF.clone())
        self.register_buffer("cand_d2", (CAND_OFF**2).sum(-1))
        self.register_buffer("cand_near", (((CAND_OFF[:, None] - CAND_OFF[None]) ** 2).sum(-1) < PATCH_SEP**2).float())
        self.register_buffer("cand_idx", torch.arange(len(CAND_OFF), dtype=torch.float32))
        self.register_buffer("grid", MAP_GRID.clone())  # the query head's height map points (heading frame)
        self.register_buffer("stencil", torch.tensor(QUERY_STENCIL))
        s = blur_sigma / CELL
        r = int(3 * s) + 1
        x = torch.arange(-r, r + 1, dtype=torch.float32)
        k = torch.exp(-0.5 * (x / s) ** 2)
        self.register_buffer("blur_k", k / k.sum())
        self.blur_r = r

    def _blur(self, mu: torch.Tensor) -> torch.Tensor:
        r, k = self.blur_r, self.blur_k
        h = F.conv2d(F.pad(mu[:, None], (r, r, 0, 0), mode="replicate"), k.view(1, 1, 1, -1))
        return F.conv2d(F.pad(h, (0, 0, r, r), mode="replicate"), k.view(1, 1, -1, 1))[:, 0]

    @staticmethod
    def _sample(grid: torch.Tensor, map_pose: torch.Tensor, w: torch.Tensor, fill: float):
        """Bilinear lookup of grid (B, CX, CY) or (B, C, CX, CY) at odometry-frame points w (B, n, 2) -> (B, n[, C]),
        ``fill`` beyond the map, and whether each point is on it."""
        d = w - map_pose[:, None, :2]
        c, s = map_pose[:, 2].cos()[:, None], map_pose[:, 2].sin()[:, None]
        gx, gy = c * d[..., 0] + s * d[..., 1], -s * d[..., 0] + c * d[..., 1]
        u = (gx - CROP_X[0]) / (CROP_X[1] - CROP_X[0]) * 2 - 1
        v = (gy - CROP_Y[0]) / (CROP_Y[1] - CROP_Y[0]) * 2 - 1
        chans = grid.dim() == 4
        out = F.grid_sample(
            grid if chans else grid[:, None],
            torch.stack((v, u), -1).unsqueeze(1),
            align_corners=False,
            padding_mode="border",
        )[:, :, 0]
        inside = (u.abs() <= EDGE) & (v.abs() <= EDGE)
        out = torch.where(inside[:, None], out, torch.full_like(out, fill))
        return (out.transpose(1, 2) if chans else out[:, 0]), inside

    def _S_at(self, S, map_pose, w, yaw):
        """The affordance for a sole at odometry-frame yaw (B, n) at points w (B, n, 2), between the S_YAWS channels."""
        s, _ = self._sample(S, map_pose, w, 0.5)
        return yaw_interp(s, yaw - map_pose[:, 2:3])

    def touchdown_patches(self, mu, S, sig, map_pose, pose, q2):
        """The touchdown patch for each foot's predicted touchdown ``q2`` (B, 2, 2; heading frame, the query head's
        first two points): a 5 x 5 patch at 5 cm of heights, 2 A - 1 and with ``sigma`` sigma / 0.1 m, then the top
        PATCH_K distinct candidates within 15 cm (offset / 0.15 m, 2 A - 1) -> (B, touchdown_patch_dim). Unknown beyond
        the crop: stance level, A 0.5, sigma 0.5 m. Each greedy pick is the first index of the largest score, taken as a
        one-hot (no data-dependent control flow, the same on every ONNX backend), and the candidates within PATCH_SEP of
        it are suppressed with -1e9."""
        B, nf = q2.shape[:2]
        z, zr = pose[:, 3:4], map_pose[:, 3:4]
        w = _place(pose, (q2[:, :, None, :] + self.patch_off).reshape(B, -1, 2))  # (B, F * 25, 2)
        yaw = pose[:, 2:3].expand(B, w.shape[1])
        h, _ = self._sample(mu, map_pose, w, 0.0)
        rel = (z - (h + zr)).clamp(-0.5, 2.0) - 0.75  # training's literal (= NOMINAL_PELVIS)
        parts = [rel.view(B, nf, -1), (2 * self._S_at(S, map_pose, w, yaw) - 1).view(B, nf, -1)]
        if self.sigma:
            parts.append(self._sample(sig, map_pose, w, 0.5)[0].view(B, nf, -1) / 0.1)
        wc = _place(pose, (q2[:, :, None, :] + self.cand_off).reshape(B, -1, 2))  # (B, F * C, 2)
        sc = self._S_at(S, map_pose, wc, pose[:, 2:3].expand(B, wc.shape[1])).view(B, nf, -1)  # (B, F, C)
        score = sc - PATCH_LAMBDA * self.cand_d2
        idx = self.cand_idx
        picks = []
        for _ in range(PATCH_K):  # a fixed count: unrolled in the graph
            top = score.max(-1, keepdim=True).values
            tied = torch.where(score >= top - PATCH_TIE, idx, torch.full_like(idx, float(len(idx))))
            j = tied.min(-1, keepdim=True).values  # (B, F, 1)
            oh = (idx == j).to(score.dtype)  # (B, F, C)
            off = (oh[..., None] * self.cand_off).sum(-2)  # cand_off[j]
            s_j = (oh * sc).sum(-1, keepdim=True)
            picks.append(torch.cat((off / 0.15, 2 * s_j - 1), -1))  # (B, F, 3)
            near = (oh[..., None] * self.cand_near).sum(-2) > 0.5  # cand_near[j]
            score = torch.where(near, torch.full_like(score, -1e9), score)
        parts.append(torch.cat(picks, -1))
        return torch.cat(parts, -1).flatten(1)

    def forward(self, obs_hist, cmd_obs, mu, S, map_pose, pose, sig=None, age=None):
        """-> the action (B, 29) and the lookup points (B, K, 2) in the heading frame."""
        B = obs_hist.shape[0]
        af = (age.float() / AGE_SCALE)[:, None]
        z = pose[:, 3:4]
        zr = map_pose[:, 3:4]
        # the query head's view: heights on its map
        wg = _place(pose, self.grid.expand(B, -1, -1))
        h, _ = self._sample(mu, map_pose, wg, 0.0)
        hmap = (z - (h + zr)).clamp(-0.5, 2.0) - NOMINAL_PELVIS
        qloc = self.qhead(obs_hist, cmd_obs, hmap, af)  # (B, K, 2), heading frame
        # each glimpse: (x, y), the stencil's heights (along the odometry axes) and a 5 cm blurred height, [sigma],
        # coverage
        w = _place(pose, qloc)
        K = w.shape[1]
        hs, _ = self._sample(mu, map_pose, (w[:, :, None] + self.stencil).reshape(B, -1, 2), 0.0)
        hb, inside = self._sample(self._blur(mu), map_pose, w, 0.0)
        hrel = (z[..., None] - (torch.cat((hs.view(B, K, -1), hb[..., None]), -1) + zr[..., None])).clamp(
            -0.5, 2.0
        ) - NOMINAL_PELVIS
        f = [qloc, hrel]
        if self.sigma:
            f.append(self._sample(sig, map_pose, w, 0.5)[0][..., None])
        f.append(inside.float()[..., None])
        # the policy's goal: the command, the lookups, the touchdown patch, the map's age
        pt = (self.touchdown_patches(mu, S, sig, map_pose, pose, qloc[:, :2]),) if self.patch else ()
        goal = torch.cat((cmd_obs, torch.cat(f, -1).flatten(1)) + pt + (af,), -1)
        if not self.patch:  # the affordance unread: a zero-weight use keeps S an input of the exported graph
            goal = goal + 0.0 * S.flatten(1)[:, :1]
        return self.pi(obs_hist, goal), qloc

    @staticmethod
    def from_checkpoint(path: str, device: str = "cpu") -> PolicyRuntime:
        """The deployable policy of a policy checkpoint (scripts/train_policy.py)."""
        ck = torch.load(path, map_location=device, weights_only=False)
        a = ck["args"]
        why = runtime_unsupported(ck)
        if why:
            raise ValueError(f"{path}: the deployable runtime cannot run this policy: " + "; ".join(why))
        K, H, sigma, patch = a.get("k_queries", 8), a["hist"], bool(a.get("q_sigma", False)), bool(a.get("q_patch"))
        pi = Policy(
            PROPRIO_DIM,
            policy_input_dim(K, sigma, patch),
            hist=H,
            dec_hidden=[int(x) for x in a["dec_hidden"].split(",")],
        )
        pi.load_state_dict(ck["pi"])
        qh = QueryHead(PROPRIO_DIM, H, K, map_dim=MAP_GRID.shape[0], x_range=(-a.get("q_back", 0.4), 1.2), extra=1)
        qh.load_state_dict(ck["qhead"])
        return PolicyRuntime(pi, qh, sigma=sigma, patch=patch).to(device).eval()


def sensor_to_pelvis(pts: torch.Tensor, R_rel: torch.Tensor, mount) -> torch.Tensor:
    """Points (n, m, 3) in a head sensor's frame -> relative to the pelvis, in its heading frame (gravity up), given the
    torso's attitude R_rel (n, 3, 3) in that frame (the IMU's roll / pitch and the waist's yaw) and the sensor's
    mount."""
    o, Rs = _mount(R_rel, torch.zeros(R_rel.shape[0], 3, device=R_rel.device), *mount)
    return o[:, None] + (Rs[:, None] @ pts[..., None]).squeeze(-1)


def encoder_unsupported(a: dict) -> list[str]:
    """Why the deployed encoder step cannot run an encoder checkpoint with training args ``a``; empty if it can."""
    why = []
    if not a.get("motion"):
        why.append("not a --motion encoder (the robot has no odometry stage)")
    if not a.get("imu"):
        why.append("not trained with --imu (the gyro's turn as the motion guess)")
    if not a.get("yaw_cond"):
        why.append("no --yaw_cond (the runtime reads the affordance at the S_YAWS sole yaws)")
    if a.get("encoder", "voxel") != "voxel" or a.get("voxel_split"):
        why.append("voxel_counts counts both sensors' points together in one voxel grid")
    return why


def load_encoder(path: str, device: str = "cpu") -> tuple[SoleEncoder, dict]:
    """The SOLE encoder of a checkpoint (scripts/train_encoder.py), frozen, and its training args."""
    ck = torch.load(path, map_location=device, weights_only=False)
    a = ck["args"]
    check_encoder_layout(a, path)
    why = encoder_unsupported(a)
    if why:
        raise ValueError(f"{path}: the deployable encoder step cannot run this encoder: " + "; ".join(why))
    model = SoleEncoder.from_args(a)
    model.load_state_dict(ck["model"])
    model = model.to(device).eval()
    for prm in model.parameters():
        prm.requires_grad_(False)
    return model, a


class PerceptionRuntime(nn.Module):
    """The SOLE encoder as it runs on the robot, one call per scan: the LiDAR's and the depth camera's points in their
    own frames, the torso's attitude in the pelvis's heading frame and the gyro's yaw change since the robot's last scan
    in; the quantized map the policy reads out. Keeps each robot's memory. ``sigma``: also the heights' sigma."""

    def __init__(self, model: SoleEncoder, args: dict, n: int, bf16: bool = True, sigma: bool = False):
        super().__init__()
        self.model, self.a, self.bf16, self.sigma = model, args, bf16, sigma
        dev = next(model.parameters()).device
        self.register_buffer(
            "h", torch.zeros(n, model.trunk.ch, NX, NY, device=dev, dtype=torch.bfloat16 if bf16 else torch.float32)
        )
        self.register_buffer("d_prev", torch.zeros(n, 4, device=dev))
        self.register_buffer("started", torch.zeros(n, dtype=torch.bool, device=dev))
        self.register_buffer("nominal_td", torch.tensor(NOMINAL_COND[:TD_DIM], device=dev))

    def reset(self, ids: torch.Tensor):
        self.h[ids], self.d_prev[ids], self.started[ids] = 0, 0.0, False

    @torch.no_grad()
    def forward(self, ids, lidar, lidar_ok, depth, depth_ok, R_rel, turn):
        """Robots ``ids`` (n,) scan: LiDAR points (n, l, 3) with validity (n, l), depth points (n, m, 3) with validity
        (either sensor may be None), R_rel (n, 3, 3), turn (n,) [rad] -> their maps mu (n, CX, CY), S (n, 4, CX, CY)
        [, sig (n, CX, CY) with ``sigma``]."""
        assert lidar is not None or depth is not None, "PerceptionRuntime: no sensor"
        n, dev = len(ids), R_rel.device
        parts = [] if lidar is None else [(sensor_to_pelvis(lidar, R_rel, LIDAR_MOUNT)[:, None], lidar_ok[:, None], 0)]
        if depth is not None:
            parts.append((sensor_to_pelvis(depth, R_rel, DEPTH_MOUNT)[:, None], depth_ok[:, None], 1))
        zero, z3 = torch.zeros(n, 1, device=dev), torch.zeros(n, 1, 3, device=dev)
        rig = {
            "p": z3,
            "R": R_rel[:, None],
            "psi": zero,
            "age": zero,
            "p_odom": z3,
            "dpsi_odom": zero,
            "p_now": z3[:, 0],
            "psi0": zero[:, 0],
            "zr": torch.full((n,), -NOMINAL_PELVIS, device=dev),
        }
        P = lift_points(parts, rig)
        h, d, mu, lv, S = encode_scan(
            self.model,
            self.h[ids].float(),
            self.d_prev[ids],
            P,
            self.started[ids],
            turn,
            True,
            self.nominal_td,
            self.bf16,
        )
        self.h[ids], self.d_prev[ids], self.started[ids] = h.to(self.h.dtype), d, True
        return quantize_map(mu, S, True) + ((quantize_sigma(lv)[1],) if self.sigma else ())

    @staticmethod
    def from_checkpoint(
        path: str, n: int, device: str = "cpu", bf16: bool = True, sigma: bool = False, ahead=None
    ) -> PerceptionRuntime:
        """``ahead`` is accepted for old callers and must be None."""
        assert ahead is None, "the deployed encoder has no ahead rule"
        model, a = load_encoder(path, device)
        return PerceptionRuntime(model, a, n, bf16, sigma)


def voxel_counts(pts: torch.Tensor, ok: torch.Tensor, nz: int, dz: float) -> torch.Tensor:
    """The encoder's voxel input at a fixed size: points (B, n, 3) relative to the pelvis in its heading frame with
    validity (B, n) -> log point counts (B, nz, NX, NY) per cell and height bin. Invalid points and points off the grid
    add zero instead of being dropped, so the graph has no variable-length lists (ONNX / TensorRT)."""
    B, n = ok.shape
    x, y, z = pts[..., 0], pts[..., 1], pts[..., 2] + NOMINAL_PELVIS  # above the stance ground
    inside = (
        ok
        & (x >= GRID_X0)
        & (x < GRID_X0 + NX * CELL)
        & (y >= GRID_Y0)
        & (y < GRID_Y0 + NY * CELL)
        & (z > H_CLAMP[0] - 0.5)
        & (z < H_CLAMP[1] + 0.5)
    )
    ix = ((x - GRID_X0) / CELL).long().clamp(0, NX - 1)
    iy = ((y - GRID_Y0) / CELL).long().clamp(0, NY - 1)
    iz = ((z - H_CLAMP[0]) / dz).long().clamp(0, nz - 1)
    b = torch.arange(B, device=pts.device)[:, None].expand(B, n)
    flat = ((b * NX + ix) * NY + iy) * nz + iz
    v = torch.zeros(B * NX * NY * nz, device=pts.device).index_add(0, flat.reshape(-1), inside.float().reshape(-1))
    return torch.log1p(v).view(B, NX, NY, nz).permute(0, 3, 1, 2)


def _upsample_matrix(n_in: int, n_out: int) -> torch.Tensor:
    """(n_out, n_in): bilinear up-sampling weights along one axis (F.interpolate, align_corners False), as a matrix."""
    e = torch.eye(n_in).view(n_in, 1, n_in, 1)
    return F.interpolate(e, size=(n_out, 1), mode="bilinear", align_corners=False)[:, 0, :, 0].T.contiguous()


class SigmaMap(nn.Module):
    """sole.encoder.online.quantize_sigma(lv)[1] in ops every backend runs alike: the ceil-mode 2 x 2 average as zero
    padding, a sum in avg_pool2d's order (row by row) and the division by each window's cell count; the int8 steps of
    SIG_Q; the bilinear up-sampling to the crop as two constant matrices (no Resize / AveragePool ceil_mode in the
    graph). lv (B, CX, CY) -> sigma (B, CX, CY) [m]."""

    def __init__(self):
        super().__init__()
        hx, hy = (CX + 1) // 2, (CY + 1) // 2
        cnt = F.pad(torch.ones(1, CX, CY), (0, CY % 2, 0, CX % 2))
        self.register_buffer(
            "cnt", ((cnt[:, 0::2, 0::2] + cnt[:, 0::2, 1::2]) + cnt[:, 1::2, 0::2]) + cnt[:, 1::2, 1::2]
        )
        self.register_buffer("wx", _upsample_matrix(hx, CX))
        self.register_buffer("wyT", _upsample_matrix(hy, CY).T.contiguous())

    def forward(self, lv: torch.Tensor) -> torch.Tensor:
        c = F.pad((0.5 * lv).exp(), (0, CY % 2, 0, CX % 2))  # zeros: the ceil-mode windows' missing cells add nothing
        avg = (((c[:, 0::2, 0::2] + c[:, 0::2, 1::2]) + c[:, 1::2, 0::2]) + c[:, 1::2, 1::2]) / self.cnt
        qs = (avg / SIG_Q).round().clamp(0, 254) - 127
        return self.wx @ ((qs + 127) * SIG_Q) @ self.wyT


class PerceptionStep(nn.Module):
    """The encoder step as a fixed-size graph for export: memory h (B, C, NX, NY), last motion d_prev (B, 4), the scan's
    voxel counts e (B, nz, NX, NY) (voxel_counts; the robot computes them on the CPU), the gyro's turn (B,) and started
    (B,) (0 at a robot's first scan) -> the new h and d, and the map mu, S quantized as the policy reads it. The carried
    memory is computed for every robot and kept where started. ``sigma``: also the heights' sigma (SigmaMap), a fifth
    output."""

    def __init__(self, model: SoleEncoder, sigma: bool = False):
        super().__init__()
        assert hasattr(model.trunk.enc, "nz") and model.trunk.motion is not None, (
            "a --motion encoder with voxel point features"
        )
        assert not model.trunk.enc.split, "voxel_counts counts both sensors together"
        self.model = model
        self.register_buffer("nominal_td", torch.tensor(NOMINAL_COND[:TD_DIM]))
        self.sig = SigmaMap() if sigma else None

    def forward(self, h, d_prev, e, turn, started):
        tr = self.model.trunk
        old = started > 0.5
        guess = torch.cat((d_prev[:, :2], turn[:, None], d_prev[:, 3:]), -1)
        h_c, d_c = tr.carry(h, e, guess)
        h = torch.where(old[:, None, None, None], h_c, h)
        d = torch.where(old[:, None], d_c, torch.zeros_like(d_c))
        h = tr.gru(tr.inject(e, d[:, 3]), h)
        mu, lv, S = decode_map(self.model, h, True, self.nominal_td, False)
        mu, S = quantize_map(mu, S, True)
        return (h, d, mu, S) + ((self.sig(lv),) if self.sig is not None else ())
