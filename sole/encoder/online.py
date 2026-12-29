"""The SOLE encoder in the policy's training loop and evaluation: what the policy sees of the terrain on the robot.

``OnlinePerception`` runs a frozen encoder for every environment. Each robot scans every ``period`` control steps
(staggered across robots: 10 Hz at period 5, and right after a reset), its head MID-360 and D435 rendered on the
simulator's heightfield with the encoder's own training sensor model (sensors.sensor_robot / sensor_frames, drawn per
robot at every reset), and the encoder's memory is carried by the ego-motion it estimates. The decoded map (height
relative to the stance ground, its sigma, and the affordance A at the nominal touchdown for four sole yaws) is cropped
to the region the policy's lookups read, published after the robot's map latency, and kept per scan in a ring on the
GPU (int8), so the dynamics model's imagination gives each imagined rollout the map the robot had at its start. The
scans run at fixed sizes without host reads (fastscan.py; one read per step counts the robots due, for the batches
beyond the first). The robot has no position estimate: the policy reads each map from where the robot was at its scan.

``PerceivedMap`` answers the policy's lookups in world coordinates from a batch of such maps. The dynamics model, the
critic and the rewards keep the true terrain: only the policy has to run on the robot.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
import warp as wp

import sole.encoder.fastscan as fastscan
from sole.affordance.label_model import NOMINAL_COND, NOMINAL_PELVIS, nominal_affordance
from sole.encoder.grid import CELL, GRID, GRID_X0, GRID_Y0, NX, NY
from sole.encoder.model import (
    S_YAWS,
    TD_DIM,
    SoleEncoder,
    check_encoder_layout,
    check_encoder_sensors,
    check_encoder_surface,
    yaw_interp,
)
from sole.encoder.sensors import DEPTH_RES, gyro_turn, imu_attitude_err, sensor_frames, sensor_robot

# the crop the policy reads: its lookup box (x -0.4..1.2, y -0.6..0.6 in the heading frame) with room for the stencil
# and the glimpses, and for the robot moving through a 0.64 s imagined rollout at up to 1 m/s (imagination reads the map
# of its start)
CROP_X, CROP_Y = (-0.6, 2.0), (-1.0, 1.0)
CONTROL_DT = 0.02  # [s]
CI0, CI1 = round((CROP_X[0] - GRID_X0) / CELL), round((CROP_X[1] - GRID_X0) / CELL)
CJ0, CJ1 = round((CROP_Y[0] - GRID_Y0) / CELL), round((CROP_Y[1] - GRID_Y0) / CELL)
CX, CY = CI1 - CI0, CJ1 - CJ0
H_Q = 1.0 / 127.0  # [m] height quantum of the stored crops (int8 over -1..1 m)
# a lookup is on the crop up to this (normalized) coordinate: the query head's map starts on the crop's back edge, so
# without a position estimate float rounding would put that row on or off the map at random (1e-4: 0.13 mm)
EDGE = 1.0 + 1e-4
SIG_Q = 0.5 / 254.0  # [m] quantum of the stored height sigma (int8 over 0..0.5 m)


def _sig_up(c: torch.Tensor) -> torch.Tensor:
    """Half-resolution sigma (B, 1, ~CX/2, ~CY/2) -> the crop grid (B, CX, CY). Sigma is smooth, and a third
    full-resolution channel in the ring would hold another ~4.6 GB at 4096 robots."""
    return F.interpolate(c, size=(CX, CY), mode="bilinear", align_corners=False)[:, 0]


@wp.kernel(enable_backward=False)
def _take_rows(take: wp.array[wp.bool], slot: wp.array[wp.int64], queue: wp.array3d[float], out: wp.array2d[float]):
    """out[i] = queue[slot[i], i] in the rows ``take``."""
    i, k = wp.tid()
    if take[i]:
        out[i, k] = queue[int(slot[i]), i, k]


def _index(d: dict, ids) -> dict:
    return {
        k: _index(v, ids) if isinstance(v, dict) else tuple(x[ids] for x in v) if isinstance(v, tuple) else v[ids]
        for k, v in d.items()
    }


class PerceivedMap:
    """A batch of perceived crops: heights ``mu`` (B, CX, CY) relative to the stance ground ``zr`` (B,) and the
    affordance ``S`` (B, 4, CX, CY) for soles at the S_YAWS yaws (or (B, CX, CY) along the heading), in the heading
    frame of the scan pose (``xy`` (B, 2), ``psi`` (B,)), and optionally the heights' standard deviation ``sig`` (B,
    CX, CY) [m]. Callable like a HeightMap: world xy (B, ..., 2) -> world heights (B, ...); differentiable in xy
    (bilinear)."""

    def __init__(
        self,
        mu: torch.Tensor,
        S: torch.Tensor,
        xy: torch.Tensor,
        psi: torch.Tensor,
        zr: torch.Tensor,
        sig: torch.Tensor | None = None,
    ):
        self.mu, self.S, self.xy, self.psi, self.zr, self.sig = mu, S, xy, psi, zr, sig

    def _uv(self, xy: torch.Tensor) -> torch.Tensor:
        """World xy (B, ..., 2) -> crop coordinates in [-1, 1] (B, n, 2) as (rows x, columns y)."""
        B = xy.shape[0]
        d = xy.reshape(B, -1, 2) - self.xy[:, None]
        c, s = self.psi.cos()[:, None], self.psi.sin()[:, None]
        gx, gy = c * d[..., 0] + s * d[..., 1], -s * d[..., 0] + c * d[..., 1]
        return torch.stack(
            ((gx - CROP_X[0]) / (CROP_X[1] - CROP_X[0]) * 2 - 1, (gy - CROP_Y[0]) / (CROP_Y[1] - CROP_Y[0]) * 2 - 1), -1
        )

    def covered(self, xy: torch.Tensor) -> torch.Tensor:
        """1 where the map has the point, 0 beyond its edge (B, ...)."""
        uv = self._uv(xy)
        return (uv.abs() <= EDGE).all(-1).float().reshape(xy.shape[:-1])

    def _sample(self, grid: torch.Tensor, xy: torch.Tensor, fill: float) -> torch.Tensor:
        """Bilinear lookup of ``grid`` (B, CX, CY), or (B, C, CX, CY) -> (B, ..., C); beyond the map's edge ``fill``
        (unknown), not the edge cells repeated: imagination acts on its start's map for 0.64 s."""
        uv = self._uv(xy)
        g = torch.stack((uv[..., 1], uv[..., 0]), -1).unsqueeze(1)  # grid_sample: last coordinate indexes the rows (x)
        chans = grid.dim() == 4
        out = F.grid_sample(grid if chans else grid[:, None], g, align_corners=False, padding_mode="border")[
            :, :, 0
        ]  # (B, C, n)
        inside = (uv.abs() <= EDGE).all(-1)[:, None]
        out = torch.where(inside, out, torch.full_like(out, fill))
        return out.transpose(1, 2).reshape(*xy.shape[:-1], -1) if chans else out[:, 0].reshape(xy.shape[:-1])

    def __call__(self, xy: torch.Tensor) -> torch.Tensor:
        return self._sample(self.mu, xy, 0.0) + self.zr.reshape(-1, *([1] * (xy.dim() - 2)))  # unknown: stance level

    def safety(self, xy: torch.Tensor, yaw: torch.Tensor | None = None) -> torch.Tensor:
        """The affordance at world points (B, ...) for a sole at world yaw ``yaw`` (B, ...) (default: the map's
        heading)."""
        if self.S.dim() == 3:
            return self._sample(self.S, xy, 0.5)
        S4 = self._sample(self.S, xy, 0.5)  # (B, ..., 4)
        rel = torch.zeros_like(S4[..., 0]) if yaw is None else yaw - self.psi.reshape(-1, *([1] * (yaw.dim() - 1)))
        return yaw_interp(S4, rel)

    def uncertainty(self, xy: torch.Tensor) -> torch.Tensor:
        return self._sample(self.sig, xy, 0.5)

    def blurred(self, sigma_m: float, with_S: bool = False) -> PerceivedMap:
        """Heights blurred by a Gaussian of ``sigma_m`` [m] (smooth slopes for the lookups' gradient); ``with_S``: the
        affordance too."""
        s = sigma_m / CELL
        r = int(3 * s) + 1
        x = torch.arange(-r, r + 1, device=self.mu.device, dtype=torch.float32)
        k = torch.exp(-0.5 * (x / s) ** 2)
        k = k / k.sum()

        def blur(m):  # (B, C, CX, CY)
            c = m.shape[1]
            m = F.conv2d(F.pad(m, (r, r, 0, 0), mode="replicate"), k.view(1, 1, 1, -1).expand(c, 1, 1, -1), groups=c)
            return F.conv2d(F.pad(m, (0, 0, r, r), mode="replicate"), k.view(1, 1, -1, 1).expand(c, 1, -1, 1), groups=c)

        h = blur(self.mu[:, None])
        S = self.S if not with_S else (blur(self.S) if self.S.dim() == 4 else blur(self.S[:, None])[:, 0])
        return PerceivedMap(h[:, 0], S, self.xy, self.psi, self.zr, self.sig)

    def index(self, i) -> PerceivedMap:
        return PerceivedMap(
            self.mu[i], self.S[i], self.xy[i], self.psi[i], self.zr[i], None if self.sig is None else self.sig[i]
        )


class TrueMap:
    """The true terrain behind PerceivedMap's interface (scripts/evaluate.py --true_map / --q_compare): exact heights,
    the label model's affordance on the true terrain (the encoder's target), full coverage and a fixed height sigma
    ``sig`` [m] (None: the run reads no sigma). No ``blurred``: blurring the whole world's heightfield every step is too
    slow, so callers pass ``with_heights(hm.blurred(...))`` made once."""

    def __init__(self, hm, hm_stab, stab, z_ref: torch.Tensor, sig: float | None = None):
        self.hm, self.hm_stab, self.stab, self.zr, self.sig_m = hm, hm_stab, stab, z_ref, sig
        self.sig = None if sig is None else True

    def _per_point(self, v: torch.Tensor, xy: torch.Tensor) -> torch.Tensor:
        return v.reshape(-1, *([1] * (xy.dim() - 2))).expand(xy.shape[:-1])

    def covered(self, xy: torch.Tensor) -> torch.Tensor:
        return torch.ones(xy.shape[:-1], device=xy.device)

    def __call__(self, xy: torch.Tensor) -> torch.Tensor:
        return self.hm(xy)

    def safety(self, xy: torch.Tensor, yaw: torch.Tensor) -> torch.Tensor:
        return nominal_affordance(self.stab, self.hm_stab, xy, yaw, self._per_point(self.zr, xy))

    def uncertainty(self, xy: torch.Tensor) -> torch.Tensor:
        return torch.full(xy.shape[:-1], self.sig_m, device=xy.device)

    def with_heights(self, hm) -> TrueMap:
        return TrueMap(hm, self.hm_stab, self.stab, self.zr, self.sig_m)


def decode_map(model, h: torch.Tensor, orient: bool, nominal_td: torch.Tensor, bf16: bool):
    """Memory ``h`` (n, C, NX, NY) -> the crop the policy reads: heights mu, log-variance lv (n, CX, CY) and the
    affordance S (n[, 4], CX, CY), float; S for a nominal touchdown at every S_YAWS yaw (``orient``) in one call
    (heights do not depend on the yaw)."""
    n = h.shape[0]
    with torch.autocast("cuda", torch.bfloat16, enabled=bf16):
        feat = model.trunk.decode(h)
        td = nominal_td.expand(n, -1)
        if orient:
            k = len(S_YAWS)
            yaws = torch.tensor(S_YAWS, device=h.device).repeat_interleave(n)
            mu, lv, s = model.head(feat.repeat(k, 1, 1, 1), td.repeat(k, 1), yaws)
            mu, lv, s = mu[:n], lv[:n], s.view(k, n, *s.shape[1:]).transpose(0, 1)
        else:
            mu, lv, s = model.head(feat, td)
    mu, lv, s = mu.float(), lv.float(), s.float()
    return mu[:, CI0:CI1, CJ0:CJ1], lv[:, CI0:CI1, CJ0:CJ1], torch.sigmoid(s)[..., CI0:CI1, CJ0:CJ1]


def encode_scan(
    model,
    h: torch.Tensor,
    d_prev: torch.Tensor,
    P: dict,
    old: torch.Tensor,
    turn: torch.Tensor,
    orient: bool,
    nominal_td: torch.Tensor,
    bf16: bool,
):
    """One scan of the encoder: its memory ``h`` (n, C, NX, NY) is carried by the motion it predicts from the last
    one ``d_prev`` (n, 4) turned by the gyro's ``turn`` (n,) for the robots ``old`` (n,) that keep it, the scan's
    points ``P`` (sensors.lift_points) go in, and the map comes out. -> h, d, and decode_map's mu, lv, S. The
    deployed runtime's step (sole.deploy.runtime.PerceptionRuntime)."""
    tr = model.trunk
    n = h.shape[0]
    with torch.autocast("cuda", torch.bfloat16, enabled=bf16):  # the networks in bf16: ~2x faster
        e = tr.points(P)
        d = torch.zeros(n, 4, device=h.device)
        if bool(old.any()):
            guess = torch.cat((d_prev[:, :2], turn[:, None], d_prev[:, 3:]), -1)
            h_old, d_old = tr.carry(h[old], e[old], guess[old])
            h[old], d[old] = h_old.float(), d_old.float()
        x = tr.inject(e, d[:, 3])
        h = tr.gru(x, h)
    return (h, d, *decode_map(model, h, orient, nominal_td, bf16))


def quantize_sigma(lv: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """The heights' sigma as the replay ring stores it: from decode_map's log-variance ``lv`` (n, CX, CY) -> (int8 codes
    (n, ~CX/2, ~CY/2) at half resolution in steps of SIG_Q, the sigma the policy reads (n, CX, CY), up-sampled from
    them). OnlinePerception and the deployed runtime share it."""
    c = F.avg_pool2d((0.5 * lv).exp()[:, None], 2, ceil_mode=True)
    qs = (c[:, 0] / SIG_Q).round().clamp(0, 254) - 127
    return qs.to(torch.int8), _sig_up(((qs + 127) * SIG_Q)[:, None])


def quantize_map(mu: torch.Tensor, S: torch.Tensor, orient: bool):
    """The map as the replay ring stores it (int8 heights in steps of H_Q over +-127 H_Q; S in 4 bits with the yaw
    channels, else 8): what the policy acts on, so acting and imagination read the same map."""
    mu = (mu / H_Q).round().clamp(-127, 127) * H_Q
    S = (S * 15).round() / 15 if orient else ((S * 254 - 127).round() + 127) / 254
    return mu, S


def _decode_crop(model, h: torch.Tensor, nominal_td: torch.Tensor, fast: bool, bf16: bool = True):
    """decode_map (four yaws) for the training loop. ``fast`` (compiled runs, bf16): the head's 1 x 1 layers on the
    crop's cells only (half the grid), the first affordance layer's feature part once for the four yaws (the touchdown
    and yaw inputs are the same at every cell: a bias per yaw), its later layers on the four as one batch: the same
    products as decode_map's convolutions (inputs and weights rounded as autocast rounds them, sums in fp32, each
    layer's output rounded to bf16) summed in another order, so S moves by a 4-bit step at ~0.5 % of cells."""
    if not fast:
        return decode_map(model, h, True, nominal_td, bf16)
    head = model.head
    with torch.autocast("cuda", torch.bfloat16):
        f = model.trunk.decode(h)[..., CI0:CI1, CJ0:CJ1]
        hv = head.h(f)
        mu, lv = hv[:, 0] / 5.0, hv[:, 1] - 7.0
    bf = torch.bfloat16
    c = f.shape[1]
    l1, l2, l3 = head.s[0], head.s[2], head.s[4]
    W1 = l1.weight[:, :, 0, 0].to(bf).float()  # (hidden, c + TD_DIM + 2), as autocast casts it
    yaws = torch.tensor(S_YAWS, device=h.device)
    t = torch.cat(((nominal_td * head.td_scale).expand(len(S_YAWS), -1), torch.stack((yaws.cos(), yaws.sin()), -1)), -1)
    bias = t.to(bf).float() @ W1[:, c:].T + l1.bias.to(bf).float()  # (yaws, hidden) fp32
    x = torch.mm(f.permute(0, 2, 3, 1).reshape(-1, c), W1[:, :c].T.to(bf), out_dtype=torch.float32)  # (cells, hidden)
    x = torch.relu((x[:, None] + bias).to(bf))  # (cells, yaws, hidden)
    x = torch.relu(F.linear(x, l2.weight[:, :, 0, 0].to(bf), l2.bias.to(bf)))
    s = F.linear(x, l3.weight[:, :, 0, 0].to(bf), l3.bias.to(bf))[..., 0]  # (cells, yaws)
    s = s.view(f.shape[0], f.shape[2], f.shape[3], -1).permute(0, 3, 1, 2)
    return mu.float(), lv.float(), torch.sigmoid(s.float())


@torch.library.custom_op("sole::grid_sample_zeros", mutates_args=())
def _grid_sample(h: torch.Tensor, g: torch.Tensor) -> torch.Tensor:
    """F.grid_sample (bilinear, zeros outside), opaque to torch.compile: Inductor's decomposition of it into gathers ran
    ~8x slower than the native kernel on the (n, 32, 80, 80) memory."""
    return F.grid_sample(h, g, align_corners=False, padding_mode="zeros")


@_grid_sample.register_fake
def _(h, g):
    return h.new_empty(h.shape[0], h.shape[1], g.shape[1], g.shape[2])


_GRID: dict = {}


def _warp_state(
    h: torch.Tensor, xy0: torch.Tensor, psi0: torch.Tensor, xy1: torch.Tensor, psi1: torch.Tensor
) -> torch.Tensor:
    """model.warp_state (the same arithmetic) with the grid on the device once and the sampling through _grid_sample."""
    key = str(h.device)
    if key not in _GRID:
        _GRID[key] = GRID.to(h.device)
    G = _GRID[key]
    c1, s1 = psi1.cos()[:, None, None], psi1.sin()[:, None, None]
    w = (
        xy1[:, None, None]
        + torch.stack((c1 * G[..., 0] - s1 * G[..., 1], s1 * G[..., 0] + c1 * G[..., 1]), -1)
        - xy0[:, None, None]
    )
    c0, s0 = psi0.cos()[:, None, None], psi0.sin()[:, None, None]
    gx, gy = c0 * w[..., 0] + s0 * w[..., 1], -s0 * w[..., 0] + c0 * w[..., 1]
    g = torch.stack(((gy - GRID_Y0) / (NY * CELL) * 2 - 1, (gx - GRID_X0) / (NX * CELL) * 2 - 1), -1)
    return _grid_sample(h.float(), g.float())


def _warp_motion(h: torch.Tensor, d: torch.Tensor) -> torch.Tensor:
    z = torch.zeros_like(d[:, 0])
    return _warp_state(h, torch.stack((z, z), -1), z, d[:, :2], d[:, 2])


def _carry(tr, h: torch.Tensor, e: torch.Tensor, guess: torch.Tensor, iters: int = 2):
    """RecurrentTrunk.carry with MotionHead.forward inlined (the same arithmetic), its warps through _warp_state."""
    m, d = tr.motion, guess
    for _ in range(iters):
        f = m.net(torch.cat((_warp_motion(h, d), e), 1))
        d = d + m.out(torch.cat((f, d / m.scale), -1)) * m.scale
    return _warp_motion(h, d), d


def _blend(dst: dict, src: dict, m: torch.Tensor):
    """dst's first len(m) rows take src's where ``m`` (in place; nested dicts and tuples as sensor_robot makes them)."""
    for k, v in src.items():
        if isinstance(v, dict):
            _blend(dst[k], v, m)
            continue
        for d_, s_ in zip(dst[k], v) if isinstance(v, tuple) else ((dst[k], v),):
            d_[: len(m)] = torch.where(m.view(-1, *([1] * (s_.dim() - 1))), s_, d_[: len(m)])


class OnlinePerception:
    def __init__(
        self,
        path: str,
        N: int,
        buffer_steps: int,
        device: str,
        period: int = 5,
        seed: int = 0,
        *,
        chunk: int = 512,
        sigma: bool = False,
        latency: tuple = (0, 0),
        ideal: bool = False,
        fresh_cap: int | None = None,
        compile: bool = False,
        graph: bool | None = None,
        bf16: bool = True,
        odo_jumps: bool = False,
        lat_tail: tuple = (0.0, 0),
        est_reg: bool = True,
        reg: str = "none",
    ):
        """The encoder checkpoint ``path`` for ``N`` robots, a ring of maps for ``buffer_steps`` control steps of
        replay. ``period``: control steps between a robot's scans. ``sigma``: the heights' sigma too (the policy reads
        it). ``latency`` (lo, hi) control steps: a scan's map reaches the policy that many steps after the scan (drawn
        per robot and episode; on the robot: odometry, the encoder and the transfer, on top of the scan period); a
        reset's first scan is published at once. ``ideal``: noise-free sensors (``_sensors``).

        Scan schedule: robot i scans at the steps t with t % period == phase[i], and at once when its episode begins,
        which sets its phase to t % period, so its next scan is a full period later (the sweep's motion, the gyro's
        bias and the motion head take scans 0.1 s apart). Not at the run's first step: every robot begins then and
        keeps its staggered phase i % period, or the ``phase`` assigned before it (one phase for all would put every
        scan in one step of five).

        Fixed shapes: the robots due each step (their phase's, ~N / period with random resets, and those whose episode
        begins) are packed in one batch of ceil(N / period) + ``fresh_cap`` (default N / 64), padded with a scratch row,
        and those beyond it in batches of ``fresh_cap`` (a mass reset puts many robots in one phase: one host read per
        step counts the robots due, ``fresh_batches`` the batches beyond the first). Batches are processed ``chunk``
        robots at a time (memory). Every per-robot tensor has a scratch row N that padded batch rows read and write.
        ``compile``: the networks and the scans' arithmetic through torch.compile (static shapes). ``graph`` (default:
        with ``compile`` on a GPU): each step replayed as CUDA graphs after two eager steps (the same kernels and random
        numbers; the graphs keep their intermediates, a few GB). ``bf16``: the networks in bf16 on a GPU (~2x faster;
        compiled runs need it).

        ``odo_jumps``, ``lat_tail``, ``est_reg`` and ``reg`` take only their defaults here: no odometry slips, no late
        sweeps, and no position estimate (reg "none")."""
        assert not odo_jumps and not (lat_tail and lat_tail[0] > 0) and reg == "none", (
            "odometry slips, late sweeps and a position estimate are not supported"
        )
        assert bf16 or not compile, "the compiled decode computes in bf16"
        ck = torch.load(path, map_location=device)
        self.a = a = ck["args"]
        check_encoder_layout(a, path)  # its map grid is this code's
        check_encoder_sensors(a, path)  # its sensors are this code's
        check_encoder_surface(a, path)  # the terrain surface it was trained on (a warning)
        self.depth_res = DEPTH_RES
        self.model = SoleEncoder.from_args(a).to(device).eval()
        self.model.load_state_dict(ck["model"])
        for p in self.model.parameters():
            p.requires_grad_(False)
        self.N, self.dev, self.period, self.chunk, self.bf16 = N, device, period, chunk, bf16
        N1 = N + 1  # row N: scratch, read and written by the padding of batches
        self.gen = torch.Generator(device=device).manual_seed(seed)
        self.h = torch.zeros(N1, self.model.trunk.ch, NX, NY, device=device, dtype=torch.bfloat16)
        # each robot's scan step mod period (set by its resets). A plain attribute: a caller may assign another (N,)
        # tensor (scripts/evaluate.py aligns its DR sets' phases before the first step); step() copies it into
        # ``_phase``, the buffer the steps and their CUDA graphs read
        self.phase = self._phase = torch.arange(N, device=device) % period
        G = -(-N // period)
        self.C = fresh_cap or max(16, N // 64)
        # the first batch (the robots due: a phase's share and C more) in pieces of one size, at most ``chunk``, padded
        self.M = M = G + self.C
        m = -(-M // chunk)
        self._piece = -(-M // m)
        self._pad = torch.full((m * self._piece - M,), N, dtype=torch.long, device=device)
        self.fresh_batches = 0  # batches beyond the first (more robots due than it holds: resets crowding a phase)
        self.t = 0
        # the encoder's training sensor model, drawn per robot at every reset, and the true pose of each robot's last
        # scan (the depth frame's time-stamp error and repeats need the frame before it)
        self.ideal = ideal
        self.sr = self._sensors(N1)
        self.d_prev = torch.zeros(N1, 4, device=device)  # the encoder's last predicted motion, the next guess
        self.prev_psi_true = torch.zeros(N1, device=device)  # the heading at the last scan, for the gyro's turn
        self.prev_pose = (torch.eye(3, device=device).expand(N1, 3, 3).clone(), torch.zeros(N1, 3, device=device))
        # the current map of every robot (the affordance for soles at the S_YAWS yaws from the scan heading) and the
        # ring of crops for the replay buffer
        self.orient = True
        self._mu = torch.zeros(N1, CX, CY, device=device)
        self._S = torch.ones(N1, len(S_YAWS), CX, CY, device=device)
        self.ahead = None  # read by callers; no rule is applied to the decoded maps
        self._sig = torch.zeros(N1, CX, CY, device=device) if sigma else None  # the heights' sigma
        self._pose = torch.zeros(N1, 4, device=device)  # xy, psi, zr of the scan the map is in (the true pose)
        self.p_now, self.psi_now = torch.zeros(N, 3, device=device), torch.zeros(N, device=device)
        # the step's inputs and time on the device (what CUDA graphs replay; step() copies them in)
        self._in_p, self._in_R = torch.zeros(N, 3, device=device), torch.eye(3, device=device).repeat(N, 1, 1)
        self._in_psi, self._in_fresh = torch.zeros(N, device=device), torch.zeros(N, dtype=torch.bool, device=device)
        self._t_dev, self._k_dev, self._j_dev = (torch.zeros((), dtype=torch.long, device=device) for _ in range(3))
        self._tdt = torch.zeros((), device=device)  # t x CONTROL_DT as torch.full makes it (float32 of the double)
        # the robots due this step, packed (then N: padding) and read by the batches (the first M, then C per batch);
        # the last entry takes the robots not due, and no batch reads it (they read up to N + C - 2 at most)
        self._slots = torch.full((max(M, N + self.C) + 1,), N, dtype=torch.long, device=device)
        self._dump = len(self._slots) - 1
        self._arC = torch.arange(self.C, device=device)
        # slots per robot: resets add scans beyond the steady rate; a slot overwritten while still referenced is caught
        # (ring_gen) and its replay starts are weighted out
        self.L = int(1.25 * buffer_steps / period) + 8
        # height (int8) and the four 4-bit affordance channels packed into two bytes
        self.ring_dev = device
        self.ring = torch.zeros(self.L, N1, 3, CX, CY, dtype=torch.int8, device=device)
        self.ring_sig = (
            torch.zeros(self.L, N1, (CX + 1) // 2, (CY + 1) // 2, dtype=torch.int8, device=device) if sigma else None
        )
        self._count = torch.zeros(N1, dtype=torch.long, device=device)  # scans so far; the map's slot = (count - 1) % L
        # latency: each scan's map waits in a per-robot queue (``pend_*``, one slot per scan in flight) until its step
        # ``pend_ready``; ``mu``, ``S``, ``sig``, ``pose`` and ``vis_count`` are what the policy sees (the ring holds
        # every scan). One pending slot would starve at latency >= the scan period: each scan would replace the map due
        # that step
        self.latency = latency
        self._lat = torch.zeros(N1, dtype=torch.long, device=device)
        self._vis_count = torch.zeros(N1, dtype=torch.long, device=device)
        self._vis_t = torch.zeros(
            N1, dtype=torch.long, device=device
        )  # the step the visible map was scanned at (``age``)
        self._rows = torch.arange(N1, device=device)
        if latency[1] > 0:
            self.Q = -(-latency[1] // period) + 1
            self.pend_mu, self.pend_S = self._mu[None].repeat(self.Q, 1, 1, 1), self._S[None].repeat(self.Q, 1, 1, 1, 1)
            self.pend_pose = self._pose[None].repeat(self.Q, 1, 1)
            self.pend_sig = None if self._sig is None else self._sig[None].repeat(self.Q, 1, 1, 1)
            self.pend_count = torch.zeros(self.Q, N1, dtype=torch.long, device=device)
            self.pend_t = torch.zeros(self.Q, N1, dtype=torch.long, device=device)
            self.pend_ready = torch.full((self.Q, N1), -1, dtype=torch.long, device=device)
            self.pend_head = torch.zeros(N1, dtype=torch.long, device=device)
            self.pend_dropped = torch.zeros(
                (), dtype=torch.long, device=device
            )  # scans that found their slot in flight
        # which scan (count - 1) each slot holds: resets force extra scans, so with episodes shorter than ~5 steps a
        # slot can be overwritten while the replay buffer still points at it; gather_valid checks it
        self.ring_gen = torch.full((self.L, N1), -1, dtype=torch.long, device=device)
        self.nominal_td = torch.tensor(NOMINAL_COND[:TD_DIM], device=device)
        self.keep: list | None = (
            None  # a list: every scan appends (robots, [(points, valid, sensor id: 0 LiDAR, 1 depth)]) (a viewer)
        )
        self.compile = compile
        self.graph = (compile and str(device) != "cpu" and torch.cuda.is_available()) if graph is None else graph
        assert not self.graph or compile, (
            "graphs capture the compiled networks (eager ones copy constants from the host)"
        )
        self._graphs, self._graph_key, self._warm = None, None, 0
        # bf16 casts where eager rounds (the compiled networks then differ from eager only in the order of sums)
        self._net_fn = (
            torch.compile(self._net, dynamic=False, options={"emulate_precision_casts": True}) if compile else self._net
        )
        # the robots' rows (the scratch row left out) of what the policy and the replay buffer read
        self.mu, self.S, self.pose = self._mu[:N], self._S[:N], self._pose[:N]
        self.sig = None if self._sig is None else self._sig[:N]
        self.count, self.lat, self.vis_count, self.vis_t = (
            self._count[:N],
            self._lat[:N],
            self._vis_count[:N],
            self._vis_t[:N],
        )

    def _u(self, shape, lo, hi):
        return lo + (hi - lo) * torch.rand(shape, device=self.dev, generator=self.gen)

    def sensor_summary(self) -> str:
        """The sensor model the robots draw from."""
        return "ideal sensors" if self.ideal else "the encoder's training sensor model"

    def _sensors(self, n: int) -> dict:
        """Sensor parameters for ``n`` robots: the encoder's training model, or with ``ideal`` noise-free sensors (no
        LiDAR / depth noise or dropout, shoulder or body shadows, mount, stereo or de-skew errors; the IMU exact)."""
        a = self.a
        if not self.ideal:
            return sensor_robot(
                n,
                self.dev,
                self.gen,
                bool(a.get("broad")),
                bool(a.get("mount_err")),
                bool(a.get("depth_art")),
                deskew=bool(a.get("deskew")),
                imu=bool(a.get("imu")),
            )
        sr = sensor_robot(n, self.dev, self.gen, imu=bool(a.get("imu")))
        sr["lidar_noise"], sr["dropout"] = torch.zeros(n, 1, 1, device=self.dev), torch.zeros(n, 1, 1, device=self.dev)
        for k in ("imu_bias", "gyro_bias"):
            if k in sr:
                sr[k].zero_()
        return sr

    def _reset(self, fresh: torch.Tensor):
        """New episodes for the robots ``fresh`` (N,): every robot's draws are made, the fresh ones keep them (no host
        read of which). Their memory is cleared where they scan (``_scan``: a fresh robot scans this step)."""
        N, m = self.N, fresh
        m1, m2 = m[:, None], m[None]
        _blend(self.sr, self._sensors(N), m)
        self.d_prev[:N] = torch.where(m1, 0.0, self.d_prev[:N])
        lo, hi = self.latency
        self.lat.copy_(torch.where(m, torch.randint(lo, hi + 1, (N,), device=self.dev, generator=self.gen), self.lat))
        if self.latency[1] > 0:  # maps of the last episode still in flight are dropped
            self.pend_ready[:, :N] = torch.where(m2, -1, self.pend_ready[:, :N])
        # a state estimator's per-episode drift (velocity and yaw-rate biases), which nothing reads without a position
        # estimate; drawn for the released policies' random stream
        if "gyro_bias" not in self.sr:
            self._u(N, -0.01, 0.01)
        for _ in range(3):
            self._u(N, 0.0, 1.0)

    @torch.no_grad()
    def step(self, hm, p: torch.Tensor, R_torso: torch.Tensor, psi: torch.Tensor, fresh: torch.Tensor):
        """One control step. ``p`` (N, 3) pelvis, ``R_torso`` (N, 3, 3), ``psi`` (N,) heading, ``fresh`` (N,) robots
        whose episode just began (memory cleared, scanned now). Updates the maps of the robots that scan."""
        k = self.t % self.period
        if self.phase is not self._phase:  # phases assigned from outside
            self._phase.copy_(self.phase)
            self.phase = self._phase
        # the step's one host read: how many robots are due (their phase's turn, or their episode begins; _pre sets a
        # fresh robot's phase to k, which leaves this count as it is), for the batches beyond the first
        n_due = int(((self._phase == k) | fresh).sum())
        nb = 1 + max(0, -(-(n_due - self.M) // self.C))
        self.fresh_batches += nb - 1
        self._in_p.copy_(p), self._in_R.copy_(R_torso), self._in_psi.copy_(psi), self._in_fresh.copy_(fresh)
        self.p_now.copy_(p), self.psi_now.copy_(psi)
        self.t += 1  # this step's scans and maps are stamped t + 1 (on the device, where CUDA graphs read it)
        self._t_dev.fill_(self.t)
        self._tdt.fill_(self.t * CONTROL_DT)
        self._k_dev.fill_(k)
        graphs = self._graphs_for(hm)
        for j in range(nb):
            self._j_dev.fill_(j)
            if graphs is not None:
                graphs[min(j, 1)].replay()
            else:
                self._pre(hm) if j == 0 else self._extra(hm)
        graphs[2].replay() if graphs is not None else self._post()

    def _pre(self, hm):
        """Resets, the maps due before the scans, and the scans of the first M robots due at phase k (_k_dev; the step's
        inputs in _in_*, its time in _t_dev)."""
        fresh, psi = self._in_fresh, self._in_psi
        self._reset(fresh)
        if self.latency[1] > 0:  # maps due now are published before this step's scans join the queue
            self._publish()
        # a reset's scan sets the robot's phase: its next scan a full period later. Not at the run's first step
        # (_t_dev 1): every robot begins and keeps its phase (i % period, or one assigned before)
        self._phase.copy_(torch.where(fresh & (self._t_dev > 1), self._k_dev, self._phase))
        # the robots due scan now (their phase's turn, or their episode begins): their indices packed in _slots
        due = (self._phase == self._k_dev) | fresh
        pos = due.long().cumsum(0) - 1
        self._slots.fill_(self.N)
        self._slots.scatter_(0, torch.where(due, pos, self._dump), self._rows[: self.N])  # the others to the dump entry
        main = torch.cat((self._slots[: self.M], self._pad))
        for ids in main.split(self._piece):
            self._scan(hm, self._in_p, self._in_R, psi, fresh, ids)

    def _extra(self, hm):
        """Batch _j_dev (>= 1) of the robots due beyond the first M: _slots[M + (j - 1) C: M + j C]."""
        ids = self._slots.index_select(0, (self._j_dev - 1) * self.C + self.M + self._arC)
        for piece in ids.split(self.chunk):
            self._scan(hm, self._in_p, self._in_R, self._in_psi, self._in_fresh, piece)

    def _post(self):
        if self.latency[1] > 0:  # a reset's first scan is due at once
            self._publish()

    def _graphs_for(self, hm):
        """The step as three CUDA graphs (_pre, one _extra batch, _post) after two eager steps (``graph``); captured
        again for another height map. None: this step runs eagerly."""
        if not self.graph or self.keep is not None:
            return None
        key = (hm.h.data_ptr(), tuple(hm.h.shape), hm.x0, hm.y0, hm.dx, hm.dy, hm.void)
        if self._graph_key == key:
            return self._graphs
        if self._warm < 2:  # compile and load every kernel first
            self._warm += 1
            return None
        self._graphs, self._graph_key = None, None
        # the batches beyond the first: compiled code that may not have run yet, once on the scratch row (a throwaway
        # generator)
        gen, self.gen = self.gen, torch.Generator(device=self.dev)
        for piece in torch.full((self.C,), self.N, dtype=torch.long, device=self.dev).split(self.chunk):
            self._scan(hm, self._in_p, self._in_R, self._in_psi, self._in_fresh, piece)
        self.gen = gen
        torch.cuda.synchronize()
        pool = torch.cuda.graph_pool_handle()
        graphs = []
        for fn in (lambda: self._pre(hm), lambda: self._extra(hm), self._post):
            g = torch.cuda.CUDAGraph()
            g.register_generator_state(self.gen)
            with torch.cuda.graph(g, pool=pool):
                fn()
            graphs.append(g)
        self._graphs, self._graph_key = graphs, key
        return graphs

    def _enqueue(self, ids, fr, real, mu, S, pose, sig):
        """Queue the maps just made by robots ``ids`` until their latency passes (a reset's first scan: at once)."""
        q = self.pend_head[ids] % self.Q
        self.pend_dropped += ((self.pend_ready[q, ids] >= 0) & real).sum()  # a tensor: no host sync per scan
        self.pend_mu[q, ids], self.pend_S[q, ids], self.pend_pose[q, ids], self.pend_count[q, ids] = (
            mu,
            S,
            pose,
            self._count[ids],
        )
        self.pend_t[q, ids] = self._t_dev
        if sig is not None:
            self.pend_sig[q, ids] = sig
        self.pend_ready[q, ids] = self._t_dev + torch.where(fr, 0, self._lat[ids])
        self.pend_head[ids] += 1

    def _publish(self):
        """Show each robot the newest queued map whose latency has passed (older due ones are superseded)."""
        ready = (self.pend_ready >= 0) & (self.pend_ready <= self._t_dev)  # (Q, N + 1)
        cnt = torch.where(ready, self.pend_count, -1)
        newest, qb = cnt.max(0)
        r = newest > self._vis_count
        rows = self._rows

        def take(cur, pend):
            if cur.is_cuda and cur.dim() > 1:  # the maps: only the rows of the robots that get a new one
                wp.launch(
                    _take_rows,
                    dim=(len(rows), cur[0].numel()),
                    device=str(cur.device),
                    stream=wp.stream_from_torch(torch.cuda.current_stream(cur.device)),
                    inputs=[wp.from_torch(r, dtype=wp.bool), wp.from_torch(qb), wp.from_torch(pend.flatten(2))],
                    outputs=[wp.from_torch(cur.flatten(1))],
                )
                return
            cur.copy_(torch.where(r.view(-1, *([1] * (cur.dim() - 1))), pend[qb, rows], cur))

        take(self._mu, self.pend_mu)
        take(self._S, self.pend_S)
        take(self._pose, self.pend_pose)
        take(self._vis_t, self.pend_t)
        if self._sig is not None:
            take(self._sig, self.pend_sig)
        self._vis_count.copy_(torch.where(r, newest, self._vis_count))
        self.pend_ready.masked_fill_(ready, -1)

    def _net(self, e, h_prev, fr, d_prev, turn):
        """The networks on one scan per robot (compiled with ``compile``): point features ``e``, stored memory
        ``h_prev`` (bf16; empty for the robots ``fr`` whose episode just began), the last motion ``d_prev`` and the
        gyro's ``turn`` -> the new memory (bf16), the motion d, and the crop's mu, lv, S."""
        old = ~fr
        h = torch.where(old[:, None, None, None], h_prev.float(), 0.0)
        tr = self.model.trunk
        with torch.autocast("cuda", torch.bfloat16, enabled=self.bf16):
            guess = torch.cat((d_prev[:, :2], turn[:, None], d_prev[:, 3:]), -1)
            h_c, d_c = _carry(tr, h, e, guess)
            h = torch.where(old[:, None, None, None], h_c.float(), h)
            d = torch.where(old[:, None], d_c.float(), 0.0)
            h = tr.gru(tr.inject(e, d[:, 3]), h)
        return (h.to(torch.bfloat16), d, *_decode_crop(self.model, h, self.nominal_td, self.compile, self.bf16))

    def _scan(self, hm, p, R_torso, psi, fresh, ids):
        a, n, N = self.a, len(ids), self.N
        real = ids < N
        ii = ids.clamp(max=N - 1)  # the padding rows read some robot's pose and write the scratch row
        pd, Rd, psd, fr = p[ii], R_torso[ii], psi[ii], fresh[ii]
        sr = _index(self.sr, ids)
        # an odometry random walk per scan, which the encoder does not read (it carries its memory by its own motion
        # estimate); drawn for the released policies' random stream
        torch.randn(n, 3, device=self.dev, generator=self.gen)
        torch.randn(n, device=self.dev, generator=self.gen)
        prev = (
            torch.where(fr[:, None, None], Rd, self.prev_pose[0][ids]),
            torch.where(fr[:, None], pd, self.prev_pose[1][ids]),
        )
        sens = {**sr, **sensor_frames(sr, self._tdt.expand(n, 1), self.gen)}
        if a.get(
            "sweep_motion"
        ):  # the encoder reads sweeps smeared by the robot's motion (no position estimate on the robot)
            sens["sweep_v"] = ((pd - prev[1]) / (self.period * CONTROL_DT))[:, None]
        parts = fastscan.render_scans(
            hm,
            Rd[:, None],
            pd[:, None],
            sens,
            self.gen,
            a["lidar_rays"],
            a["graze"],
            a["depth"],
            prev,
            jit=self.compile,
            grid=(pd, psd, pd[:, 2] - NOMINAL_PELVIS) if self.keep is None else None,
        )
        self.prev_pose[0][ids], self.prev_pose[1][ids] = Rd, pd
        if self.keep is not None:  # a viewer: host reads are fine
            self.keep.append(
                (ids[real], [(q[real, 0], m[real, 0], sid) for q, m, sid in parts])
            )  # sid: 0 LiDAR, 1 depth
        zero = torch.zeros(n, 1, device=self.dev)
        rig = {
            "p": pd[:, None],
            "R": Rd[:, None],
            "psi": psd[:, None],
            "age": zero,
            "p_odom": pd[:, None],
            "dpsi_odom": zero,
            "p_now": pd,
            "psi0": psd,
            "zr": pd[:, 2] - NOMINAL_PELVIS,
        }
        if a.get("imu") and not self.ideal:
            rig["imu_err"] = imu_attitude_err(sr, psd[:, None], self.gen)
        tr = self.model.trunk
        e = fastscan.voxel_features(parts, rig, tr.enc.nz, tr.enc.dz, jit=self.compile)
        # the guess for the motion since the last scan: the last motion, turned by the gyro
        dpsi = torch.remainder(psd - self.prev_psi_true[ids] + math.pi, 2 * math.pi) - math.pi
        turn = (dpsi if self.ideal else gyro_turn(sr, dpsi, self.gen)) if a.get("imu") else self.d_prev[ids][:, 2]
        h, d, mu, lv, S = self._net_fn(e, self.h[ids], fr, self.d_prev[ids], turn)
        self.d_prev[ids], self.prev_psi_true[ids] = d, psd
        self.h[ids] = h
        # the policy acts on the map as the ring stores it and imagination reads it back (quantize_map)
        mu, S = quantize_map(mu, S, True)
        pose = torch.cat((pd[:, :2], psd[:, None], (pd[:, 2] - NOMINAL_PELVIS)[:, None]), -1)
        cnt = self._count[ids]
        slot = cnt % self.L
        S15 = (S * 15).round()  # four 4-bit channels packed into two bytes
        packed = [(S15[:, 0] + 16 * S15[:, 1]) - 128, (S15[:, 2] + 16 * S15[:, 3]) - 128]
        self.ring[slot, ids] = torch.stack(((mu / H_Q).round().clamp(-127, 127), *packed), 1).to(torch.int8)
        self.ring_gen[slot, ids] = cnt
        sig = None
        if self._sig is not None:  # kept at half resolution; acting and imagination both read it back up-sampled
            c = F.avg_pool2d((0.5 * lv).exp()[:, None], 2, ceil_mode=True)  # lv: the crop (decode_map)
            qs = (c[:, 0] / SIG_Q).round().clamp(0, 254) - 127
            sig = _sig_up(((qs + 127) * SIG_Q)[:, None])
            self.ring_sig[slot, ids] = qs.to(torch.int8)
        self._count[ids] = cnt + 1
        if self.latency[1] > 0:  # wait ``lat`` steps (step() publishes), except a reset's first scan
            self._enqueue(ids, fr, real, mu, S, pose, sig)
        else:
            self._mu[ids], self._S[ids], self._pose[ids], self._vis_count[ids] = mu, S, pose, cnt + 1
            self._vis_t[ids] = self._t_dev
            if sig is not None:
                self._sig[ids] = sig

    def age(self) -> torch.Tensor:
        """(N,) control steps since the visible map's scan (the robot knows it from time stamps)."""
        return self.t - self.vis_t

    def used_pose(self) -> torch.Tensor:
        """The pose (xy, psi, zr) the policy places each map at. Without a position estimate the map moves with the
        robot: lookups made from the true pose land where lookups made from the scan's position (turned by the IMU's
        heading change) land, heights relative to the scan's ground."""
        return torch.cat((self.p_now[:, :2], self.pose[:, 2:3], (self.p_now[:, 2] - NOMINAL_PELVIS)[:, None]), -1)

    def current(self) -> PerceivedMap:
        pose = self.used_pose()
        return PerceivedMap(self.mu, self.S, pose[:, :2], pose[:, 2], pose[:, 3], self.sig)

    def slots(self) -> torch.Tensor:
        """(N,) ring slot of every robot's current map, to store with its transitions."""
        return (self.vis_count - 1) % self.L

    def gens(self) -> torch.Tensor:
        """(N,) which scan every robot's current map is (to store with its transitions; ``gather_valid``)."""
        return self.vis_count - 1

    def gather_valid(self, slot: torch.Tensor, env: torch.Tensor, gen: torch.Tensor) -> torch.Tensor:
        """(B,) whether the ring still holds the map these replay starts acted on (not overwritten by a later scan)."""
        return self.ring_gen[slot.long(), env.long()] == gen.long()

    def gather(self, slot: torch.Tensor, env: torch.Tensor, pose: torch.Tensor) -> PerceivedMap:
        """The stored maps of replay-buffer starts (ring ``slot``, robot ``env``, map ``pose`` (B, 4))."""
        q = self.ring[slot, env].float()
        b = q[:, 1:] + 128  # (B, 2, CX, CY) bytes of two 4-bit S each
        mu, S = q[:, 0] * H_Q, torch.stack((b[:, 0] % 16, b[:, 0] // 16, b[:, 1] % 16, b[:, 1] // 16), 1) / 15
        sig = None
        if self.ring_sig is not None:
            qs = self.ring_sig[slot, env].float()
            sig = _sig_up(((qs + 127) * SIG_Q)[:, None])
        return PerceivedMap(mu, S, pose[:, :2], pose[:, 2], pose[:, 3], sig)
