"""What the policy reads: lookups placed by the query head, a glimpse at each lookup, and the touchdown patch.

The policy never sees the whole encoder map. The query head places K = 8 lookup points in the heading frame (the first
four regress each foot's next two touchdowns, the other four are free), and at each lookup the policy takes a glimpse:
the map's heights on a five-point stencil, one height from the map blurred by 5 cm, the height's uncertainty (sigma) and
whether the map covers the point. At each foot's predicted next touchdown, the touchdown patch adds a 5 x 5 grid of
heights, sigma and affordance, and the three spots nearby with the highest affordance.

Used by training, evaluation and play alike; `sole.deploy.runtime` reimplements the same inputs for the robot.
"""

from __future__ import annotations

import torch

from sole.policy.mdp import CMD_DIM, LocoMDP, _yaw2, heading, push_heading
from sole.utils.rotations import mv

Q_FEAT = 8  # per lookup: (x, y), 5 stencil heights, 1 blurred height; then sigma (with sigma maps) and coverage
AGE_SCALE = 10.0  # the map's age input: control steps / AGE_SCALE

# The glimpse's height stencil around each lookup. The +-5 cm offsets are along the world axes (as the released policies
# were trained), while the lookup itself is placed in the heading frame.
QUERY_STENCIL = [[0.0, 0.0], [0.05, 0.0], [-0.05, 0.0], [0.0, 0.05], [0.0, -0.05]]
_STENCIL: dict = {}

# Touchdown patch: a 5 x 5 grid at 5 cm around each foot's predicted next touchdown (the first two lookups, never moved),
# and the PATCH_K best distinct candidate footholds within 15 cm (greedy, at least PATCH_SEP apart so that two stones are
# never averaged into the gap between them), each as its heading-frame offset / 0.15 m and its affordance.
_pg = torch.arange(-0.10, 0.10 + 1e-6, 0.05)
PATCH_OFF = torch.stack(torch.meshgrid(_pg, _pg, indexing="ij"), -1).reshape(-1, 2)
_cg = torch.arange(-0.15, 0.15 + 1e-6, 0.05)
CAND_OFF = torch.stack(torch.meshgrid(_cg, _cg, indexing="ij"), -1).reshape(-1, 2)
PATCH_K, PATCH_SEP, PATCH_LAMBDA = 3, 0.08, 10.0
_PATCH_C: dict = {}


def query_stencil(device) -> torch.Tensor:
    """QUERY_STENCIL as a tensor on ``device``, made once (a host copy per imagined step would sync)."""
    t = _STENCIL.get(str(device))
    if t is None:
        t = _STENCIL[str(device)] = torch.tensor(QUERY_STENCIL, device=device)
    return t


def patch_dim(sigma: bool) -> int:
    """Touchdown-patch inputs per robot: per foot 25 heights, 25 affordances (25 sigmas) and PATCH_K x 3 candidates."""
    return 2 * (len(PATCH_OFF) * (2 + int(sigma)) + 3 * PATCH_K)


def goal_dim(k: int, sigma: bool, patch: bool) -> int:
    """Size of the policy's goal vector: command, K glimpses, the touchdown patches and the map's age."""
    per = Q_FEAT + int(sigma) + 1  # + coverage
    return CMD_DIM + k * per + (patch_dim(sigma) if patch else 0) + 1


def query_world(S, qloc: torch.Tensor) -> torch.Tensor:
    """World xy of heading-frame lookups ``qloc`` (..., K, 2) relative to the pelvis of state ``S``."""
    p, R = S[0], S[1]
    H2 = _yaw2(heading(R))
    return p[..., None, :2] + mv(H2.unsqueeze(-3), qloc)


@torch.no_grad()
def touchdown_patches(pmap, S, q2: torch.Tensor) -> torch.Tensor:
    """Touchdown patches at the predicted touchdowns ``q2`` (B, 2, 2; heading frame) -> (B, patch_dim). No gradient."""
    dev = q2.device
    c = _PATCH_C.get(str(dev))
    if c is None:  # once per device: no host copy inside a CUDA graph
        c = _PATCH_C[str(dev)] = (
            PATCH_OFF.to(dev),
            CAND_OFF.to(dev),
            (CAND_OFF**2).sum(-1).to(dev),
            ((CAND_OFF[:, None] - CAND_OFF[None]) ** 2).sum(-1).to(dev) < PATCH_SEP**2,
        )
    po, co, cd2, near = c
    B, F = q2.shape[:2]
    p, psi = S[0], heading(S[1])
    w = query_world(S, (q2[:, :, None, :] + po).reshape(B, -1, 2))  # (B, F * 25, 2)
    yaw = psi[:, None].expand(w.shape[:-1])
    rel = (p[..., 2:3] - pmap(w)).clamp(-0.5, 2.0) - 0.75
    parts = [rel.view(B, F, -1), (2 * pmap.safety(w, yaw) - 1).view(B, F, -1)]
    if pmap.sig is not None:
        parts.append(pmap.uncertainty(w).view(B, F, -1) / 0.1)
    wc = query_world(S, (q2[:, :, None, :] + co).reshape(B, -1, 2))
    sc = pmap.safety(wc, psi[:, None].expand(wc.shape[:-1])).view(B, F, -1)  # (B, F, C)
    score = sc - PATCH_LAMBDA * cd2
    picks = []
    for _ in range(PATCH_K):
        j = score.argmax(-1)  # (B, F)
        s_j = torch.gather(sc, -1, j[..., None])
        picks.append(torch.cat((co[j] / 0.15, 2 * s_j - 1), -1))  # (B, F, 3)
        score = torch.where(near[j], torch.full_like(score, -1e9), score)  # suppress candidates near the pick
    parts.append(torch.cat(picks, -1))
    return torch.cat(parts, -1).flatten(1)


def glimpses(hm_blur, S, qloc: torch.Tensor, grad_hms, pmap) -> torch.Tensor:
    """The glimpse at each of K heading-frame lookups ``qloc`` (..., K, 2) on the encoder map ``pmap``.

    Per lookup: (x, y), 5 stencil heights and 1 height of ``hm_blur`` (the map blurred by 5 cm), relative to the pelvis,
    then sigma (if the map has it) and coverage.

    The heights carry the return's gradient to the lookup positions. A sharp map has zero slope on flat cells and a huge
    one at a wall, so with ``grad_hms`` (the map blurred at several widths) the heights keep their values but take their
    gradient with respect to the lookup position from the mean of the blurred maps.
    """
    p = S[0]
    smoothed = bool(grad_hms) and qloc.requires_grad
    w = query_world(S, qloc.detach() if smoothed else qloc)  # the body keeps the sharp gradient either way
    st = query_stencil(p.device)
    hs, hb = pmap(w.unsqueeze(-2) + st), hm_blur(w).unsqueeze(-1)
    if smoothed:
        wq = query_world((p.detach(), S[1].detach()), qloc)  # the lookup's own gradient only, not the body's

        def smooth(xy):
            z = sum(g(xy) for g in grad_hms) / len(grad_hms)
            return z - z.detach()

        hs = hs + smooth(wq.unsqueeze(-2) + st.detach())
        hb = hb + smooth(wq).unsqueeze(-1)
    rel = (p[..., 2:3, None] - torch.cat((hs, hb), -1)).clamp(-0.5, 2.0) - 0.75
    # the coordinates are a plain input: the return may move a lookup only through the terrain it reads
    f = torch.cat((qloc.detach(), rel), -1)
    if pmap.sig is not None:
        f = torch.cat((f, pmap.uncertainty(w.detach()).unsqueeze(-1)), -1)
    return torch.cat((f, pmap.covered(w.detach()).unsqueeze(-1)), -1)


def query_map(mdp: LocoMDP, S, pmap, grid: torch.Tensor | None = None) -> torch.Tensor:
    """The coarse height map the query head sees (mdp.head_grid, 17 x 11), read from the encoder map ``pmap``."""
    grid = mdp.head_grid if grid is None else grid
    xy = mdp.map_world_xy(S, grid)
    return mdp.height_map(S, pmap(xy), grid)


def policy_goal(
    mdp: LocoMDP,
    S,
    cmd,
    o_hist,
    qhead,
    pmap,
    age: torch.Tensor,
    grad_queries: bool = False,
    grad_sigmas=(),
    pmap_blurs=None,
    patch: bool = False,
):
    """The policy's goal vector and the lookups: (goal, qloc).

    ``pmap``: the encoder map (`sole.encoder.online.PerceivedMap`). ``age`` (B,): control steps since the map's scan; the
    map is read from where the robot was at the scan, and the query head and the policy get its age. ``grad_queries``
    (imagination): the lookups carry the return's gradient, taken from the map blurred at ``grad_sigmas``.
    ``pmap_blurs``: the map blurred at 5 cm and at ``grad_sigmas``, made once per rollout and shared by its steps.
    ``patch``: append the touchdown patches.
    """
    c = mdp.cmd_obs(S, cmd)
    af = (age.float() / AGE_SCALE).unsqueeze(-1)
    qloc = qhead(o_hist, c, query_map(mdp, S, pmap) if qhead.map_dim else None, af)
    if not grad_queries:
        qloc = qloc.detach()
    # the wider blurs only carry lookup gradients (imagination); acting reads the 5 cm one
    blurs = pmap_blurs or [pmap.blurred(s) for s in (0.05, *(grad_sigmas if grad_queries else ()))]
    f = glimpses(blurs[0], S, qloc, list(blurs[1:]) if grad_queries else None, pmap)
    parts = [c, f.flatten(-2)] + ([touchdown_patches(pmap, S, qloc[..., :2, :].detach())] if patch else []) + [af]
    return torch.cat(parts, -1), qloc


def wm_inputs(mdp: LocoMDP, S, g, a, xi_n, extra) -> torch.Tensor:
    """World-model input: invariant state, action, normalized simulation context, ``extra`` and terrain features."""
    return torch.cat([mdp.invariant(S, g), a, xi_n, extra, mdp.wm_terrain(S, g)], -1)


def s2r_extra(S, a_prev, a_prev2, xi2_n, push_w) -> torch.Tensor:
    """The domain-randomization inputs of the world model: the two previous executed actions, the normalized
    actuator/mass context and the push force in the heading frame."""
    return torch.cat((a_prev, a_prev2, xi2_n, push_heading(S, push_w)), -1)
