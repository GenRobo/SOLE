"""The policy viewer's look (scripts/play.py): palette, lights, terrain patch, robot and ghost meshes, follow camera."""

from __future__ import annotations

import os

import mujoco
import numpy as np
import trimesh

from sole.paths import DATA_DIR, REPO

# ------------------------------------------------------------------------------------------------ palette
SKY_TOP = (244, 246, 249)
SKY_BOTTOM = (221, 227, 234)
INK = (38, 42, 50)
PORCELAIN = (238, 240, 243)
GRAPHITE = (58, 63, 72)
LEFT = (229, 154, 47)  # amber
RIGHT = (84, 102, 214)  # indigo
CMD = (255, 112, 52)
LOOKUP = (255, 84, 89)  # lookups of a policy that does not read the affordance
LIDAR = (240, 161, 10)
DEPTH = (47, 123, 246)
HORIZON_NEAR = np.array([40, 190, 255])
HORIZON_FAR = np.array([118, 92, 255])
STONE = [(0.0, (198, 186, 166)), (0.5, (170, 152, 126)), (1.0, (132, 114, 90))]
PIT = [(0.0, (96, 104, 118)), (1.0, (38, 43, 54))]
# the affordance as in the paper's figures: dark red (0) through cream (0.55) to dark teal (1)
AFFORDANCE = [
    (0.0, (142, 31, 47)),
    (0.18, (184, 50, 63)),
    (0.42, (233, 162, 126)),
    (0.55, (244, 238, 226)),
    (0.72, (127, 192, 166)),
    (1.0, (13, 94, 80)),
]
# heights relative to the stance ground, -0.5 m (deep blue) to +0.5 m (brown)
HEIGHT = [
    (0.0, (30, 53, 87)),
    (0.25, (79, 115, 155)),
    (0.42, (169, 190, 211)),
    (0.5, (243, 239, 230)),
    (0.6, (226, 201, 155)),
    (0.78, (192, 138, 78)),
    (1.0, (107, 61, 26)),
]


def hexrgb(c) -> str:
    return "#" + "".join(f"{int(x):02x}" for x in c)


def lerp_rgb(stops, t) -> np.ndarray:
    """Piecewise-linear colour map: ``stops`` [(t, rgb), ...] at values ``t`` (...) -> (..., 3) floats."""
    t = np.clip(np.asarray(t, dtype=float), 0, 1)
    out = np.zeros(t.shape + (3,))
    for (t0, c0), (t1, c1) in zip(stops[:-1], stops[1:]):
        m = (t >= t0) & (t <= t1)
        u = ((t - t0) / max(t1 - t0, 1e-9))[m][:, None]
        out[m] = np.array(c0) * (1 - u) + np.array(c1) * u
    return out


def affordance_rgb(a) -> np.ndarray:
    """The affordance in [0, 1] (...) -> uint8 colours (..., 3)."""
    return lerp_rgb(AFFORDANCE, a).astype(np.uint8)


def height_rgb(rel) -> np.ndarray:
    """Heights relative to the stance ground [m] (...) -> uint8 colours (..., 3)."""
    return lerp_rgb(HEIGHT, np.asarray(rel) + 0.5).astype(np.uint8)


def horizon_rgb(u) -> np.ndarray:
    """Position along the dynamics model's horizon, 0 (now) to 1 (its end) -> uint8 colours."""
    u = np.clip(np.asarray(u, dtype=float), 0, 1)[..., None]
    return (HORIZON_NEAR * (1 - u) + HORIZON_FAR * u).astype(np.uint8)


def tint(c, w: float, base=(255, 255, 255)) -> tuple:
    return tuple(int(x * (1 - w) + b * w) for x, b in zip(c, base))


def gradient_css(stops, n: int = 12) -> str:
    """A CSS linear-gradient of a colour map, for legends."""
    return "linear-gradient(90deg," + ",".join(hexrgb(c) for c in lerp_rgb(stops, np.linspace(0, 1, n))) + ")"


# ------------------------------------------------------------------------------------------------ scene
def setup_scene(server) -> None:
    server.scene.set_up_direction("+z")
    server.gui.configure_theme(
        dark_mode=False,
        brand_color=CMD,
        control_width="large",
        control_layout="floating",
        show_logo=False,
        show_share_button=False,
    )
    # a soft vertical sky gradient; the fog fades into its bottom colour
    t = np.linspace(0, 1, 256)[:, None, None]
    sky = np.repeat((np.array(SKY_TOP) * (1 - t) + np.array(SKY_BOTTOM) * t).astype(np.uint8), 4, axis=1)
    server.scene.set_background_image(sky, format="png")
    server.scene.configure_fog(near=14.0, far=40.0, color=SKY_BOTTOM)
    server.scene.configure_default_lights(enabled=False)
    # a warm key light from high front-left casts the contact shadows; a cool sky fill and a soft ambient light
    server.scene.add_light_directional(
        "/lights/key", color=(255, 246, 236), intensity=2.2, cast_shadow=True, position=(-4.0, -6.0, 10.0)
    )
    server.scene.add_light_hemisphere(
        "/lights/fill", sky_color=(226, 234, 246), ground_color=(150, 132, 108), intensity=1.1
    )
    server.scene.add_light_ambient("/lights/ambient", color=(255, 255, 255), intensity=0.25)


def terrain_patch(hm: np.ndarray, meta, cx: float, cy: float, z_ref: float, half: float, step: int = 2):
    """Vertex-coloured mesh of the heightfield ``hm`` (rows y, columns x; ``meta`` = x0, y0, dx, dy) within ``half`` of
    (cx, cy): warm stone by height above ``z_ref``, slate pits, darker risers, faint lines every 0.5 m."""
    x0, y0, dx, dy = meta
    c0, c1 = max(int((cx - half - x0) / dx), 0), min(int((cx + half - x0) / dx), hm.shape[1] - 1)
    r0, r1 = max(int((cy - half - y0) / dy), 0), min(int((cy + half - y0) / dy), hm.shape[0] - 1)
    sub = hm[r0 : r1 + 1 : step, c0 : c1 + 1 : step]
    nr, nc = sub.shape
    X, Y = np.meshgrid(x0 + (c0 + np.arange(nc) * step) * dx, y0 + (r0 + np.arange(nr) * step) * dy)
    V = np.stack((X, Y, sub), -1).reshape(-1, 3)
    idx = np.arange(nr * nc).reshape(nr, nc)
    a, b, c, d = idx[:-1, :-1], idx[:-1, 1:], idx[1:, :-1], idx[1:, 1:]
    F = np.concatenate((np.stack((a, b, d), -1).reshape(-1, 3), np.stack((a, d, c), -1).reshape(-1, 3)))
    rel = sub - z_ref
    col = np.where((rel < -0.1)[..., None], lerp_rgb(PIT, (-rel - 0.1) / 0.8), lerp_rgb(STONE, (rel + 0.3) / 1.5))
    gy, gx = np.gradient(sub, dy * step, dx * step)
    col = col * (1 - 0.35 * np.clip(np.hypot(gx, gy) / 2.0, 0, 1)[..., None])
    fx, fy = (X % 0.5) / 0.5, (Y % 0.5) / 0.5
    line = (np.minimum(fx, 1 - fx) < 0.03) | (np.minimum(fy, 1 - fy) < 0.03)
    col = col * np.where(line[..., None], 0.9, 1.0)
    rgba = np.concatenate((col.reshape(-1, 3), np.full((nr * nc, 1), 255.0)), -1).astype(np.uint8)
    return trimesh.Trimesh(vertices=V, faces=F, vertex_colors=rgba, process=False)


# ------------------------------------------------------------------------------------------------ robot
class RobotModel:
    """Visual meshes of the G1 MJCF, posed with MuJoCo forward kinematics."""

    def __init__(self, decimate_to: int = 1200):
        self.m = mujoco.MjModel.from_xml_path(os.path.join(DATA_DIR, "g1_description", "g1_29dof.xml"))
        self.d = mujoco.MjData(self.m)
        m = self.m
        self.geoms = []
        for g in range(m.ngeom):
            if m.geom_type[g] != mujoco.mjtGeom.mjGEOM_MESH or m.geom_contype[g] != 0:
                continue  # visual meshes only (the collision copies have contype 1)
            mid = m.geom_dataid[g]
            v0, nv = m.mesh_vertadr[mid], m.mesh_vertnum[mid]
            f0, nf = m.mesh_faceadr[mid], m.mesh_facenum[mid]
            verts = m.mesh_vert[v0 : v0 + nv].astype(np.float32).copy()
            faces = m.mesh_face[f0 : f0 + nf].astype(np.int32).copy()
            body = m.body(m.geom_bodyid[g]).name
            if body.startswith("left_ankle_roll"):
                color = LEFT
            elif body.startswith("right_ankle_roll"):
                color = RIGHT
            else:
                color = GRAPHITE if m.geom_rgba[g][0] < 0.4 else PORCELAIN
            self.geoms.append({"id": g, "verts": verts, "faces": faces, "lite": (verts, faces), "color": color})
        self._decimate(decimate_to)

    def _decimate(self, target: int):
        """Lighter meshes for the ghosts, cached under runs/ (decimation takes a minute on a busy CPU); the full
        meshes without the fast_simplification package."""
        cache = os.path.join(REPO, "runs", "viewer_cache", f"ghost_meshes_{target}.npz")
        if os.path.exists(cache):
            z = np.load(cache)
            if len(z.files) == 2 * len(self.geoms):
                for i, gd in enumerate(self.geoms):
                    gd["lite"] = (z[f"v{i}"], z[f"f{i}"])
                return
        try:
            import fast_simplification
        except ImportError:
            return
        out = {}
        for i, gd in enumerate(self.geoms):
            v, f = gd["verts"], gd["faces"]
            if len(f) > target:
                vv, ff = fast_simplification.simplify(v, f, 1 - target / len(f))
                gd["lite"] = (vv.astype(np.float32), ff.astype(np.int32))
            out[f"v{i}"], out[f"f{i}"] = gd["lite"]
        os.makedirs(os.path.dirname(cache), exist_ok=True)
        np.savez_compressed(cache, **out)

    def poses(self, qpos: np.ndarray) -> list:
        """(position, wxyz) of every visual mesh for MuJoCo ``qpos`` (36: pelvis xyz, wxyz, 29 joints)."""
        self.d.qpos[:] = qpos
        mujoco.mj_kinematics(self.m, self.d)
        out = []
        for gd in self.geoms:
            q = np.empty(4)
            mujoco.mju_mat2Quat(q, self.d.geom_xmat[gd["id"]])
            out.append((self.d.geom_xpos[gd["id"]].copy(), q))
        return out


class RobotView:
    def __init__(self, server, robot: RobotModel, name: str):
        self.h = [
            server.scene.add_mesh_simple(
                f"{name}/g{i}", gd["verts"], gd["faces"], color=gd["color"], cast_shadow=True, receive_shadow=True
            )
            for i, gd in enumerate(robot.geoms)
        ]

    def update(self, poses: list):
        for h, (pos, wxyz) in zip(self.h, poses):
            h.position, h.wxyz = pos, wxyz


class GhostView:
    """Up to ``n`` translucent copies of the robot (batched per mesh), coloured along the dynamics model's horizon."""

    def __init__(self, server, robot: RobotModel, name: str, n: int):
        self.n = n
        u = np.linspace(0.0, 1.0, n)
        self.h = []
        for i, gd in enumerate(robot.geoms):
            vv, ff = gd["lite"]
            self.h.append(
                server.scene.add_batched_meshes_simple(
                    f"{name}/g{i}",
                    vv,
                    ff,
                    batched_wxyzs=np.tile([1.0, 0, 0, 0], (n, 1)),
                    batched_positions=np.full((n, 3), -100.0),
                    batched_colors=horizon_rgb(u),
                    batched_opacities=np.linspace(0.5, 0.18, n),
                    cast_shadow=False,
                    receive_shadow=False,
                    lod="off",
                )
            )

    def update(self, ghost_poses: list):
        """``ghost_poses``: RobotModel.poses of each ghost, nearest first; the unused copies move out of sight."""
        for gi, h in enumerate(self.h):
            pos = np.full((self.n, 3), -100.0)
            wq = np.tile([1.0, 0, 0, 0], (self.n, 1))
            for j in range(min(len(ghost_poses), self.n)):
                pos[j], wq[j] = ghost_poses[j][gi]
            h.batched_positions, h.batched_wxyzs = pos, wq


def segs(points: np.ndarray, colors: np.ndarray):
    """A polyline (n, 3) with per-point colours as line segments (n - 1, 2, 3) for add_line_segments."""
    p = np.stack((points[:-1], points[1:]), 1)
    c = np.stack((colors[:-1], colors[1:]), 1).astype(np.uint8)
    return p, c


# ------------------------------------------------------------------------------------------------ camera
class FollowCamera:
    """Moves each client's view with the robot and keeps the orbit the user set."""

    OFFSET = np.array([-2.4, -2.9, 1.2])

    def __init__(self, server):
        self.server = server
        self.cams: dict = {}
        self.recenter = True

    def _send(self, client, c: dict):
        with client.atomic():
            client.camera.position = tuple(c["pos"])
            client.camera.look_at = tuple(c["look"])
        c["sent"] = (c["sent"] + [(c["pos"].copy(), c["look"].copy())])[-20:]

    def _attach(self, client, target: np.ndarray):
        c = {"pos": target + self.OFFSET, "look": target.copy(), "sent": [], "anchor": target.copy()}
        self.cams[client.client_id] = c
        with client.atomic():
            client.camera.up_direction = (0.0, 0.0, 1.0)
            client.camera.fov = 0.8
        self._send(client, c)

        @client.camera.on_update
        def _(cam):
            rp, rl = np.asarray(cam.position), np.asarray(cam.look_at)
            # our own updates come back as camera events: only a view we did not send is the user's orbit
            if any(np.allclose(rp, sp, atol=2e-3) and np.allclose(rl, sl, atol=2e-3) for sp, sl in c["sent"]):
                return
            c["pos"], c["look"], c["sent"] = rp.copy(), rl.copy(), []

    def update(self, target: np.ndarray, follow: bool):
        for cid, client in list(self.server.get_clients().items()):
            if cid not in self.cams:
                self._attach(client, target)
                continue
            c = self.cams[cid]
            if self.recenter:
                c["pos"], c["look"], c["anchor"] = target + self.OFFSET, target.copy(), target.copy()
                self._send(client, c)
                continue
            delta = target - c["anchor"]
            c["anchor"] = target.copy()
            if follow and np.linalg.norm(delta) > 1e-4:
                c["pos"], c["look"] = c["pos"] + delta, c["look"] + delta
                self._send(client, c)
        self.recenter = False
