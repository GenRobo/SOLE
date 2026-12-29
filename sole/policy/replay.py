"""Fixed-size GPU replay buffer of simulator transitions, laid out as (time, env).

Adapted from supermimic_vibed (MIT). Besides the transitions the dynamics model is fitted on, it keeps the command, and
the foot contact flags and foot positions of the next state, from which the query head's hindsight footholds (each
foot's next touchdowns) and the step-lead memory are read."""

from __future__ import annotations

import torch

from sole.policy.mdp import CMD_DIM, STATE_DIM, XI2_DIM, XI_DIM, heading
from sole.utils.rotations import quat_to_mat

# stored per transition; the trainer adds its encoder-map fields (map_slot, map_pose, ...) before building the buffer
FIELDS = {
    "s": (STATE_DIM, torch.float32),
    "s1": (STATE_DIM, torch.float32),
    "a": (29, torch.float32),
    "a_prev": (29, torch.float32),
    "xi": (XI_DIM, torch.float32),
    "cmd": (CMD_DIM, torch.float32),
    "xi2": (XI2_DIM, torch.float32),
    "a_prev2": (29, torch.float32),
    "push": (3, torch.float32),
    "r": ((), torch.float32),
    "ep_step": ((), torch.int32),
    "done": ((), torch.bool),
    "nonfinite": ((), torch.bool),
    "contact1": ((2,), torch.bool),
    "foot1": ((2, 2), torch.float32),
}
# the start fields sample_starts returns, when stored
START_KEYS = (
    "s",
    "a_prev",
    "a_prev2",
    "xi",
    "xi2",
    "cmd",
    "map_slot",
    "map_pose",
    "map_gen",
    "sig_scale",
    "map_age",
    "map_lat",
)


class ReplayBuffer:
    def __init__(self, T: int, N: int, device: str):
        self.T, self.N, self.device = T, N, device
        self.data = {}
        if "ff" in FIELDS:  # the feet's forces (sole.policy.forces)
            self.WINDOW_KEYS = (*self.WINDOW_KEYS, "ff")
        for k, (shape, dt) in FIELDS.items():
            shp = (T, N) + ((shape,) if isinstance(shape, int) else shape)
            self.data[k] = torch.zeros(shp, dtype=dt, device=device)
        # ptr and size also live on the device: the row lookups inside the learner's CUDA graphs (hindsight_footholds in
        # the query head's update) read them there. As Python ints a captured graph would keep the capture's values and,
        # once the buffer wrapped, read rows from other times and episodes
        self._ptr_t = torch.zeros((), dtype=torch.long, device=device)
        self._size_t = torch.zeros((), dtype=torch.long, device=device)
        self.ptr, self.size = 0, 0

    @property
    def ptr(self) -> int:
        return self._ptr

    @ptr.setter
    def ptr(self, v: int) -> None:
        self._ptr = int(v)
        self._ptr_t.fill_(self._ptr)

    @property
    def size(self) -> int:
        return self._size

    @size.setter
    def size(self, v: int) -> None:
        self._size = int(v)
        self._size_t.fill_(self._size)

    def add(self, tr: dict):
        for k in FIELDS:
            # a non-finite next state is masked out of every window; zeroed so that 0 * NaN cannot reach a loss
            self.data[k][self.ptr] = (
                torch.nan_to_num(tr[k], nan=0.0, posinf=0.0, neginf=0.0) if k in ("s1", "foot1") else tr[k]
            )
        self.ptr = (self.ptr + 1) % self.T
        self.size = min(self.size + 1, self.T)

    def _row(self, age: torch.Tensor) -> torch.Tensor:
        """Map age-ordered time index (0 = oldest) to the storage row (graph-safe: the device copies of ptr, size)."""
        return (self._ptr_t - self._size_t + age) % self.T

    WINDOW_KEYS = ("s", "s1", "a", "a_prev", "a_prev2", "xi", "xi2", "push", "done", "nonfinite")

    def sample_windows(self, B: int, k: int, out: dict | None = None):
        """``B`` windows of ``k`` consecutive transitions (B, k, ...) and their ``mask``. ``out``: a previous call's
        result to gather into (the same draws and values; the dynamics model's CUDA graph reads these buffers)."""
        if k < 1 or k > self.size:
            raise ValueError(f"cannot sample {k}-step windows from {self.size} buffered steps")
        t0 = torch.randint(0, self.size - k + 1, (B,), device=self.device)
        env = torch.randint(0, self.N, (B,), device=self.device)
        rows = self._row(t0.unsqueeze(-1) + torch.arange(k, device=self.device))
        e = env.unsqueeze(-1).expand_as(rows)
        if out is None:
            out = {key: self.data[key][rows, e] for key in self.WINDOW_KEYS}
        else:
            flat = (rows * self.N + e).reshape(-1)
            for key in self.WINDOW_KEYS:
                d = self.data[key]
                torch.index_select(
                    d.view(self.T * self.N, *d.shape[2:]), 0, flat, out=out[key].view(B * k, *d.shape[2:])
                )
        d = out["done"].float()
        mask = torch.cumprod(torch.cat((torch.ones(B, 1, device=self.device), 1 - d[:, :-1]), -1), -1)
        mask = mask * (~out["nonfinite"]).float()
        if "mask" in out and out["mask"].shape == mask.shape:
            out["mask"].copy_(mask)
        else:
            out["mask"] = mask
        return out

    def sample_starts(self, B: int, hist: int, lookahead: int = 0):
        """``B`` start points (with ``lookahead`` future steps available) and their observation history: (start fields,
        their "age" and "env"), (history of s, a_prev, xi over ``hist`` steps, oldest first, within the episode)."""
        age = torch.randint(0, max(self.size - lookahead, 1), (B,), device=self.device)
        env = torch.randint(0, self.N, (B,), device=self.device)
        row = self._row(age)
        ep_step = self.data["ep_step"][row, env].long()
        back = torch.arange(hist - 1, -1, -1, device=self.device)
        back = torch.minimum(back.unsqueeze(0), ep_step.unsqueeze(-1))
        back = torch.minimum(back, age.unsqueeze(-1))
        hrows = self._row(age.unsqueeze(-1) - back)
        henv = env.unsqueeze(-1).expand_as(hrows)
        start = {k: self.data[k][row, env] for k in START_KEYS if k in self.data}
        hist_d = {k: self.data[k][hrows, henv] for k in ("s", "a_prev", "xi")}
        start["age"], start["env"] = age, env
        return start, hist_d

    @torch.no_grad()
    def last_touchdown_leads(self, age: torch.Tensor, env: torch.Tensor, back: int = 75):
        """Each foot's lead at its last touchdown before the start state (the trainer's step-lead memory).

        The lead of a landing foot: its centre's distance ahead of the other foot's along the pelvis heading of the
        touchdown's state. Looks back at most ``back`` transitions, within the start's episode. Returns (B, 2) leads [m]
        (0 where none) and (B, 2) bool: the foot touched down in that window. Graph-safe (the device ptr / size)."""
        ep = self.data["ep_step"][self._row(age), env].long()
        n = torch.minimum(
            torch.minimum(torch.full_like(age, back), ep), age
        )  # this episode's transitions in the buffer
        j = torch.arange(back, device=self.device)
        ages = (
            age.unsqueeze(-1) - back + j
        )  # (B, back): transitions t-back .. t-1 (the last one produces the start state)
        first = (back - n).unsqueeze(-1)
        inside = j >= first
        rows = self._row(ages.clamp(min=0))
        e = env.unsqueeze(-1).expand_as(rows)
        c = self.data["contact1"][rows, e]  # (B, back, 2): contact of the state each transition produced
        # the contact before the window's first transition: both feet down when that state is the episode's first or the
        # buffer's oldest (as hindsight_footholds: the first touchdown follows a real lift-off)
        fresh = (n == ep) | (n == age)
        c_before = self.data["contact1"][self._row((age - n - 1).clamp(min=0)), env] | fresh.unsqueeze(-1)  # (B, 2)
        c_prev = torch.cat((torch.ones_like(c[:, :1]), c[:, :-1]), 1)
        c_prev = torch.where((j == first).unsqueeze(-1), c_before.unsqueeze(1), c_prev)
        rise = c & ~c_prev & inside.unsqueeze(-1)  # (B, back, 2)
        found = rise.any(1)  # (B, 2)
        last = (rise.float() * (j + 1).view(1, -1, 1)).argmax(1)  # (B, 2): each foot's latest rising edge
        foot = self.data["foot1"][rows, e]  # (B, back, 2 feet, 2)
        psi = heading(quat_to_mat(self.data["s1"][rows, e][..., 3:7]))  # (B, back)
        hd = torch.stack((torch.cos(psi), torch.sin(psi)), -1)
        df = ((foot[:, :, 0] - foot[:, :, 1]) * hd).sum(-1)  # left ahead of right
        lead = torch.gather(torch.stack((df, -df), -1), 1, last.unsqueeze(1)).squeeze(1)  # (B, 2)
        return torch.where(found, torch.nan_to_num(lead), torch.zeros_like(lead)), found

    @torch.no_grad()
    def hindsight_footholds(self, age: torch.Tensor, env: torch.Tensor, horizon: int = 75, n_steps: int = 2):
        """Positions of the next ``n_steps`` touchdowns of each foot after the start state (the query head's labels).

        Returns (B, n_steps, 2 feet, 2) xy in the start's heading frame relative to its pelvis, and a validity mask
        (B, n_steps, 2). A touchdown is a rising edge of the foot contact flag inside the same episode, within
        ``horizon`` transitions."""
        B, H, a0 = age.shape[0], horizon, age
        ages = a0.unsqueeze(-1) + torch.arange(H, device=self.device)  # transition t+j produces state s_{t+j+1}
        ok_age = ages < self._size_t  # the device copy: this runs inside the query head's CUDA graph
        rows = self._row(torch.minimum(ages, self._size_t - 1))
        e = env.unsqueeze(-1).expand_as(rows)
        c = self.data["contact1"][rows, e]  # (B, H, 2)
        done = self.data["done"][rows, e]  # (B, H)
        prev_row = self._row((a0 - 1).clamp(min=0))
        c0 = self.data["contact1"][prev_row, env]  # contact of the state touchdowns are counted from
        # ...unless it is an episode's first state (that row belongs to the previous episode) or the oldest row: count
        # both feet as down, so the first touchdown follows a real lift-off
        fresh = (self.data["ep_step"][self._row(a0), env] == 0) | (a0 == 0)
        c0 = c0 | fresh.unsqueeze(-1)
        c_prev = torch.cat((c0.unsqueeze(1), c[:, :-1]), 1)
        alive = torch.cumprod(torch.cat((torch.ones(B, 1, device=self.device), 1 - done[:, :-1].float()), 1), 1) > 0
        live = (alive & ok_age).unsqueeze(-1)
        rise = c & ~c_prev & live  # (B, H, 2)
        order = torch.cumsum(rise.long(), 1)  # touchdown counter per foot
        foot = self.data["foot1"][rows, e]  # (B, H, 2, 2)
        s = self.data["s"][self._row(age), env]
        p = s[:, :3]
        psi = heading(quat_to_mat(s[:, 3:7]))
        cs, sn = torch.cos(psi), torch.sin(psi)
        out = torch.zeros(B, n_steps, 2, 2, device=self.device)
        valid = torch.zeros(B, n_steps, 2, dtype=torch.bool, device=self.device)
        for n in range(n_steps):
            hit = rise & (order == n + 1)  # (B, H, 2)
            found = hit.any(1)  # (B, 2)
            idx = hit.float().argmax(1)  # (B, 2)
            xy = torch.gather(foot, 1, idx.view(B, 1, 2, 1).expand(B, 1, 2, 2)).squeeze(1)  # (B, 2, 2)
            d = xy - p[:, None, :2]
            out[:, n, :, 0] = cs[:, None] * d[..., 0] + sn[:, None] * d[..., 1]
            out[:, n, :, 1] = -sn[:, None] * d[..., 0] + cs[:, None] * d[..., 1]
            valid[:, n] = found
        return out, valid
