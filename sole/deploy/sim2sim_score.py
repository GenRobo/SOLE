"""The commanded-crossing score, one implementation for scripts/evaluate.py (all robots at once, torch) and the MuJoCo
sim2sim (one robot, numpy, ``CrossingScore``): ``cmd_update`` is the per-step bookkeeping, ``cmd_success`` the final
verdict.

The rule:
  crossing  3.5 m along the commanded heading from the spawn, within 1 m of its line, with no counted fall before
  rim       the tile's rim (TILE / 2 - EDGE from its centre in x or y) reached with no fall on the tile before. From
            then on falls do not count (the terrain is behind the robot), also before the crossing, which may still come
  hold      a fall within HOLD s after the crossing counts; one at the step the hold ends does not
  success   crossed, no counted fall, and the rim reached or the hold ended inside the trial

CrossingScore's states for one robot, decided (frozen: later steps, e.g. while a video keeps recording, change nothing):
  held     success: the hold ended (step t_cross + HOLD / dt) inside the trial
  rim      success: crossed and on the rim, in either order
  fall     failure: a counted fall (the fall rule, or a non-finite state)
  timeout  failure: the trial ended undecided
and undecided: walk (not crossed; possibly on the rim already, where falls no longer count) and hold (crossed).
"""

from __future__ import annotations

import math

import numpy as np

GOAL, LATERAL, HOLD = 3.5, 1.0, 1.0  # [m] along the command, [m] off its line (--cross_lateral), [s] (--cross_hold)

WALK, HOLDING = "walk", "hold"
HELD, RIM, FALL, TIMEOUT = "held", "rim", "fall", "timeout"
SUCCESS = (HELD, RIM)


def cmd_update(
    xp,
    t: int,
    xy,
    term,
    spawn,
    u,
    centre,
    rim: float,
    hold: int,
    fell_tile,
    fell_cmd,
    crossed,
    t_cross,
    on_rim,
    t_rim,
    goal: float = GOAL,
    lateral: float = LATERAL,
):
    """The commanded-crossing bookkeeping after control step ``t`` for robots in arrays (``xp``: torch or numpy):
    pelvis ``xy`` (N, 2), the fall rule ``term`` (N,), ``spawn`` / ``u`` (the commanded heading's unit vector) /
    ``centre`` (N, 2), ``rim`` [m], ``hold`` [steps]. Returns the new (fell_tile, fell_cmd, crossed, t_cross, on_rim,
    t_rim): a fall on the tile before the rim, a counted fall, the crossing and its step, the rim and its step."""
    fell_tile = fell_tile | (term & ~on_rim)
    held = crossed & (t - t_cross >= hold)
    fell_cmd = fell_cmd | (term & ~on_rim & ~held)
    rel = xy - spawn
    prog, side = (rel * u).sum(-1), abs(rel[..., 1] * u[..., 0] - rel[..., 0] * u[..., 1])
    cross_now = (prog >= goal) & (side <= lateral) & ~crossed & ~fell_cmd
    t_cross = xp.where(cross_now, t, t_cross)
    crossed = crossed | cross_now
    a = abs(xy - centre)
    rim_now = (xp.maximum(a[..., 0], a[..., 1]) >= rim) & ~fell_tile & ~on_rim
    t_rim = xp.where(rim_now, t, t_rim)
    on_rim = on_rim | rim_now
    return fell_tile, fell_cmd, crossed, t_cross, on_rim, t_rim


def cmd_success(crossed, fell_cmd, on_rim, t_cross, steps: int, hold: int):
    """The verdict after ``steps`` control steps: crossed, no counted fall, and the rim or the whole hold."""
    return crossed & ~fell_cmd & (on_rim | (t_cross + hold <= steps - 1))


class CrossingScore:
    """One robot's commanded crossing through ``cmd_update``. ``spawn`` (x, y) and ``yaw`` (the commanded heading) set
    the line, ``centre`` and ``rim`` the tile's rim (centre +- rim in x or y), ``steps`` the trial's control steps,
    ``dt`` their length."""

    def __init__(
        self,
        spawn,
        yaw: float,
        steps: int,
        dt: float,
        rim: float,
        centre=(0.0, 0.0),
        goal: float = GOAL,
        lateral: float = LATERAL,
        hold: float = HOLD,
    ):
        self.spawn = np.array([[float(spawn[0]), float(spawn[1])]])
        self.u = np.array([[math.cos(yaw), math.sin(yaw)]])
        self.centre = np.array([[float(centre[0]), float(centre[1])]])
        self.rim, self.goal, self.lateral = rim, goal, lateral
        self.hold_steps = int(hold / dt)  # as scripts/evaluate.py: int(cross_hold / 0.02)
        self.steps, self.last = steps, steps - 1
        f, i = np.zeros(1, bool), np.full(1, -1, np.int64)
        self.s = [f, f.copy(), f.copy(), i, f.copy(), i.copy()]  # fell_tile, fell_cmd, crossed, t_cross, on_rim, t_rim
        self.state, self.t = WALK, -1  # the state and the step that decided it
        self.along = self.dist = 0.0  # furthest along the command and from the spawn, until the decision

    t_cross = property(lambda self: int(self.s[3][0]))
    t_rim = property(lambda self: int(self.s[5][0]))

    @property
    def decided(self) -> bool:
        return self.state not in (WALK, HOLDING)

    @property
    def success(self) -> bool:
        return self.state in SUCCESS

    def step(self, t: int, xy, fell: bool) -> bool:
        """Control step ``t`` (0-based) done: the pelvis at ``xy`` after it (None: the state is non-finite, which counts
        as the fall rule), ``fell`` whether the fall rule fired. Returns whether the score is decided; once it is,
        nothing changes."""
        if self.decided:
            return True
        p = np.full((1, 2), np.nan) if xy is None else np.array([[float(xy[0]), float(xy[1])]])
        self.s = list(
            cmd_update(
                np,
                t,
                p,
                np.array([bool(fell) or xy is None]),
                self.spawn,
                self.u,
                self.centre,
                self.rim,
                self.hold_steps,
                *self.s,
                goal=self.goal,
                lateral=self.lateral,
            )
        )
        fell_tile, fell_cmd, crossed, t_cross, on_rim, _ = (x[0] for x in self.s)
        if np.isfinite(p).all():
            rel = p[0] - self.spawn[0]
            self.along, self.dist = max(self.along, float(rel @ self.u[0])), max(self.dist, float(np.hypot(*rel)))
        if fell_cmd:
            self.state, self.t = FALL, t
        elif crossed and on_rim:
            self.state, self.t = RIM, t
        elif crossed and t - t_cross >= self.hold_steps:
            self.state, self.t = HELD, t
        elif t >= self.last:  # the trial's end: cmd_success, which the branches above have already decided if true
            self.state, self.t = TIMEOUT, t
        else:
            self.state = HOLDING if crossed else WALK
        return self.decided

    def result(self) -> dict:
        """The episode dict's score fields."""
        return {
            "outcome": self.state,
            "t_outcome": self.t,
            "success": self.success,
            "fell": self.state == FALL,
            "crossed": self.t_cross >= 0,
            "t_cross": self.t_cross,
            "t_rim": self.t_rim,
        }
