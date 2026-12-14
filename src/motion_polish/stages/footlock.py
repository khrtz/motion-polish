"""Foot contacts and foot locking.

Contacts: per foot, the contact point (the ball of the foot, ``toes`` role, else the ankle) is
on the ground while it is low *and* slow. Entering needs both under the ``*_on`` limits; leaving
needs either over the looser ``*_off`` limits (hysteresis), so a contact does not chatter on and
off around one threshold. Contacts shorter than ``min_contact_s`` are dropped and gaps shorter
than ``min_gap_s`` are filled.

Locking: during a contact the contact point is held at one spot on the ground (horizontally, the
median of where the clip puts it over the contact). Between contacts the correction is eased
from the value at the end of one contact to the value at the start of the next across the swing,
so nothing pops. Vertically the whole contact is shifted so its lowest moment touches the floor:
forcing every planted frame to the rest height pushed the heel into the floor at heel strike
(measured: ankle 45 mm under its rest height on CMU 35_01), because the ball is still in the air
there. The shape of the heel-toe roll is kept; height wobble within ``flat_band_m`` of the lowest
point (noise) is flattened onto the floor.

The leg reaches the corrected ankle with two-bone IK (the foot keeps the clip's
angle). Where the leg cannot reach, the hips are lowered just enough, smoothly.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import gaussian_filter1d

from .. import quat as Q
from ..motion import Motion
from ..quat import FloatArray
from .ik import apply_limb_ik
from .retarget import contact_rest_heights


@dataclass(frozen=True)
class ContactSettings:
    #: Enter a contact below this height above the point's rest height (m) ...
    height_on_m: float = 0.03
    #: ... and leave above this one.
    height_off_m: float = 0.05
    #: Enter below this horizontal speed (m/s) ...
    speed_on_mps: float = 0.6
    #: ... and leave above this one.
    speed_off_mps: float = 1.0
    #: The speed limits grow with the body's travel speed: ``on`` is at least this fraction of
    #: the hips' horizontal speed, ``off`` at least 1.5 x that. A running foot's ball rolls at
    #: 0.3-1.5 m/s through a 3-5 frame stance at 30 fps (CMU 35_17, 09_01), above the walking
    #: limits, while the swing foot moves at 6-8 m/s.
    speed_rel_travel: float = 0.4
    #: A foot whose low points over the clip sit above its rest height by up to this (m) is
    #: judged against those low points (a hovering foot still has contacts, which the lock then
    #: brings down); beyond it the foot is taken to be really in the air.
    max_hover_m: float = 0.06
    #: A contact is extended over neighbouring frames while the point stays below this height
    #: above rest (m), whatever its speed: a foot that skims along the floor before it lifts off
    #: (or after it lands) is sliding, not swinging. Just above motion-audit's 0.012 m contact
    #: height, so what the audit counts as planted is held.
    skim_height_m: float = 0.015
    #: Contacts shorter than this are dropped (s).
    min_contact_s: float = 0.07
    #: Gaps between contacts shorter than this are filled (s).
    min_gap_s: float = 0.07


@dataclass(frozen=True)
class FootLockSettings:
    contacts: ContactSettings = ContactSettings()
    #: Push of the knee toward the body's forward, x thigh length (see ``ik``).
    pole_bias: float = 0.15
    #: Mirror knees the clip bends backwards to the front.
    knee_forward: bool = True
    #: Legs reach at most this fraction of thigh + shin.
    max_reach: float = 0.995
    #: Hold planted points at their rest height (fixes hovering and sinking feet while planted).
    pin_height: bool = True
    #: Height changes of a planted point smaller than this are flattened onto the floor (m);
    #: larger ones (the ball still coming down at heel strike) keep their shape. Equal to
    #: ``contacts.height_on_m`` by default: what counts as planted is held flat.
    flat_band_m: float = 0.03
    #: Frames next to a contact that skim the floor after the correction join the contact, up to
    #: this long on each side (s). Without a cap the growth fed itself (each held frame is pinned
    #: down, which lowers the next one): on the synthetic walk the contacts grew from 64 % to 80 %
    #: of the frames and the swing foot was pulled 19 cm.
    max_grow_s: float = 0.07
    #: Each planted foot is placed at least this far from the body's midline (a fraction of the
    #: hip-joint spacing) at the closest moment of its contact, by a sideways shift held for the
    #: whole contact and eased between contacts. CMU 35_01's pelvis sways about 9 cm over a
    #: planted foot and its feet land under the body's midline; on the broad-legged UAL mannequin
    #: that read as legs crossing. UAL's own walk keeps its ankles 0.29 hip widths out at the
    #: closest. 0 turns it off.
    min_foot_gap: float = 0.25
    #: Between contacts the correction fades out while the foot is this high above its rest
    #: height, as a fraction of leg length (from, to): a foot that goes up high (a kick, a
    #: jump, a roll) follows the clip. Normal walk and run swings stay below ``from``.
    fade_height_leg: tuple[float, float] = (0.35, 0.6)
    #: Hold the landing and lifting frames of a contact only partly (see ``lock_feet``).
    soft_edges: bool = False
    #: The hips come down at most this far so legs can reach their held feet (m); past it the
    #: foot is let go of a little (it slips at the end of the contact, as the foot rolls off).
    #: Uncapped, CMU runs dropped the hips 8 cm at push-off: a visible crouch.
    max_hip_drop_m: float = 0.015
    #: Smoothing (s) of the hips drop that lets legs reach their locked feet.
    hip_drop_smooth_s: float = 0.1
    #: With ``pin_height``: first move the whole clip up or down so that the feet's low point
    #: over the clip (see ``_settle_shift``) is at its rest height. A figure sunk into the floor
    #: or floating as a whole is moved, not crouched or stretched: UAL's own walk floats 15 mm,
    #: and sunk by 25 mm (``degrade.sink``) its feet were pulled up by bending the knees.
    settle: bool = True


DEFAULT_FOOTLOCK = FootLockSettings()


def _runs(mask: np.ndarray) -> list[tuple[int, int]]:
    m = np.asarray(mask, bool)
    if m.size == 0:
        return []
    d = np.diff(np.concatenate([[0], m.astype(int), [0]]))
    return list(zip(np.flatnonzero(d == 1).tolist(), (np.flatnonzero(d == -1) - 1).tolist()))


def _contact_groups(mask: np.ndarray, loop: bool) -> list[np.ndarray]:
    """Frame indices of each contact. A loop is stored closed (its last frame repeats the first):
    a contact running over the seam is one contact, its frames at the end then those at the
    start (the repeated last frame is left out). Taken as two, the two halves were held 13 mm
    apart on a CMU walk loop, a jump at the seam."""
    m = np.asarray(mask, bool)
    if not loop or m.size < 2:
        return [np.arange(a, b + 1) for a, b in _runs(m)]
    runs = _runs(m[:-1])
    groups = [np.arange(a, b + 1) for a, b in runs]
    if len(runs) > 1 and runs[0][0] == 0 and runs[-1][1] == m.size - 2:
        groups = [np.concatenate([groups[-1], groups[0]])] + groups[1:-1]
    return groups


def contact_point(motion: Motion, side: str) -> int:
    sk = motion.skeleton
    return sk.role(f"toes_{side}") if sk.has_role(f"toes_{side}") else sk.role(f"foot_{side}")


def heel_point(motion: Motion, side: str, pos: FloatArray, rot: FloatArray) -> FloatArray:
    """``(F, 3)`` the heel: the floor point under the ankle in the rest pose, carried with the foot.
    Its height above the floor at rest is 0 (the rest pose's lowest foot point is on the floor)."""
    sk = motion.skeleton
    a = sk.role(f"foot_{side}")
    rpos, rrot = sk.rest_world()
    pts = [a] + sk.descendants(a)
    low = min(rpos[j, 1] for j in pts)
    heel = np.array([rpos[a, 0], low, rpos[a, 2]])
    local = Q.rotate(Q.inv(rrot[a]), heel - rpos[a])
    return pos[:, a] + Q.rotate(rot[:, a], local[None])


def rest_height(motion: Motion, joint: int, pos: FloatArray) -> float:
    rh = contact_rest_heights(motion.skeleton)
    name = motion.skeleton.names[joint]
    if name in rh:
        return rh[name]
    return float(np.percentile(pos[:, joint, 1], 2))


def detect_contacts(motion: Motion, settings: ContactSettings = ContactSettings(),
                    pos: FloatArray | None = None) -> dict[str, np.ndarray]:
    """``{"l": (F,) bool, "r": (F,) bool}`` planted frames per foot."""
    if pos is None:
        pos = motion.positions()
    out = {}
    hips = pos[:, motion.carrier()].copy()
    hips[:, 1] = 0.0
    travel = np.linalg.norm(np.gradient(hips, axis=0), axis=-1) * motion.fps
    travel = gaussian_filter1d(travel, sigma=max(1.0, 0.25 * motion.fps), mode="wrap" if motion.loop else "nearest")
    v_on = np.maximum(settings.speed_on_mps, settings.speed_rel_travel * travel)
    v_off = np.maximum(settings.speed_off_mps, 1.5 * settings.speed_rel_travel * travel)
    for s in "lr":
        j = contact_point(motion, s)
        p = pos[:, j]
        h = p[:, 1] - rest_height(motion, j, pos)
        h = h - float(np.clip(np.percentile(h, 2), 0.0, settings.max_hover_m))
        hv = p.copy()
        hv[:, 1] = 0.0
        if motion.loop:
            ext = np.concatenate([hv[-2:-1] - (hv[-1] - hv[0]), hv, hv[1:2] + (hv[-1] - hv[0])])
            v = np.linalg.norm(np.gradient(ext, axis=0), axis=-1)[1:-1] * motion.fps
        else:
            v = np.linalg.norm(np.gradient(hv, axis=0), axis=-1) * motion.fps
        on = (h < settings.height_on_m) & (v < v_on)
        off = (h > settings.height_off_m) | (v > v_off)
        state = False
        c = np.zeros(len(h), bool)
        for i in range(len(h)):
            if not state and on[i]:
                state = True
            elif state and off[i]:
                state = False
            c[i] = state
        # extend over skimming frames on both sides
        low = h < settings.skim_height_m
        for a, b in _runs(c):
            i = a - 1
            while i >= 0 and low[i] and not c[i]:
                c[i] = True
                i -= 1
            i = b + 1
            while i < len(c) and low[i] and not c[i]:
                c[i] = True
                i += 1
        # fill short gaps, then drop short contacts
        gap = max(1, int(round(settings.min_gap_s * motion.fps)))
        for a, b in _runs(~c):
            if a > 0 and b < len(c) - 1 and b - a + 1 < gap:
                c[a:b + 1] = True
        short = max(1, int(round(settings.min_contact_s * motion.fps)))
        for a, b in _runs(c):
            if b - a + 1 < short:
                c[a:b + 1] = False
        if motion.loop:
            c[-1] = c[0] = c[0] or c[-1]
        out[s] = c
    return out


def _smoothstep(u: FloatArray) -> FloatArray:
    u = np.clip(u, 0.0, 1.0)
    return u * u * (3 - 2 * u)


def displacement(p: FloatArray, contact: np.ndarray, rest_h: float | None, band: float = 0.03,
                 hold: FloatArray | None = None) -> FloatArray:
    """Correction ``(F, 3)`` that holds ``p`` still during each contact and eases between them.
    ``hold`` ``(F,)`` in 0..1: how fully each contact frame is held (frames where the foot is
    still landing or already lifting get less); the held point is the median of the fully held
    frames."""
    f = len(p)
    d = np.zeros((f, 3))
    runs = _runs(contact)
    if not runs:
        return d
    w = np.ones(f) if hold is None else np.asarray(hold, float)
    for a, b in runs:
        seg = p[a:b + 1]
        full = w[a:b + 1] > 0.5
        tgt = np.median(seg[full] if full.any() else seg, axis=0)
        d[a:b + 1, 0] = tgt[0] - seg[:, 0]
        d[a:b + 1, 2] = tgt[2] - seg[:, 2]
        if rest_h is not None:
            # the lowest moment of the contact touches the floor; a roll that lifts the point
            # more than ``band`` keeps its shape, smaller wobble (noise) is flattened
            lo = seg[:, 1].min()
            excess = seg[:, 1] - lo
            d[a:b + 1, 1] = rest_h + np.maximum(excess - band, 0.0) - seg[:, 1]
        d[a:b + 1] *= w[a:b + 1, None]
    # between contacts: ease from the end value of one to the start value of the next
    for (a0, b0), (a1, b1) in zip(runs, runs[1:]):
        n = a1 - b0
        u = _smoothstep(np.arange(1, n) / n)[:, None]
        d[b0 + 1:a1] = (1 - u) * d[b0] + u * d[a1]
    d[:runs[0][0]] = d[runs[0][0]]
    d[runs[-1][1] + 1:] = d[runs[-1][1]]
    return d


def _ease_between(values: FloatArray, runs: list[tuple[int, int]], f: int, loop: bool) -> FloatArray:
    """``(F, 3)``: ``values[i]`` over run i, smoothstep from one run's value to the next between
    runs, held before the first and after the last (wrapping for loops)."""
    out = np.zeros((f, 3))
    for (a, b), v in zip(runs, values):
        out[a:b + 1] = v
    pairs = list(zip(runs, runs[1:], values, values[1:]))
    if loop and len(runs) > 1:
        pairs.append((runs[-1], (runs[0][0] + f - 1, runs[0][1] + f - 1), values[-1], values[0]))
    for (a0, b0), (a1, b1), v0, v1 in pairs:
        n = a1 - b0
        for i in range(b0 + 1, a1):
            u = _smoothstep(np.array((i - b0) / n))
            out[i % (f - 1) if loop else i] = v0 + (v1 - v0) * u
    if not loop:
        out[:runs[0][0]] = values[0]
        out[runs[-1][1] + 1:] = values[-1]
    elif len(runs) == 1:
        out[:] = values[0]
    if loop:
        out[-1] = out[0]
    return out


def _widen_steps(motion: Motion, pos: FloatArray, contacts: dict[str, np.ndarray], corr: dict[str, FloatArray],
                 gap: float) -> None:
    """Shift each contact sideways (held over it, eased between) so that the planted ankle is at
    least ``gap`` hip widths from the body's midline at the contact's closest moment."""
    sk = motion.skeleton
    hl, hr = pos[:, sk.role("upper_leg_l")], pos[:, sk.role("upper_leg_r")]
    side = hl - hr
    side[:, 1] = 0.0
    width = np.linalg.norm(side, axis=-1)
    side = side / np.maximum(width[:, None], 1e-12)
    mid = (hl + hr) / 2
    for s, sg in (("l", 1.0), ("r", -1.0)):
        runs = _runs(contacts[s])
        if not runs:
            continue
        ankle = pos[:, sk.role(f"foot_{s}")] + corr[s]
        x = np.sum((ankle - mid) * side, -1) * sg
        groups = _contact_groups(contacts[s], motion.loop)
        shift_of = {}
        for g in groups:
            need = max(0.0, gap * float(np.median(width[g])) - float(x[g].min()))
            d = side[g].mean(axis=0)
            d[1] = 0.0
            v = d / max(np.linalg.norm(d), 1e-12) * need * sg
            for i in g:
                shift_of[int(i)] = v
        # a run over a loop's seam is two runs here, with the same shift
        shifts = [shift_of.get(a, shift_of.get(b, np.zeros(3))) for a, b in runs]
        corr[s] = corr[s] + _ease_between(np.array(shifts), runs, motion.n_frames, motion.loop)


def knee_heading(motion: Motion, side: str, pos: FloatArray) -> FloatArray:
    """Where a knee bends: over the foot while the foot is down (a turned-out stance turns the
    knee out with it), the body's forward while it is up (a swinging foot's heading is noise:
    following it put the knee 9 cm inside the leg on a CMU walk). Feet more than 45 degrees off
    the body's forward count as that far."""
    sk = motion.skeleton
    fwd = sk.forward(pos)
    if not sk.has_role(f"toes_{side}"):
        return fwd
    ball = pos[:, sk.role(f"toes_{side}")]
    fd = ball - pos[:, sk.role(f"foot_{side}")]
    fd[:, 1] = 0.0
    fd /= np.maximum(np.linalg.norm(fd, axis=-1, keepdims=True), 1e-12)
    ang = np.arctan2(np.cross(fwd, fd)[:, 1], np.sum(fwd * fd, -1))
    ang = np.clip(ang, -np.pi / 4, np.pi / 4)
    h = ball[:, 1] - np.percentile(ball[:, 1], 5)
    v = np.linalg.norm(np.gradient(ball[:, [0, 2]], axis=0), axis=-1) * motion.fps
    down = ((h < 0.04) & (v < 0.8)).astype(float)
    sig = max(1.0, 0.05 * motion.fps)
    down = gaussian_filter1d(down, sig, mode="wrap" if motion.loop else "nearest")
    a = gaussian_filter1d(ang * down, sig, mode="wrap" if motion.loop else "nearest")
    # turn the body's forward about the vertical by the (down-weighted) foot angle
    return Q.rotate(Q.from_axis_angle(np.array([0.0, 1.0, 0.0]), a), fwd)


def knee_reference(motion: Motion, side: str, pos: FloatArray | None = None) -> FloatArray:
    return knee_guide(motion, side, pos)[0]


def knee_guide(motion: Motion, side: str, pos: FloatArray | None = None) -> tuple[FloatArray, FloatArray]:
    """``(reference, trust)``: ``knee_reference`` and how far to trust it per frame (0..1).

    The body's forward comes from the hip line, which says nothing when the pelvis is tipped
    on its side (a cartwheel, a roll: CMU 02_07 at 14.7 s, where it turned 104 degrees in one
    frame). Trust falls to 0 when the hip line is tilted more than 60 degrees from level or the
    reference turns faster than 20 degrees per frame (at 30 fps); IK then keeps the clip's own
    knee there."""
    sk = motion.skeleton
    if pos is None:
        pos = motion.positions()
    ref = _knee_reference(motion, side, pos)
    hl = pos[:, sk.role("upper_leg_l")] - pos[:, sk.role("upper_leg_r")]
    level = np.linalg.norm(hl[:, [0, 2]], axis=-1) / np.maximum(np.linalg.norm(hl, axis=-1), 1e-12)
    trust = _smoothstep((level - 0.5) / 0.3)
    if len(ref) > 1:
        step = np.degrees(np.arccos(np.clip(np.sum(ref[1:] * ref[:-1], axis=-1), -1.0, 1.0))) * 30.0 / motion.fps
        rate = np.maximum(np.concatenate([step[:1], step]), np.concatenate([step, step[-1:]]))
        trust = trust * (1.0 - _smoothstep((rate - 10.0) / 10.0))
    sig = max(0.5, 0.05 * motion.fps)
    trust = np.minimum(trust, gaussian_filter1d(trust, sig, mode="wrap" if motion.loop else "nearest"))
    return ref, trust


def _knee_reference(motion: Motion, side: str, pos: FloatArray) -> FloatArray:
    """Where a knee should point, per frame: the horizontal direction of its foot (ankle to toes),
    falling back to the body's forward. The foot is a better guide than the hips in wide or
    turned stances (a lunge to the side, a sword stance), where the knee follows the toes."""
    sk = motion.skeleton
    fwd = sk.forward(pos)
    if not sk.has_role(f"toes_{side}"):
        return fwd
    d = pos[:, sk.role(f"toes_{side}")] - pos[:, sk.role(f"foot_{side}")]
    d[:, 1] = 0.0
    n = np.linalg.norm(d, axis=-1, keepdims=True)
    fd = d / np.maximum(n, 1e-12)
    # trust the foot when it is clearly horizontal and points the body's way; a foot pointing
    # down (swing) or backwards (a running back-kick) has a meaningless heading, so blend to
    # the body's forward there instead of following it round
    length = np.clip((n - 0.02) / 0.04, 0.0, 1.0)
    agree = np.clip(2.0 * np.sum(fd * fwd, axis=-1, keepdims=True), 0.0, 1.0)
    w = length * agree
    ref = w * fd + (1 - w) * fwd
    # a body that spins fast turns the reference fast too; a short Gaussian (50 ms) keeps the
    # knee from following it in a single frame
    sig = max(0.5, 0.05 * motion.fps)
    if motion.loop:                      # stored closed: wrap over all frames but the last
        body = gaussian_filter1d(ref[:-1], sig, axis=0, mode="wrap")
        ref = np.concatenate([body, body[:1]])
    else:
        ref = gaussian_filter1d(ref, sig, axis=0, mode="nearest")
    return ref / np.maximum(np.linalg.norm(ref, axis=-1, keepdims=True), 1e-12)


def _settle_shift(motion: Motion, pos: FloatArray, rot: FloatArray) -> float:
    """Vertical move that puts the feet's low point over the clip (2nd percentile of the lower of
    ball and heel, the lower foot) at its rest height."""
    sk = motion.skeleton
    lows = []
    for s in "lr":
        j = contact_point(motion, s)
        rh = rest_height(motion, j, pos)
        y = pos[:, j, 1]
        if j != sk.role(f"foot_{s}"):
            y = np.minimum(y, heel_point(motion, s, pos, rot)[:, 1] + rh)
        lows.append(float(np.percentile(y - rh, 2)))
    return -min(lows)


def lock_feet(motion: Motion, settings: FootLockSettings = DEFAULT_FOOTLOCK,
              contacts: dict[str, np.ndarray] | None = None) -> tuple[Motion, dict[str, np.ndarray]]:
    """Hold planted feet still with leg IK. Returns the motion and the contacts used."""
    sk = motion.skeleton
    pos, rot = motion.fk()
    if contacts is None:
        contacts = detect_contacts(motion, settings.contacts, pos)
    f = motion.n_frames
    period = f - 1
    # loops: work on three cycles so contacts that cross the seam are held across it
    if motion.loop:
        travel = pos[-1, motion.carrier()] - pos[0, motion.carrier()]
        travel[1] = 0.0
    contacts = {s: np.array(contacts[s], bool) for s in "lr"}
    settle = 0.0
    if settings.pin_height and settings.settle:
        settle = _settle_shift(motion, pos, rot)
        if abs(settle) > 1e-4:
            motion = motion.copy()
            vec = np.zeros((f, 3))
            vec[:, 1] = settle
            motion.move_joint_world(motion.carrier(), vec)
            pos, rot = motion.fk()
    corr: dict[str, FloatArray] = {}
    for s in "lr":
        j = contact_point(motion, s)
        p = pos[:, j].copy()
        rh = rest_height(motion, j, pos) if settings.pin_height else None
        if rh is not None and j != sk.role(f"foot_{s}"):
            # heights are those of the foot's lowest point, ball or heel: at heel strike the
            # ball is up and the heel is on the floor. Pinning the ball alone pushed the heel
            # 4 to 5 cm into the floor on CMU walks (the floor stage then lifted it back by
            # bending the knee: a crouch).
            heel_y = heel_point(motion, s, pos, rot)[:, 1]
            p[:, 1] = np.minimum(p[:, 1], heel_y + rh)
        # the correction lowers a contact's end onto the floor; frames next to it that end up
        # skimming the floor after the correction are held too (one frame per pass, up to
        # ``max_grow_s``)
        # landing and lifting frames of a contact are held only partly: from full at the skim
        # height down to none at the contact height. Held fully, the first frame of a landing
        # (ball 12 mm up, still moving) was pulled 21 mm forward in one frame.
        if rh is not None and settings.soft_edges:
            # heights of the ball itself (at heel strike it is still up), above its lowest point
            # in the same contact (a whole contact can float: it is pinned down below)
            by = pos[:, j, 1]
            hr = np.zeros(f)
            for a0, b0 in _runs(contacts[s]):
                hr[a0:b0 + 1] = by[a0:b0 + 1] - by[a0:b0 + 1].min()
            span = max(settings.contacts.height_on_m - settings.contacts.skim_height_m, 1e-6)
            hold = 1.0 - _smoothstep((hr - settings.contacts.skim_height_m) / span)
            # ... and, while the ball is still above the floor (from 4 mm to 10 mm up), from full
            # below 0.2 m/s to none at 0.6 m/s: a ball still swinging in to land. On the floor
            # a moving ball is a slide and is held.
            v = np.linalg.norm(np.gradient(pos[:, j][:, [0, 2]], axis=0), axis=-1) * motion.fps
            up = _smoothstep((hr - 0.004) / 0.006)
            hold = hold * (1.0 - up * _smoothstep((v - 0.2) / 0.4))
        else:
            hold = None
        passes = int(round(settings.max_grow_s * motion.fps))
        if motion.loop:              # the seam's neighbours are the other end, moved by the travel
            ext = np.concatenate([p[-2:-1] - travel, p, p[1:2] + travel])
            step = (ext[2:] - ext[:-2]) / 2
        else:
            step = np.gradient(p, axis=0)
        slow = np.linalg.norm(step[:, [0, 2]], axis=-1) * motion.fps < 0.3
        # a contact starts at its first slow frame and ends at its last: the frame a foot lands
        # on is often still moving (12 mm up at 0.6 m/s on the synthetic walk), and holding it
        # pulled it 21 mm in one frame and lowered the hips to reach
        trimmed = contacts[s].copy()
        for g in _contact_groups(contacts[s], motion.loop):
            idx = np.flatnonzero(slow[g])
            trimmed[g] = False
            if len(idx):
                trimmed[g[idx[0]:idx[-1] + 1]] = True
        if motion.loop:
            trimmed[-1] = trimmed[0]
        contacts[s] = trimmed
        for it in range(passes + 1):
            c = contacts[s]
            if motion.loop:
                pe = np.concatenate([p[:-1] - travel, p[:-1], p + travel])
                ce = np.concatenate([c[:-1], c[:-1], c])
                he = None if hold is None else np.concatenate([hold[:-1], hold[:-1], hold])
                corr[s] = displacement(pe, ce, rh, settings.flat_band_m, he)[period:2 * period + 1]
            else:
                corr[s] = displacement(p, c, rh, settings.flat_band_m, hold)
            if rh is None or it == passes:
                break
            low = (p[:, 1] + corr[s][:, 1]) < rh + settings.contacts.skim_height_m
            # only slow frames: holding a frame that moves fast drags the foot back by a lot
            grow = low & slow & ~c & (np.roll(c, 1) | np.roll(c, -1))
            if not motion.loop:
                grow[0] &= bool(c[1]) if len(c) > 1 else False
                grow[-1] &= bool(c[-2]) if len(c) > 1 else False
            if not grow.any():
                break
            contacts[s] = c | grow
        if rh is not None:
            # a foot that leaves the floor fast but stays skimming it after the correction is
            # lifted to the skim height instead (held, it would be dragged back; left low, it
            # drags along the floor)
            h = p[:, 1] + corr[s][:, 1]
            # (also the landing and lifting frames of a contact, which are held only partly)
            loose = contacts[s] & (hold < 0.5) if hold is not None else np.zeros(f, bool)
            drag = ((~contacts[s] & ~slow) | loose) & (h < rh + settings.contacts.skim_height_m)
            corr[s][:, 1] += np.where(drag, rh + settings.contacts.skim_height_m - h, 0.0)
    if settings.min_foot_gap > 0:
        _widen_steps(motion, pos, contacts, corr, settings.min_foot_gap)
    lo, hi = (x * sk.leg_length() for x in settings.fade_height_leg)
    for s in "lr":
        j = contact_point(motion, s)
        h = pos[:, j, 1] - rest_height(motion, j, pos)
        corr[s] = corr[s] * (1.0 - _smoothstep(np.clip((h - lo) / max(hi - lo, 1e-6), 0.0, 1.0)))[:, None]
    targets = {s: pos[:, sk.role(f"foot_{s}")] + corr[s] for s in "lr"}
    # how far the hips must come down so both legs can reach
    drop = np.zeros(f)
    for s in "lr":
        hip, knee, ankle = (pos[:, sk.role(f"{r}_{s}")] for r in ("upper_leg", "lower_leg", "foot"))
        # a leg the clip already stretches further than ``max_reach`` may stay that stretched:
        # the hips come down only for reach the held foot adds (else a clean walk that straightens
        # its legs crouched by 15 mm)
        reach = np.maximum((np.linalg.norm(knee - hip, axis=-1) + np.linalg.norm(ankle - knee, axis=-1))
                           * settings.max_reach, np.linalg.norm(ankle - hip, axis=-1))
        tgt = ankle + corr[s]
        dv = tgt - hip
        horiz = np.linalg.norm(dv[:, [0, 2]], axis=-1)
        need_v = np.sqrt(np.maximum(reach ** 2 - horiz ** 2, 0.0))
        excess = np.maximum(-dv[:, 1] - need_v, 0.0)
        drop = np.maximum(drop, excess)
    drop = np.minimum(drop, settings.max_hip_drop_m)
    out = motion
    if np.any(drop > 1e-5):
        from .floor import ease_up
        w = max(1, int(round(settings.hip_drop_smooth_s * motion.fps)))
        dd = ease_up(drop, w, motion.loop)
        out = motion.copy()
        vec = np.zeros((f, 3))
        vec[:, 1] = -dd
        out.move_joint_world(out.carrier(), vec)
    for s in "lr":
        _, trust = knee_guide(out, s, pos)
        ref = knee_heading(out, s, pos)
        out = apply_limb_ik(out, sk.role(f"upper_leg_{s}"), sk.role(f"lower_leg_{s}"), sk.role(f"foot_{s}"),
                            targets[s], forward=ref, pole_bias=settings.pole_bias,
                            knee_forward=settings.knee_forward, max_reach=1.0, forward_weight=trust)
    out.meta["footlock"] = {"hip_drop_max_m": float(drop.max()), "settle_m": float(settle),
                            "contact_share": {s: float(np.mean(contacts[s])) for s in "lr"}}
    return out, contacts
