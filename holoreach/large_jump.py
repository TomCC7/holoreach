"""Training-only static goal jumps carried as ordinary reference frames."""
import mujoco
import numpy as np
from scipy.spatial.transform import Rotation
from .config import (DT, MANIFEST, SITES, UPPER_Q, LARGEJUMP_MIN_DISPLACEMENT, LARGEJUMP_MAX_DISPLACEMENT,
                     LARGEJUMP_MIN_BASE_SHIFT, LARGEJUMP_MAX_BASE_SHIFT, load_model, validate_largejump_minima)
from .data import Clip, ReferenceBank

JUMP_TICK = 12  # 0.24 s after ordinary RSI; no simulator event at this tick.
MIX = (4, 50)
CLIP_COUNTS = {"wbt": 39, "smooth_hold": 5, "decoupled": 2, "large_jump": MIX[0]}


def _validate_ticks(ticks, frames):
    if not ticks or not 0 < ticks[0] or ticks[-1] >= frames-1 or ticks != sorted(set(ticks)):
        raise ValueError('Step ticks must be strictly increasing inside the clip')


def _static_native_frame(model, scratch, pose):
    if pose.shape != (model.nq,) or not np.isfinite(pose).all():
        raise ValueError('Invalid native pose')
    q = pose[UPPER_Q]
    limits = model.jnt_range[1:]
    if np.any(q < limits[:, 0]) or np.any(q > limits[:, 1]):
        raise ValueError('Endpoint outside native joint limits')
    scratch.qpos[:] = pose
    scratch.qvel[:] = 0.
    mujoco.mj_fwdPosition(model, scratch)
    if any(c.dist < -1e-5 and not (
        'r1pro_floor' in (names := [model.geom(int(g)).name for g in c.geom])
        and any('wheel' in name for name in names)) for c in scratch.contact):
        raise ValueError('Endpoint penetrating contact')
    sites = [model.site(s).id for s in SITES[:-1]]
    r = Rotation.from_quat(pose[[4, 5, 6, 3]]).as_matrix()
    p = np.vstack((scratch.site_xpos[sites], [*pose[:2], 0.]))
    return dict(p=p, r=np.concatenate((scratch.site_xmat[sites].reshape(-1, 3, 3), r[None])),
                root=pose[:3], root_r=r, root_q=pose[3:7], q_ref=q, native_qpos=pose,
                v=np.zeros_like(p), dq_ref=np.zeros_like(q), ref_root_vel=np.zeros(6),
                native_qvel=np.zeros(model.nv), is_hold=1, ref_vel_valid=0, is_decoupled_synthetic=0,
                reward_mask=np.ones(len(SITES)))


def linked_translation_clip(model, scratch, pose, frames, stages, *, episode_id, split):
    """Static native-FK pose plus piecewise-constant world XY offsets (not deltas)."""
    stages = list(stages)
    ticks = [t for t, _ in stages]
    _validate_ticks(ticks, frames)
    xy = np.asarray([offset for _, offset in stages])
    if xy.shape != (len(ticks), 2) or not np.isfinite(xy).all():
        raise ValueError('Invalid linked translation offset')
    frame = _static_native_frame(model, scratch, pose)
    arrays = {k: np.repeat(np.asarray(v, dtype=np.float32)[None], frames, axis=0) for k, v in frame.items()}
    translations = {k: frame[k] for k in ('p', 'root', 'native_qpos')}
    for tick, offset in stages:
        for key, origin in translations.items():
            arrays[key][tick:, ..., :2] = origin[..., :2] + offset
    return Clip(episode_id, split, arrays, 'large_jump')


class LargeJumpBank(ReferenceBank):
    def __init__(self, manifest=MANIFEST, split='train', seed=20261116, *, ratio=MIX[0]/MIX[1],
                 min_displacement=LARGEJUMP_MIN_DISPLACEMENT, min_base_shift=LARGEJUMP_MIN_BASE_SHIFT,
                 curriculum=None, update=0):
        if split != 'train':
            raise ValueError('Large jumps are TRAIN-only')
        validate_largejump_minima(min_displacement, min_base_shift)
        super().__init__(manifest, split, seed)
        self.min_displacement = min_displacement
        self.min_base_shift = min_base_shift
        self.curriculum = curriculum.validate() if curriculum is not None else None
        self.step_max_m = self.curriculum.max_at(update) if self.curriculum is not None else None
        self.samples['large_jump'] = 0
        self.ratio = 0.
        self.set_ratio(ratio)
        self.model = load_model()
        self.scratch = mujoco.MjData(self.model)
        self.sites = [self.model.site(s).id for s in SITES[:-1]]

    def set_ratio(self, ratio):
        if not 0. <= ratio <= 1.:
            raise ValueError('largejump ratio must be in [0, 1]')
        if ratio != self.ratio:
            self.ratio = ratio
            self._cycle.clear()

    def sample(self, seconds=8.52, kind=None):
        if kind is not None or not self.ratio:
            return super().sample(seconds, kind)
        if not self._cycle:
            # Exact quotas for 4% and 8%; unbiased rounding for other ratios.
            quota = self.ratio * MIX[1]
            jumps = int(quota)
            if quota != jumps and self.rng.random() < quota - jumps:
                jumps += 1
            ordinary = MIX[1] - jumps
            holds, decoupled = round(ordinary * .10), round(ordinary * .05)
            self._cycle = list(self.rng.permutation(
                ['wbt'] * (ordinary-holds-decoupled) + ['smooth_hold'] * holds
                + ['decoupled'] * decoupled + ['large_jump'] * jumps))
        kind = str(self._cycle.pop())
        if kind != 'large_jump':
            return super().sample(seconds, kind)
        for _ in range(256):
            try:
                src = self.load(int(self.rng.integers(len(self.rows))), seconds=seconds)
                result = self.jump(src)
            except ValueError:
                continue
            self.samples[kind] += 1
            return result
        raise RuntimeError('No admissible static jump endpoint in 256 attempts')

    def jump(self, src):
        t = JUMP_TICK
        if src.split != 'train' or src.kind != 'wbt' or len(src) <= t+1:
            raise ValueError('Expected a valid TRAIN WBT window')
        if self.curriculum is not None:
            return self.linked_jump(src)
        a = src.arrays
        pose = a['native_qpos'][t].astype(np.float64)
        q = pose[UPPER_Q]
        limits = self.model.jnt_range[1:]
        if np.any(q < limits[:,0]) or np.any(q > limits[:,1]):
            raise ValueError('Endpoint outside native joint limits')
        angle = self.rng.uniform(-np.pi,np.pi)
        shift = self.rng.uniform(self.min_base_shift, LARGEJUMP_MAX_BASE_SHIFT)
        pose[:2] = a['native_qpos'][0,:2] + shift*np.array([np.cos(angle),np.sin(angle)])
        turn = Rotation.from_rotvec([0,0,self.rng.uniform(-.20,.20)])
        rot = turn * Rotation.from_quat(pose[[4,5,6,3]])
        pose[3:7] = rot.as_quat()[[3,0,1,2]]
        d = self.scratch  # NEVER a live world
        d.qpos[:] = pose
        d.qvel[:] = 0
        mujoco.mj_fwdPosition(self.model,d)
        p = np.vstack((d.site_xpos[self.sites], [pose[0], pose[1], 0.]))
        r = np.concatenate((d.site_xmat[self.sites].reshape(-1,3,3), rot.as_matrix()[None]))
        # Reject non-wheel contacts/penetrations; ordinary wheel/floor support is allowed.
        for c in d.contact:
            names = [self.model.geom(int(g)).name for g in c.geom]
            if c.dist < -1e-5 and not ('r1pro_floor' in names and any('wheel' in g for g in names)):
                raise ValueError('Endpoint penetrating contact')
        displacement = np.linalg.norm(p[1:3]-a['p'][0,1:3],axis=-1)
        if not np.all((displacement >= self.min_displacement) & (displacement <= LARGEJUMP_MAX_DISPLACEMENT)):
            raise ValueError('Wrist displacement outside admission band')
        out = {k:v.copy() for k,v in a.items()}
        out['ref_vel_valid'] = src.ref_vel_valid().copy()
        for k,v in dict(p=p, r=r, v=0, root=pose[:3], root_r=rot.as_matrix(), root_q=pose[3:7],
                        ref_root_vel=0, q_ref=q, dq_ref=0, native_qpos=pose, native_qvel=0, is_hold=1, ref_vel_valid=0).items():
            out[k][t:] = v
        if not all(np.isfinite(v).all() for v in out.values()):
            raise ValueError('Nonfinite jump')
        return Clip(src.episode_id, src.split, out, 'large_jump')

    def _posture_jump(self, src, pose0, cfg):
        initial = _static_native_frame(self.model, self.scratch, pose0)
        z0 = initial['p'][1:3, 2].mean()
        root0 = np.asarray(initial['root_r'])
        yaw0 = np.arctan2(root0[1, 0], root0[0, 0])
        offset = np.zeros(2)
        if self.rng.random() < .5:
            angle = self.rng.uniform(-np.pi, np.pi)
            offset = self.rng.uniform(cfg.min_m, self.step_max_m) * np.array([np.cos(angle), np.sin(angle)])
        best_delta, raised = 0., None
        for _ in range(8):
            try:
                candidate = self.load(int(self.rng.integers(len(self.rows))), seconds=.1)
                pose1 = candidate.arrays['native_qpos'][0].copy()
                # Keep the native tilt, but discard the other episode's XY origin and yaw.
                pose1[:2] = pose0[:2] + offset
                rotation = Rotation.from_quat(pose1[3:7], scalar_first=True)
                matrix = rotation.as_matrix()
                yaw1 = np.arctan2(matrix[1, 0], matrix[0, 0])
                aligned = Rotation.from_rotvec([0., 0., yaw0 - yaw1]) * rotation
                pose1[3:7] = aligned.as_quat(scalar_first=True)
                frame = _static_native_frame(self.model, self.scratch, pose1)
            except ValueError:
                continue
            delta = abs(frame['p'][1:3, 2].mean() - z0)
            if delta > best_delta:
                raised, best_delta = frame, delta
        if raised is None:
            raise ValueError('No admissible TRAIN posture with a different wrist height')

        tick = JUMP_TICK
        stages = [(0, initial), (tick, raised)]
        if cfg.omni_reversal and self.rng.random() < cfg.reversal_fraction:
            lo = round(cfg.reversal_min_interval_s / DT)
            hi = round(cfg.reversal_max_interval_s / DT)
            jumps = int(self.rng.integers(2, 4))
            tick += int(self.rng.integers(lo, hi + 1))
            pose2 = pose0.copy()
            pose2[:2] -= offset
            stages.append((tick, _static_native_frame(self.model, self.scratch, pose2)))
            if jumps == 3:
                tick += int(self.rng.integers(lo, hi + 1))
                stages.append((tick, raised))
        else:
            stages.append((round(cfg.reversal_s / DT), initial))
        _validate_ticks([t for t, _ in stages[1:]], len(src))
        arrays = {k: np.empty((len(src), *np.shape(v)), dtype=np.float32) for k, v in initial.items()}
        for (tick, frame), end in zip(stages, [t for t, _ in stages[1:]] + [len(src)]):
            for key, value in frame.items():
                arrays[key][tick:end] = value
        return Clip(src.episode_id, src.split, arrays, 'large_jump')

    def linked_jump(self, src):
        cfg = self.curriculum
        assert cfg is not None and self.step_max_m is not None
        pose = src.arrays['native_qpos'][0].astype(np.float64)
        if cfg.posture_jump_fraction and self.rng.random() < cfg.posture_jump_fraction:
            return self._posture_jump(src, pose, cfg)
        yaw = Rotation.from_quat(pose[[4, 5, 6, 3]]).as_euler('xyz')[2]
        heading = yaw if self.rng.random() < cfg.forward_fraction else self.rng.uniform(-np.pi, np.pi)
        distance = self.rng.uniform(cfg.min_m, self.step_max_m)
        offset = distance * np.array([np.cos(heading), np.sin(heading)])
        stages = [(JUMP_TICK, offset)]
        if self.rng.random() < cfg.reversal_fraction:
            if cfg.omni_reversal:
                lo = round(cfg.reversal_min_interval_s / DT)
                hi = round(cfg.reversal_max_interval_s / DT)
                tick = JUMP_TICK
                for i in range(1, int(self.rng.integers(2, 4))):
                    tick += int(self.rng.integers(lo, hi + 1))
                    stages.append((tick, -offset if i % 2 else offset))
            else:
                stages.append((round(cfg.reversal_s / DT), (0., 0.)))
        return linked_translation_clip(self.model, self.scratch, pose, len(src), stages,
                                       episode_id=src.episode_id, split=src.split)
