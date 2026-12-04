"""Offline MuJoCo robustness sweep for a HoloReach compact checkpoint."""
from __future__ import annotations

import collections
import hashlib
import json
import math
import pathlib
import argparse
import time

import mujoco
import numpy as np
import torch

from holoreach import eval_large_step as els
from holoreach.checkpoint import actor_from_checkpoint
from holoreach.config import DT, MODEL_SHA, SITES, UPPER_Q, load_model
from holoreach.environment import Environment
from holoreach.large_jump import linked_translation_clip
from holoreach.planar import world_pose

def sha256_file(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def build_cases() -> list[tuple[str, str, list, object]]:
    """Build a compact, discriminating set of 8 deterministic cases from extended suite."""
    wanted = [
        'full_+x_1m',
        'partial_+x_1m',
        'partial_-x_1m',
        'partial_+y_1m',
        'partial_+x_2m',
        'partial_+x_then_reverse_1.2m',
        'partial_rapid_reversal_1.5m',
        'partial_+x_3m',
    ]
    case_map = {name: (mode, stages) for name, mode, stages in els.cases(extended=True)}
    model = load_model()
    scratch = mujoco.MjData(model)
    pose = model.qpos0.copy()
    pose[UPPER_Q] = els.BENCHMARK_HOME
    selected = []
    for name in wanted:
        mode, stages = case_map[name]
        clip = linked_translation_clip(
            model, scratch, pose, round(els.HORIZON_S / DT) + 1, stages,
            episode_id=name, split='stress',
        )
        for key in ('root', 'native_qpos'):
            clip.arrays[key][:] = clip.arrays[key][0]
        clip.arrays['p'][:, (0, 3, 4, 5)] = clip.arrays['p'][0, (0, 3, 4, 5)]
        selected.append((name, mode, stages, clip))
    return selected


@torch.inference_mode()
def rollout_perturbed(actor, clip, mode, stages, cfg: dict) -> dict:
    class FixedBank:
        def sample(self):
            return clip

    env = Environment(FixedBank(), 1, 'cpu', partial_coverage=True)
    if env.clips[0] is not clip or not env.reset_receipts[0]['passed']:
        raise RuntimeError('Stress case could not initialize at its exact reference pose')
    env.partial[0] = (mode == 'partial')

    m = env.model
    damping_scale = float(cfg.get('damping_scale', 1.0))
    if damping_scale != 1.0:
        m.dof_damping[6:] *= damping_scale

    frictionloss_add = float(cfg.get('frictionloss_add', 0.0))
    if frictionloss_add > 0.0:
        m.dof_frictionloss[6:] += frictionloss_add

    floor_friction_scale = float(cfg.get('floor_friction_scale', 1.0))
    if floor_friction_scale != 1.0:
        for gi in range(m.ngeom):
            gname = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, gi) or ''
            if 'floor' in gname.lower():
                m.geom_friction[gi, 0] *= floor_friction_scale

    payload_kg = float(cfg.get('payload_per_wrist_kg', 0.0))
    if payload_kg > 0.0:
        for sname in SITES[1:3]:
            sid = m.site(sname).id
            bid = int(m.site_bodyid[sid])
            old_mass = float(m.body_mass[bid])
            m.body_mass[bid] = old_mass + payload_kg
            m.body_inertia[bid] *= (m.body_mass[bid] / max(old_mass, 1e-4))

    kp_scale = float(cfg.get('kp_scale', 1.0))
    if kp_scale != 1.0:
        for ai in range(m.nu):
            if m.actuator_gainprm[ai, 0] > 0 and m.actuator_biasprm[ai, 1] < 0:
                m.actuator_gainprm[ai, 0] *= kp_scale
                m.actuator_biasprm[ai, 1] *= kp_scale

    mujoco.mj_setConst(m, env.worlds[0])

    delay_steps = int(cfg.get('delay_steps', 0))
    d = env.worlds[0]
    start = d.qpos[:2].copy()
    wrists = [m.site(s).id for s in SITES[1:3]]
    peak_tilt = 0.0
    peak_pitch = 0.0
    excursion = 0.0
    fell = False
    terminated = False
    tail = []
    cmd_queue: collections.deque = collections.deque()
    error = None
    delta = np.zeros(2)
    finite = True

    for tick in range(len(clip)):
        if tick:
            goal, _ = env.targets()
            raw = actor(env.history, goal)
            cmd = actor.commands(raw)
            if delay_steps > 0:
                if not cmd_queue:
                    for _ in range(delay_steps):
                        cmd_queue.append(cmd.clone())
                cmd_queue.append(cmd.clone())
                exec_cmd = cmd_queue.popleft()
            else:
                exec_cmd = cmd
            env.step(raw, exec_cmd)
            terminated = bool(env.last_terminated[0])
        finite = bool(np.isfinite(d.qpos).all() and np.isfinite(d.qvel).all())
        if not finite:
            error = None
            break
        mujoco.mj_kinematics(m, d)
        _, r = world_pose(d.qpos)
        tilt = math.degrees(math.acos(np.clip(r[2, 2], -1.0, 1.0)))
        pitch = math.degrees(math.asin(np.clip(-r[2, 0], -1.0, 1.0)))
        peak_tilt = max(peak_tilt, tilt)
        peak_pitch = max(peak_pitch, abs(pitch))
        delta = d.qpos[:2] - start
        excursion = max(excursion, float(np.linalg.norm(delta)))
        error = np.linalg.norm(d.site_xpos[wrists] - clip.arrays['p'][tick, 1:3], axis=-1)
        if tick >= stages[-1][0]:
            tail.append(bool(error.max() <= els.SETTLE_WRIST_M and np.linalg.norm(d.qvel[:2]) <= els.SETTLE_SPEED_M_S))
        if terminated:
            fell = tilt > 45.0
            break

    settled = None
    dwell = round(els.SETTLE_DWELL_S / DT) + 1
    if not terminated and len(tail) >= dwell and all(tail[-dwell:]):
        settled = (max((i for i, good in enumerate(tail) if not good), default=-1) + 1) * DT

    return {
        'mode': mode,
        'fell': fell,
        'terminated': terminated,
        'finite': finite,
        'settled': settled is not None,
        'settle_time_s': round(settled, 2) if settled is not None else None,
        'peak_tilt_deg': round(peak_tilt, 3),
        'peak_pitch_deg': round(peak_pitch, 3),
        'final_wrist_pos_err_mm': round(float(error.mean() * 1000.0), 2) if error is not None else None,
        'base_displacement_m': round(float(np.linalg.norm(delta)), 3) if finite else None,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkpoint', type=pathlib.Path)
    parser.add_argument('--output', required=True, type=pathlib.Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('Refusing to overwrite a result')
    checkpoint = args.checkpoint
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(0)
    ckpt_sha = sha256_file(checkpoint)
    payload = torch.load(checkpoint, map_location='cpu', weights_only=True)
    if payload.get('model_sha', MODEL_SHA) != MODEL_SHA:
        raise ValueError('Checkpoint physics model mismatch')
    step = int(payload['step'])
    actor = actor_from_checkpoint(payload).cpu().eval()

    selected = build_cases()
    case_names = [c[0] for c in selected]
    print(f'Loaded {checkpoint.name} step={step} sha256={ckpt_sha[:12]} | cases={len(selected)}: {case_names}', flush=True)

    conditions = [
        ('nominal', {}),
        ('delay_1step_20ms', {'delay_steps': 1}),
        ('delay_2step_40ms', {'delay_steps': 2}),
        ('delay_3step_60ms', {'delay_steps': 3}),
        ('damping_0.5x', {'damping_scale': 0.5}),
        ('damping_2.0x', {'damping_scale': 2.0}),
        ('joint_friction_2Nm', {'frictionloss_add': 2.0}),
        ('joint_friction_5Nm', {'frictionloss_add': 5.0}),
        ('floor_friction_0.5x', {'floor_friction_scale': 0.5}),
        ('floor_friction_0.3x', {'floor_friction_scale': 0.3}),
        ('payload_1kg_each', {'payload_per_wrist_kg': 1.0}),
        ('payload_2kg_each', {'payload_per_wrist_kg': 2.0}),
        ('kp_0.8x', {'kp_scale': 0.8}),
        ('combined_1step_2Nm_0.6floor_1kg', {
            'delay_steps': 1,
            'frictionloss_add': 2.0,
            'floor_friction_scale': 0.6,
            'payload_per_wrist_kg': 1.0,
        }),
    ]

    results = {}
    for cond_name, cfg in conditions:
        tc = time.time()
        per_case = {}
        for cname, mode, stages, clip in selected:
            per_case[cname] = rollout_perturbed(actor, clip, mode, stages, cfg)
        fell_n = sum(1 for r in per_case.values() if r['fell'])
        term_n = sum(1 for r in per_case.values() if r['terminated'])
        nonfin_n = sum(1 for r in per_case.values() if not r['finite'])
        settled_n = sum(1 for r in per_case.values() if r['settled'])
        errs = [r['final_wrist_pos_err_mm'] for r in per_case.values() if r['final_wrist_pos_err_mm'] is not None]
        settles = [r['settle_time_s'] for r in per_case.values() if r['settle_time_s'] is not None]
        max_tilt = max(r['peak_tilt_deg'] for r in per_case.values())
        summary = {
            'config': cfg,
            'total_cases': len(per_case),
            'fell': fell_n,
            'terminated': term_n,
            'nonfinite': nonfin_n,
            'settled': settled_n,
            'mean_final_wrist_err_mm': round(float(np.mean(errs)), 2) if errs else None,
            'max_final_wrist_err_mm': round(float(np.max(errs)), 2) if errs else None,
            'mean_settle_s': round(float(np.mean(settles)), 2) if settles else None,
            'max_tilt_deg': round(float(max_tilt), 3),
            'cases': per_case,
        }
        results[cond_name] = summary
        print(
            f'[{cond_name:32s}] fell={fell_n}/{len(per_case)} term={term_n}/{len(per_case)} '
            f'settled={settled_n}/{len(per_case)} err={summary["mean_final_wrist_err_mm"]}mm '
            f'max_tilt={summary["max_tilt_deg"]}deg ({time.time() - tc:.2f}s)',
            flush=True,
        )

    ckpt_sha_after = sha256_file(checkpoint)
    assert ckpt_sha == ckpt_sha_after, 'Checkpoint hash changed!'

    out = {
        'checkpoint': checkpoint.name,
        'step': step,
        'checkpoint_sha256': ckpt_sha,
        'model_sha256': MODEL_SHA,
        'read_only_verified': ckpt_sha == ckpt_sha_after,
        'dt_s': DT,
        'cases': case_names,
        'conditions': results,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x') as f:
        json.dump(out, f, indent=2, allow_nan=False)
        f.write('\n')


if __name__ == '__main__':
    main()
