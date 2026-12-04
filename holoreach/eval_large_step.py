"""Deterministic native CPU linked-wrist step stress test for a trusted checkpoint."""
import argparse
import hashlib
import math
from pathlib import Path

import mujoco
import numpy as np
import torch

from .checkpoint import actor_from_checkpoint
from .config import DT, MODEL_SHA, SITES, UPPER_Q, atomic_json, load_model
from .environment import Environment
from .large_jump import JUMP_TICK, linked_translation_clip
from .planar import world_pose

HORIZON_S = 8.52
SETTLE_WRIST_M = .05
SETTLE_SPEED_M_S = .05
SETTLE_DWELL_S = .5
# Fixed benchmark reset, in upper joint order.
BENCHMARK_HOME = (-0.45655059814453125, 0.8875847458839417, 0.3095497786998749,
             -0.012327577918767929, -0.036510128527879715, 0.019179390743374825,
             0.03514867648482323, -0.6674458980560303, -0.27410808205604553,
             0.10781662166118622, -0.10177036374807358, 0.10113147646188736,
             -0.6784693002700806, 0.5239219665527344, -1.3844377994537354,
             -0.0039028532337397337, 0.10534334927797318, -0.07410385459661484)


def cases(extended=False):
    for mode in ('partial', 'full'):
        for meters in (.6, 1., 1.5, 2.):
            yield f'{mode}_+x_{meters:g}m', mode, [(JUMP_TICK, (meters, 0.))]
    for axis, direction in (('-x', (-1, 0)), ('+y', (0, 1)), ('-y', (0, -1))):
        for meters in (1., 1.5):
            yield f'partial_{axis}_{meters:g}m', 'partial', [(JUMP_TICK, tuple(meters * x for x in direction))]
    yield 'partial_+x_then_reverse_1.2m', 'partial', [(JUMP_TICK, (1.2, 0.)), (round(2. / DT), (0., 0.))]
    if extended:
        for axis, (x, y) in (('+x', (1, 0)), ('-x', (-1, 0)), ('+y', (0, 1)), ('-y', (0, -1))):
            for meters in (2.5, 3., 5.):
                yield f'partial_{axis}_{meters:g}m', 'partial', [(JUMP_TICK, (x * meters, y * meters))]
        interval = round(1.2 / DT)
        yield 'partial_rapid_reversal_1.5m', 'partial', [
            (JUMP_TICK + i * interval, (x, 0.)) for i, x in enumerate((1.5, -1.5, 1.5))]


@torch.inference_mode()
def rollout(actor, clip, mode, stages):
    class FixedBank:
        def sample(self):
            return clip

    env = Environment(FixedBank(), 1, 'cpu', partial_coverage=True)
    if env.clips[0] is not clip or not env.reset_receipts[0]['passed']:
        raise RuntimeError('Stress case could not initialize at its exact reference pose')
    env.partial[0] = mode == 'partial'
    d = env.worlds[0]
    start = d.qpos[:2].copy()
    wrists = [env.model.site(s).id for s in SITES[1:3]]
    peak_tilt = peak_pitch = excursion = 0.
    fell = terminated = False
    tail = []
    for tick in range(len(clip)):
        if tick:
            goal, _ = env.targets()
            raw = actor(env.history, goal)
            env.step(raw, actor.commands(raw))
            terminated = bool(env.last_terminated[0])
        finite = np.isfinite(d.qpos).all() and np.isfinite(d.qvel).all()
        if not finite:
            error = None
            break
        # mj_step's cached sites can still precede the integrated qpos.
        mujoco.mj_kinematics(env.model, d)
        _, r = world_pose(d.qpos)
        tilt = math.degrees(math.acos(np.clip(r[2, 2], -1., 1.)))
        pitch = math.degrees(math.asin(np.clip(-r[2, 0], -1., 1.)))
        peak_tilt = max(peak_tilt, tilt)
        peak_pitch = max(peak_pitch, abs(pitch))
        delta = d.qpos[:2] - start
        excursion = max(excursion, float(np.linalg.norm(delta)))
        error = np.linalg.norm(d.site_xpos[wrists] - clip.arrays['p'][tick, 1:3], axis=-1)
        if tick >= stages[-1][0]:
            tail.append(bool(error.max() <= SETTLE_WRIST_M and np.linalg.norm(d.qvel[:2]) <= SETTLE_SPEED_M_S))
        if terminated:
            fell = tilt > 45.
            break
    settled = None
    dwell = round(SETTLE_DWELL_S / DT) + 1
    if not terminated and len(tail) >= dwell and all(tail[-dwell:]):
        settled = (max((i for i, good in enumerate(tail) if not good), default=-1) + 1) * DT
    goal = np.asarray(stages[0][1], dtype=float)
    return dict(mode=mode, stages=[dict(t_s=t * DT, offset_xy_m=list(xy)) for t, xy in stages],
                fell=fell, terminated=terminated, termination_time_s=tick * DT if terminated else None,
                elapsed_s=tick * DT, peak_tilt_deg=peak_tilt, peak_pitch_deg=peak_pitch,
                final_wrist_pos_err_mm=float(error.mean() * 1000) if error is not None else None,
                final_per_wrist_err_mm=(error * 1000).tolist() if error is not None else None,
                base_displacement_achieved_m=float(np.linalg.norm(delta)) if finite else None,
                base_final_xy_m=delta.tolist() if finite else None,
                base_along_first_step_m=float(delta @ (goal / np.linalg.norm(goal))) if finite else None,
                base_peak_excursion_m=excursion, settle_time_s=settled, rsi=env.reset_receipts[0])


def evaluate(checkpoint, *, extended=False):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(0)
    payload = torch.load(checkpoint, map_location='cpu', weights_only=True)
    if payload.get('model_sha', MODEL_SHA) != MODEL_SHA:  # older compact files omit model_sha
        raise ValueError('Checkpoint physics model mismatch')
    actor = actor_from_checkpoint(payload).cpu().eval()
    model = load_model()
    scratch = mujoco.MjData(model)
    pose = model.qpos0.copy()
    pose[UPPER_Q] = BENCHMARK_HOME
    results = {}
    for name, mode, stages in cases(extended):
        clip = linked_translation_clip(model, scratch, pose, round(HORIZON_S / DT)+1, stages,
                                       episode_id=name, split='stress')
        # Match the demo's Both (Linked) drag: only the wrist target sites move.
        # Full therefore sees an unchanged chest/elbow/footprint target.
        for key in ('root', 'native_qpos'):
            clip.arrays[key][:] = clip.arrays[key][0]
        clip.arrays['p'][:, (0, 3, 4, 5)] = clip.arrays['p'][0, (0, 3, 4, 5)]
        results[name] = rollout(actor, clip, mode, stages)
    with checkpoint.open('rb') as stream:
        checksum = hashlib.file_digest(stream, 'sha256').hexdigest()
    return dict(checkpoint=checkpoint.name, checkpoint_sha256=checksum, step=payload['step'],
                model_sha256=MODEL_SHA, backend='native MuJoCo CPU', mujoco_version=mujoco.__version__,
                nominal_physics=True, initial_pose='benchmark home posture', initial_qpos=pose.tolist(),
                target_protocol='Both (Linked): translate both wrist positions only; Full sees fixed non-wrist goals',
                dt_s=DT, horizon_s=HORIZON_S,
                metrics=dict(peak='50 Hz post-integration root tilt and absolute Euler pitch, including terminal frame',
                             wrist='final world position error averaged over both wrists (terminal frame if failed)',
                             settle='seconds after last jump until both wrists <=50 mm and base speed <=0.05 m/s for the entire remaining interval (at least 0.5 s)'),
                cases=results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkpoint', type=Path)
    parser.add_argument('--output', type=Path, required=True, help='Path to RESULT.json')
    parser.add_argument('--extended', action='store_true', help='Add extreme and rapid reversal Partial cases')
    args = parser.parse_args()
    result = evaluate(args.checkpoint, extended=args.extended)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    atomic_json(args.output, result)
    print(f"{args.output}: {sum(c['fell'] for c in result['cases'].values())}/{len(result['cases'])} falls")


if __name__ == '__main__':
    main()
