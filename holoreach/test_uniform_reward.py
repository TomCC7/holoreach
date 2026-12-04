"""Opt-in uniform rewards, physical diagnostics and historical data compatibility."""
from argparse import ArgumentParser
from dataclasses import replace
import math

import numpy as np
import torch

from .checkpoint import config_from_checkpoint, save_checkpoint
from .config import BASE_POSE_WEIGHT, Config, DT, WRIST_POS_SCALE, WRIST_POS_WEIGHT
from .data import frame, goal_features, smooth_hold_clock
from .environment import Environment
from .evaluate import stationary_hold
from .kinematics import Kinematics, encode_position_xy
from .large_jump import JUMP_TICK, LargeJumpBank, linked_translation_clip
from .replay import CUDAReplay
from .rewards import charb, components
from .train import add_reward_options, build, reward_options, uniform_reward_options


def score_fixture(error):
    fk = Kinematics().double()
    state = error.new_zeros(len(error), 60)
    nxt = state.clone()
    state[:, 18:36], nxt[:, 18:36] = .02, .04
    p, r = fk(state[:, :18])
    root = error.new_zeros(len(error), 3)
    identity = torch.eye(3, dtype=error.dtype).expand(len(error), -1, -1)
    command = error.new_zeros(len(error), 21)
    command[:, 0] = .6
    mask = error.new_ones(len(error), 6)
    target = dict(p=p-error[:, None], r=r, v=torch.zeros_like(p), p_local=p, r_local=r,
                  q_ref=state[:, :18], reward_mask=mask, root_p=root, ref_root_p=error,
                  root_r=identity, ref_root_r=identity, base_v=root+.5,
                  ref_root_vel=error.new_zeros(len(error), 6), is_hold=error.new_ones(len(error)),
                  is_decoupled_synthetic=error.new_zeros(len(error)))
    goal = goal_features(p, r, mask)
    return target, lambda cfg: components(fk, state, nxt, command, command, target, goal, cfg=cfg)


def test_hold_damping_disables_only_velocity_penalty():
    target, score = score_fixture(torch.zeros(2, 3, dtype=torch.float64))
    target['is_hold'][1] = 0
    default, _ = score(Config())
    changed, _ = score(Config(hold_damp_weight=0.))
    accel = torch.full((2,), -DT*.015*((.04-.02)/DT)**2, dtype=torch.float64)
    torch.testing.assert_close(changed['r_acc_hold_damp'], accel)
    torch.testing.assert_close(default['r_acc_hold_damp'], accel-DT*.8*.04**2*target['is_hold'].float(),
                               rtol=1e-7, atol=1e-10)
    assert all(torch.equal(term, changed[k]) for k, term in default.items() if k != 'r_acc_hold_damp')


def test_softsign_matches_reward_kernels_preserves_slope_and_raw_metric():
    distance = torch.tensor([1e-5, 2., 5., .25], dtype=torch.float64, requires_grad=True)
    z = distance.new_tensor([0., 0., 0., .1])
    error = torch.stack((.6*distance, .8*distance, z), -1)
    _, score = score_fixture(error)
    cfg = Config(goal_xy_softsign_r0=1.)
    raw, _ = score(cfg)
    shaped, metrics = score(replace(cfg, reward_xy_softsign=True))
    wrist = encode_position_xy(error, 1.).norm(dim=-1)
    xy = encode_position_xy(error[:, :2], 1.).norm(dim=-1)
    torch.testing.assert_close(shaped['r_wrist_pos'], 2*DT*WRIST_POS_WEIGHT*charb(wrist,.005,WRIST_POS_SCALE))
    torch.testing.assert_close(shaped['r_base_pose'], DT*BASE_POSE_WEIGHT*(.7*charb(xy,.01,cfg.base_position_scale)+.3))
    torch.testing.assert_close(metrics['wrist_pos'], error.norm(dim=-1)[:, None].expand(-1, 2))
    floors = (2*DT*WRIST_POS_WEIGHT*charb(distance.new_tensor(1.), .005, WRIST_POS_SCALE),
              DT*BASE_POSE_WEIGHT*(.7*charb(distance.new_tensor(1.),.01,cfg.base_position_scale)+.3))
    for k, floor in zip(('r_wrist_pos', 'r_base_pose'), floors):
        assert (shaped[k][1:3] > floor).all() and (shaped[k][1:3] > raw[k][1:3]).all()
        slope = torch.autograd.grad(shaped[k][0], distance, retain_graph=True)[0][0]
        old_slope = torch.autograd.grad(raw[k][0], distance, retain_graph=True)[0][0]
        assert slope != 0 and math.isfinite(slope)
        torch.testing.assert_close(slope, old_slope, rtol=1e-4, atol=0.)
    off, _ = score(Config(reward_xy_softsign=True))
    legacy, _ = score(Config())
    assert all(torch.equal(off[k], legacy[k]) for k in off)


def test_clip_validity_and_native_target_mask():
    bank = LargeJumpBank(seed=20261116)
    wbt, hold, decoupled = [bank.sample(kind=k) for k in ('wbt', 'smooth_hold', 'decoupled')]
    legacy = next(c for c in (bank.sample() for _ in range(50)) if c.kind == 'large_jump')
    source = legacy.arrays['native_qpos'][JUMP_TICK].astype(float)
    linked = linked_translation_clip(bank.model, bank.scratch, source, 40,
                                     [(12, [.3, .1]), (25, [-.3, -.1])], episode_id='linked', split='train')
    static = stationary_hold(wbt)
    times = np.arange(len(hold))*DT
    ramp_start = max(.5, len(hold)*DT-2.5)
    _, rate, _, _ = smooth_hold_clock(times, ramp_start)
    ramp = np.flatnonzero((rate > 0) & (rate < 1))[0]
    tail = np.flatnonzero(rate == 0)[0]
    env = Environment(bank, 1)
    fk = Kinematics()
    for clip, expectations in [(wbt, [(0,1)]), (decoupled, [(0,1)]), (hold, [(ramp,1),(tail,0)]),
                               (static, [(0,0)]), (legacy, [(JUMP_TICK-1,1),(JUMP_TICK,0)]),
                               (linked, [(0,0),(12,0),(25,0)])]:
        np.testing.assert_array_equal(clip.arrays['ref_vel_valid'], 1.-clip.arrays['is_hold'])
        env.reset(0, clip)
        for tick, valid in expectations:
            env.ticks[0] = tick
            goal, target = env.targets()
            assert target['ref_vel_valid'].item() == valid
            _, label = frame(clip, tick, torch.zeros(3), torch.eye(3))
            assert label['ref_vel_valid'].item() == valid
            state, cmd = torch.zeros(1, 60), torch.zeros(1, 21)
            target['ref_root_vel'].zero_()
            target['base_v'][:, 0] = .25
            cmd[:, 0] = .6
            def score(cfg):
                return components(fk, state, state, cmd, cmd, target, goal, cfg=cfg)[0]
            raw, mask_cfg = score(Config()), Config(mask_missing_ref_vel=True)
            masked = score(mask_cfg)
            del target['ref_vel_valid']
            fallback = score(mask_cfg)
            for k in ('r_base_vel', 'r_base_twist'):
                assert raw[k].item() < 0
                assert torch.equal(masked[k], raw[k]*valid)
                assert torch.equal(fallback[k], masked[k])


def test_cli_and_compact_checkpoint_roundtrip(tmp_path):
    p = ArgumentParser()
    add_reward_options(p)
    assert not uniform_reward_options(p.parse_args([]))
    args = p.parse_args(['--hold-damp-weight', '0', '--reward-xy-softsign', '--mask-missing-ref-vel'])
    options = reward_options(args)
    assert options == dict(hold_damp_weight=0., reward_xy_softsign=True, mask_missing_ref_vel=True)
    learner = build('cpu', 1, 4, goal_xy_softsign_r0=1., **options)
    save_checkpoint(learner, tmp_path)
    payload = torch.load(tmp_path/'checkpoint-0-compact.pt', weights_only=True)
    assert config_from_checkpoint(payload) == learner.cfg
    for k in options:
        del payload['config'][k]
    assert config_from_checkpoint(payload) == replace(learner.cfg, **{k: getattr(Config, k) for k in options})


def test_legacy_replay_derives_validity_on_restore():
    replay = CUDAReplay(1, 3, 0, 'cpu')
    payload = replay.checkpoint_state()
    payload['storage']['target:is_hold'] = torch.tensor([[0., 1., 0.]])
    replay.restore_state(payload)
    assert replay.storage['target:ref_vel_valid'].tolist() == [[1., 0., 1.]]
