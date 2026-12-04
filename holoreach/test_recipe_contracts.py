"""Recipe sampler, reward scope and cold-start CLI contracts."""
from dataclasses import asdict, replace
import json
import sys

import mujoco
import numpy as np
import pytest
import torch
from scipy.spatial.transform import Rotation

from . import convergence as driver
from .config import Config, ComCenterConfig, DT, LargeStepCurriculum, MODEL_SHA, UPPER_Q
from .data import frame, smooth_hold_clock
from .environment import Environment
from .large_jump import JUMP_TICK, LargeJumpBank
from .learner import target_critic_tau_at
from .train import build, add_target_critic_option
from .test_uniform_reward import score_fixture


@pytest.mark.parametrize('fraction', [-.01, 1.01, float('nan')])
def test_posture_fraction_bounds(fraction):
    with pytest.raises(ValueError, match='posture_jump_fraction'):
        LargeStepCurriculum(posture_jump_fraction=fraction).validate()


def test_posture_stages_are_admissible_native_train_poses(monkeypatch):
    cfg = LargeStepCurriculum(initial_max_m=.3, omni_reversal=True, reversal_fraction=1.,
                              posture_jump_fraction=1.)
    bank = LargeJumpBank(seed=71, ratio=1., curriculum=cfg)
    d = mujoco.MjData(bank.model)
    load, candidates, sources = bank.load, [], []
    def record(index, **kwargs):
        clip = load(index, **kwargs)
        assert (clip.split, clip.kind) == ('train', 'wbt')
        if kwargs['seconds'] == .1:
            candidates.append(clip.arrays['native_qpos'][0])
        else:
            candidates.clear()
            sources.append(clip)
        return clip
    monkeypatch.setattr(bank, 'load', record)

    def native(pose):
        d.qpos[:] = pose
        mujoco.mj_fwdPosition(bank.model, d)
        limits = bank.model.jnt_range[1:]
        admissible = np.all((limits[:, 0] <= pose[UPPER_Q]) & (pose[UPPER_Q] <= limits[:, 1]))
        for c in d.contact:
            names = [bank.model.geom(int(g)).name for g in c.geom]
            admissible &= c.dist >= -1e-5 or ('r1pro_floor' in names and any('wheel' in n for n in names))
        return d.site_xpos[bank.sites[1:3], 2].mean() if admissible else None

    counts, variants, signs = set(), set(), set()
    for _ in range(16):
        clip = bank.sample()
        a = clip.arrays
        assert clip.kind == 'large_jump' and clip.split == 'train'
        assert all(np.isfinite(v).all() for v in a.values())
        assert all(not a[k].any() for k in ('v', 'dq_ref', 'ref_root_vel', 'native_qvel', 'ref_vel_valid'))
        qpos = a['native_qpos']
        np.testing.assert_array_equal(qpos[0], sources[-1].arrays['native_qpos'][0])
        ticks = np.r_[0, np.flatnonzero(np.any(np.diff(qpos, axis=0), axis=1)) + 1]
        assert len(ticks) in (3, 4) and ticks[1] == JUMP_TICK
        counts.add(len(ticks))
        assert np.all((.8 <= np.diff(ticks[1:]) * DT) & (np.diff(ticks[1:]) * DT <= 1.8))
        z0, z1 = native(qpos[0]), native(qpos[JUMP_TICK])
        assert z0 is not None and z1 is not None
        signs.add(np.sign(z1 - z0))
        offsets = qpos[ticks, :2] - qpos[0, :2]
        move = np.linalg.norm(offsets[1])
        variants.add(bool(move))
        assert move == 0 or move == pytest.approx(.3, abs=1e-6)
        def euler(pose):
            return Rotation.from_quat(pose[[4, 5, 6, 3]]).as_euler('xyz')

        angles0, angles1 = euler(qpos[0]), euler(qpos[JUMP_TICK])
        yaw_delta = (angles1[2] - angles0[2] + np.pi) % (2 * np.pi) - np.pi
        assert abs(yaw_delta) < 1e-3
        best = []
        for candidate in candidates:
            shifted = candidate.copy()
            shifted[:2] = qpos[JUMP_TICK, :2]
            angles = euler(candidate)
            angles[2] = angles0[2]
            shifted[[4, 5, 6, 3]] = Rotation.from_euler('xyz', angles).as_quat()
            z = native(shifted)
            if z is not None:
                best.append(abs(z - z0))
        assert abs(z1 - z0) == pytest.approx(max(best), abs=1e-6)
        assert abs(z1 - z0) > .05
        matching = [p for p in candidates if np.array_equal(qpos[JUMP_TICK, np.r_[2, 7:qpos.shape[1]]],
                                                           p[np.r_[2, 7:qpos.shape[1]]])]
        assert any(np.allclose(angles1[:2], euler(p)[:2], atol=1e-6) for p in matching)
        np.testing.assert_allclose(offsets[1:], (-1)**np.arange(len(ticks)-1)[:, None] * offsets[1], atol=1e-6)
        for i, (t, end) in enumerate(zip(ticks, np.r_[ticks[1:], len(qpos)])):
            assert native(qpos[t]) is not None
            np.testing.assert_array_equal(qpos[t, 2:], qpos[ticks[i % 2], 2:])
            np.testing.assert_allclose(d.site_xpos[bank.sites], a['p'][t, :5], atol=1e-6)
            np.testing.assert_allclose(d.site_xmat[bank.sites].reshape(-1, 3, 3), a['r'][t, :5], atol=1e-6)
            np.testing.assert_array_equal(a['q_ref'][t], qpos[t, UPPER_Q])
            for k, v in a.items():
                np.testing.assert_array_equal(v[t:end], np.broadcast_to(v[t], v[t:end].shape), err_msg=k)
    assert counts == {3, 4} and variants == {False, True} and signs == {-1, 1}


def test_smooth_hold_only_velocity_damping():
    bank = LargeJumpBank(ratio=1., curriculum=LargeStepCurriculum(posture_jump_fraction=1.))
    smooth, jump = bank.sample(kind='smooth_hold'), bank.sample()
    _, _, _, held = smooth_hold_clock(np.arange(len(smooth))*DT, max(.5, (len(smooth)-1)*DT-2.5))
    tail = int(np.flatnonzero(held)[0])
    env = Environment(bank, 1)
    target, score = score_fixture(torch.zeros(3, 3, dtype=torch.float64))
    masks = []
    for clip, tick in [(smooth, 0), (smooth, tail), (jump, JUMP_TICK)]:
        env.reset(0, clip)
        env.ticks[0] = tick
        _, live = env.targets()
        _, label = frame(clip, tick, torch.zeros(3), torch.eye(3))
        assert live['is_smooth_hold'].item() == label['is_smooth_hold'].item()
        masks.append(live['is_smooth_hold'][0])
    target.update(is_hold=torch.tensor([0., 1., 1.]), is_smooth_hold=torch.stack(masks))
    cfg = Config(hold_damp_only_smooth_hold=True, hold_damp_weight=.3)
    scoped, _ = score(cfg)
    zero, _ = score(replace(cfg, hold_damp_weight=0.))
    old, _ = score(replace(cfg, hold_damp_only_smooth_hold=False))
    term = 'r_acc_hold_damp'
    torch.testing.assert_close(scoped[term] - zero[term], torch.tensor([0., -DT*.3*.04**2, 0.], dtype=torch.float64),
                               rtol=1e-7, atol=1e-10)
    assert scoped[term][2] == zero[term][2] > old[term][2]
    assert all(torch.equal(scoped[k], zero[k]) for k in scoped if k != term)


def test_target_critic_tau_at():
    cfg = Config(target_critic_tau=.05, target_critic_tau_start_update=5500).validate()
    assert [target_critic_tau_at(cfg, u) for u in (0, 1, 5499, 5500, 5501)] == [1., 1., 1., .05, .05]
    legacy = replace(cfg, target_critic_tau_start_update=0)
    assert target_critic_tau_at(legacy, 0) == target_critic_tau_at(legacy, 1) == .05
    with pytest.raises(ValueError, match='target_critic_tau_start_update'):
        replace(cfg, target_critic_tau_start_update=-1).validate()


def test_actual_learner_target_critic_uses_scheduled_tau():
    from argparse import ArgumentParser

    parser = ArgumentParser()
    add_target_critic_option(parser)
    flags = ['--target-critic-tau', '.05', '--target-critic-tau-start-update', '5500']
    learner = build('cpu', 2, 4, **vars(parser.parse_args(flags)))
    learner.collect(48)
    targets = list(learner.target_critic.parameters())
    online = list(learner.critic.parameters())
    for u, tau in ((5499, 1.), (5500, .05), (5501, .05)):
        learner.updates = learner.optimizer_updates['actor'] = u - 1
        before = [p.detach().clone() for p in targets]
        assert learner.update()['update'] == u
        assert any(not torch.equal(old, src) for old, src in zip(before, online))
        for old, target, src in zip(before, targets, online):
            torch.testing.assert_close(target, old.lerp(src.detach(), tau), rtol=0, atol=0)


def test_cold_start_recipe_cli(tmp_path, monkeypatch):
    source = ComCenterConfig(num_envs=512, batch_size=4096, wm_batch_size=2048,
                             sync_wm_critic_lr=False, largejump_ratio=.12,
                             actor_lr_end=2e-5, actor_lr_cosine_start=5500, actor_lr_cosine_end=9500)
    recipe = tmp_path / 'recipe.json'
    legacy_config = asdict(source)
    del legacy_config['target_critic_tau_start_update']
    recipe.write_text(json.dumps(dict(config=legacy_config, model_sha=MODEL_SHA, collector_steps=4,
                                      wm_warmup_updates=2000, partial_coverage=True)))
    def check(args, curriculum):
        recorded, baseline, cfg = driver.large_step_run_configs(args, curriculum)
        assert args.resume is None and args.updates == 10000 and args.recipe_eval_cadence
        assert baseline == source
        assert (cfg.num_envs, cfg.eval_every, recorded['collector_steps'], recorded['wm_warmup_updates']) == (512, 2000, 4, 2000)
        assert cfg.large_step == LargeStepCurriculum(omni_reversal=True, forward_fraction=0., reversal_fraction=1.,
                                                      initial_max_m=.3, ramp_start=0, ramp_end=2000,
                                                      posture_jump_fraction=.35)
        assert (cfg.largejump_ratio, cfg.goal_xy_softsign_r0) == (.10, 1.)
        assert cfg.reward_xy_softsign and cfg.mask_missing_ref_vel and cfg.hold_damp_only_smooth_hold
        assert (cfg.com_center_weight, cfg.wrist_pos_fine_weight, cfg.wrist_pos_fine_scale, cfg.hold_damp_weight) == (.8, .6, .01, .3)
        assert cfg.sync_wm_critic_lr and cfg.target_critic_tau == .05 and cfg.critic_lr_end == 1e-4
        assert (cfg.target_critic_tau_start_update, cfg.fine_wrist_start_update) == (5500, 2000)
        assert (cfg.actor_lr_cosine_start, cfg.actor_lr_cosine_end, cfg.lr, cfg.actor_lr_end) == (5500, 9500, 1e-4, 2e-5)
        assert [driver.actor_learning_rate(cfg, u) for u in (0, 5500, 7500, 9500, 10000)] == pytest.approx([1e-4, 1e-4, 6e-5, 2e-5, 2e-5])
        assert all(driver.critic_learning_rate(cfg, u) == 1e-4 for u in range(10001))
        return 0
    monkeypatch.setattr(driver, 'run_large_step', check)
    monkeypatch.setattr(sys, 'argv', ['convergence', '--output', str(tmp_path / 'out'), '--recipe', str(recipe),
        '--updates', '10000', '--recipe-eval-cadence', '--goal-xy-softsign-r0', '1.0', '--reward-xy-softsign', '--mask-missing-ref-vel',
        '--large-step-omni-reversal', '--largejump-ratio', '0.10', '--large-step-forward-fraction', '0',
        '--large-step-reversal-fraction', '1.0', '--large-step-initial-max-m', '0.30',
        '--large-step-ramp-start', '0', '--large-step-ramp-end', '2000', '--large-step-posture-jump-fraction', '0.35',
        '--com-center-weight', '0.8', '--wrist-pos-fine-weight', '0.6', '--wrist-pos-fine-scale', '0.010',
        '--hold-damp-weight', '0.3', '--hold-damp-only-smooth-hold', '--sync-wm-critic-lr',
        '--fine-wrist-start-update', '2000', '--target-critic-tau', '0.05',
        '--target-critic-tau-start-update', '5500', '--critic-lr-min', '1e-4'])
    assert driver.main() == 0
