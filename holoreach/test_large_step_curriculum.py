"""CPU coverage for linked-translation sampling and the staged recipe boundary."""
from argparse import ArgumentParser
from dataclasses import asdict, replace

import mujoco
import numpy as np
import pytest
import torch

from .checkpoint import actor_from_checkpoint
from .config import ABI_ID, ABI_SHA, DT, ComCenterConfig, LargeStepCurriculum, UPPER_Q
from .convergence import large_step_config
from .environment import Environment
from .eval_large_step import cases
from .large_jump import JUMP_TICK, LargeJumpBank
from .train import add_large_step_options, build, large_step_options


def fixed_curriculum(**changes):
    return replace(LargeStepCurriculum(min_m=2., initial_max_m=2., max_m=2.,
                                       forward_fraction=1., reversal_fraction=1.), **changes)


def test_seeded_quota_and_schedule():
    cfg = LargeStepCurriculum(ramp_start=10_000, ramp_end=13_000, forward_fraction=0.)
    assert [cfg.max_at(u) for u in (0, 10000, 11500, 13000, 14000)] == pytest.approx([.8, .8, 1.4, 2., 2.])
    banks = [LargeJumpBank(seed=37, ratio=.12, curriculum=cfg, update=11500) for _ in range(2)]
    batches = [[bank.sample() for _ in range(50)] for bank in banks]
    left, right = batches
    assert [c.kind for c in left] == [c.kind for c in right]
    jumps = [(a, b) for a, b in zip(left, right) if a.kind == 'large_jump']
    assert len(jumps) == 6
    shifts = []
    for a, b in jumps:
        np.testing.assert_array_equal(a.arrays['p'], b.arrays['p'])
        shifts.append(a.arrays['root'][JUMP_TICK, :2] - a.arrays['root'][0, :2])
    assert np.all(np.abs(np.asarray(shifts)[:, 1]) > 0.)  # non-axis azimuths
    assert np.all((.30 <= np.linalg.norm(shifts, axis=1)) & (np.linalg.norm(shifts, axis=1) <= 1.4))


def test_linked_two_stage_native_fk_and_partial_admission():
    bank = LargeJumpBank(seed=61, ratio=1., curriculum=fixed_curriculum())
    clip = bank.sample()
    a = clip.arrays
    jump2 = round(bank.curriculum.reversal_s / DT)
    delta = a['root'][JUMP_TICK] - a['root'][0]
    np.testing.assert_allclose(delta, 2. * a['root_r'][0, :, 0], atol=1e-6)
    np.testing.assert_allclose(a['p'][JUMP_TICK] - a['p'][JUMP_TICK-1], np.broadcast_to(delta, (6, 3)), atol=1e-6)
    for k, v in a.items():
        np.testing.assert_array_equal(v[jump2:], np.broadcast_to(v[0], v[jump2:].shape), err_msg=k)
    for k in ('dq_ref', 'native_qvel', 'v', 'ref_root_vel', 'is_decoupled_synthetic'):
        assert not a[k].any()
    d = mujoco.MjData(bank.model)
    for t in (0, JUMP_TICK, jump2):
        d.qpos[:] = a['native_qpos'][t]
        mujoco.mj_kinematics(bank.model, d)
        np.testing.assert_allclose(d.site_xpos[bank.sites], a['p'][t, :5], atol=1e-6)
        np.testing.assert_allclose(d.site_xmat[bank.sites].reshape(-1, 3, 3), a['r'][t,:5], atol=1e-6)
    env = Environment(bank, 1, partial_coverage=True)
    env.coverage_slot = 0
    modes = []
    for _ in range(5):
        env.reset(0, clip)
        assert env.clips[0] is clip
        goal, target = env.targets()
        modes.append(bool(env.partial[0]))
        assert goal.reshape(6, 10)[:, -1].tolist() == ([0, 1, 1, 0, 0, 0] if modes[-1] else [1]*6)
        assert target['reward_mask'].all()
    assert modes == [False, True, True, True, True]
    command = torch.zeros(1, 21)
    command[:, 3:] = torch.from_numpy(a['native_qpos'][0, UPPER_Q])
    episode = env.episode.copy()
    for _ in range(jump2 + 1):
        _, done = env.step(command, command)
        assert not done.item()
    np.testing.assert_array_equal(env.episode, episode)
    assert env.worlds[0].time == pytest.approx((jump2 + 1) * DT)
    env.partial_coverage = False
    env.reset(0, clip)
    assert not env.partial[0]


def test_cli_build_schedule_and_checkpoint_roundtrip():
    torch.set_num_threads(1)
    parser = ArgumentParser()
    add_large_step_options(parser)
    assert large_step_options(parser.parse_args([])) == {}
    opts = large_step_options(parser.parse_args(['--large-step-curriculum', '--large-step-reversal-fraction', '0']))
    learner = build('cpu', 1, 4, largejump_ratio=1., partial_coverage=True, **opts)
    learner.collect(1, upcoming_update=3000)
    assert learner.env.bank.step_max_m == 2.
    clip = learner.env.bank.sample()
    np.testing.assert_array_equal(clip.arrays['root'][100], clip.arrays['root'][JUMP_TICK])
    options = dict(config=asdict(learner.cfg), abi_id=ABI_ID, abi_sha256=ABI_SHA, actor=learner.actor.state_dict())
    actor = actor_from_checkpoint(options)
    assert all(torch.equal(v, actor.state_dict()[k]) for k, v in options['actor'].items())


def test_legacy_config_and_sampler_unchanged():
    source = ComCenterConfig(largejump_ratio=.12, joint_pos_weight=.6)
    active = large_step_config(source, fixed_curriculum())
    remaining = asdict(active)
    remaining.pop('large_step')
    assert remaining == asdict(source)
    bank = LargeJumpBank(seed=91, ratio=1.)
    clip = bank.sample()
    assert bank.curriculum is None and not clip.arrays['is_hold'][:JUMP_TICK].any()
    assert np.linalg.norm(clip.arrays['root'][JUMP_TICK, :2] - clip.arrays['root'][0, :2]) <= 1.02
    env = Environment(bank, 1, partial_coverage=True)
    env.coverage_slot = 1
    env.reset(0, clip)
    assert env.clips[0] is clip and env.partial[0]


def test_omni_rapid_stages_and_partial_targets():
    cfg = fixed_curriculum(omni_reversal=True, forward_fraction=0.)
    bank = LargeJumpBank(seed=71, ratio=1., curriculum=cfg)
    counts, quadrants = set(), set()
    clips = [bank.sample() for _ in range(16)]
    for clip in clips:
        root = clip.arrays['root'][:, :2]
        ticks = np.flatnonzero(np.any(np.diff(root, axis=0), axis=1)) + 1
        counts.add(len(ticks))
        assert len(ticks) in (2, 3) and ticks[0] == JUMP_TICK
        assert np.all((.8 <= np.diff(ticks) * DT) & (np.diff(ticks) * DT <= 1.8))
        offsets = root[ticks] - root[0]
        quadrants.add(tuple(np.sign(offsets[0])))
        np.testing.assert_allclose(offsets, (-1)**np.arange(len(ticks))[:, None] * offsets[0], atol=1e-6)
        np.testing.assert_allclose(np.linalg.norm(offsets, axis=-1), 2., atol=1e-6)
        np.testing.assert_allclose(clip.arrays['p'][ticks, 1:3, :2] - clip.arrays['p'][0, 1:3, :2],
                                   np.broadcast_to(offsets[:, None], (len(ticks), 2, 2)), atol=1e-6)
    assert counts == {2, 3} and len(quadrants) == 4
    env = Environment(bank, 1, partial_coverage=True)
    clip = clips[-1]
    env.coverage_slot = 1
    env.reset(0, clip)
    assert env.partial[0] and env.clips[0] is clip
    for tick in np.flatnonzero(np.any(np.diff(clip.arrays['root'], axis=0), axis=1)) + 1:
        env.ticks[0] = tick
        g, target = env.targets()
        assert g.unflatten(-1, (6, 10))[0, :, -1].tolist() == [0, 1, 1, 0, 0, 0]
        assert target['reward_mask'].all()
        # Goal and reward labels retain the raw translation in meters.
        torch.testing.assert_close(g.unflatten(-1, (6, 10))[:, 1:3, :3], target['p'][:, 1:3])


def test_extended_stress_cases():
    default = list(cases())
    extended = list(cases(extended=True))
    assert len(default) == 15 and extended[:15] == default
    assert len(extended) == len({name for name, _, _ in extended}) == 28
    assert all(mode == 'partial' for _, mode, _ in extended[15:])
    assert {xy for _, _, [(_, xy)] in extended[15:-1]} == {
        (x*m, y*m) for x, y in ((1, 0), (-1, 0), (0, 1), (0, -1)) for m in (2.5, 3., 5.)}
    stages = extended[-1][2]
    assert [xy for _, xy in stages] == [(1.5, 0.), (-1.5, 0.), (1.5, 0.)]
    assert np.diff([t for t, _ in stages]) * DT == pytest.approx([1.2, 1.2])


@pytest.mark.parametrize('changes', [dict(max_m=2.1), dict(initial_max_m=.1), dict(ramp_end=0),
                                     dict(forward_fraction=-1.), dict(reversal_s=2.01)])
def test_invalid_curriculum(changes):
    with pytest.raises(ValueError):
        replace(LargeStepCurriculum(), **changes).validate()
