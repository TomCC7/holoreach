"""CPU regressions for the posture mask on native and imagined transitions."""
import argparse
from dataclasses import replace

import pytest
import torch

from .config import Config, DT, POSTURE_WEIGHT
from .data import observation_mask
from .rewards import base_acceleration, charb, components, joint_mask
from .train import add_manifest_options, add_reward_options, build, reward_options


def test_legacy_mask_is_bitwise_unchanged():
    goal = torch.rand(5, 6, 10, generator=torch.Generator().manual_seed(7))
    synthetic = torch.tensor([0., 1., 0., 1., 0.])
    g = goal[:, (0, 3, 4), -1].repeat_interleave(torch.tensor([4, 7, 7]), dim=1)
    legacy = (.2 + .8 * g) * (1 - synthetic[:, None])
    assert torch.equal(joint_mask(goal.flatten(1), synthetic), legacy)
    assert torch.equal(joint_mask(goal.flatten(1), synthetic, .2), legacy)


@pytest.mark.parametrize(('mask', 'neutral'), [(.2, False), (1., False), (.2, True)])
def test_cpu_native_and_bptt_posture_reward(mask, neutral, monkeypatch):
    parser = argparse.ArgumentParser()
    add_reward_options(parser)
    add_manifest_options(parser)
    assert parser.parse_args([]).partial_joint_pos_mask == .2
    flags = ['--partial-joint-pos-mask', str(mask)]
    if neutral:
        flags += ['--partial-joint-pos-target', 'neutral']
    args = parser.parse_args(flags)
    learner = build('cpu', 3, 3, partial_coverage=True, train_manifest=args.train_manifest,
                    partial_joint_pos_mask=args.partial_joint_pos_mask, **reward_options(args))
    assert type(learner.cfg) is Config
    assert learner.cfg.partial_joint_pos_target == args.partial_joint_pos_target
    env = learner.env
    full = env.bank.sample(kind='wbt')
    synthetic = env.bank.sample(kind='decoupled')
    env.coverage_slot = 0
    for i, clip in enumerate((full, full, synthetic)):
        env.reset(i, clip)
    assert env.partial.tolist() == [False, True, False]

    history = env.history.clone()
    goal, before = env.targets()
    raw = torch.zeros(3, 21)
    command = learner.actor.commands(raw)
    previous = torch.cat((command[:, :3], history[:, -1, :18]), -1)
    next_state, done = env.step(raw, command)
    assert not done.any()
    _, after = env.targets()
    expected_mask = torch.tensor([1., mask, 0.])[:, None].expand(-1, 18)
    torch.testing.assert_close(joint_mask(goal, after['is_decoupled_synthetic'], mask), expected_mask,
                               atol=0, rtol=0)
    expected_target = after['q_ref'].clone()
    if neutral:
        expected_target[1].zero_()
    posture = charb(next_state[:, :18] - expected_target, .02, .50)
    expected = DT * (POSTURE_WEIGHT * (expected_mask * posture).mean(-1))
    assert expected[0] > 0 and expected[1] > 0 and expected[2] == 0
    native, _ = learner.reward(learner.actor.fk, history[:, -1], next_state, command, previous,
                               after, goal, cfg=learner.cfg,
                               acceleration=base_acceleration(before['wm_state'], after['wm_state']))
    torch.testing.assert_close(native['r_joint_pos'], expected, atol=0, rtol=0)

    # Substitute the observed successor for the WM prediction to test the
    # actual BPTT reward binding at matched native inputs, without training.
    monkeypatch.setattr(learner.wm, 'forward', lambda *_: after['wm_state'])
    monkeypatch.setattr(learner.actor, 'forward', lambda *_: raw)
    observed = []

    def score(*args, **kwargs):
        assert kwargs['cfg'].partial_joint_pos_mask == mask
        terms, diagnostics = components(*args, **kwargs)
        observed.append(terms)
        return terms, diagnostics

    monkeypatch.setattr(learner, 'reward', score)
    modality = observation_mask(torch.ones(3, 6), torch.as_tensor(env.partial))
    targets = {k: torch.stack((before[k], *[v] * learner.cfg.horizon), 1) for k, v in after.items()}
    learner._actor_gradients(dict(history=history[:, None], action=raw[:, None],
                                  next_state=next_state[:, None], target=targets, modality_mask=modality))
    assert len(observed) == learner.cfg.horizon
    torch.testing.assert_close(observed[0]['r_joint_pos'], native['r_joint_pos'], atol=0, rtol=0)


@pytest.mark.parametrize('mask', [-.1, 1.1, float('nan')])
def test_mask_range(mask):
    with pytest.raises(ValueError, match='partial_joint_pos_mask'):
        replace(Config(), partial_joint_pos_mask=mask).validate()
