"""Cold-start stage boundaries and independently toggled upper execution."""
from argparse import ArgumentParser
from dataclasses import asdict

import mujoco
import numpy as np
import pytest
import torch

from .checkpoint import actor_from_checkpoint
from .config import ABI_ID, ABI_SHA, DT, SUBSTEPS, Config, StagedConfig
from .data import ReferenceBank
from .large_jump import LargeJumpBank
from .learner import actor_learning_rate, critic_learning_rate, fine_wrist_weight_at
from .train import add_staged_options, add_upper_options, build, staged_options


@pytest.mark.parametrize('ratio', [.0, .04, .08])
def test_train_sampler_switches_at_boundary(ratio):
    learner = build('cpu', 1, 4, largejump_ratio=ratio, largejump_start_update=6)
    bank = learner.env.bank
    learner.updates = 4
    learner.collect(0)
    assert learner.cfg.largejump_at(5) == 0.
    nominal = ReferenceBank(seed=learner.cfg.seed)
    nominal.sample()  # initial real environment reset
    assert [bank.sample().kind for _ in range(20)] == [nominal.sample().kind for _ in range(20)]
    learner.updates = 5
    learner.collect(0)
    assert learner.cfg.largejump_at(6) == ratio
    assert sum(bank.sample().kind == 'large_jump' for _ in range(50)) == round(50 * ratio)


@pytest.mark.parametrize('ratio, tail', [(.04, 0.), (0., .08)])
def test_train_sampler_replaces_ratio_at_end(ratio, tail):
    parser = ArgumentParser()
    add_staged_options(parser)
    opts = staged_options(parser.parse_args([
        '--largejump-ratio', str(ratio), '--largejump-start-update', '5',
        '--largejump-end-update', '8', '--largejump-after-end-ratio', str(tail),
    ]))
    learner = build('cpu', 1, 4, **opts)
    bank = learner.env.bank
    assert isinstance(bank, LargeJumpBank)
    for upcoming_update, expected in ((4, 0.), (5, ratio), (7, ratio), (8, tail), (9, tail)):
        learner.updates = upcoming_update - 1
        learner.collect(0)
        assert bank.ratio == expected
        assert sum(bank.sample().kind == 'large_jump' for _ in range(50)) == round(50 * expected)
    assert StagedConfig(largejump_ratio=.04, largejump_after_end_ratio=.08).largejump_at(10000) == .04


def test_staged_cli_actor_lr_and_checkpoint():
    parser = ArgumentParser()
    add_staged_options(parser)
    opts = staged_options(parser.parse_args([
        '--fine-wrist-start-update', '6000', '--wrist-pos-fine-weight', '.60',
        '--actor-lr-cosine-start', '8000', '--actor-lr-cosine-end', '11500',
        '--actor-lr-min', '2e-5', '--largejump-ratio', '0',
    ]))
    learner = build('cpu', 1, 4, **opts)
    assert isinstance(learner.cfg, StagedConfig) and opts['largejump_ratio'] == 0.
    assert learner.cfg.wrist_pos_fine_scale == .010
    assert [fine_wrist_weight_at(learner.cfg, i) for i in (0, 5999, 6000, 12000)] == [0., 0., .60, .60]
    param = next(learner.actor.parameters())
    for count, rate in ((1, 1e-4), (8000, 1e-4), (9750, 6e-5), (11500, 2e-5), (12000, 2e-5)):
        learner.optimizer_updates['actor'] = count-1
        param.grad = torch.ones_like(param)
        assert learner.step_actor() == pytest.approx(rate)
        for opt in (learner.wm_opt, learner.critic_opt):
            assert all(g['lr'] == 1e-4 for g in opt.param_groups)
    actor_from_checkpoint(dict(abi_id=ABI_ID, abi_sha256=ABI_SHA,
                               actor=learner.actor.state_dict(), config=asdict(learner.cfg)))


@pytest.mark.parametrize('end', [0., -1e-4, float('nan'), float('inf'), -float('inf')])
def test_critic_lr_endpoint_validation(end):
    with pytest.raises(ValueError, match='critic_lr_end'):
        Config(critic_lr_end=end).validate()


@pytest.mark.parametrize('sync', [False, True])
def test_critic_learning_rate(sync):
    steps = (19, 20, 30, 40, 41)
    for end, rates in ((None, (1e-4, 1e-4, 6e-5, 2e-5, 2e-5) if sync else (1e-4,) * 5),
                       (4e-5, (1e-4, 1e-4, 7e-5, 4e-5, 4e-5)),
                       (1e-4, (1e-4,) * 5)):
        cfg = StagedConfig(actor_lr_end=2e-5, actor_lr_cosine_start=20, actor_lr_cosine_end=40,
                           sync_wm_critic_lr=sync, critic_lr_end=end).validate()
        actual = [critic_learning_rate(cfg, u) for u in steps]
        assert actual == pytest.approx(rates, rel=1e-12)
        if end is None and sync:
            assert actual == [actor_learning_rate(cfg, u) for u in steps]
        if end == cfg.lr:
            assert actual == list(rates)


@pytest.mark.parametrize('sync, critic_end', [(False, None), (True, None), (True, 1e-4), (False, 4e-5)])
def test_wm_and_critic_lr_at_actual_cpu_optimizer_steps(sync, critic_end):
    parser = ArgumentParser()
    add_staged_options(parser)
    cli = ['--actor-lr-cosine-start', '6500', '--actor-lr-cosine-end', '9500', '--actor-lr-min', '2e-5']
    if sync:
        cli += ['--sync-wm-critic-lr']
    if critic_end is not None:
        cli += ['--critic-lr-min', str(critic_end)]
    opts = staged_options(parser.parse_args(cli))
    learner = build('cpu', 2, 4, **opts)
    assert learner.cfg.sync_wm_critic_lr is sync
    assert learner.cfg.critic_lr_end == critic_end
    learner.collect(48)
    seen = {key: [] for key in ('actor', 'wm', 'critic')}
    for key, rates in seen.items():
        opt = getattr(learner, f'{key}_opt')
        opt.register_step_pre_hook(lambda opt, *_, rates=rates: rates.append(tuple(g['lr'] for g in opt.param_groups)))
    for step, expected in ((8001, 5.995811210559017e-5), (8025, 5.895292206768507e-5), (9500, 2e-5)):
        learner.updates = learner.optimizer_updates['actor'] = step - 1
        row = learner.update()
        assert row['update'] == step
        assert row['actor_lr'] == pytest.approx(expected, rel=1e-12)
        for key, count in (('actor', 1), ('wm', learner.cfg.wm_batches),
                           ('critic', learner.cfg.critic_epochs * learner.cfg.critic_minibatches)):
            if key == 'critic' and critic_end is not None:
                lr = critic_learning_rate(learner.cfg, step)
            else:
                lr = row['actor_lr'] if key == 'actor' or sync else learner.cfg.lr
            assert row[f'{key}_lr'] == lr
            assert seen[key] == [(lr,)] * count
            seen[key].clear()


@pytest.mark.parametrize('shaper,dr', [(False, True), (True, False)])
def test_independent_upper_flags_and_native_switch(monkeypatch, shaper, dr):
    parser = ArgumentParser()
    add_upper_options(parser)
    flags = [('--' if enabled else '--no-') + opt for opt, enabled in
             [('upper-shaper', shaper), ('upper-dr', dr)]]
    learner = build('cpu', 1, 4, **vars(parser.parse_args(flags)))
    env = learner.env
    assert (env.upper.shaper, env.upper.randomize) == (shaper, dr)
    assert learner.wm.upper_execution and learner.wm.upper_shaper == shaper
    context = env.upper.context
    if dr:
        context[:, 0] = 5  # exercise exact 10 ms endpoint
    old = context[:, 3:21].clone()
    raw = torch.cat((torch.zeros(1, 3), old + .1), -1)
    cmd = learner.actor.commands(raw)
    effective, _ = learner.wm.execution(raw, context)
    calls = []
    step = mujoco.mj_step
    def observe(model, data):
        calls.append(data.ctrl[:18].copy())
        return step(model, data)
    monkeypatch.setattr(mujoco, 'mj_step', observe)
    env.step(raw, cmd)
    assert len(calls) == SUBSTEPS and DT == .020
    if dr:
        np.testing.assert_array_equal(calls[:5], old.expand(5, -1).numpy())
        np.testing.assert_array_equal(calls[5:], cmd[:, 3:].expand(5, -1).numpy())
        assert env.last_execution_saturation[4:].count_nonzero() == 0
    else:
        assert not np.array_equal(calls[-1], cmd[0, 3:].numpy())
    np.testing.assert_allclose(np.mean(calls, axis=0), effective[0, 3:].numpy(), atol=1e-7)
