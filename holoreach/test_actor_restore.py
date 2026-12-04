from argparse import ArgumentParser
from dataclasses import asdict

import numpy as np
import torch

from .checkpoint import actor_from_checkpoint
from .config import ABI_ID, ABI_SHA, DT, SUBSTEPS, UPPER_Q
from .environment import execution_saturation, summarize_saturation
from .evaluate import reset_slew_previous
from .rewards import servo_costs
from .train import add_upper_options, build
from .upper_execution import UpperExecution


def test_eval_reset_previous_is_base_then_measured_upper():
    history = torch.full((2, 10, 60), -99.)
    q = torch.arange(1., 37.).reshape(2, 18)
    history[:, -1, :18] = q
    holding = torch.cat((torch.zeros(2, 3), q), dim=-1)
    previous = reset_slew_previous(history)
    torch.testing.assert_close(previous, holding)
    assert ((holding - previous) / DT).square().sum() == 0


def test_explicit_off_retains_nominal_servo_and_privileged_base():
    parser = ArgumentParser()
    add_upper_options(parser)
    flags = vars(parser.parse_args(['--no-upper-shaper', '--no-upper-dr']))
    learner = build('cpu', 1, 4, partial_coverage=True, base_dr=True,
                    pose_head=True, pose_critic=True, **flags)
    env = learner.env
    original = asdict(learner.cfg)
    assert all(original[k] is False for k in flags)
    assert learner.cfg.privileged_base_dr and learner.wm.privileged_base_dr
    assert env.upper is None and not learner.wm.upper_shaper
    assert env.partial_coverage and learner.cfg.pose_critic
    state = learner.actor.state_dict()
    payload = dict(abi_id=ABI_ID, abi_sha256=ABI_SHA, actor=state)
    for cfg in (original, {k: v for k, v in original.items() if k not in flags}):
        loaded = actor_from_checkpoint(dict(payload, config=cfg))
        torch.testing.assert_close(loaded.state_dict(), state)
    command = torch.full((1, 21), 30.)
    env.step(command, command)
    np.testing.assert_array_equal(env.worlds[0].ctrl[:18], command[0, 3:].numpy())
    np.testing.assert_array_equal(env.model.actuator_gainprm[:18, 0], env.nominal_upper_gain)
    np.testing.assert_array_equal(env.model.actuator_biasprm[:18, 1:3], env.nominal_upper_bias)
    row = summarize_saturation([env.last_execution_saturation])
    assert row['upper_torque_fraction'] == 1.
    assert all(v == 0. for k, v in row.items() if 'shaper' in k)


def test_servo_cost_uses_active_gains_and_delayed_shaped_requests():
    learner = build('cpu', 1, 4)
    fk = learner.actor.fk.double()
    env = learner.env
    np.testing.assert_allclose(fk.kp.numpy(), env.nominal_upper_gain)
    np.testing.assert_allclose(fk.kd.numpy(), -env.nominal_upper_bias[:, 1], rtol=1e-7)
    q = torch.as_tensor(env.worlds[0].qpos[UPPER_Q].copy())[None]
    dq = torch.full_like(q, .1)
    before = q.new_zeros(1, 57)
    before[:, :3] = q.new_tensor([4., 2., .7])
    before[:, 3:21] = q + 1.2
    after = before.clone()
    after[:, 3:21] = q - .8
    after.requires_grad_()
    actual = servo_costs(fk, q, dq, q + 999, upper_before=before, upper_after=after)
    tau_old = 2 * fk.kp * 1.2 - .7 * fk.kd * dq
    tau_new = -2 * fk.kp * .8 - .7 * fk.kd * dq
    expected = q.new_zeros(2, 1)
    for fraction, tau in ((4 / SUBSTEPS, tau_old), (1 - 4 / SUBSTEPS, tau_new)):
        expected[0] += fraction * (-.02 * (tau / fk.effort).square().mean(-1))
        expected[1] += fraction * (-.75 * ((tau[..., :4].abs() - 108).relu() / 108).square().sum(-1))
    torch.testing.assert_close(torch.stack(actual), expected)
    grad, = torch.autograd.grad(sum(actual).sum(), after)
    assert torch.isfinite(grad).all() and grad[:, 3:21].count_nonzero() == 18


def test_saturation_native_axis_order_sign_and_shaper_limits():
    upper = UpperExecution(2, 'cpu', 1, False)
    old_accel = torch.zeros(2, 18)
    upper.context[:, 21:39] = upper.bound[0]
    upper.context[:, 39:] = upper.bound[1]
    old_accel.copy_(upper.context[:, 39:] - DT * upper.bound[2])
    limits = torch.tensor([[-1., 1.]]).repeat(21, 1)
    force = torch.zeros(2, 21)
    force[0, :18] = -1.
    force[:, 18] = 1.
    force[0, 20] = -1.
    row = execution_saturation(force, limits, upper, old_accel)
    torch.testing.assert_close(row, torch.tensor([1., 0., .5, .5, 1., 1., 1.]))
    stats = summarize_saturation([row, torch.zeros_like(row)])
    assert stats['base_x_force_fraction'] == .5
    assert stats['base_yaw_torque_fraction'] == .25
    assert stats['upper_torque_fraction'] == .25
    assert stats['upper_shaper_jerk_fraction'] == .5
