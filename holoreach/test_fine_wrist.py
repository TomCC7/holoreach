"""Fine-wrist reward and eager actor optimizer contracts."""
from dataclasses import replace
import math

import pytest
import torch

from .config import Config, DT, FineWristConfig
from .data import observation_mask
from .learner import Learner
from .policy import Actor
from .rewards import components, fine_wrist_position, total


@pytest.mark.parametrize('mm', [0, 5, 10, 20, 50])
def test_fine_wrist_value_and_gradient(mm):
    distance = mm / 1000
    error = torch.tensor([[[distance, 0., 0.], [0., -distance, 0.]]],
                         dtype=torch.float64, requires_grad=True)
    cfg = FineWristConfig()
    value = fine_wrist_position(error, cfg.wrist_pos_fine_weight, cfg.wrist_pos_fine_scale)
    exponent = -.5 * (distance / .010)**2
    assert value.item() == pytest.approx(1.2 * math.expm1(exponent), rel=1e-13, abs=0)
    (grad,) = torch.autograd.grad(value.sum(), error)
    torch.testing.assert_close(grad, -.60 * math.exp(exponent) * error / .010**2,
                               rtol=1e-11, atol=0)
    if mm == 0:
        assert value.item() == 0 and torch.count_nonzero(grad) == 0


def test_unified_reward_matches_run41_except_intended_changes():
    actor = Actor()
    state = torch.zeros(3, 60)
    command = torch.zeros(3, 21)
    p, r = actor.fk(state[:, :18])
    root = torch.zeros(3, 3)
    rotation = torch.eye(3).expand(3, -1, -1)
    yaw = .13
    ref_rotation = torch.tensor([[math.cos(yaw), -math.sin(yaw), 0],
                                 [math.sin(yaw), math.cos(yaw), 0], [0, 0, 1.]]).expand_as(rotation)
    mask = torch.tensor([[1., 1., 1., 1., 1., 1.]]).expand(3, -1).clone()
    mask[2] = torch.tensor([0., 1., 1., 0., 0., 1.])
    goal = torch.ones(3, 6, 10)
    goal[..., -1] = observation_mask(mask, torch.tensor([False, True, True]))
    global_p = p.clone()
    global_p[:, 1, 0] += .005
    global_p[:, 2, 1] += .020
    target = dict(p=global_p, r=r, p_local=p+.010, r_local=r, v=torch.zeros_like(p),
                  base_v=root, q_ref=state[:, :18]+.1, root_p=root, root_r=rotation,
                  ref_root_p=root+torch.tensor([.12, .05, 0.]), ref_root_r=ref_rotation,
                  ref_root_vel=torch.zeros(3, 6), reward_mask=mask,
                  is_decoupled_synthetic=torch.tensor([0., 0., 1.]), is_hold=torch.zeros(3))
    def terms(cfg, weight=None):
        return components(actor.fk, state, state, command, command, target, goal.flatten(1),
                          cfg=cfg, fine_wrist_weight=weight)[0]
    old, new = terms(Config()), terms(FineWristConfig())
    # The same tensor address is used on both sides of the CUDA capture boundary.
    weight = torch.zeros(())
    off = terms(FineWristConfig(), weight)
    assert off['r_wrist_pos_fine'].count_nonzero() == 0
    weight.fill_(.60)
    torch.testing.assert_close(terms(FineWristConfig(), weight)['r_wrist_pos_fine'],
                               new['r_wrist_pos_fine'])
    assert set(new) - set(old) == {'r_wrist_pos_fine'}
    fine = DT * .60 * (math.expm1(-.125) + math.expm1(-2.))
    base = DT * .60 * (.7*(1-(math.hypot(.13, .01)-.01)/.200)
                       + .3*(1-(math.hypot(yaw, .01)-.01)/.20))
    torch.testing.assert_close(new['r_wrist_pos_fine'], torch.full((3,), fine))
    torch.testing.assert_close(new['r_base_pose'], torch.full((3,), base))
    torch.testing.assert_close(new['r_body'], .70*old['r_body'])
    assert new['r_body'][0] == new['r_body'][1] > 0 and new['r_body'][2] == 0
    assert new['r_joint_pos'][0] > new['r_joint_pos'][1] > new['r_joint_pos'][2] == 0
    for key in set(old) - {'r_body', 'r_base_pose'}:
        assert torch.equal(new[key], old[key]), key
    target.update(p=p, p_local=p, ref_root_p=root, ref_root_r=rotation, q_ref=state[:, :18])
    cfg = FineWristConfig()
    assert cfg.max_step_reward == .382 and cfg.v_max == pytest.approx(38.2)
    assert total(terms(cfg))[:2].max().item() <= .38200002
    assert torch.equal(terms(replace(cfg, wrist_pos_fine_weight=0.))['r_joint_pos'], terms(cfg)['r_joint_pos'])


@pytest.mark.parametrize(('update', 'expected'), [
    (2001, 1e-4), (2200, 1e-4), (2600, 8.82842712474619e-5), (3000, 6e-5),
    (3400, 3.17157287525381e-5), (3800, 2e-5), (4000, 2e-5),
])
def test_upcoming_cumulative_lr_reaches_eager_step(update, expected):
    param = torch.nn.Parameter(torch.ones(1))
    opt = torch.optim.Adam([param], lr=1e-4)
    learner = Learner.__new__(Learner)
    learner.cfg = FineWristConfig()
    learner.optimizer_updates = {'actor': update-1}
    learner.actor_opt = opt
    seen = []
    opt.register_step_pre_hook(lambda optimizer, *_: seen.append(optimizer.param_groups[0]['lr']))
    param.sum().backward()
    assert learner.step_actor() == pytest.approx(expected, rel=1e-15, abs=0)
    assert seen == [opt.param_groups[0]['lr']]
    assert param.item() < 1.
