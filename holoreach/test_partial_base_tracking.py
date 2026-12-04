"""Per-sample footprint gate and legacy reward parity on CPU."""
from argparse import ArgumentParser
from dataclasses import replace

import mujoco
import pytest
import torch

from .config import (BASE_PLANAR_VELOCITY_WEIGHT, BASE_POSE_WEIGHT, BASE_TWIST_COMMAND_WEIGHT,
                     BASE_TWIST_MEASURED_WEIGHT, Config, DT, MODEL_PATH, SITES, UPPER_Q)
from .data import goal_features, observation_mask
from .kinematics import Kinematics
from .rewards import charb, components
from .train import add_reward_options, add_staged_options, reward_options, staged_options


@pytest.fixture
def reward_fixture():
    fk = Kinematics()
    state = torch.zeros(3, 60)
    cmd = torch.zeros(3, 21)
    cmd[:, 0] = .6
    p, r = fk(state[:, :18])
    root = torch.zeros_like(p[:, 0])
    ref_root = root.clone()
    ref_root[:, 0] = .1
    base_v = root.clone()
    base_v[:, 0] = 2.  # nonzero motion-excess penalty
    identity = torch.eye(3).expand(3, -1, -1)
    reward_mask = torch.ones(3, 6)
    visible = observation_mask(reward_mask, torch.tensor([True, False, False]))
    visible[-1, 5] = .5   # exercise interpolation, not a boolean branch
    goal = goal_features(p, r, visible)
    assert SITES[5] == 'footprint'
    assert goal.reshape(-1, 6, 10)[:, 5, -1].tolist() == [0., 1., .5]
    target = dict(p=p, r=r, p_local=p, r_local=r, v=torch.zeros_like(p), base_v=base_v,
                  q_ref=torch.full_like(state[:, :18], .25), root_p=root, ref_root_p=ref_root, root_r=identity,
                  ref_root_r=identity, ref_root_vel=torch.zeros(3, 6), reward_mask=reward_mask,
                  is_hold=torch.zeros(3), is_decoupled_synthetic=torch.zeros(3))

    def score(config):
        terms, _ = components(fk, state, state, cmd, torch.zeros_like(cmd), target, goal, cfg=config)
        return terms

    return score, target, cmd


def test_partial_base_tracking_uses_actor_footprint_visibility(reward_fixture):
    score, target, cmd = reward_fixture
    ref_root, base_v = target['ref_root_p'], target['base_v']
    cfg = Config()
    legacy = score(cfg)
    assert cfg.partial_base_tracking_scale == 1.0
    assert cfg.partial_base_vel_scale is None
    # Directly evaluate the old, ungated equations in this zero-yaw fixture.
    for key, expected in {
        'r_base_pose': DT * (BASE_POSE_WEIGHT * (.7 * (1 - ((ref_root[:, 0].square() + .01**2).sqrt() - .01) / cfg.base_position_scale) + .3)),
        'r_base_vel': DT * (BASE_PLANAR_VELOCITY_WEIGHT * ((1 - ((base_v[:, 0].square() + .02**2).sqrt() - .02) / .20) - 1)),
        'r_base_twist': DT * (-BASE_TWIST_COMMAND_WEIGHT * cmd[:, :3].square().mean(-1)
                             - BASE_TWIST_MEASURED_WEIGHT * base_v.square().mean(-1)),
    }.items():
        assert torch.equal(legacy[key], expected), key

    parser = ArgumentParser()
    add_staged_options(parser)
    opts = staged_options(parser.parse_args(['--partial-base-tracking-scale', '0']))
    gated = score(replace(cfg, **opts).validate())
    assert legacy['r_cmd_slew'].ne(0).all() and legacy['r_base_motion_excess'].ne(0).all()
    for key in legacy:
        if key in ('r_base_pose', 'r_base_vel', 'r_base_twist'):
            assert legacy[key].ne(0).all()
            assert torch.equal(gated[key], legacy[key] * torch.tensor([0., 1., .5])), key
        else:
            assert torch.equal(gated[key], legacy[key]), key


def test_ablation_reward_flags(reward_fixture):
    score, target, _ = reward_fixture
    parser = ArgumentParser()
    add_reward_options(parser)
    add_staged_options(parser)
    defaults = parser.parse_args([])
    assert (defaults.joint_pos_weight, defaults.partial_base_vel_scale,
            defaults.partial_body_scale, defaults.partial_joint_pos_target) == (.6, None, 1., 'ref')
    assert reward_options(defaults) == {}

    def score_flags(flags):
        args = parser.parse_args(flags.split())
        return score(Config(**staged_options(args), **reward_options(args)).validate())

    baseline = score_flags('')
    for key in ('r_base_pose', 'r_base_vel', 'r_base_twist', 'r_body', 'r_joint_pos'):
        assert baseline[key].ne(0).all(), key
    arm_b = score_flags('--partial-base-tracking-scale 1 --partial-base-vel-scale 0')
    arm_a = score_flags('--partial-base-tracking-scale 1 --partial-base-vel-scale 0 --joint-pos-weight 0')
    arm_c = score_flags('--partial-body-scale 0 --partial-joint-pos-target neutral')

    neutral = torch.from_numpy(mujoco.MjModel.from_xml_path(str(MODEL_PATH)).qpos0[UPPER_Q].copy())
    assert neutral.tolist() == [0.] * 18
    neutral_score = DT * (.6 * (.2 * charb(-neutral.to(target['q_ref']), .02, .50)).mean())
    assert baseline['r_joint_pos'][0] < neutral_score

    for key, original in baseline.items():
        b_expected = original.clone()
        if key in ('r_base_vel', 'r_base_twist'):
            b_expected[:1] = 0.
            b_expected[2] *= .5
        assert torch.equal(arm_b[key], b_expected), key
        assert torch.equal(arm_a[key], torch.zeros_like(original) if key == 'r_joint_pos' else b_expected), key
        c_expected = original.clone()
        if key == 'r_body':
            c_expected[:1] = 0.
            c_expected[2] *= .5
        elif key == 'r_joint_pos':
            c_expected[0] = neutral_score
        assert torch.equal(arm_c[key], c_expected), key


@pytest.mark.parametrize('field', ['partial_base_tracking_scale', 'partial_base_vel_scale', 'partial_body_scale'])
@pytest.mark.parametrize('scale', [-.1, 1.1, float('nan')])
def test_partial_scale_bounds(field, scale):
    with pytest.raises(ValueError, match=field):
        Config(**{field: scale}).validate()


@pytest.mark.parametrize('weight', [-.1, float('inf'), float('nan')])
def test_joint_pos_weight_bounds(weight):
    with pytest.raises(ValueError, match='joint_pos_weight'):
        Config(joint_pos_weight=weight).validate()
