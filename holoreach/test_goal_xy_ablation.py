"""CPU contracts for model-only goal encoding and opt-in ablation wiring."""
from argparse import ArgumentParser
from dataclasses import asdict
import json

import pytest
import torch

from .checkpoint import actor_from_checkpoint, export_onnx, save_checkpoint
from .config import Config, ComCenterConfig, PoseConfig, MODEL_SHA, PRODUCTION_CONFIG, WM_REP_DIM
from .convergence import read_large_step_recipe
from .kinematics import encode_position_xy
from .policy import Actor, Critic, encode_goal_xy
from .train import add_large_step_options, add_pose_options, build, large_step_options, pose_options


def test_softsign_math_and_grad():
    p = torch.tensor([[0., 0., 3.], [.003, -.004, -7.], [3., 4., 8.],
                      [-1e8, 1e8, 10.]], dtype=torch.float64, requires_grad=True)
    e = encode_position_xy(p, 1.)
    assert encode_position_xy(p, 0.) is p
    assert torch.equal(e[:, 2], p[:, 2])
    assert e[:, :2].norm(dim=-1).max() < 1.
    torch.testing.assert_close(e[1, :2], p[1, :2], rtol=.005, atol=0)
    torch.testing.assert_close(e[2, :2], p[2, :2] / 6)
    assert torch.autograd.gradcheck(lambda x: encode_position_xy(x, 1.), (p,))


def goals():
    g = torch.zeros(2, 6, 10)
    g[..., :3] = torch.tensor([1e6, -1e6, -.5])
    g[..., 3:9] = torch.tensor([1., 0., 0., 0., 1., 0.])
    g[..., 9] = 1.
    return g.flatten(1)


@pytest.mark.parametrize('pose_head', [False, True])
def test_actor_feature_paths(pose_head):
    actor = Actor(pose_head=pose_head, goal_xy_softsign_r0=1.)
    full = goals()
    goal = full.clone().unflatten(-1, (6, 10))
    goal[1, [0, 3, 4, 5]] = 0.
    goal = goal.flatten(-2).requires_grad_()
    h = torch.zeros(2, 10, 60)
    with torch.no_grad():
        actor.decoder[-1].weight.normal_(std=.01)
        if pose_head:
            # Force raw decoder outputs far past the goal radius.
            actor.pose_decoder.net[-1].bias[::9] = 1e6
    f = actor.features(h, goal)
    if pose_head:
        complete, residual, wrist, _ = f[:, 124:].split([54, 54, 18, 64], -1)
        assert complete.reshape(-1, 6, 9)[..., :2].norm(dim=-1).max() <= 1.
        err = residual.reshape(2, 6, 9)[..., :2].norm(dim=-1)
        visible = goal.reshape(2, 6, 10)[..., -1].bool()
        assert err[visible].max() <= 1. and err[~visible].max() < 2.
        a, b, c = actor.pose_supervision(actor.encode_history(h), full, align_weight=1.)
        # Encoding must also cover the target: unencoded million-meter labels would explode.
        assert torch.stack((a, b, c)).max() < 10.
        (a + b + c).backward()
        assert actor.pose_encoder.net[0].weight.grad.isfinite().all()
        assert actor.pose_decoder.net[-1].weight.grad.isfinite().all()
    else:
        torch.testing.assert_close(f[:, 124:184], encode_goal_xy(goal, 1.))
        wrist = f[:, 184:]
    assert wrist.reshape(-1, 2, 9)[..., :2].norm(dim=-1).max() <= 1.
    actor(h, goal).sum().backward()
    assert goal.grad.isfinite().all() and goal.grad[:, 10:12].abs().sum() > 0


def test_critic_pre_normalization_and_privileged_pose():
    critic = Critic(PoseConfig(pose_head=True, pose_critic=True, goal_xy_softsign_r0=1.))
    g = goals()
    full = g.unflatten(-1, (6, 10))[..., :9].flatten(-2)
    captured = []
    hook = critic.net.register_forward_pre_hook(lambda _, args: captured.append(args[0]))
    state = torch.zeros(2, 70)
    state[:, 3] = 1.
    critic(state, g, true_full_pose=full)
    hook.remove()
    goal = captured[0][:, WM_REP_DIM:WM_REP_DIM + 60].unflatten(-1, (6, 10))
    assert goal[..., :2].norm(dim=-1).max() < 1.
    pose = captured[0][:, -54:].unflatten(-1, (6, 9))
    assert pose[..., :2].norm(dim=-1).max() <= 1.
    assert torch.equal(pose[..., 2], g.unflatten(-1, (6, 10))[..., 2])


@pytest.mark.parametrize('r0', [0., 1.])
def test_checkpoint_roundtrip(tmp_path, r0):
    learner = build('cpu', 1, 4, pose_head=True, goal_xy_softsign_r0=r0)
    with torch.no_grad():
        learner.actor.decoder[-1].weight.normal_(std=.01)
    save_checkpoint(learner, tmp_path)
    for tag in ('full', 'compact'):
        payload = torch.load(tmp_path / f'checkpoint-0-{tag}.pt', weights_only=tag == 'compact')
        assert payload['config']['goal_xy_softsign_r0'] == r0
        if r0 == 0.:
            # Historical payloads have no field; strict tensor loads still work.
            del payload['config']['goal_xy_softsign_r0']
        restored = actor_from_checkpoint(payload)
        assert restored.goal_xy_softsign_r0 == r0
        h, g = torch.zeros(2, 10, 60), goals()
        torch.testing.assert_close(restored(h, g), learner.actor(h, g), atol=0, rtol=0)


def test_pose_softsign_onnx_dynamic_batches(tmp_path):
    actor = Actor(pose_head=True, goal_xy_softsign_r0=1.).eval()
    with torch.no_grad():
        actor.decoder[-1].weight.normal_(std=.01)
    goal = goals().unflatten(-1, (6, 10))
    goal[:, [0, 3, 4, 5]] = 0.
    result = export_onnx(actor, tmp_path / 'actor.onnx', torch.zeros(2, 10, 60), goal.flatten(-2))
    assert result['batches'] == [1, 2, 3]
    diff = result['max_action_diff']
    assert isinstance(diff, float) and diff < 1e-5


def test_recipe_arms_only_change_requested_fields(tmp_path):
    envs, batch, wm_batch, collector, warmup = PRODUCTION_CONFIG
    base = ComCenterConfig(num_envs=envs, batch_size=batch, wm_batch_size=wm_batch,
                           largejump_ratio=.12, pose_head=True, partial_base_vel_scale=0.)
    recipe = tmp_path / 'launch.json'
    options = asdict(base)
    del options['goal_xy_softsign_r0']
    recipe.write_text(json.dumps(dict(config=options, model_sha=MODEL_SHA, collector_steps=collector,
                                      wm_warmup_updates=warmup)))
    parser = ArgumentParser()
    add_pose_options(parser)
    add_large_step_options(parser)
    rapid = ['--large-step-omni-reversal', '--large-step-ramp-end', '2000']
    encoding = ['--goal-xy-softsign-r0', '1.0']
    for flags, ratio, r0 in ((rapid, .1, 0.), (encoding, None, 1.), (rapid + encoding, .1, 1.)):
        args = parser.parse_args(flags)
        assert pose_options(args) == ({'goal_xy_softsign_r0': 1.} if r0 else {})
        curriculum = large_step_options(args).get('large_step')
        _, source, cfg = read_large_step_recipe(recipe, curriculum, ratio, r0=r0)
        assert source == base
        assert cfg.goal_xy_softsign_r0 == r0
        actual = asdict(cfg)
        if ratio is not None:
            assert actual.pop('large_step')['forward_fraction'] == 0.
            assert actual['largejump_ratio'] == ratio
            actual['largejump_ratio'] = base.largejump_ratio
        actual['goal_xy_softsign_r0'] = Config.goal_xy_softsign_r0
        assert actual == asdict(base)
