"""Pose action feature layouts, learning boundaries and deployment parity."""
from argparse import ArgumentParser
from dataclasses import asdict, replace
import json
import sys

import pytest
import torch

from . import convergence
from .checkpoint import actor_from_checkpoint, export_onnx, save_checkpoint
from .config import DEFAULT_ACTOR_HIDDEN_DIMS, MODEL_SHA, PRODUCTION_CONFIG, ComCenterConfig, PoseConfig
from .kinematics import rot6d
from .policy import Actor
from .train import add_pose_options, build, pose_options


# Ordered slices of the historical full input, plus an independent width oracle.
LAYOUTS = {
    'full': (314, (slice(0, 314),)),
    'z_only': (206, (slice(0, 124), slice(250, 314), slice(232, 250))),
    'residual_only': (178, (slice(0, 124), slice(178, 232))),
    'completed_residual': (232, (slice(0, 232),)),
    'completed_so3_residual': (232, (slice(0, 232),)),
    'completed_residual_wrist': (250, (slice(0, 250),)),
    'residual_wrist_z': (260, (slice(0, 124), slice(178, 314))),
    'so3_residual_z': (242, (slice(0, 124), slice(178, 232), slice(250, 314))),
    # Use the completed slot as a placeholder for measured FK in the oracle.
    'measured_so3_residual_z': (296, (slice(0, 232), slice(250, 314))),
}
SO3_MODES = {'completed_so3_residual': 178, 'so3_residual_z': 124, 'measured_so3_residual_z': 178}
Z_MODES = ('full', 'z_only', 'residual_wrist_z', 'so3_residual_z', 'measured_so3_residual_z')


@pytest.mark.parametrize('mode', Z_MODES)
def test_single_completer_rejects_latent_modes(mode):
    opts = dict(pose_head=True, pose_action_features=mode, pose_completer_single=True)
    with pytest.raises(ValueError, match='pose_completer_single'):
        PoseConfig(**opts).validate()
    with pytest.raises(ValueError, match='pose_completer_single'):
        Actor(**opts)



def inputs():
    rng = torch.Generator().manual_seed(57)
    history = torch.randn(2, 10, 60, generator=rng) * .1
    goal = torch.randn(2, 6, 10, generator=rng)
    goal[..., 9] = 1.
    goal[1, [0, 3, 4, 5], 9] = 0.  # Hidden pose channels contain garbage.
    return history, goal.flatten(-2)


@pytest.mark.parametrize('mode', LAYOUTS)
@pytest.mark.parametrize('r0', [0., 1.])
def test_layout_and_gradient_isolation(mode, r0):
    actor = Actor(pose_head=True, pose_action_features=mode, goal_xy_softsign_r0=r0)
    full = Actor(pose_head=True, goal_xy_softsign_r0=r0)
    full.load_state_dict({k: v for k, v in actor.state_dict().items() if k != 'decoder.0.weight'}, strict=False)
    history, goal = inputs()
    width, slices = LAYOUTS[mode]
    with torch.no_grad():
        actor.decoder[-1].weight.normal_(std=.01)
        original = full.features(history, goal)
        expected = torch.cat(tuple(original[..., s] for s in slices), -1)
        if mode in SO3_MODES:
            # Independently reconstruct the relative rotation for both visible
            # targets and hidden completions without using from_rot6d.
            current_p, current_r = actor.fk(history[:, -1, :18])
            target = original[:, 124:178].reshape(2, 6, 9)[..., 3:9]
            a, b = target.split(3, dim=-1)
            x = a / a.norm(dim=-1, keepdim=True)
            z = torch.linalg.cross(x, b)
            z = z / z.norm(dim=-1, keepdim=True)
            y = torch.linalg.cross(z, x)
            local_x = (current_r.transpose(-1, -2) @ x.unsqueeze(-1)).squeeze(-1)
            local_y = (current_r.transpose(-1, -2) @ y.unsqueeze(-1)).squeeze(-1)
            start = SO3_MODES[mode]
            expected[:, start:start+54].reshape(2, 6, 9)[..., 3:9] = torch.cat((local_x, local_y), -1)
            if mode == 'measured_so3_residual_z':
                measured = torch.cat((current_p, rot6d(current_r)), -1).flatten(-2)
                expected[:, 124:178] = measured
                assert torch.equal(actor.features(history, goal)[:, 124:178], measured)
    seen = []
    hook = actor.decoder.register_forward_pre_hook(lambda _, args: seen.append(args[0]))
    output = actor(history, goal)
    hook.remove()
    assert actor.decoder[0].in_features == width
    assert seen[0].shape == (2, width)
    if mode in SO3_MODES:
        torch.testing.assert_close(seen[0], expected, atol=1e-6, rtol=0)
    else:
        assert torch.equal(seen[0], expected)
    assert output.shape == (2, 21) and output.isfinite().all()
    output.square().mean().backward()
    assert actor.encoder[0].weight.grad.abs().sum() > 0
    for net in (actor.pose_encoder, actor.pose_decoder):
        assert all(p.grad is None or not torch.count_nonzero(p.grad) for p in net.parameters())

    actor.zero_grad(set_to_none=True)
    full_loss, partial_loss, _ = actor.pose_supervision(actor.encode_history(history), goal)
    (full_loss + partial_loss).backward()
    for net in (actor.pose_encoder, actor.pose_decoder):
        assert all(p.grad is not None and p.grad.isfinite().all() for p in net.parameters())
        assert sum(p.grad.abs().sum() for p in net.parameters()) > 0


@pytest.mark.parametrize('mode', SO3_MODES)
def test_so3_residual_identity_at_all_sites(monkeypatch, mode):
    actor = Actor(pose_head=True, pose_action_features=mode)
    history, _ = inputs()
    p, r = actor.fk(history[:, -1, :18])
    pose = torch.cat((p, rot6d(r)), -1)
    visible = torch.ones_like(pose[..., :1])
    visible[1, [0, 3, 4, 5]] = 0
    goal = torch.cat((torch.where(visible.bool(), pose, 123.), visible), -1).flatten(-2)
    monkeypatch.setattr(actor.pose_decoder, 'forward', lambda _: pose.flatten(-2))
    start = SO3_MODES[mode]
    residual = actor.features(history, goal)[:, start:start+54].reshape(2, 6, 9)
    identity = rot6d(torch.eye(3)).expand(2, 6, 6)
    torch.testing.assert_close(residual[..., :3], torch.zeros_like(p), atol=0, rtol=0)
    torch.testing.assert_close(residual[..., 3:], identity, atol=1e-6, rtol=0)


@pytest.mark.parametrize('mode', LAYOUTS)
def test_rl_gradient_scale_only_reaches_included_latent(mode):
    actor = Actor(pose_head=True, pose_action_features=mode)
    history, goal = inputs()
    actor.pose_z_rl_grad_scale = 1.
    params = tuple(actor.pose_encoder.parameters()) + tuple(actor.pose_decoder.parameters())
    y1 = actor.features(history, goal)
    g1 = torch.autograd.grad(y1.square().sum(), params, allow_unused=True)
    actor.pose_z_rl_grad_scale = .25
    y2 = actor.features(history, goal)
    g2 = torch.autograd.grad(y2.square().sum(), params, allow_unused=True)
    assert torch.equal(y1, y2)
    n = len(list(actor.pose_encoder.parameters()))
    if mode in Z_MODES:
        assert sum(g.abs().sum() for g in g1[:n]) > 0
        for a, b in zip(g1[:n], g2[:n]):
            torch.testing.assert_close(b, a * .25, atol=0, rtol=0)
    else:
        assert all(g is None for g in g1[:n] + g2[:n])
    assert all(g is None for g in g1[n:] + g2[n:])


@pytest.mark.parametrize('mode', LAYOUTS)
def test_compiled_action(mode):
    actor = Actor(pose_head=True, pose_action_features=mode, goal_xy_softsign_r0=1.)
    with torch.no_grad():
        actor.decoder[-1].weight.normal_(std=.01)
    history, goal = inputs()
    # Each layout must compile independently of Dynamo's per-frame cache limit.
    torch.compiler.reset()
    compiled = torch.compile(actor, backend='eager', fullgraph=True)
    actual = compiled(history, goal)
    torch.testing.assert_close(actual, actor(history, goal), atol=0, rtol=0)
    actual.square().mean().backward()
    assert actor.decoder[-1].weight.grad.norm() > 0


@pytest.mark.parametrize('mode', LAYOUTS)
def test_full_compact_and_onnx_parity(tmp_path, mode):
    widths = (2048, 1024, 512, 256) if mode == 'measured_so3_residual_z' else DEFAULT_ACTOR_HIDDEN_DIMS
    learner = build('cpu', 1, 4, pose_head=True, pose_action_features=mode, goal_xy_softsign_r0=1.,
                    actor_hidden_dims=widths)
    with torch.no_grad():
        torch.manual_seed(57)
        learner.actor.decoder[-1].weight.normal_(std=.01)
    result = save_checkpoint(learner, tmp_path)
    assert result['actor_state_exact'] and result['max_action_diff'] == 0.
    history, goal = inputs()
    with torch.no_grad():
        expected = learner.actor(history, goal)
    for tag in ('full', 'compact'):
        payload = torch.load(tmp_path / f'checkpoint-0-{tag}.pt', weights_only=(tag == 'compact'))
        assert payload['config']['pose_action_features'] == mode
        if mode == 'full':
            del payload['config']['pose_action_features']  # Legacy checkpoint.
        rebuilt = actor_from_checkpoint(payload)
        assert rebuilt.pose_action_features == mode
        assert torch.equal(rebuilt(history, goal), expected)
    result = export_onnx(learner.actor, tmp_path / 'actor.onnx', history, goal)
    assert result['batches'] == [1, 2, 3]
    diff = result['max_action_diff']
    assert isinstance(diff, float) and diff < 1e-6


@pytest.mark.parametrize('mode', LAYOUTS)
def test_train_cli(mode):
    parser = ArgumentParser()
    add_pose_options(parser)
    assert parser.parse_args([]).pose_action_features == 'full'
    args = parser.parse_args(['--pose-head', '--pose-action-features', mode])
    assert PoseConfig(**pose_options(args)).validate().actor_options()['pose_action_features'] == mode


def test_rejects_invalid_modes():
    parser = ArgumentParser()
    add_pose_options(parser)
    with pytest.raises(SystemExit):
        parser.parse_args(['--pose-action-features', 'unknown'])
    for kwargs in (dict(pose_head=True, pose_action_features='unknown'), dict(pose_action_features='z_only')):
        with pytest.raises(ValueError, match='pose_action_features'):
            PoseConfig(**kwargs).validate()
        with pytest.raises(ValueError, match='pose_action_features'):
            Actor(**kwargs)


@pytest.mark.parametrize('mode', LAYOUTS)
def test_convergence_cli_cold_recipe_override(tmp_path, monkeypatch, mode):
    envs, batch, wm_batch, collector, warmup = PRODUCTION_CONFIG
    source = ComCenterConfig(num_envs=envs, batch_size=batch, wm_batch_size=wm_batch,
                             pose_head=True, pose_action_features='completed_residual')
    path = tmp_path / 'recipe.json'
    path.write_text(json.dumps(dict(config=asdict(source), model_sha=MODEL_SHA,
                                    collector_steps=collector, wm_warmup_updates=warmup)))
    argv = ['convergence', '--output', str(tmp_path), '--recipe', str(path)]
    monkeypatch.setattr(convergence, 'run_large_step', convergence.large_step_run_configs)
    monkeypatch.setattr(sys, 'argv', argv)
    _, old, active = convergence.main()
    assert old == active == source
    monkeypatch.setattr(sys, 'argv', argv + ['--pose-action-features', mode])
    _, old, active = convergence.main()
    assert old == source and active == replace(source, pose_action_features=mode)
    monkeypatch.setattr(sys, 'argv', sys.argv + ['--resume', 'ignored.pt'])
    with pytest.raises(SystemExit) as error:
        convergence.main()
    assert error.value.code == 2
