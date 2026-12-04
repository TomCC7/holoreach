"""Architecture ablations preserve the deployment ABI and learning boundaries."""
import argparse
from dataclasses import asdict, replace
import json
import sys

import pytest
import torch

from . import convergence
from .checkpoint import actor_from_checkpoint, export_onnx, save_checkpoint
from .config import (ACTOR_ARCH_OPTIONS, MODEL_SHA, PRODUCTION_CONFIG, ComCenterConfig,
                     Config, PoseConfig)
from .policy import Actor, Critic, encode_goal_xy, masked_sites, pose_mse
from .test_pose_action_features import inputs
from .train import add_pose_options, build, pose_options


@pytest.mark.parametrize('widths,pose_head,single,dyn_aux', [
    ((512, 256, 128), True, False, True),
    ((1024, 512, 256), True, False, True),
    ((2048, 1024, 512, 256), True, False, True),
    ((1024, 512, 256), False, False, True),
    ((256, 128), True, True, False),
])
def test_checkpoint_onnx_abi(tmp_path, widths, pose_head, single, dyn_aux):
    mode = 'completed_so3_residual' if single else 'full'
    learner = build('cpu', 1, 4, pose_head=pose_head, actor_hidden_dims=widths,
                    pose_completer_single=single, dyn_aux_head=dyn_aux, pose_action_features=mode,
                    goal_xy_softsign_r0=1.)
    actor = learner.actor
    assert [layer.out_features for layer in actor.decoder if isinstance(layer, torch.nn.Linear)] == [*widths, 21]
    with torch.no_grad():
        actor.decoder[-1].weight.normal_(std=.01)
    history, goal = inputs()
    with torch.no_grad():
        expected = actor(history, goal)
    assert expected.shape == (2, 21) and expected.isfinite().all()
    receipt = save_checkpoint(learner, tmp_path)
    assert receipt['actor_state_exact'] and receipt['max_action_diff'] == 0.
    for name in ('full', 'compact'):
        payload = torch.load(tmp_path / f'checkpoint-0-{name}.pt', weights_only=(name == 'compact'))
        assert payload['config']['actor_hidden_dims'] == widths
        assert payload['config']['pose_completer_single'] is single
        assert payload['config']['dyn_aux_head'] is dyn_aux
        if widths == Config.actor_hidden_dims:
            for key in ACTOR_ARCH_OPTIONS:
                del payload['config'][key]  # Legacy checkpoint schema.
        assert torch.equal(actor_from_checkpoint(payload)(history, goal), expected)
    out = tmp_path / 'actor.onnx'
    assert export_onnx(actor, out, history, goal)['max_action_diff'] < 1e-6
    import onnxruntime as ort
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = opts.inter_op_num_threads = 1
    session = ort.InferenceSession(str(out), sess_options=opts, providers=['CPUExecutionProvider'])
    assert [(x.name, x.type, x.shape) for x in session.get_inputs()] == [
        ('state_history', 'tensor(float)', ['N', 10, 60]), ('urr_goal', 'tensor(float)', ['N', 60])]
    output, = session.get_outputs()
    assert (output.name, output.type, output.shape) == ('raw_action', 'tensor(float)', ['N', 21])
    # Exercise singleton Partial separately, not just repeated Full inputs.
    out_partial, = session.run(None, {'state_history': history[1:].numpy(), 'urr_goal': goal[1:].numpy()})
    with torch.no_grad():
        expected_partial = actor(history[1:], goal[1:])
    torch.testing.assert_close(torch.from_numpy(out_partial), expected_partial, atol=1e-6, rtol=0)


@pytest.mark.parametrize('mode', ['residual_only', 'completed_residual', 'completed_so3_residual',
                                  'completed_residual_wrist'])
@pytest.mark.parametrize('r0', [0., 1.])
def test_single_completer_supervision_and_rl_isolation(mode, r0):
    actor = Actor(pose_head=True, pose_action_features=mode, goal_xy_softsign_r0=r0,
                  pose_completer_single=True, pose_z_rl_grad_scale=1.)
    assert not hasattr(actor, 'pose_encoder') and not hasattr(actor, 'pose_decoder')
    assert actor.pose_completer.net[0].in_features == 124
    assert actor.pose_completer.net[-1].out_features == 54
    history, goal = inputs()
    with torch.no_grad():
        actor.decoder[-1].weight.normal_(std=.01)
        corrupted = goal.reshape(2, 6, 10).clone()
        corrupted[..., :9][corrupted[..., 9] == 0] = 1e5
        assert torch.equal(actor(history, goal), actor(history, corrupted.flatten(-2)))
    actor(history, goal).square().mean().backward()
    assert actor.encoder[0].weight.grad.norm() > 0
    assert all(p.grad is None for p in actor.pose_completer.parameters())
    actor.zero_grad(set_to_none=True)
    h = actor.encode_history(history)
    lp_full, lp_partial, align = actor.pose_supervision(h, goal)
    assert lp_full > 0 and lp_partial > 0 and align == 0
    full = encode_goal_xy(goal, r0)
    label, valid = masked_sites(full)
    partial = full.reshape(2, 6, 10).clone()
    partial[:, [0, 3, 4, 5]] = 0.
    for loss, view in ((lp_full, full), (lp_partial, partial.flatten(-2))):
        torch.testing.assert_close(loss, pose_mse(actor.pose_completer(h, view), label, valid.squeeze(-1)))
    ((lp_full + lp_partial) / 2).backward()
    assert actor.pose_completer.net[-1].weight.grad.norm() > 0
    assert actor.encoder[0].weight.grad.norm() > 0


@pytest.mark.parametrize('kwargs', [dict(), dict(pose_head=True), dict(pose_head=True, pose_action_features='z_only'),
                                    dict(pose_head=True, pose_action_features='residual_only',
                                         pose_latent_align_weight=.1)])
def test_incompatible_single_completer(kwargs):
    with pytest.raises(ValueError, match='pose_completer_single'):
        PoseConfig(pose_completer_single=True, **kwargs).validate()


@pytest.mark.parametrize('widths', [[], [0], [-1], [True], [1.5], '256'])
def test_invalid_widths(widths):
    with pytest.raises(ValueError, match='actor_hidden_dims'):
        Config(actor_hidden_dims=widths)
    with pytest.raises(ValueError, match='actor_hidden_dims'):
        Actor(actor_hidden_dims=widths)


@pytest.mark.parametrize('pose_head', [False, True])
def test_disabled_auxiliary_heads_cpu_update(pose_head):
    learner = build('cpu', 2, 4, pose_head=pose_head, pose_critic=False, dyn_aux_head=False,
                    pose_completer_single=pose_head, pose_action_features='residual_only' if pose_head else 'full')
    assert learner.actor.dyn_aux is None
    assert learner.critic.net[0].in_features == Critic(Config()).net[0].in_features
    assert Critic(PoseConfig(pose_head=True, pose_critic=True)).net[0].in_features == learner.critic.net[0].in_features + 54
    learner.collect(48)
    metrics = learner.update()
    assert metrics['dyn_aux_loss'] == 0. and metrics['update'] == 1
    assert learner.optimizer_updates['actor'] == 1
    if pose_head:
        assert metrics['pose_loss'] > 0


def test_training_cli():
    parser = argparse.ArgumentParser()
    add_pose_options(parser)
    assert pose_options(parser.parse_args([])) == {}
    assert pose_options(parser.parse_args(['--pose-critic'])) == {'pose_critic': True}
    assert pose_options(parser.parse_args(['--no-pose-critic'])) == {'pose_critic': False}
    flags = ['--actor-hidden-dims', '2048,1024,512,256', '--no-dyn-aux', '--pose-completer-single']
    assert pose_options(parser.parse_args(flags)) == dict(actor_hidden_dims=(2048, 1024, 512, 256),
                                                        dyn_aux_head=False, pose_completer_single=True)
    for invalid in ('', '1,', '0,2', '1.5,2', '-1,2'):
        with pytest.raises(SystemExit):
            parser.parse_args([f'--actor-hidden-dims={invalid}'])


def test_cold_recipe_overrides_and_resume_guard(tmp_path, monkeypatch):
    envs, batch, wm_batch, collector, warmup = PRODUCTION_CONFIG
    source = ComCenterConfig(num_envs=envs, batch_size=batch, wm_batch_size=wm_batch,
                             pose_head=True, pose_action_features='completed_residual', pose_critic=True)
    path = tmp_path / 'recipe.json'
    old = asdict(source)
    for key in ACTOR_ARCH_OPTIONS:
        del old[key]
    path.write_text(json.dumps(dict(config=old, model_sha=MODEL_SHA, collector_steps=collector,
                                    wm_warmup_updates=warmup)))
    changed = dict(actor_hidden_dims=(1024, 512, 256), pose_completer_single=True,
                   pose_critic=False, dyn_aux_head=False)
    def inspect(args, curriculum):
        _, saved, active = convergence.large_step_run_configs(args, curriculum)
        assert saved == source
        assert active == replace(source, **changed)
        for key, value in changed.items():
            with pytest.raises(ValueError, match=f'Changing {key} requires a cold start'):
                convergence.validate_full_checkpoint(dict(schema='r1pro-superreach-50hz-v0.8',
                    abi_id=convergence.ABI_ID, abi_sha256=convergence.ABI_SHA, model_sha=MODEL_SHA, config=old),
                    replace(source, **{key: value}), 10000, cuda_device_count=1, source_cfg=source)
        return 0
    monkeypatch.setattr(convergence, 'run_large_step', inspect)
    argv = ['convergence', '--output', str(tmp_path / 'out'), '--recipe', str(path)]
    flags = [('--actor-hidden-dims', '1024,512,256'), ('--pose-completer-single',),
             ('--no-pose-critic',), ('--no-dyn-aux',)]
    monkeypatch.setattr(sys, 'argv', argv + [arg for flag in flags for arg in flag])
    assert convergence.main() == 0
    for flag in flags:
        monkeypatch.setattr(sys, 'argv', argv + ['--resume', 'input.pt', *flag])
        with pytest.raises(SystemExit) as error:
            convergence.main()
        assert error.value.code == 2
