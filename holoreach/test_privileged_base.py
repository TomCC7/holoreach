from dataclasses import asdict

import pytest
import torch

from .base_execution import BaseExecution, imagined_execution
from .checkpoint import actor_from_checkpoint, save_checkpoint
from .config import BaseDRConfig, Config
from .data import ReferenceBank
from .environment import Environment
from .learner import Learner
from .policy import Critic, WorldModel
from .warp_environment import WarpEnvironment


@pytest.mark.parametrize('device', ['cpu', 'cuda:0'])
def test_privileged_execution_matches_plant_and_delay_jacobian(device):
    if device != 'cpu' and not torch.cuda.is_available():
        pytest.skip('Warp requires CUDA')
    env = (Environment if device == 'cpu' else WarpEnvironment)(ReferenceBank(seed=42), 4, device, base_dr=True)
    dr = env.base_dr
    dr.delay.copy_(torch.arange(4, device=device))
    dr.tau.fill_(.02)
    dr.gain.fill_(1.1)
    dr.deadband.fill_(.001)
    context = env.base_execution_context()
    ground_truth = BaseExecution(4, device, 42)
    ground_truth.restore_state(dr.checkpoint_state())
    wm = WorldModel(privileged_base_dr=True).to(device)
    actions = [torch.full((4, 21), .7, device=device, requires_grad=True) for _ in range(5)]
    for t, raw in enumerate(actions):
        issued = wm.proc(raw)
        effective, context = imagined_execution(issued[:, :3], context)
        assert torch.equal(effective, ground_truth.apply(issued[:, :3]))
        env.step(raw.detach(), issued.detach())
        assert torch.equal(context, env.base_execution_context())
        _, labels = env.targets()
        assert 'base_context' not in labels
        assert torch.equal(env.history[:, -1], wm.sensor(env.full_state()))
        if t < 4:
            derivative, = torch.autograd.grad(effective[:, 0].sum(), actions[0], retain_graph=True)
            assert torch.equal(derivative[:, 0] > 0, torch.arange(4, device=device) <= t)
            assert not derivative[:, 1:].any()


def test_actor_blind_privileged_replay_and_checkpoint(tmp_path):
    cfg = BaseDRConfig(num_envs=2, batch_size=2, base_dr=True, privileged_base_dr=True,
                       pose_head=True, pose_critic=True)
    env = Environment(ReferenceBank(seed=cfg.seed), 2, base_dr=True)
    learner = Learner(env, cfg)
    h, (g, labels) = env.history.clone(), env.targets()
    first = env.base_execution_context()
    expected = learner.actor(h, g)
    env.base_dr.reset(env.base_dr.lanes)
    env.base_dr.filtered.fill_(.2)
    second = env.base_execution_context()
    assert not torch.equal(first, second)
    assert torch.equal(expected, learner.actor(env.history, env.targets()[0]))
    raw = expected.detach().requires_grad_()
    # A fitted (nonzero) WM must respond to the context; zero-initialized
    # dynamics would make this test vacuous.
    torch.nn.init.normal_(learner.wm.dynamics[-1].weight, std=.01)
    state, after = learner.wm(labels['wm_state'], raw, second)
    assert not torch.equal(state, learner.wm(labels['wm_state'], raw, first)[0])
    assert torch.equal(learner.wm.sensor(state)[:, -21:], raw)
    from .learner import full_pose_label
    from .data import observation_mask, goal_features
    pose = full_pose_label(labels)
    g = goal_features(labels['p'], labels['r'], observation_mask(labels['reward_mask'], torch.tensor(True)))
    changed = dict(labels, p=labels['p'].clone())
    changed['p'][:, [0, 3, 4, 5]] += 1.
    g_changed = goal_features(changed['p'], changed['r'], observation_mask(labels['reward_mask'], torch.tensor(True)))
    torch.nn.init.normal_(learner.actor.decoder[-1].weight, std=.05)
    assert torch.equal(learner.actor(h, g), learner.actor(h, g_changed))
    inputs = []
    hook = learner.critic.net.register_forward_pre_hook(lambda _, args: inputs.append(args[0]))
    value = learner.critic(state, g, after, pose)
    assert inputs[-1].shape[-1] == 67+60+54+23
    torch.testing.assert_close(inputs[-1][..., 127:181], pose)
    assert not torch.equal(value, learner.critic(state, g, first, pose))
    assert not torch.equal(value, learner.critic(state, g, after, full_pose_label(changed)))
    hook.remove()
    gradient, = torch.autograd.grad(value.sum(), raw)
    assert torch.isfinite(gradient).all() and gradient.abs().sum() > 0

    learner.collect(1)
    assert torch.equal(learner.replay._storage['target:base_context'][:, 0], second)
    assert not torch.equal(env.base_execution_context(), second)
    learner.collect(48)
    assert torch.isfinite(torch.tensor(learner.train_world_model())).all()
    # Inspect the inputs from the actual imagined/TD path, not just direct
    # Critic.forward calls. The true pose must survive the Partial mask.
    batch = learner.actor_batch()
    learner.actor_batch = lambda: batch
    calls = []
    hook = learner.target_critic.register_forward_pre_hook(lambda _, args: calls.append(args))
    metrics = learner.update()
    hook.remove()
    states, goals, _, true_pose = calls[1]  # flattened imagined target-critic batch
    n = cfg.batch_size
    from .planar import world_pose
    target = learner.anchor(batch['target'], 0, *world_pose(states[:n]))
    torch.testing.assert_close(true_pose[:n], full_pose_label(target))
    assert goals[:n].reshape(n, 6, 10)[:, 0, 9].eq(0).any()
    for state, _, _, pose in (calls[0], calls[-1]):
        target = learner.anchor(batch['target'], cfg.horizon, *world_pose(state))
        torch.testing.assert_close(pose, full_pose_label(target))
    assert all(torch.isfinite(torch.tensor([metrics[k] for k in ('wm_loss', 'critic_loss', 'actor_loss')])))
    receipt = save_checkpoint(learner, tmp_path)
    compact = torch.load(receipt['compact'], weights_only=False)
    assert 'privileged_base_dr' not in compact['config'] and 'base_dr' not in compact['config']
    assert not any('context' in k for k in compact['actor'])
    full = torch.load(receipt['full'], weights_only=False)
    assert full['config'] == asdict(cfg) and 'base_context' in full['replay'][0][-1]['target']
    nominal = Environment(ReferenceBank(seed=cfg.seed), 1, base_dr=False)
    assert nominal.base_execution_context() is None
    nominal_goal, _ = nominal.targets()
    actor = actor_from_checkpoint(compact)
    assert torch.equal(actor(nominal.history, nominal_goal), learner.actor(nominal.history, nominal_goal))
    assert Critic(Config())(nominal.full_state(), nominal_goal).shape == (1,)
