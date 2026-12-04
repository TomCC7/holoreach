"""CPU geometry, FK, and opt-in reward contracts."""
import argparse
from dataclasses import asdict, replace

import mujoco as mj
import numpy as np
import pytest
import torch

from .config import ComCenterConfig, DT, StagedConfig, load_model
from .kinematics import Kinematics
from .rewards import components
from .support import centering_rate, mjx_com_in_base, signed_margin, support_triangle
from .train import add_staged_options, staged_options


def native_samples():
    m = load_model()
    d = mj.MjData(m)
    base = m.body('base_link').id
    rng = np.random.default_rng(52)
    poses = [m.qpos0.copy()]
    for _ in range(8):
        q = m.qpos0.copy()
        q[:3] = rng.normal(size=3)
        mj.mju_euler2Quat(q[3:7], rng.uniform(-.6, .6, 3) + [0., 0., 1.2], 'xyz')
        q[7:] = rng.uniform(m.jnt_range[1:, 0], m.jnt_range[1:, 1])
        poses.append(q)
    result = []
    for q in poses:
        d.qpos[:] = q
        mj.mj_forward(m, d)
        result.append((d.subtree_com[base] - d.xpos[base]) @ d.xmat[base].reshape(3, 3))
    return m, base, np.stack(poses), np.stack(result)


def test_torch_fk_matches_native_and_gradients():
    m, _, q, expected = native_samples()
    fk = Kinematics(m)
    assert {'support_center', '_com_moments', '_com_mass'}.isdisjoint(fk.state_dict())
    angles = torch.tensor(q[:, 7:], dtype=torch.float32, requires_grad=True)
    result = fk.com(angles)
    np.testing.assert_allclose(result.detach(), expected, atol=1e-5, rtol=0)
    (grad,) = torch.autograd.grad(result[:, :2].square().sum(), angles)
    assert torch.isfinite(grad).all() and grad[:, :4].abs().max() > 0


def test_mjx_position_stage_matches_native():
    pytest.importorskip('jax')
    pytest.importorskip('mujoco.mjx')
    import jax
    import jax.numpy as jnp
    from mujoco import mjx

    m, base, q, expected = native_samples()
    # MJX JAX rejects margins on plane/mesh pairs. This position-only
    # comparison never runs collision detection; keep all inertias intact.
    m.geom_margin[:] = 0.
    m.pair_margin[:] = 0.
    model = mjx.put_model(m)
    data = mjx.make_data(model)

    def com(qpos):
        d = mjx.kinematics(model, data.replace(qpos=qpos))
        return mjx_com_in_base(mjx.com_pos(model, d), base)

    batch = jax.jit(jax.vmap(com))(jnp.asarray(q))
    np.testing.assert_allclose(batch, expected, atol=1e-5, rtol=0)
    grad = jax.grad(lambda pose: centering_rate(com(pose)[:2], (.0055, 0.), .25, .10))(jnp.asarray(q[1]))
    assert np.isfinite(grad).all() and np.max(np.abs(grad[7:11])) > 0


def test_triangle_and_centering_gradient():
    m = load_model()
    d = mj.MjData(m)
    mj.mj_fwdPosition(m, d)
    v, n, c, radius = support_triangle(m, d)
    np.testing.assert_allclose(c, [.0055000836663408, 0.], atol=1e-14)
    assert radius == pytest.approx(.1634699163336592)
    assert signed_margin(c, v, n) == pytest.approx(radius)
    assert signed_margin(v[1], v, n) == pytest.approx(0.)
    assert signed_margin(v[1] - [.01, 0.], v, n) < 0
    xy = torch.tensor(np.stack((c, v[1])), requires_grad=True)
    r = centering_rate(xy, c, .25, .10)
    assert r[0] == 0 and r[0] > r[1]
    (grad,) = torch.autograd.grad(r.sum(), xy)
    torch.testing.assert_close(grad, -.5 * (xy - torch.from_numpy(c)) / .10**2)


def test_cli_and_reward_are_opt_in():
    parser = argparse.ArgumentParser()
    add_staged_options(parser)
    assert staged_options(parser.parse_args([])) == {}
    opts = staged_options(parser.parse_args(['--com-center-weight', '.25', '--com-center-scale', '.12', '--com-target-x', '.02', '--com-target-y', '-.01']))
    cfg = ComCenterConfig(**opts).validate()
    assert {k: asdict(cfg)[k] for k in opts} == opts
    assert set(asdict(cfg)) - set(asdict(StagedConfig())) == set(opts)
    for k, value in [('com_center_weight', -1), ('com_center_scale', 0), ('com_target_x', float('nan'))]:
        with pytest.raises(ValueError):
            replace(cfg, **{k: value}).validate()
    fk = Kinematics()
    state, cmd = torch.zeros(3, 60), torch.zeros(3, 21)
    next_state = state.clone()
    next_state[:, :4] = torch.tensor([[.1, -.2, .4, 0.], [-.6, .6, -.3, 0.], [.8, -.9, .2, 0.]])
    next_state.requires_grad_()
    p, r = fk(state[..., :18])
    root = torch.zeros_like(p[:, 0])
    goal = torch.ones(3, 6, 10)
    goal[1:, [0, 3, 4, 5], -1] = 0
    target = dict(p=p, r=r, p_local=p, r_local=r, v=p*0, base_v=root,
                  q_ref=state[:, :18], root_p=root, ref_root_p=root, root_r=r[:, -1],
                  ref_root_r=r[:, -1], ref_root_vel=torch.zeros(3, 6),
                  reward_mask=torch.ones(3, 6), is_hold=torch.tensor([1., 0., 0.]),
                  is_decoupled_synthetic=torch.tensor([0., 0., 1.]))
    def score(config):
        return components(fk, state, next_state, cmd, cmd, target, goal.flatten(1), cfg=config)[0]
    old, off, on = score(StagedConfig()), score(replace(cfg, com_center_weight=0.)), score(cfg)
    assert old.keys() == off.keys() and on.keys() - old.keys() == {'r_com_center'}
    for key in old:
        assert torch.equal(old[key], off[key]) and torch.equal(old[key], on[key])
    expected = DT * centering_rate(fk.com(next_state[:, :18])[..., :2], (.02, -.01), .25, .12)
    assert torch.equal(on['r_com_center'], expected)
    (grad,) = torch.autograd.grad(on['r_com_center'].sum(), next_state)
    assert torch.isfinite(grad).all() and (grad[:, :4].abs().amax(-1) > 0).all()
    assert torch.count_nonzero(grad[:, 18:]) == 0
