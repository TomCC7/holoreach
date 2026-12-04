"""Base Execution DR at the native actuator boundary, without observation DR."""
import numpy as np
import pytest
import torch

from .config import DT, UPPER_Q
from .data import ReferenceBank
from .environment import Environment
from .policy import WorldModel
from .warp_environment import WarpEnvironment


def test_disabled_base_dr_is_bit_exact():
    nominal = Environment(ReferenceBank(seed=42), 2)
    explicit = Environment(ReferenceBank(seed=42), 2, base_dr=False)
    assert nominal.base_dr is explicit.base_dr is None
    cmd = torch.cat((torch.tensor([[.14, -.11, .31], [-.05, .18, -.24]]),
                     nominal.full_state()[:, UPPER_Q]), -1)
    rng = torch.get_rng_state()
    for _ in range(5):
        for a, b in zip(nominal.step(cmd, cmd), explicit.step(cmd, cmd)):
            assert torch.equal(a, b)
        assert torch.equal(nominal.full_state(), explicit.full_state())
    assert torch.equal(rng, torch.get_rng_state())
    for a, b in zip(nominal.worlds, explicit.worlds):
        for key in ('qpos', 'qvel', 'ctrl', 'qacc'):
            np.testing.assert_array_equal(getattr(a, key), getattr(b, key))


@pytest.mark.parametrize('device', ['cpu', 'cuda:0'])
def test_base_dr_actuator_and_clean_observations(device):
    gpu = device.startswith('cuda')
    if gpu and not torch.cuda.is_available():
        pytest.skip('Warp requires CUDA')
    cls = WarpEnvironment if gpu else Environment
    bank = ReferenceBank(seed=42)
    env = cls(bank, 4, device, base_dr=True)
    dr = env.base_dr
    assert dr.history.device == torch.device(device)
    cmd = torch.cat((dr.gain.new_tensor([[.32, -.012, .15]]).expand(4, -1),
                     env.full_state()[:, UPPER_Q]), -1)
    raw = cmd * .5  # issued policy action is distinct from physical command
    copy = cmd.clone()
    dr.delay.copy_(dr.delay.new_tensor([0, 1, 2, 3]))
    dr.tau.copy_(dr.tau.new_tensor([[0.], [.02], [.18], [.20]]))
    dr.gain.copy_(dr.gain.new_tensor([[1.2, 1.2, .8]]).expand(4, -1))
    dr.deadband.copy_(dr.deadband.new_tensor([[.03, .03, .04]]).expand(4, -1))
    for tick in range(12):
        state, _ = env.step(raw, cmd)
        factor = 1 - (1 - DT / (dr.tau + DT)) ** (tick + 1 - dr.delay[:, None]).clamp_min(0)
        target = factor * cmd[:, :3] * dr.gain
        target[target.abs() < dr.deadband] = 0
        expected = target if gpu else target.double()
        ctrl = env.ctrl if gpu else torch.tensor(np.stack([d.ctrl for d in env.worlds]))
        torch.testing.assert_close(ctrl[:, 18:], torch.as_tensor(expected), atol=2e-7, rtol=1e-6)
        assert torch.equal(ctrl[:, :18], cmd[:, 3:])
        assert torch.equal(cmd, copy)
        assert torch.equal(state[:, -21:], raw)
        assert torch.equal(state, WorldModel.sensor(env.full_state()))
        goal, labels = env.targets()
        assert torch.equal(labels['wm_state'], env.full_state())
        assert all(torch.isfinite(x).all() for x in (state, labels['wm_state'], goal))
        if gpu:
            assert env.step_graph is not None
            assert not env.wp.to_torch(env.wp_data.overflow).any()
    saved = {k: v.clone() for k, v in dr.checkpoint_state().items()}
    if gpu:
        # Exercise the production batched reset path as well as captured steps.
        env.reset_done(dr.delay.new_tensor([True, False, True, False], dtype=torch.bool))
        reset_ids, intact_ids = [0, 2], [1, 3]
    else:
        env.reset(0, env.clips[0])
        reset_ids, intact_ids = [0], [1, 2, 3]
    for key in ('tau', 'gain', 'deadband'):
        assert not torch.equal(getattr(dr, key)[reset_ids], saved[key][reset_ids])
    for key in ('history', 'filtered'):
        assert not getattr(dr, key)[reset_ids].any()
    for key in dr._fields:
        assert torch.equal(getattr(dr, key)[intact_ids], saved[key][intact_ids])
    assert (dr.delay[reset_ids] >= 0).all() and (dr.delay[reset_ids] <= 3).all()
    assert (dr.tau[reset_ids] >= 0).all() and (dr.tau[reset_ids] <= .20).all()
    assert (dr.gain[reset_ids] >= .80).all() and (dr.gain[reset_ids] <= 1.20).all()
    assert torch.equal(dr.gain[reset_ids, 0], dr.gain[reset_ids, 1])
    assert (dr.deadband[reset_ids] >= 0).all() and (dr.deadband[reset_ids] <= dr.max_deadband).all()
    # Restore both actuator memory and the reset RNG, then replay a reset.
    after = {k: v.clone() for k, v in dr.checkpoint_state().items()}
    dr.restore_state(saved)
    dr.reset(dr.lanes[reset_ids])
    assert all(torch.equal(v, dr.checkpoint_state()[k]) for k, v in after.items())
