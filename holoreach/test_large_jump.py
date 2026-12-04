"""CPU contract tests against the real TRAIN archives and native model."""
import unittest
from unittest.mock import patch
import mujoco
import numpy as np
import pytest
import torch
from holoreach import evaluate as ev
from holoreach.config import DT, ACTION_DIM, UPPER_Q
from holoreach.data import ReferenceBank
from holoreach.environment import Environment
from holoreach.large_jump import LargeJumpBank, JUMP_TICK


class JumpTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.bank = LargeJumpBank()
        cls.clips = [cls.bank.sample() for _ in range(100)]
        cls.jumps = [c for c in cls.clips if c.kind == 'large_jump']

    def test_rate_and_finite_static_reachable_endpoints(self):
        self.assertEqual(len(self.jumps), 8)
        self.assertEqual(self.bank.samples, dict(wbt=78, smooth_hold=10, decoupled=4, large_jump=8))
        d = mujoco.MjData(self.bank.model)
        for c in self.jumps:
            a = c.arrays
            self.assertEqual(c.split, 'train')
            self.assertTrue(all(np.isfinite(v).all() for v in a.values()))
            self.assertFalse(a['is_hold'][:JUMP_TICK].any())
            for k,v in a.items():
                np.testing.assert_array_equal(v[JUMP_TICK:],np.broadcast_to(v[JUMP_TICK],v[JUMP_TICK:].shape),err_msg=k)
            for k in ('dq_ref','native_qvel','v','ref_root_vel'):
                self.assertFalse(a[k][JUMP_TICK:].any(), k)
            d.qpos[:] = a['native_qpos'][JUMP_TICK]
            mujoco.mj_kinematics(self.bank.model,d)
            np.testing.assert_allclose(d.site_xpos[self.bank.sites],a['p'][JUMP_TICK,:5],atol=3e-5,rtol=0)
            np.testing.assert_allclose(d.site_xmat[self.bank.sites].reshape(-1,3,3),a['r'][JUMP_TICK,:5],atol=3e-5,rtol=0)
        print('TRAIN sample mix:',self.bank.samples,flush=True)

    def test_native_switch_has_no_reset_and_large_measured_error(self):
        env = Environment(LargeJumpBank(),1,base_dr=True)
        ids = self.bank.sites[1:3]
        wrist, base = [], []
        for c in self.jumps:
            env.reset(0,c)
            self.assertIs(c,env.clips[0])
            d = env.worlds[0]
            command = torch.zeros(1,ACTION_DIM)
            command[:,3:] = torch.tensor(d.qpos[UPPER_Q].copy())
            episode = env.episode.copy()
            with patch.object(mujoco,'mj_resetData',side_effect=AssertionError('physics reset at switch')):
                for _ in range(JUMP_TICK-1):
                    _, done = env.step(command,command)
                    self.assertFalse(done.item())
                _, before = env.targets()
                _, done = env.step(command,command)
                self.assertFalse(done.item())
                state=d.qpos.copy(), d.qvel.copy(), d.qacc_warmstart.copy(), d.time, env.history.clone()
                goal, after = env.targets()
                np.testing.assert_array_equal(env.episode,episode)
                self.assertEqual(env.ticks[0],JUMP_TICK)
                self.assertAlmostEqual(d.time,JUMP_TICK*DT,places=9)
                for x,y in zip(state[:3],(d.qpos,d.qvel,d.qacc_warmstart)):
                    np.testing.assert_array_equal(x,y)
                self.assertEqual(state[3],d.time)
                self.assertTrue(torch.equal(state[4],env.history))
                self.assertEqual(before['is_hold'].item(),0)
                self.assertEqual(after['is_hold'].item(),1)
                self.assertTrue(torch.isfinite(goal).all())
                # Refresh Cartesian measurements at exact integrated qpos.
                mujoco.mj_kinematics(env.model,d)
                a = c.arrays
                wrist.extend(np.linalg.norm(d.site_xpos[ids]-a['p'][JUMP_TICK,1:3],axis=-1))
                base.append(np.linalg.norm(d.qpos[:2]-a['root'][JUMP_TICK,:2]))
        for name,errors in [('wrist',wrist),('base',base)]:
            print(f'Physical switch {name} error m: [{min(errors):.4f}, {max(errors):.4f}]',flush=True)
            self.assertGreaterEqual(min(errors),.30)
            self.assertLessEqual(max(errors),1.20)

    def test_dev_hold_unchanged(self):
        self.assertIs(ev.ReferenceBank,ReferenceBank)
        with self.assertRaises(ValueError):
            LargeJumpBank(ev.DEV_MANIFEST,split='dev')
        dev = ev.ReferenceBank(ev.DEV_MANIFEST,split='dev',seed=771)
        clip,_ = ev.long_range_case(dev)
        hold = ev.stationary_hold(clip)
        self.assertEqual((clip.kind,hold.kind),('wbt','eval_hold'))
        for k in ('v','ref_root_vel','native_qvel','dq_ref'):
            self.assertFalse(hold.arrays[k].any())
        self.assertTrue(hold.arrays['is_hold'].all())
        self.assertNotIn('large_jump',dev.samples)
        print('Unmodified DEV/HOLD:',clip.episode_id,hold.episode_id,flush=True)


def test_relaxed_cli_minima_admit_smaller_nonpenetrating_jumps():
    from argparse import ArgumentParser
    from holoreach.train import add_staged_options, build, staged_options

    parser = ArgumentParser()
    add_staged_options(parser)
    opts = staged_options(parser.parse_args([
        '--largejump-ratio', '.06', '--largejump-min-base-shift', '.15',
        '--largejump-min-displacement', '.15',
    ]))
    bank = build('cpu', 1, 4, **opts).env.bank
    assert isinstance(bank, LargeJumpBank)
    assert bank.min_base_shift == bank.min_displacement == .15
    d = mujoco.MjData(bank.model)
    base_shifts, wrist_shifts = [], []
    for _ in range(48):
        # Force the jump quota slot, not acceptance of a single proposal.
        # The production sampler rejects out-of-band or penetrating endpoints.
        bank._cycle = ['large_jump']
        a = bank.sample().arrays
        assert all(np.isfinite(v).all() for v in a.values())
        d.qpos[:] = a['native_qpos'][JUMP_TICK]
        mujoco.mj_fwdPosition(bank.model, d)
        for contact in d.contact:
            names = [bank.model.geom(int(g)).name for g in contact.geom]
            assert contact.dist >= -1e-5 or ('r1pro_floor' in names and any('wheel' in g for g in names))
        base_shifts.append(np.linalg.norm(a['root'][JUMP_TICK, :2] - a['root'][0, :2]))
        wrist_shifts.extend(np.linalg.norm(a['p'][JUMP_TICK, 1:3] - a['p'][0, 1:3], axis=-1))
    assert .15 <= min(base_shifts) < .46 and max(base_shifts) <= 1.02
    assert .15 <= min(wrist_shifts) < .38 and max(wrist_shifts) <= 1.12


@pytest.mark.parametrize('key, value', [('min_displacement', 0.), ('min_displacement', 1.13),
                                        ('min_base_shift', 0.), ('min_base_shift', 1.03)])
def test_invalid_jump_minima(key, value):
    from .config import Config

    with pytest.raises(ValueError, match=key):
        Config(**{'largejump_' + key: value}).validate()
    with pytest.raises(ValueError, match=key):
        LargeJumpBank(**{key: value})


if __name__ == '__main__':
    unittest.main(verbosity=2)
