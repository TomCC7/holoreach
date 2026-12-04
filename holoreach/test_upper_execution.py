import math
from unittest.mock import patch

import mujoco
import numpy as np
import pytest
import torch

from . import upper_execution as upper
from .checkpoint import actor_from_checkpoint, save_checkpoint
from .config import DT, SUBSTEPS, UPPER_Q, UpperExecutionConfig
from .data import ReferenceBank
from .environment import Environment
from .learner import Learner
from .warp_environment import WarpEnvironment


def test_shaper_strict_bounds_and_ruckig():
    rk = pytest.importorskip('ruckig')
    bounds = upper.limits()
    q = torch.zeros(3, 18)
    v, a = torch.zeros_like(q), torch.zeros_like(q)
    otg = rk.Ruckig(18, DT)
    pairs = [(rk.InputParameter(18), rk.OutputParameter(18)) for _ in q]
    for i, _ in pairs:
        i.max_velocity, i.max_acceleration, i.max_jerk = bounds.tolist()
        i.synchronization = rk.Synchronization.No
    traces, reference = [], []
    peak = torch.zeros(3)
    for tick in range(500):
        target = torch.tensor([1., 3. if tick < 125 else -2., .5*math.sin(tick*DT*1.5)])[:, None].expand_as(q)
        old_v, old_a = v, a
        q, v, a = upper.shape(target, q, v, a, bounds)
        jerk = (a-old_a)/DT
        # Check extremal interior velocity too, when acceleration changes sign.
        vertex = torch.where(jerk != 0, -old_a/jerk, 0.).clamp(0., DT)
        middle = old_v + vertex*(old_a + .5*vertex*jerk)
        fractions = torch.stack((middle.abs().maximum(v.abs()), a.abs(), jerk.abs())) / bounds[:,None]
        peak = peak.maximum(fractions.amax((1, 2)))
        assert (fractions <= 1).all()
        for row, (i, o) in zip(target.tolist(), pairs):
            i.target_position = row
            assert otg.update(i, o) in (rk.Result.Working, rk.Result.Finished)
            o.pass_to_input(i)
        traces.append(q)
        reference.append(torch.tensor([o.new_position for _, o in pairs]))
    y, r = torch.stack(traces), torch.stack(reference)
    assert (peak > .99).all()  # all three limits exercised
    assert (y-r).abs().amax() < .025
    for threshold in (.1, .5, .9):
        assert ((y[:,0]>threshold).int().argmax(0)-(r[:,0]>threshold).int().argmax(0)).abs().max() <= 1
    print('Ruckig max errors (rad):', (y-r).abs().amax((0,2)).tolist(), 'bound fractions:', peak.tolist())


def test_mixed_retargets_stay_viable():
    generator = torch.Generator().manual_seed(923)
    q = torch.zeros(128, 18)
    v, a = torch.zeros_like(q), torch.zeros_like(q)
    target = torch.zeros_like(q)
    bound = upper.limits()
    for tick in range(600):
        if tick % 13 == 0:
            target = torch.where(torch.rand(q.shape, generator=generator)<.3,
                                 10*torch.randn(q.shape, generator=generator), target)
        old = a
        q,v,a = upper.shape(target,q,v,a,bound)
        assert torch.isfinite(q).all()
        assert (torch.stack((v,a,(a-old)/DT)).abs() <= bound[:,None]).all()


def _trace_cpu(env, raw, command):
    native = mujoco.mj_step
    controls = []
    def record(model, data):
        controls.append(data.ctrl.copy())
        native(model, data)
    with patch.object(mujoco, 'mj_step', record):
        env.step(raw, command)
    return torch.tensor(np.stack(controls).reshape(-1,SUBSTEPS,21).transpose(1,0,2),dtype=torch.float32)


def test_cpu_native_delay_gains_and_history():
    env = Environment(ReferenceBank(seed=42), 6, upper_shaper=True, upper_dr=True)
    dr = env.upper
    dr.context[:,0] = torch.arange(6)
    dr.context[:,1:3] = torch.tensor([.75,1.2])
    before = dr.context.clone()
    torch.testing.assert_close(before[:,3:21],torch.tensor(np.stack([d.qpos[UPPER_Q] for d in env.worlds]),dtype=torch.float32))
    raw = torch.full((6,21), .5)
    damping, force = env.model.dof_damping.copy(), env.model.actuator_forcerange.copy()
    trace = _trace_cpu(env,raw,raw)
    for step in range(SUBSTEPS):
        want = torch.stack([before[i,3:21] if step<i else dr.context[i,3:21] for i in range(6)])
        assert torch.equal(trace[step,:,:18],want)
        assert torch.equal(trace[step,:,18:],raw[:,:3])
    assert torch.equal(env.history[:,-1,-21:],raw)
    np.testing.assert_allclose(env.model.actuator_gainprm[:18,0],env.nominal_upper_gain*.75)
    np.testing.assert_allclose(env.model.actuator_biasprm[:18,1],env.nominal_upper_bias[:,0]*.75)
    np.testing.assert_allclose(env.model.actuator_biasprm[:18,2],env.nominal_upper_bias[:,1]*1.2)
    np.testing.assert_array_equal(env.model.dof_damping,damping)
    np.testing.assert_array_equal(env.model.actuator_forcerange,force)
    assert np.any(env.model.actuator_biasprm[:18,0])
    nominal = upper.UpperExecution(6,'cpu',42,False)
    nominal.reset(nominal.lanes,before[:,3:21])
    assert nominal.context[:,0].eq(0).all() and nominal.context[:,1:3].eq(1).all()


@pytest.mark.skipif(not torch.cuda.is_available(), reason='native Warp trace requires CUDA')
def test_warp_captured_substep_targets_match_cpu():
    import warp as wp
    import mujoco_warp as mjw
    cpu = Environment(ReferenceBank(seed=42),6,upper_shaper=True,upper_dr=True)
    trace = torch.empty(SUBSTEPS,6,21,device='cuda')
    native = mjw.step
    substep = 0
    def record(model,data):
        nonlocal substep
        trace[substep].copy_(wp.to_torch(data.ctrl))
        substep += 1
        native(model,data)
    with patch.object(mjw,'step',record):
        gpu = WarpEnvironment(ReferenceBank(seed=42),6,upper_shaper=True,upper_dr=True)
    cpu.upper.context[:,0] = torch.arange(6)
    cpu.upper.context[:,1:3] = torch.tensor([.75,1.2])
    gpu.upper.context.copy_(cpu.upper.context)
    gpu._update_upper_gains()
    raw = torch.full((6,21),.5)
    expected = _trace_cpu(cpu,raw,raw)
    gpu.step(raw.cuda(),raw.cuda())
    assert substep == SUBSTEPS
    torch.testing.assert_close(trace.cpu(),expected,rtol=0,atol=2e-7)
    torch.testing.assert_close(gpu._gain[:,:18,0].cpu(),torch.tensor(cpu.model.actuator_gainprm[:18,0],dtype=torch.float32).expand(6,-1))
    torch.testing.assert_close(gpu._bias[:,:18,1:3].cpu(),torch.tensor(cpu.model.actuator_biasprm[:18,1:3],dtype=torch.float32).expand(6,-1,-1))
    assert torch.equal(gpu.history[:,-1,-21:].cpu(),raw)


def test_upper_privilege_in_actual_learner(tmp_path):
    cfg = UpperExecutionConfig(num_envs=2,batch_size=2,base_dr=True,privileged_base_dr=True,pose_head=True,pose_critic=True)
    env = Environment(ReferenceBank(seed=cfg.seed),2,base_dr=True,upper_shaper=True,upper_dr=True)
    learner = Learner(env,cfg)
    history = env.history.clone()
    goal, target = env.targets()
    assert history.shape == (2,10,60) and goal.shape == (2,60)
    action = learner.actor(history,goal)
    env.upper.context[:,0] = torch.tensor([0,5])
    assert action.shape == (2,21) and torch.equal(learner.actor(env.history,env.targets()[0]),action)
    pre = env.upper.context.clone()
    target.update(base_context=env.base_execution_context(),upper_context=pre)
    raw = (action.detach()+.001).requires_grad_()
    effective, after = learner.wm.execution(raw,learner.execution_context(target))
    _, current, expected = upper.execute(raw[:,3:],pre,env.upper.bound)
    torch.testing.assert_close(after[:,-upper.CONTEXT_DIM:],expected)
    torch.testing.assert_close(effective[0,3:],current[0])
    torch.testing.assert_close(effective[1,3:],(current[1]+pre[1,3:21])*.5)
    assert torch.isfinite(torch.autograd.grad(effective[:,3:].sum(),raw)[0]).all()
    learner.collect(49)
    sample = learner.actor_batch()
    assert sample['target']['upper_context'].shape[-2:] == (33,upper.CONTEXT_DIM)
    assert learner.wm.dynamics[0].in_features == 67+21+23+upper.CONTEXT_DIM
    assert learner.critic.net[0].in_features == 67+60+54+23+upper.CONTEXT_DIM
    metrics = learner.update()  # actual seven-step WM training and 32-step actor BPTT
    assert all(math.isfinite(metrics[k]) for k in ('wm_loss','actor_loss','critic_loss'))
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in learner.actor.parameters())
    saved = save_checkpoint(learner,tmp_path)
    compact = torch.load(saved['compact'],weights_only=False)
    assert not any('upper' in k or 'base_dr' in k for k in compact['config'])
    assert not any('context' in k or 'shaper' in k for k in compact['actor'])
    assert torch.equal(actor_from_checkpoint(compact)(history,goal),learner.actor(history,goal))
    full = torch.load(saved['full'],weights_only=False)
    assert torch.equal(full['collector']['upper']['context'],env.upper.context)
    assert 'upper_context' in full['replay'][0][-1]['target']
