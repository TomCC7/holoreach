"""Focused ABI/timing/data/reward regression tests; no hardware access."""
import inspect
import unittest
from dataclasses import replace
import numpy as np
import pytest
import torch
from .config import BASE_COMMAND_SCALE,Config,PoseConfig,DT,PHYSICS_DT,SUBSTEPS,NQ,NV,UPPER_Q,WM_QVEL,WM_PREVIOUS,WM_STATE_DIM,WM_REP_DIM
from .planar import rotation as yaw_rotation, world_pose, yaw_quaternion
from .data import ReferenceBank
from .policy import Actor,Critic,modality_dropout
from .smoke import fk_check,mask_check
from .replay import Replay


def native_state(n):
    state=torch.zeros(n,WM_STATE_DIM)
    state[:,3]=1.
    return state


def test_torso_rated_torque_and_global_effort():
    from .config import UPPER_ACTION, load_model
    from .kinematics import Kinematics
    from .rewards import components

    model = load_model()
    fk = Kinematics(model).double()
    assert [model.joint(j).name for j in fk.joints[:4]] == [
        f'torso_joint{i}' for i in range(1, 5)]
    for i, j in enumerate(fk.joints[:4], 1):
        np.testing.assert_array_equal(model.jnt_actfrcrange[j], [-180., 180.])
        np.testing.assert_array_equal(model.actuator(f'torso_joint{i}_position').forcerange,
                                      [-180., 180.])

    tau = torch.zeros(6, 18, dtype=torch.float64)
    tau[:, :4] = torch.tensor([
        [0., -90., 108., -108.], [150., 0., 0., 0.], [0., -150., 0., 0.],
        [0., 0., 129., -150.], [107.999, -107.999, 0., 0.],
        [108.001, -108.001, 0., 0.],
    ], dtype=tau.dtype)
    tau[:, 4:] = 160.  # Arms pay global effort but not the torso penalty.
    tau.requires_grad_()
    state = tau.new_zeros(6, 60)
    command = tau.new_zeros(6, 21)
    command[:, UPPER_ACTION] = tau / fk.kp
    p, r = fk(state[:, :18])
    root = tau.new_zeros(6, 3)
    rot = torch.eye(3, dtype=tau.dtype).expand(6, -1, -1)
    target = dict(p=p, r=r, p_local=p, r_local=r, v=torch.zeros_like(p),
                  base_v=root, q_ref=state[:, :18], root_p=root, root_r=rot,
                  ref_root_p=root, ref_root_r=rot, ref_root_vel=tau.new_zeros(6, 6),
                  reward_mask=tau.new_ones(6, 6), is_hold=tau.new_zeros(6),
                  is_decoupled_synthetic=tau.new_zeros(6))
    terms, _ = components(fk, state, state, command, command, target, tau.new_ones(6, 60))
    rated = terms['r_torso_rated_excess']
    expected_rate = -.75 / 108**2 * tau.new_tensor([0, 42**2, 42**2, 21**2+42**2, 0, 2*.001**2])
    torch.testing.assert_close(rated / DT, expected_rate, atol=1e-15, rtol=1e-10)
    assert rated[[0, 4]].count_nonzero() == 0
    grad, = torch.autograd.grad(rated.sum(), tau, retain_graph=True)
    expected_grad = torch.zeros_like(tau)
    expected_grad[1, 0], expected_grad[2, 1] = 42., -42.
    expected_grad[3, 2:4] = tau.new_tensor([21., -42.])
    expected_grad[5, :2] = tau.new_tensor([.001, -.001])
    torch.testing.assert_close(grad, expected_grad * (-1.5 * DT / 108**2), atol=1e-15, rtol=1e-10)
    assert grad[[0, 4]].count_nonzero() == 0
    effort = terms['r_limit_effort']  # Zero joint-limit cost at this fixture pose.
    torch.testing.assert_close(effort, -.02 * DT * (tau / fk.effort).square().mean(-1))
    grad, = torch.autograd.grad(effort.sum(), tau)
    torch.testing.assert_close(grad, -.04 * DT / 18 * tau / fk.effort.square())


class ContractTests(unittest.TestCase):
    def test_global_hands_use_live_root_and_joint_gradients(self):
        from .config import WRIST_ORI_SCALE, WRIST_ORI_WEIGHT, WRIST_POS_SCALE, WRIST_POS_WEIGHT
        from .kinematics import rotation_angle
        from .learner import Learner
        from .rewards import charb, components
        fk=Actor().fk
        state=torch.zeros(1,60)
        ref_p,ref_r=fk(state[:,:18])
        yaw=torch.tensor(.30,requires_grad=True)
        xyz=torch.tensor([[.16,-.11,0.]],requires_grad=True)
        rotation=yaw_rotation(yaw[None])
        root=torch.zeros_like(xyz)
        ident=torch.eye(3)[None]
        recorded=dict(p=ref_p,r=ref_r,v=torch.zeros_like(ref_p),root_p=root,root_r=ident)
        target=Learner.anchor({k:v[:,None] for k,v in recorded.items()},0,xyz,rotation)
        target.update(p_local=ref_p,r_local=ref_r,base_v=root,q_ref=state[:,:18],
                      ref_root_p=root,ref_root_r=ident,ref_root_vel=torch.zeros(1,6),
                      reward_mask=torch.ones(1,6))
        next_state=state.clone(); next_state[0,4]=.15; next_state.requires_grad_()
        cmd=torch.zeros(1,21)
        p,r=fk(next_state[:,:18]); world_p=(rotation[:,None]@p[...,None]).squeeze(-1)+xyz[:,None]
        world_r=rotation[:,None]@r
        ep=(world_p-ref_p).norm(dim=-1)[:,1:3]
        ea=rotation_angle(world_r.transpose(-1,-2)@ref_r)[:,1:3]
        expected={'r_wrist_pos':DT*WRIST_POS_WEIGHT*charb(ep,.005,WRIST_POS_SCALE).sum(-1),
                  'r_wrist_ori':DT*WRIST_ORI_WEIGHT*charb(ea,.01,WRIST_ORI_SCALE).sum(-1)}
        full=torch.ones(1,6,10); sparse=full.clone(); sparse[:,[0,3,4,5]]=0
        for hold,synthetic,goal in ((0,0,full),(1,0,sparse),(0,1,sparse)):
            with self.subTest(hold=hold,synthetic=synthetic):
                target.update(is_hold=torch.tensor([float(hold)]),is_decoupled_synthetic=torch.tensor([float(synthetic)]))
                terms,diag=components(fk,state,next_state,cmd,cmd,target,goal.flatten(1))
                torch.testing.assert_close(diag['wrist_pos'],ep)
                torch.testing.assert_close(diag['wrist_ori'],ea)
                for name,value in expected.items():
                    torch.testing.assert_close(terms[name],value)
                    actual=torch.autograd.grad(terms[name].sum(),(xyz,yaw,next_state),retain_graph=True,allow_unused=True)
                    want=torch.autograd.grad(value.sum(),(xyz,yaw,next_state),retain_graph=True,allow_unused=True)
                    for a,b in zip(actual,want):
                        if b is None:
                            self.assertIsNone(a)
                        else:
                            self.assertGreater(float(b.norm()),0.)
                            torch.testing.assert_close(a,b)
                for name in ('r_body','r_joint_pos'):
                    dp,dyaw=torch.autograd.grad(terms[name].sum(),(xyz,yaw),retain_graph=True,allow_unused=True)
                    self.assertIsNone(dp)
                    self.assertIsNone(dyaw)
                if synthetic:
                    self.assertEqual(float(terms['r_joint_pos'].detach()),0.)

    def test_local_body_urr_respects_site_masks_and_fixed_posture_denominator(self):
        from .config import POSTURE_WEIGHT, UPPER_AUX_WEIGHT
        from .rewards import charb, components
        fk=Actor().fk
        state=torch.zeros(2,60); command=torch.zeros(2,21)
        p,r=fk(state[:,:18]); root=torch.zeros(2,3); rot=torch.eye(3).expand(2,-1,-1)
        mask=torch.ones(2,6); mask[:,[0,4]]=0
        delta=torch.tensor([.08,.12]); p_local=p.clone(); p_local[:,3,0]+=delta
        p_local[:,[0,1,2,4,5],0]+=10.  # Inactive or not a local-body term.
        target=dict(p=p,r=r,p_local=p_local,r_local=r,v=torch.zeros_like(p),base_v=root,
                    q_ref=torch.full((2,18),.15),root_p=root,root_r=rot,ref_root_p=root,
                    ref_root_r=rot,ref_root_vel=torch.zeros(2,6),reward_mask=mask,
                    is_decoupled_synthetic=torch.tensor([0.,1.]),is_hold=torch.zeros(2))
        goal=torch.ones(2,6,10); goal[0,[0,3,4]]=0
        terms,_=components(fk,state,state,command,command,target,goal.flatten(1))
        torch.testing.assert_close(terms['r_body'],DT*UPPER_AUX_WEIGHT*(charb(delta,.01,.15)+.5))
        expected=.2*DT*POSTURE_WEIGHT*charb(torch.tensor(.15),.02,.50)
        torch.testing.assert_close(terms['r_joint_pos'],torch.stack((expected,expected*0)))

    def test_world_model_preserves_cross_group_direct_action_gradients(self):
        from .policy import WorldModel
        wm=WorldModel().requires_grad_(False)
        # Dense learned weights, not the default zero output Jacobian.
        with torch.random.fork_rng():
            torch.manual_seed(14)
            wm.dynamics[-1].reset_parameters()
        state=native_state(1)
        state[:,3:7]=yaw_quaternion(torch.tensor(.4))
        state[:,NQ:NQ+3]=torch.tensor([.1,-.2,0.])
        state.requires_grad_()
        action=torch.zeros(1,21,requires_grad=True)
        predicted=wm(state,action)
        torch.testing.assert_close(predicted,wm(state,action.detach()),rtol=0,atol=0)
        outputs=dict(root_p=world_pose(predicted)[0],root_r=world_pose(predicted)[1],
                     base_v=wm.body_velocity(predicted),
                     upper=predicted[:,NQ+6:NQ+NV])
        for name,value in outputs.items():
            with self.subTest(name=name):
                # Independent nonzero residuals; test each loss, not a sum that can cancel.
                grad,ds=torch.autograd.grad((value-.3).square().sum(),(action,state),retain_graph=True)
                self.assertGreater(float(grad[:,3:21].norm()),0.)
                self.assertGreater(float(grad[:,:3].norm()),0.)
                self.assertGreater(float(ds.norm()),0.)

    def test_world_model_linear_frames_backpropagate_through_learned_dynamics(self):
        from .policy import WorldModel
        wm=WorldModel().requires_grad_(False)
        with torch.random.fork_rng():
            torch.manual_seed(15)
            wm.dynamics[-1].reset_parameters()
        state=native_state(1)
        state[:,3:7]=yaw_quaternion(torch.tensor(.73))
        state[:,NQ:NQ+3]=torch.tensor([.1,-.2,.01])
        state.requires_grad_()
        rep=wm.representation(state)
        predicted=wm(state,torch.zeros(1,21))
        for value in (rep[:,:2],predicted[:,:2],predicted[:,NQ:NQ+2]):
            grad,=torch.autograd.grad(value.sum(),state,retain_graph=True)
            self.assertGreater(float(grad[:,3:7].norm()),0.)
            self.assertGreater(float(grad[:,NQ:NQ+2].norm()),0.)

    def test_global_base_pose_and_velocity_have_live_state_gradients(self):
        from .config import BASE_PLANAR_VELOCITY_WEIGHT
        from .rewards import charb, components
        actor=Actor(); state=torch.zeros(1,60); goal=torch.ones(1,60)
        p,r=actor.fk(state[:,:18]); yaw=torch.tensor(.35,requires_grad=True)
        rotation=yaw_rotation(yaw[None])
        velocity=torch.tensor([[.12,-.08,0.]],requires_grad=True)
        command=torch.zeros(1,21); command[0,:2]=torch.tensor([.11,.05]); command.requires_grad_()
        xyz=torch.tensor([[-.2,-.13,0.]],requires_grad=True)
        ref_vel=torch.tensor([[.07,.13,0.,0.,0.,0.]])
        target=dict(p=p,r=r,p_local=p,r_local=r,v=torch.zeros_like(p),base_v=velocity,
                    q_ref=state[:,:18],root_p=xyz,root_r=rotation,ref_root_p=torch.zeros_like(xyz),
                    ref_root_r=torch.eye(3)[None],ref_root_vel=ref_vel,reward_mask=torch.ones(1,6),
                    is_decoupled_synthetic=torch.zeros(1),is_hold=torch.zeros(1))
        terms,_=components(actor.fk,state,state,command,command,target,goal)
        self.assertEqual({k for k in terms if k.startswith('r_base_')}, {'r_base_pose','r_base_vel','r_base_motion_excess','r_base_twist'})
        for name in ('r_base_pose','r_base_vel'):
            dc,=torch.autograd.grad(terms[name].sum(),command,retain_graph=True,allow_unused=True)
            self.assertIsNone(dc)  # No direct command-target shaping.
        turn,dv=torch.autograd.grad(terms['r_base_vel'].sum(),(yaw,velocity),retain_graph=True)
        live_world_error=(rotation@velocity[...,None]).squeeze(-1)[:,:2]-ref_vel[:,:2]
        physical_tracking=DT*BASE_PLANAR_VELOCITY_WEIGHT*charb(live_world_error.norm(dim=-1),.02,.20)
        expected_turn,expected_dv=torch.autograd.grad(physical_tracking.sum(),(yaw,velocity),retain_graph=True)
        self.assertGreater(float(expected_turn.abs()),0.)
        torch.testing.assert_close(turn,expected_turn)
        torch.testing.assert_close(dv,expected_dv)
        pose_yaw,pose_dp=torch.autograd.grad(terms['r_base_pose'].sum(),(yaw,xyz))
        self.assertLess(float(pose_yaw*yaw.detach()),0.)
        self.assertLess(float((pose_dp*xyz.detach()).sum()),0.)

    def test_clock_and_ceiling(self):
        cfg=Config().validate()
        self.assertEqual(PHYSICS_DT*SUBSTEPS,DT)
        self.assertEqual(cfg.max_step_reward,.382)
        from .config import load_model
        import mujoco
        self.assertEqual(load_model().opt.integrator,mujoco.mjtIntegrator.mjINT_IMPLICITFAST)
        self.assertEqual(cfg.horizon,32)
        self.assertEqual(cfg.dt,.02)
        self.assertEqual(cfg.gamma,.99)
        self.assertEqual(cfg.lam,.95)
        self.assertAlmostEqual(cfg.v_max,38.2)
        self.assertEqual(cfg.wm_frames,8)
        self.assertEqual(cfg.replay_ticks,426)
        self.assertAlmostEqual(cfg.v_max,cfg.max_step_reward/(1-cfg.gamma))
        critic=Critic(cfg)
        critic.config=replace(cfg,gamma=.9)
        self.assertAlmostEqual(critic._v_max,cfg.max_step_reward/.1)

    def test_qref_free_and_streams(self):
        actor=Actor()
        h=torch.zeros(2,10,60)
        goal=torch.randn(2,60)
        self.assertEqual(list(inspect.signature(actor.forward).parameters),['state_history','urr_goal'])
        self.assertEqual(actor.features(h,goal).shape,(2,202))
        self.assertEqual(actor(h,goal).shape,(2,21))
        self.assertEqual(actor.encoder[0].in_channels,60)
        self.assertEqual(actor.dyn_aux[0].in_features,64+60+21)
        self.assertEqual(len(Config().exploration_std),21)
        self.assertEqual(Config().exploration_std,(.0018,.0018,.0036)+(.03,)*18)
        raw=torch.zeros(2,21)
        self.assertTrue(torch.equal(actor.commands(raw),raw))

    def test_one_sided_reward_and_value_bounds(self):
        from .rewards import charb
        self.assertLess(float(charb(torch.tensor(1.35),.005,.1)),-10.)
        critic=Critic(Config())
        with torch.no_grad():
            for parameter in critic.parameters():parameter.zero_()
            critic.net[-1].bias.fill_(-210.)
        self.assertEqual(float(critic(native_state(1),torch.zeros(1,60))),-210.)

    def test_hold_damping_gradients_and_reward_ceiling(self):
        from .config import MAX_STEP_REWARD, BASE_TWIST_COMMAND_WEIGHT, BASE_TWIST_MEASURED_WEIGHT
        from .rewards import components, total
        actor=Actor(); state=torch.zeros(2,60); goal=torch.ones(2,6,10)
        p,r=actor.fk(state[:,:18])
        base_v=torch.tensor([[.1,-.2,0.],[.1,-.2,0.]],requires_grad=True)
        command=torch.zeros(2,21); command[:,:3]=torch.tensor([.1,-.1,.2]); command.requires_grad_()
        root=torch.zeros(2,3)
        rotation=torch.eye(3).expand(2,-1,-1)
        target=dict(p=p,r=r,p_local=p,r_local=r,v=torch.zeros_like(p),base_v=base_v,q_ref=state[:,:18],
                    root_p=root,root_r=rotation,ref_root_p=root,ref_root_r=rotation,ref_root_vel=torch.zeros(2,6),
                    reward_mask=goal[...,-1],is_decoupled_synthetic=torch.zeros(2),is_hold=torch.tensor([1.,0.]))
        next_state=state.clone(); next_state[:,18:36]=.1
        terms,_=components(actor.fk,state,next_state,command,command,target,goal.flatten(1))
        expected_damping=-DT*(BASE_TWIST_COMMAND_WEIGHT*command[:,:3].square().mean(-1)
                               +BASE_TWIST_MEASURED_WEIGHT*base_v.square().mean(-1))
        torch.testing.assert_close(terms['r_base_twist'],expected_damping)
        torch.testing.assert_close(terms['r_acc_hold_damp'], -DT*(.015*(next_state[:,18:36]/DT).square().mean(-1)
                                                                 +.8*target['is_hold']*next_state[:,18:36].square().mean(-1)))
        zeros=torch.zeros_like(command)
        target['base_v']=torch.zeros_like(base_v)
        perfect,_=components(actor.fk,state,state,zeros,zeros,target,goal.flatten(1))
        expected=torch.full((2,),MAX_STEP_REWARD)
        # Independent FP32 term scaling and reduction may round one ULP.
        ulp=float((torch.nextafter(expected,torch.full_like(expected,float('inf')))-expected).max())
        torch.testing.assert_close(total(perfect),expected,rtol=0,atol=ulp)
        torch.testing.assert_close(actor.base_scale,torch.tensor(BASE_COMMAND_SCALE))
        # Nonzero lag has the same direct pose penalty on hold and moving clips.
        target['ref_root_p']=torch.tensor([[.2,0.,0.],[.2,0.,0.]])
        lag,diag=components(actor.fk,state,state,command,command,target,goal.flatten(1))
        torch.testing.assert_close(lag['r_base_pose'][0],lag['r_base_pose'][1])
        torch.testing.assert_close(lag['r_base_vel'][0],lag['r_base_vel'][1])
        self.assertTrue(bool((total(lag)<MAX_STEP_REWARD).all()))
        torch.testing.assert_close(diag['upper_pos'],torch.zeros(2,2))
        target['p']=p+torch.tensor([.2,0.,0.])
        target['is_decoupled_synthetic']=torch.tensor([0.,1.])
        _,diag=components(actor.fk,state,state,command,command,target,goal.flatten(1))
        torch.testing.assert_close(diag['upper_pos'],torch.zeros(2,2))
        torch.testing.assert_close(diag['wrist_pos'],torch.full((2,2),.2))

    def test_moving_base_twist_is_smooth_ungated_and_light(self):
        from .rewards import components
        # Pin the calibrated command/measured weights independently of the scorer.
        BASE_TWIST_COMMAND_WEIGHT, BASE_TWIST_MEASURED_WEIGHT = 6., 3.
        actor=Actor(); state=torch.zeros(1,60); goal=torch.ones(1,60)
        p,r=actor.fk(state[:,:18])
        root=torch.zeros(1,3)
        ref_r=torch.tensor([[[0.,-1.,0.],[1.,0.,0.],[0.,0.,1.]]])
        ref=torch.tensor([[.21,-.12,.31]])
        target=dict(p=p,r=r,p_local=p,r_local=r,v=torch.zeros_like(p),q_ref=state[:,:18],
                    root_p=root,root_r=torch.eye(3)[None],ref_root_p=root,ref_root_r=ref_r,
                    ref_root_vel=torch.tensor([[.12,.21,.4,.5,-.6,.31]]),
                    reward_mask=torch.ones(1,6),is_decoupled_synthetic=torch.zeros(1),is_hold=torch.zeros(1))
        def score(cmd,meas):
            command=torch.cat((cmd,state[:,:18]),-1)
            target['base_v']=torch.cat((meas[:,:2],root[:,:1]),-1)
            next_state=torch.cat((state[:,:38],meas[:,2:3],state[:,39:]),-1)
            terms,_=components(actor.fk,state,next_state,command,command,target,goal)
            return terms['r_base_twist']
        torch.testing.assert_close(score(ref,ref),torch.zeros(1),rtol=0,atol=0)
        d=torch.tensor([[.1,-.2,.3]])
        for sign in (-1.,1.):
            cmd=(ref+sign*d).requires_grad_(); meas=(ref-sign*d).requires_grad_()
            result=score(cmd,meas)
            torch.testing.assert_close(result,-DT*(BASE_TWIST_COMMAND_WEIGHT+BASE_TWIST_MEASURED_WEIGHT)*d.square().mean(-1))
            gc,gm=torch.autograd.grad(result.sum(),(cmd,meas),create_graph=True)
            torch.testing.assert_close(gc,-2*DT*BASE_TWIST_COMMAND_WEIGHT/3*sign*d)
            torch.testing.assert_close(gm,2*DT*BASE_TWIST_MEASURED_WEIGHT/3*sign*d)
            self.assertTrue(bool(torch.isfinite(torch.cat((gc,gm),-1)).all()))
            cc,cm=torch.autograd.grad(gc.sum()+gm.sum(),(cmd,meas))
            torch.testing.assert_close(cc,torch.full_like(cmd,-2*DT*BASE_TWIST_COMMAND_WEIGHT/3))
            torch.testing.assert_close(cm,torch.full_like(meas,-2*DT*BASE_TWIST_MEASURED_WEIGHT/3))
            target['is_hold'].fill_(1.)
            torch.testing.assert_close(score(cmd,meas),result,rtol=0,atol=0)
            target['is_hold'].zero_()

    def test_separated_evaluation_fields(self):
        from .evaluate import evaluate,tracking_errors
        from .config import RUN_ROOT
        import tempfile,json,os
        actor=Actor()
        p=torch.zeros(1,6,3)
        identity=torch.eye(3)[None]
        rz=torch.tensor([[[0.,-1.,0.],[1.,0.,0.],[0.,0.,1.]]])
        r=identity[:,None].expand(-1,6,-1,-1)
        ref=torch.tensor([[.1,0.,0.]])
        rp=torch.zeros_like(ref)
        target=dict(p=torch.tensor([0.,-.1,0.]).expand_as(p),r=identity[:,None].expand_as(r),
                    p_local=p,r_local=r,root_p=rp,root_r=rz,ref_root_p=ref,ref_root_r=identity)
        target['r']=rz.transpose(-1,-2)[:,None].expand_as(r)
        errors=tracking_errors(p,r,target)
        for key in ('base_wrist_pos_mm','pos_mm','base_xy_mm'):
            torch.testing.assert_close(errors[key],torch.full_like(errors[key],100.))
        for key in ('base_yaw_deg','ori_deg'):
            torch.testing.assert_close(errors[key],torch.full_like(errors[key],90.))
        for key in ('upper_pos_mm','upper_ori_deg'):
            torch.testing.assert_close(errors[key],torch.zeros_like(errors[key]))
        with tempfile.TemporaryDirectory(dir=os.environ.get('R1PRO_TEST_ARTIFACT_DIR',RUN_ROOT),prefix='eval-contract-') as tmp:
            from pathlib import Path
            receipt=evaluate(actor,tmp)
            self.assertEqual(receipt,json.loads((Path(tmp)/'RESULT.json').read_text()))
        self.assertEqual(set(receipt['suites']),{'dev_full','dev_partial','hold_full','hold_partial'})
        names=('upper_pos_mm','upper_ori_deg','base_xy_mm','base_yaw_deg','base_wrist_pos_mm','pos_mm','ori_deg')
        required={f'{name}_{stat}_{unit}' for key in names for name,unit in [key.rsplit('_',1)] for stat in ('mean','p95')}
        required|={'actual_base_travel_m','ref_base_travel_m','departure_rate','slew_rms','hold_dq_rms'}
        for suite,row in receipt['suites'].items():
            self.assertTrue(required<=row.keys())
            self.assertTrue(all(np.isfinite(row[k]) and row[k]>=0 for k in required if row[k] is not None))
            self.assertEqual(row['ref_base_travel_m']==0.,suite.startswith('hold'))

    def test_safe_absolute_action_initialization(self):
        actor=Actor()
        h=torch.zeros(2,10,60)
        h[:,:,:18]=.05
        raw=actor(h,torch.zeros(2,60))
        self.assertLess(float(raw[:,3:21].abs().max()),3e-7)
        self.assertEqual(float(raw[:,:3].abs().max()),0.)
        h[:,:,42:60]=.06
        torch.testing.assert_close(actor(h,torch.zeros(2,60)),raw)
        actor.decoder[-1].bias.data.fill_(100.)
        raw=actor(h,torch.zeros(2,60))
        self.assertTrue(bool((raw[:,3:21]<=actor.fk.upper+1e-6).all()))
        self.assertTrue(bool((raw[:,3:21]>=actor.fk.lower-1e-6).all()))
        expected=raw[:,:3].tanh()*raw.new_tensor(BASE_COMMAND_SCALE)
        torch.testing.assert_close(actor.commands(raw)[:,:3],expected)

    def test_nonfinite_optimizer_is_fail_closed(self):
        from .learner import finite_step
        p=torch.nn.Parameter(torch.tensor([1.,2.]))
        optimizer=torch.optim.Adam([p],lr=1e-4)
        before=p.detach().clone()
        with self.assertRaises(FloatingPointError):
            finite_step((p*float('nan')).sum(),optimizer,[p])
        self.assertTrue(torch.equal(p.detach(),before))
        self.assertEqual(len(optimizer.state),0)

    def test_holonomic_xml_and_abi(self):
        import hashlib
        import json
        import mujoco
        from .config import ABI_PATH, ABI_SHA, BASE_Z, load_model
        from .policy import WorldModel
        self.assertEqual(hashlib.sha256(ABI_PATH.read_bytes()).hexdigest(), ABI_SHA)
        abi=json.loads(ABI_PATH.read_text())
        self.assertEqual(tuple(abi['command']['base_scale']), BASE_COMMAND_SCALE)
        self.assertEqual(abi['command']['layout'][:3], ['vx_body_m_s','vy_body_m_s','wz_rad_s'])
        model=load_model()
        self.assertEqual((model.nq,model.nv,model.nu),(NQ,NV,21))
        self.assertEqual([model.joint(i).name for i in range(1,19)],
                         [f'torso_joint{i}' for i in range(1,5)] +
                         [f'{side}_arm_joint{i}' for side in ('left','right') for i in range(1,8)])
        self.assertEqual(model.body('base_link').pos[2],BASE_Z)
        self.assertEqual(model.jnt_type[0],mujoco.mjtJoint.mjJNT_FREE)
        np.testing.assert_array_equal(model.dof_damping[:6],0.)
        np.testing.assert_array_equal(model.dof_frictionloss[:6],0.)
        np.testing.assert_array_equal(model.actuator_biasprm[18:,2],-model.actuator_gainprm[18:,0])
        self.assertFalse(model.actuator_ctrllimited.any())
        self.assertEqual(model.npair,3)
        raw=torch.randn(4,21,requires_grad=True)
        torch.testing.assert_close(WorldModel().proc(raw),Actor().commands(raw))

    def _holonomic_tracking(self, use_gpu):
        import mujoco
        from .environment import Environment
        from .evaluate import stationary_hold
        from .policy import WorldModel
        cpu=Environment(ReferenceBank(seed=871),4)
        gpu=None
        if use_gpu:
            from .warp_environment import WarpEnvironment
            gpu=WarpEnvironment(ReferenceBank(seed=871),4)
        for i,clip in enumerate(cpu.clips):
            cpu.reset(i,stationary_hold(clip))
            cpu.worlds[i].qpos[3:7]=yaw_quaternion(np.array([np.pi/2,-.7,.4,-.5][i]))
            cpu.worlds[i].qvel[:]=0
            mujoco.mj_forward(cpu.model,cpu.worlds[i])
            if gpu:
                gpu.worlds[i].qpos[:]=cpu.worlds[i].qpos
                gpu.worlds[i].qvel[:]=0
                gpu.clips[i]=cpu.clips[i]
        if gpu:
            with gpu._native_stream(): gpu._upload_resets(list(range(4)))
        command=torch.cat((torch.tensor([[.6,0,0],[0,-.5,0],[0,0,.7],[.15,-.1,.25]]),
                           torch.tensor(np.stack([d.qpos[UPPER_Q] for d in cpu.worlds]),dtype=torch.float32)),dim=-1)
        max_q=max_dq=max_track=0.
        for tick in range(200):
            if tick==100: command[:,:3]=0
            expected=command[:,:3].numpy()
            cs,_=cpu.step(command,command)
            st=cpu.full_state()
            torch.testing.assert_close(WorldModel.sensor(st),cs)
            np.testing.assert_allclose([d.ctrl[18:] for d in cpu.worlds],expected,atol=1e-6)
            if tick in (99,199):
                root_r=world_pose(st)[1]
                rates=torch.cat((WorldModel.body_velocity(st)[:,:2],st[:,NQ+5:NQ+6]),-1)
                err=float(np.abs(rates.numpy()-expected).max())
                max_track=max(max_track,err)
                self.assertLess(err,.08,(tick,rates.numpy(),expected))
            if gpu:
                gs,_=gpu.step(command.cuda(),command.cuda())
                torch.testing.assert_close(WorldModel.sensor(gpu.full_state()),gs)
                diff=(gpu.full_state().cpu()-st).abs()
                max_q=max(max_q,float(diff[:,:3].max()))
                max_dq=max(max_dq,float(diff[:,WM_QVEL].max()))
        self.assertLess(max_q,.07)
        self.assertLess(max_dq,.25)
        print(f'holonomic_gpu={use_gpu} max_q_diff={max_q:.9g} max_dq_diff={max_dq:.9g} max_tracking_error={max_track:.9g}')

    def test_open_loop_holonomic_actuation(self):
        self._holonomic_tracking(False)

    @unittest.skipUnless(torch.cuda.is_available(),'CUDA parity test')
    def test_holonomic_cpu_gpu_parity(self):
        self._holonomic_tracking(True)

    def test_main_gradient_decomposition(self):
        encoder=torch.nn.Linear(3,4)
        x=torch.randn(7,3);z=encoder(x)
        main=(z.sin().square()).mean();aux=.01*z.square().mean()
        direct=torch.autograd.grad(main,list(encoder.parameters()),retain_graph=True)
        extra=torch.autograd.grad(aux,list(encoder.parameters()),retain_graph=True)
        (main+aux).backward()
        for p,m,a in zip(encoder.parameters(),direct,extra):
            torch.testing.assert_close(p.grad-a,m,atol=1e-7,rtol=1e-6)

    def test_empirical_moments_and_read_only_forward(self):
        from .policy import EmpiricalNormalizer
        normalizer=EmpiricalNormalizer(3)
        a=torch.randn(7,3);b=torch.randn(11,3)+2
        normalizer.update(a);normalizer.update(b)
        complete=torch.cat((a,b))
        torch.testing.assert_close(normalizer.mean,complete.mean(0))
        torch.testing.assert_close(normalizer.std,complete.std(0,unbiased=False))
        count=normalizer.count.clone()
        normalizer.eval();normalizer(torch.randn(4,10,3));normalizer.update(torch.randn(4,3))
        self.assertTrue(torch.equal(normalizer.count,count))

    def test_raw_action_memory_real_and_imagined(self):
        from .environment import Environment
        from .policy import WorldModel
        env=Environment(ReferenceBank(seed=901),1)
        actor=Actor()
        state=env.history[:,-1]
        raw=torch.cat((torch.tensor([[.4,-.3,.2]]),state[:,:18]+.03),-1)
        command=actor.commands(raw)
        self.assertFalse(torch.equal(raw,command))
        _,target=env.targets()
        model=WorldModel()
        torch.testing.assert_close(model.sensor(target['wm_state']),state)
        predicted=model(target['wm_state'],raw)
        self.assertTrue(torch.equal(predicted[:,WM_PREVIOUS],raw))
        self.assertEqual(predicted.shape,(1,WM_STATE_DIM))
        self.assertTrue(torch.equal(model.sensor(predicted)[:,39:],raw))
        actual,_=env.step(raw,command)
        self.assertTrue(torch.equal(actual[:,39:],raw))

    def test_goal_reanchors_with_native_base_pose(self):
        import mujoco
        from .environment import Environment
        env=Environment(ReferenceBank(seed=88),1)
        d=env.worlds[0]
        _,old=env.targets()
        world=(old['root_r'][:,None]@old['p'].unsqueeze(-1)).squeeze(-1)+old['root_p'][:,None]
        d.qpos[:3]+=np.array([.2,-.1,0.])
        d.qpos[3:7]=[.9238795325,.3826834324,0.,0.]
        mujoco.mj_forward(env.model,d)
        _,new=env.targets()
        recovered=(new['root_r'][:,None]@new['p'].unsqueeze(-1)).squeeze(-1)+new['root_p'][:,None]
        torch.testing.assert_close(world,recovered,atol=1e-6,rtol=1e-6)
        self.assertFalse(torch.equal(old['p'],new['p']))
        for key in ('p_local','r_local','ref_root_p','ref_root_r','ref_root_vel'):
            torch.testing.assert_close(old[key],new[key],rtol=0,atol=0)
        arrays=env.clips[0].arrays
        t=env.ticks[0]
        np.testing.assert_allclose(new['p_local'][0],(arrays['p'][t]-arrays['root'][t])@arrays['root_r'][t])
        np.testing.assert_allclose(new['r_local'][0],arrays['root_r'][t].T@arrays['r'][t])

    def test_unreachable_reset_retries_without_crash(self):
        from .environment import Environment
        from .data import Clip
        bank=ReferenceBank(seed=91);env=Environment(bank,1)
        clip=bank.sample()
        arrays={k:v.copy() for k,v in clip.arrays.items()}
        arrays['p'][:,1:3]+=10.
        bad=Clip('unreachable-test','train',arrays)
        env.reset(0,bad)
        self.assertGreater(env.rsi_retry_count,0)
        self.assertTrue(env.reset_receipts[0]['passed'])
        self.assertNotEqual(env.clips[0].episode_id,'unreachable-test')
        self.assertEqual(float(arrays['p'][0,1,0]),float(bad.arrays['p'][0,1,0]))

    def test_analytic_fk(self):
        self.assertLess(fk_check(Actor())['max_pose_absolute_error'],1e-6)

    def test_fixed_18_joint_normalization(self):
        result=mask_check(Actor())
        self.assertAlmostEqual(result['full_partial_gradient_ratio'],.2,places=6)
        self.assertEqual(result['decoupled_reward'],0.)
        self.assertEqual(result['decoupled_gradient_max'],0.)

    @unittest.skipUnless(torch.cuda.is_available(),'CUDA parity test')
    def test_cuda_batched_targets_controls_and_replay(self):
        from .environment import Environment
        from .warp_environment import WarpEnvironment
        from .replay import CUDAReplay
        cpu=Environment(ReferenceBank(seed=871),2)
        gpu=WarpEnvironment(ReferenceBank(seed=871),2)
        for i,clip in enumerate(cpu.clips):
            gpu.reset(i,clip,i)
            cpu.reset(i,clip,i)
        cg,ct=cpu.targets(); gg,gt=gpu.targets()
        torch.testing.assert_close(gg.cpu(),cg,atol=2e-6,rtol=2e-6)
        for key in ct:
            torch.testing.assert_close(gt[key].cpu(),ct[key],atol=2e-6,rtol=2e-6)
        pre=gpu.qpos.clone()
        raw=torch.zeros((2,21),device='cuda'); cmd=raw.clone()
        cmd[:,:3]=torch.tensor([[.2,-.1,.05],[-.2,.1,-.1]],device='cuda')
        cpu.step(raw.cpu(),cmd.cpu())
        cpu_controls=np.stack([d.ctrl[18:] for d in cpu.worlds])
        initial=gpu.gpu_episode.clone()
        _,_=gpu.step(raw,cmd)
        torch.testing.assert_close(gpu.ctrl[:,18:].cpu(),torch.tensor(cpu_controls,dtype=torch.float32),atol=2e-5,rtol=2e-5)
        self.assertTrue(torch.equal(gpu.gpu_ticks.cpu(),torch.tensor([1,2])))
        self.assertFalse(torch.equal(pre,gpu.qpos))
        torch.testing.assert_close(gpu.ctrl[:,:18],cmd[:,3:21])
        from .policy import WorldModel
        replay_model=WorldModel().cuda()
        self.assertEqual(replay_model.representation(gpu.full_state()).shape,(2,WM_REP_DIM))
        proc=replay_model.proc(raw)
        self.assertEqual(proc.shape,(2,21))
        torch.testing.assert_close(proc[:,3:21],raw[:,3:21])
        preserved=gpu.qpos[0].clone()
        gpu.reset_done(torch.tensor([False,True],device='cuda'))
        torch.testing.assert_close(gpu.qpos[0],preserved,atol=0,rtol=0)
        self.assertTrue(torch.equal(gpu.gpu_episode-initial,torch.tensor([0,1],device='cuda')))
        self.assertTrue(torch.equal(gpu.gpu_ticks.cpu(),torch.tensor([1,0])))
        replay=CUDAReplay(2,6,21,'cuda:0')
        for t in range(9):
            x=torch.full((2,1),float(t),device='cuda'); done=torch.tensor([t in (2,6),False],device='cuda')
            ep=torch.tensor([(t>2)+(t>6),0],device='cuda')
            replay.append(x,x,{'wm_state':x,'p_local':x},x,x,x,done,ep,x)
        starts,slots=replay.candidates(3)
        self.assertEqual(starts.cpu().tolist(),[[0,0],[0,1],[1,0],[1,1],[1,2],[1,3]])
        b=replay.sample(3,32,mode='actor')
        self.assertEqual(b['history'].shape,(32,1,1))
        self.assertEqual(b['target']['p_local'].shape,(32,3,1))
        self.assertTrue(torch.all(b['target']['p_local'].diff(dim=1)==1))

    def test_dropout_never_erases_wrist_or_reward(self):
        g=torch.randn(5,6,10)
        g[...,-1]=1
        reward=g[...,-1].clone()
        dropped=modality_dropout(g.flatten(1),probability=1.).reshape(5,6,10)
        self.assertTrue(torch.equal(dropped[:,1:3],g[:,1:3]))
        self.assertEqual(float(dropped[:,[0,3,4,5]].abs().max()),0.)
        self.assertTrue(torch.equal(reward,g[...,-1]))

    def test_exact_85_10_5_mixture_and_holds(self):
        bank=ReferenceBank(seed=712)
        clips=[bank.sample() for _ in range(20)]
        self.assertEqual(bank.samples,{'wbt':17,'smooth_hold':2,'decoupled':1})
        self.assertEqual(len(bank.rows),10324)
        for clip in clips:
            self.assertEqual(clip.split,'train')
            self.assertEqual(len(clip),427)
            self.assertTrue(all(a.dtype==np.float32 for a in clip.arrays.values()))
            if clip.kind=='smooth_hold':
                hold=clip.arrays['is_hold']>0
                self.assertGreaterEqual(hold.sum()*DT,1.)
                self.assertLessEqual(hold.sum()*DT,2.)
                self.assertEqual(float(abs(clip.arrays['dq_ref'][hold]).max()),0.)
                self.assertLess(float(np.abs(np.diff(clip.arrays['q_ref'][hold],axis=0)).max()),1e-7)

    def test_smooth_hold_c2_joins(self):
        from .data import smooth_hold_clock
        from scipy.interpolate import CubicSpline
        t=np.arange(101)*.01
        q=np.stack((np.sin(t),t**3),axis=-1)
        s=CubicSpline(t,q)
        source,rate,acc,hold=smooth_hold_clock(np.array([.3,.3+1.]),.3)
        np.testing.assert_allclose(source,[.3,.8],atol=1e-14)
        np.testing.assert_allclose(rate,[1.,0.],atol=1e-14)
        np.testing.assert_allclose(acc,[0.,0.],atol=1e-14)
        a=s(source,2)*rate[:,None]**2+s(source,1)*acc[:,None]
        np.testing.assert_allclose(a[0],s(.3,2),atol=1e-10)
        np.testing.assert_array_equal(a[1],np.zeros(2))

    def test_native_rsi_wrist_alignment(self):
        from .environment import Environment
        from .kinematics import rotation_angle
        bank=ReferenceBank(seed=42)
        env=Environment(bank,1)
        fk=Actor().fk
        for index in range(64):
            clip=bank.load(index,start=10)
            env.reset(0,clip,start_frame=17 if index%2 else 0)
            goal,target=env.targets()
            p,r=fk(env.history[:,-1,:18])
            pos=torch.linalg.vector_norm(p[:,1:3]-target['p'][:,1:3],dim=-1)*1000
            ori=rotation_angle(r[:,1:3].transpose(-1,-2)@target['r'][:,1:3])*180/torch.pi
            self.assertLess(float(pos.max()),5.,(index,env.reset_receipts[0]))
            self.assertLess(float(ori.max()),1.,(index,env.reset_receipts[0]))
            np.testing.assert_allclose(env.worlds[0].qvel,clip.arrays['native_qvel'][env.ticks[0]],atol=1e-7)
            self.assertTrue(torch.equal(env.history[:,0],env.history[:,-1]))

    def test_body_omega_base_abi(self):
        import mujoco
        from .environment import Environment
        env=Environment(ReferenceBank(),1)
        d=env.worlds[0]
        d.qvel[:3]=[.12,.23,-.34]
        # Articulated chest motion must not contaminate base IMU channels.
        d.qvel[3:7]=[.3,.4,.5,.6]
        mujoco.mj_forward(env.model,d)
        state=env.sensor(0)
        np.testing.assert_allclose(state[36:39],[.3,.4,.5],atol=1e-7)
        np.testing.assert_array_equal(state[39:],np.zeros(21))
        self.assertEqual(state.shape,(60,))

    def test_wrist_residual_order_and_masks(self):
        from .kinematics import rot6d
        fk=Actor().fk
        q=torch.zeros(2,18)
        p,r=fk(q)
        g=torch.cat((p,rot6d(r),torch.ones(2,6,1)),dim=-1)
        g[:,1,:3]+=torch.tensor([.01,.02,.03])
        g[:,2,:3]+=torch.tensor([.04,.05,.06])
        e=fk.wrist_residual(q,g.flatten(1))
        torch.testing.assert_close(e[:,:3],torch.tensor([[.01,.02,.03]]).expand(2,-1))
        torch.testing.assert_close(e[:,9:12],torch.tensor([[.04,.05,.06]]).expand(2,-1))
        g[:,1:3]=0
        self.assertEqual(float(fk.wrist_residual(q,g.flatten(1)).abs().max()),0.)

    def test_c2_reference(self):
        from .verify_reference import verify
        receipt=verify(64)
        self.assertTrue(receipt['passed'],receipt['gates'])

    def test_replay_ring_wrap_and_sampling_parity(self):
        from collections import deque
        capacity=17;seed=71
        replay=Replay(3,capacity,seed);rng=np.random.default_rng(seed)
        reference=[deque(maxlen=capacity) for _ in range(3)]
        for t in range(43):
            h=torch.randn(3,10,60);g=torch.randn(3,60);a=torch.randn(3,21);s=torch.randn(3,60)
            done=torch.tensor([(t+i*3)%11==10 for i in range(3)])
            episodes=np.array([(t+i*3)//11 for i in range(3)])
            target={'q_ref':torch.randn(3,18)}
            replay.append(h,g,target,a,a,s,done,episodes)
            for i in range(3):
                reference[i].append(dict(history=h[i].clone(),goal=g[i].clone(),done=bool(done[i]),episode=int(episodes[i]),q_ref=target['q_ref'][i].clone()))
            if t%7:
                continue
            for frames in (1,6,8):
                choices=[]
                for i,lane in enumerate(reference):
                    rows=list(lane)
                    for start in range(len(rows)-frames+1):
                        w=rows[start:start+frames]
                        if w[0]['episode']==w[-1]['episode'] and not any(x['done'] for x in w[:-1]):choices.append((i,start))
                self.assertEqual(replay.candidates(frames),choices)
                if not choices:
                    continue
                selected=[choices[int(k)] for k in rng.integers(len(choices),size=5)]
                windows=[list(reference[i])[j:j+frames] for i,j in selected]
                actual=replay.sample(frames,5)
                for key in ('history','goal'):
                    expected=torch.stack([torch.stack([row[key] for row in w]) for w in windows])
                    self.assertTrue(torch.equal(actual[key],expected))
                expected=torch.stack([torch.stack([row['q_ref'] for row in w]) for w in windows])
                self.assertTrue(torch.equal(actual['target']['q_ref'],expected))

    def test_no_automatic_export_or_render(self):
        import ast
        from .checkpoint import save_checkpoint
        from .evaluate import evaluate
        from .train import run
        self.assertFalse(inspect.signature(save_checkpoint).parameters['export'].default)
        self.assertEqual(inspect.signature(evaluate).parameters['video_frames'].default,0)
        for node in ast.walk(ast.parse(inspect.getsource(run))):
            if isinstance(node,ast.Call) and isinstance(node.func,ast.Name):
                kwargs={k.arg:k.value for k in node.keywords}
                if node.func.id=='save_checkpoint':
                    self.assertIsInstance(kwargs['export'],ast.Constant)
                    self.assertIs(kwargs['export'].value,False)
                elif node.func.id=='evaluate':
                    self.assertIsInstance(kwargs['video_frames'],ast.Constant)
                    self.assertEqual(kwargs['video_frames'].value,0)

    def test_world_model_root_nullspace_supervised(self):
        from .policy import WorldModel
        wm=WorldModel()
        state=native_state(2)
        current=state[:,None].expand(-1,8,-1).clone()
        bias=torch.tensor(.03,requires_grad=True)
        def biased(state,action):
            return torch.cat((state[:,:2]+bias,state[:,2:]),-1)
        wm.forward=biased
        loss,de,se=wm.rollout_loss(current,torch.zeros(2,8,21),current)
        self.assertEqual(float(de.detach()),0.)
        self.assertEqual(float(se.detach()),0.)
        self.assertGreater(float(loss.detach()),0.)
        self.assertGreater(float(torch.autograd.grad(loss,bias)[0].abs()),0.)

    def test_world_model_velocity_loss_remains_optimized(self):
        from .policy import WorldModel
        wm=WorldModel()
        state=native_state(2)
        current=state[:,None].expand(-1,8,-1).clone()
        bias=torch.tensor(.03,requires_grad=True)
        def biased(state,action):
            return torch.cat((state[:,:NQ+6],state[:,NQ+6:NQ+NV]+bias,state[:,WM_PREVIOUS]),-1)
        wm.forward=biased
        loss,de,se=wm.rollout_loss(current,torch.zeros(2,8,21),current)
        torch.testing.assert_close(loss,.5*(de+se))
        self.assertGreater(float(torch.autograd.grad(loss,bias)[0].abs()),0.)

    def test_critic_normalization_real_only(self):
        from .train import build
        learner=build('cpu',2,2)
        normalizer=learner.critic.obs_normalizer
        self.assertEqual(int(normalizer.count),0)
        learner.collect(3)
        self.assertEqual(int(normalizer.count),6)
        goal,target=learner.env.targets()
        before={k:v.clone() for k,v in normalizer.state_dict().items()}
        value=learner.critic(target['wm_state'],goal)
        value.sum().backward()
        seen=[]
        hook=learner.critic.net.register_forward_pre_hook(lambda module,args:seen.append(args[0].detach()))
        dropped=goal.clone().reshape(-1,6,10)
        dropped[:,5]=0
        learner.critic(target['wm_state'],dropped.flatten(1))
        hook.remove()
        normalized_goal=seen[0][...,WM_REP_DIM:].reshape(-1,6,10)
        torch.testing.assert_close(normalized_goal[...,-1],dropped[...,-1])
        self.assertEqual(float(normalized_goal[:,5].abs().max()),0.)
        for k,v in normalizer.state_dict().items():
            self.assertTrue(torch.equal(v,before[k]))
        self.assertTrue(torch.isfinite(value).all())
        self.assertEqual(normalizer.mean.numel(),WM_REP_DIM+60)

    def test_replay_rejects_cross_episode_windows(self):
        replay=Replay(1)
        h=torch.zeros(1,10,60);g=torch.zeros(1,60);a=torch.zeros(1,21);s=torch.zeros(1,60)
        for tick in range(12):
            replay.append(h,g,{'q_ref':torch.zeros(1,18)},a,a,s,torch.tensor([tick==5]),np.array([tick//6]))
        self.assertEqual(replay.candidates(8),[])
        with self.assertRaises(RuntimeError):replay.sample(8,1)
        self.assertEqual(len(replay.candidates(6)),2)


@pytest.fixture
def pose_inputs():
    from .data import goal_features
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(47)
        history = .10*torch.randn(2, 10, 60)
        p = .2*torch.randn(2, 6, 3)
        r = yaw_rotation(torch.randn(2, 6))
        return history, goal_features(p, r, torch.ones(2,6))


def wrists_only(goal):
    from .data import observation_mask
    visible = observation_mask(torch.ones_like(goal[..., 9::10]),
                               torch.ones_like(goal[..., 9], dtype=torch.bool))
    sites = goal.unflatten(-1, (6,10))
    return torch.where(visible[..., None].bool(), sites, 0.).flatten(-2)


def test_pose_actor_explicit_stream_layout_and_hidden_values(pose_inputs):
    from .policy import ActionDecoder, POSE_ACTION_FEATURE_DIM
    from .kinematics import rot6d
    actor = Actor(pose_head=True)
    assert isinstance(actor.decoder, ActionDecoder)
    history, full = pose_inputs
    p,r = actor.fk(history[:, -1, :18])
    measured = torch.cat((p, rot6d(r)), -1).flatten(-2)
    h = actor.encode_history(history)
    for goal in [full, wrists_only(full)]:
        seen = []
        handle = actor.decoder.register_forward_pre_hook(lambda _, args: seen.append(args[0]))
        raw = actor(history, goal)
        handle.remove()
        assert raw.shape == (2,21) and torch.isfinite(raw).all()
        torch.testing.assert_close(raw, torch.zeros_like(raw), atol=2e-7, rtol=0)
        features, = seen
        assert features.shape == (2,POSE_ACTION_FEATURE_DIM)
        obs, hist, completed, err, wrist, z = features.split((60,64,54,54,18,64), -1)
        sites = goal.unflatten(-1, (6,10))
        valid = sites[...,9:10].bool()
        prediction = actor.pose_decoder(actor.pose_encoder(h, goal))
        assert prediction.shape == (2,54)
        expected = torch.where(valid, sites[..., :9], prediction.unflatten(-1, (6,9))).flatten(-2)
        torch.testing.assert_close(obs, actor.obs_normalizer(history[:, -1]))
        torch.testing.assert_close(hist, h)
        torch.testing.assert_close(completed, expected)
        torch.testing.assert_close(err, expected-measured)
        torch.testing.assert_close(wrist, actor.fk.wrist_residual(history[:, -1, :18], goal))
        torch.testing.assert_close(z, actor.pose_encoder(h, goal))
        poisoned = torch.cat((torch.where(valid, sites[..., :9], float('nan')), sites[..., 9:]), -1)
        torch.testing.assert_close(features, actor.features(history, poisoned.flatten(-2)), atol=0, rtol=0)


def test_pose_gradient_paths(pose_inputs):
    history, full = pose_inputs
    history.requires_grad_()
    partial = wrists_only(full).requires_grad_()
    actor = Actor(pose_head=True)
    # A zero-initialized action head would make any stop-grad check vacuous.
    with torch.no_grad():
        actor.decoder[-1].weight.normal_(std=.05)
    enc = tuple(actor.pose_encoder.parameters())
    dec = tuple(actor.pose_decoder.parameters())
    rl = actor(history, partial).square().sum()
    grads = torch.autograd.grad(rl, (*enc, *dec, history, partial, actor.decoder[-1].weight), allow_unused=True)
    assert all(g is None for g in grads[:-3])
    assert all(torch.isfinite(g).all() and g.norm()>0 for g in grads[-3:])
    action = actor(history, partial)
    actor.pose_z_rl_grad_scale = 1.
    full_scale = torch.autograd.grad(actor(history, partial).square().sum(), (*enc, *dec), allow_unused=True)
    actor.pose_z_rl_grad_scale = .25
    quarter_scale = torch.autograd.grad(actor(history, partial).square().sum(), (*enc, *dec), allow_unused=True)
    torch.testing.assert_close(action, actor(history, partial), atol=0, rtol=0)
    for original, scaled in zip(full_scale[:len(enc)], quarter_scale[:len(enc)]):
        assert original.norm()>0
        torch.testing.assert_close(scaled, .25*original)
    assert all(g is None for g in full_scale[len(enc):]+quarter_scale[len(enc):])
    lf, lp, align = actor.pose_supervision(actor.encode_history(history), full)
    assert align == 0
    gradients = torch.autograd.grad(lf+lp, enc+dec+(history, actor.decoder[-1].weight), allow_unused=True)
    assert all(torch.isfinite(g).all() and g.norm()>0 for g in gradients[:-1])
    assert gradients[-1] is None


def test_pose_supervision_masks_and_alignment(pose_inputs):
    from .policy import latent_alignment, pose_mse
    history, full = pose_inputs
    actor = Actor(pose_head=True)
    h = actor.encode_history(history)
    label = full.clone().unflatten(-1, (6,10))
    label[1,2:,9] = 0  # synthetic: incomplete labels, excluded from alignment
    label[1,2:,:9] = float('nan')
    label = label.flatten(-2)
    lf, lp, alignment = actor.pose_supervision(h, label, align_weight=.5)
    assert torch.isfinite(lf) and torch.isfinite(lp) and alignment > 0
    partial = wrists_only(label)
    expected = (actor.pose_encoder(h, partial)[0]-actor.pose_encoder(h,label)[0]).square().mean()
    torch.testing.assert_close(alignment, expected)
    invalid = torch.zeros(2,60)
    assert all(x == 0 for x in actor.pose_supervision(h, invalid, align_weight=1.))
    zf = torch.randn(2,64,requires_grad=True)
    zp = torch.randn_like(zf,requires_grad=True)
    gp, gf = torch.autograd.grad(latent_alignment(zp, zf, torch.tensor([True,False])), (zp,zf), allow_unused=True)
    assert gf is None and gp[0].norm()>0 and gp[1].count_nonzero()==0
    prediction = torch.ones(2,54,requires_grad=True)
    valid = torch.zeros(2,6,dtype=torch.bool)
    valid[0,1] = True
    labels = torch.full((2,6,9), float('nan'))
    labels[0,1] = 0
    loss = pose_mse(prediction, labels, valid)
    assert loss == 1
    gp, = torch.autograd.grad(loss, (prediction,))
    assert torch.isfinite(gp).all() and gp.count_nonzero()==9


@pytest.mark.parametrize('kwargs', [dict(pose_critic=True), dict(pose_latent_align_weight=.3),
    dict(pose_head=True,pose_loss_weight=float('nan')), dict(pose_head=True,pose_z_rl_grad_scale=1.1),
    dict(pose_head=True,pose_latent_align_weight=-1)])
def test_pose_configuration_rejects_invalid_flags(kwargs):
    with pytest.raises(ValueError):
        PoseConfig(**kwargs).validate()


@pytest.mark.parametrize('pose_head', [False,True])
def test_pose_checkpoint_actor_and_compact_export(pose_head, tmp_path, pose_inputs):
    from dataclasses import asdict
    from .checkpoint import actor_from_checkpoint, export_onnx
    from .config import ABI_ID, ABI_SHA
    cfg = PoseConfig(pose_head=True) if pose_head else Config()
    with torch.random.fork_rng(devices=[]), torch.no_grad():
        torch.manual_seed(123)
        actor = Actor(**cfg.actor_options()).eval()
        actor.decoder[-1].weight.normal_(std=.02)
    config = asdict(cfg)
    if not pose_head:
        assert 'pose_head' not in config
    payload = dict(abi_id=ABI_ID, abi_sha256=ABI_SHA, config=config, actor=actor.state_dict())
    path = tmp_path/'compact.pt'
    torch.save(payload, path)
    rebuilt = actor_from_checkpoint(torch.load(path, weights_only=True))
    assert rebuilt.pose_head == pose_head
    assert rebuilt.decoder[0].in_features == (314 if pose_head else 202)
    history, full = pose_inputs
    goal = torch.stack((full[0], wrists_only(full)[1]))
    torch.testing.assert_close(rebuilt(history, goal), actor(history, goal), atol=0, rtol=0)
    if pose_head:
        exported = export_onnx(rebuilt, tmp_path/'actor.onnx', history, goal)
        assert exported['max_action_diff'] < 1e-6


def test_pose_actor_fullgraph(pose_inputs):
    actor = Actor(pose_head=True)
    with torch.no_grad():
        actor.decoder[-1].weight.normal_(std=.05)
    history, goal = pose_inputs
    goal = wrists_only(goal)
    compiled = torch.compile(actor, backend='eager', fullgraph=True)
    torch.testing.assert_close(compiled(history, goal), actor(history, goal))
    compiled(history, goal).square().sum().backward()
    assert actor.decoder[-1].weight.grad.norm()>0
    assert all(p.grad is None for p in actor.pose_encoder.parameters())


@pytest.mark.parametrize('pose_critic,align_weight', [(False,0.), (True,.1)])
def test_pose_cotrain_learner_update(pose_critic, align_weight, tmp_path):
    from .data import ReferenceBank
    from .environment import Environment
    from .learner import Learner
    cfg = PoseConfig(num_envs=2, batch_size=2, wm_batches=1, critic_epochs=1, critic_minibatches=1,
                 pose_head=True, pose_critic=pose_critic, pose_latent_align_weight=align_weight)
    learner = Learner(Environment(ReferenceBank(seed=cfg.seed),2), cfg)
    learner.collect(48)
    modules = (learner.actor.pose_encoder, learner.actor.pose_decoder, learner.actor.decoder)
    weights = [list(m.parameters())[-2] for m in modules]
    before = [w.detach().clone() for w in weights]
    row = learner.update()
    assert row['optimizer_updates'] == dict(actor=1, critic=1, wm=1)
    assert row['pose_loss'] == pytest.approx(.5*(row['pose_loss_full']+row['pose_loss_partial']))
    assert all(np.isfinite(row[key]) and row[key]>0 for key in ('pose_loss_full','pose_loss_partial'))
    assert (row['pose_latent_align_loss'] > 0) == bool(align_weight)
    assert all(not torch.equal(w, initial) for w,initial in zip(weights,before))
    assert int(learner.critic.obs_normalizer.count)==96
    if pose_critic:
        from .checkpoint import save_checkpoint
        receipt = save_checkpoint(learner, tmp_path)
        assert receipt['actor_state_exact'] and receipt['max_action_diff'] == 0
        full = torch.load(receipt['full'], map_location='cpu', weights_only=False, mmap=True)
        assert full['config']['pose_critic'] and full['config']['pose_latent_align_weight'] == align_weight
        torch.testing.assert_close(full['actor_opt'], learner.actor_opt.state_dict())


@pytest.mark.skipif(not torch.cuda.is_available(), reason='requires CUDA Graph capture')
@pytest.mark.parametrize('pose_critic,align_weight,rl_scale', [(False,0.,0.), (True,.1,.25)])
def test_pose_learner_cuda_graph(pose_critic, align_weight, rl_scale):
    from .data import ReferenceBank
    from .learner import Learner
    from .warp_environment import WarpEnvironment

    cfg = PoseConfig(num_envs=2, batch_size=2, wm_batches=1, critic_epochs=1, critic_minibatches=1,
                     pose_head=True, pose_critic=pose_critic, pose_latent_align_weight=align_weight,
                     pose_z_rl_grad_scale=rl_scale)
    learner = Learner(WarpEnvironment(ReferenceBank(seed=cfg.seed), 2, 'cuda:0'), cfg)
    learner.collect(48)
    # Exercise eager warmup, capture, and replay on a newly sampled batch.
    steps = learner.actor_grad_runner._warmup + 2
    for step in range(1, steps+1):
        row = learner.update()
        counts = row['optimizer_updates']
        assert isinstance(counts, dict) and counts['actor'] == step
        assert all(np.isfinite(row[k]) for k in ('actor_loss', 'actor_grad_norm', 'pose_loss', 'critic_loss'))
        assert (row['pose_latent_align_loss'] > 0) == bool(align_weight)
    assert learner.actor_grad_runner._graph is not None


if __name__=='__main__':
    unittest.main()
