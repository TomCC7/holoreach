"""Independent native MuJoCo worlds; GPU learning does not imply GPU physics."""
import numpy as np
import torch
import mujoco
from .config import DT,SUBSTEPS,load_model,ACTION_DIM,SENSOR_DIM,UPPER_Q,UPPER_DQ,UPPER_JOINTS,BASE_ACTION,UPPER_ACTION,controller_spec
from .base_execution import BaseExecution
from .upper_execution import UpperExecution, scale_servo, substep_target
from .data import goal_features, observation_mask
from .planar import body_linear, episode_end, world_pose
from .config import PARTIAL_NUM, PARTIAL_DEN


SATURATION_KEYS = ('base_x_force_fraction', 'base_y_force_fraction', 'base_yaw_torque_fraction',
                   'upper_torque_fraction', 'upper_shaper_velocity_fraction',
                   'upper_shaper_accel_fraction', 'upper_shaper_jerk_fraction')


def execution_saturation(force, force_range, upper=None, previous_acceleration=None):
    # Native actuator_force after the last physics substep, before any reset;
    # model order is upper(18), body X/Y/yaw, not policy order.
    hit = (force <= force_range[:, 0] * .99999) | (force >= force_range[:, 1] * .99999)
    base = hit[:, 18:].float().mean(0)
    torque = hit[:, :18].float().mean().reshape(1)
    shaped = base.new_zeros(3)
    if upper is not None and upper.shaper:
        _, _, v, a = upper.context.split((3, 18, 18, 18), -1)
        rates = torch.stack((v, a, (a-previous_acceleration)/DT))
        shaped = (rates.abs() >= .999 * upper.bound[:, None]).float().mean((1, 2))
    return torch.cat((base, torque, shaped))


def summarize_saturation(samples):
    return dict(zip(SATURATION_KEYS, torch.stack(samples).mean(0).tolist())) if samples else {}


def upper_gravity_feedforward(model, data):
    # Joint-only gravity feedforward inside force limits, never a root wrench.
    mujoco.mj_forward(model, data)
    bodies=model.jnt_bodyid[UPPER_JOINTS]
    force=model.body_subtreemass[bodies,None]*model.opt.gravity
    moment=np.cross(data.subtree_com[bodies]-data.xanchor[UPPER_JOINTS],force)
    model.actuator_biasprm[:18,0]=-(data.xaxis[UPPER_JOINTS]*moment).sum(-1)


class Environment:
    def __init__(self,bank,num_envs=4,device='cpu',*,partial_coverage=False,base_dr=False,upper_shaper=False,upper_dr=False,seed=20261116):
        self.bank=bank
        self.model=load_model()
        self.worlds=[mujoco.MjData(self.model) for _ in range(num_envs)]
        self.spec=controller_spec()
        self.force_range=torch.as_tensor(self.model.actuator_forcerange.copy(),device=device,dtype=torch.float32)
        self.device=device
        self.clips=[None]*num_envs
        self.partial_coverage=partial_coverage
        self.partial=np.zeros(num_envs,dtype=bool)
        self.coverage_slot=0
        self.ticks=np.zeros(num_envs,dtype=np.int64)
        self.episode=np.zeros(num_envs,dtype=np.int64)
        self.previous=np.zeros((num_envs,ACTION_DIM),dtype=np.float32)
        self.commands=np.zeros_like(self.previous)
        self.history=torch.zeros(num_envs,10,SENSOR_DIM,device=device)
        self.base_body=int(self.model.jnt_bodyid[0])
        self.reset_receipts=[None]*num_envs
        self.rsi_retry_count=0
        self.rsi_fallback_count=0
        self.base_dr=BaseExecution(num_envs,device,seed) if base_dr else None
        self.upper = (UpperExecution(num_envs, device, seed, upper_dr, shaper=upper_shaper)
                      if upper_shaper or upper_dr else None)
        self.nominal_upper_gain = self.model.actuator_gainprm[:18,0].copy()
        self.nominal_upper_bias = self.model.actuator_biasprm[:18,1:3].copy()
        for i in range(num_envs):
            self.reset(i)

    def reset(self,i,clip=None,start_frame=0):
        self._reset_world(i,clip,start_frame)
        if self.base_dr is not None:
            self.base_dr.reset(self.base_dr.lanes[i:i+1])
        if self.upper is not None:
            self.upper.reset(self.upper.lanes[i:i+1], torch.as_tensor(
                self.worlds[i].qpos[UPPER_Q], device=self.device, dtype=torch.float32))

    def _reset_world(self,i,clip=None,start_frame=0):
        from .rsi import align_wrists
        d=self.worlds[i]
        best=None
        for attempt in range(8):
            if clip is None:
                clip=self.bank.sample()
            mujoco.mj_resetData(self.model,d)
            d.qpos[:]=clip.arrays['native_qpos'][start_frame]
            d.qvel[:]=clip.arrays['native_qvel'][start_frame]
            receipt=align_wrists(self.model,d,self.spec,clip,start_frame)
            score=receipt['aligned_pos_max_mm']/5+receipt['aligned_ori_max_deg']
            if best is None or score<best[0]:
                best=(score,clip,start_frame,d.qpos.copy(),d.qvel.copy(),receipt)
            if receipt['passed']:
                break
            self.rsi_retry_count+=1
            clip=None
            start_frame=0
        else:
            assert best is not None
            _,clip,start_frame,qpos,qvel,receipt=best
            d.qpos[:]=qpos;d.qvel[:]=qvel
            self.rsi_fallback_count+=1
        receipt=dict(receipt,attempts=attempt+1,fallback=not receipt['passed'],
                     episode_id=clip.episode_id,start_frame=start_frame)
        self.reset_receipts[i]=receipt
        self.previous[i]=0
        self.commands[i]=0
        self.clips[i]=clip
        self.assign_coverage(i)
        self.ticks[i]=start_frame
        self.episode[i]+=1
        mujoco.mj_forward(self.model,d)
        s=self.sensor(i)
        self.history[i]=torch.tensor(s,device=self.device)[None,:].expand(10,-1)

    def assign_coverage(self,i):
        # Cycle over successful linked episode admissions, not RSI attempts.
        # Both legacy and curriculum large jumps have linked wrists and take
        # ordinary Full/Partial slots; only decoupled synthetic clips are Full-only.
        ordinary=not self.clips[i].arrays['is_decoupled_synthetic'][0]
        self.partial[i]=self.partial_coverage and ordinary and self.coverage_slot >= PARTIAL_DEN-PARTIAL_NUM
        if self.partial_coverage and ordinary:
            self.coverage_slot=(self.coverage_slot+1)%PARTIAL_DEN

    def restore_coverage(self,state):
        self.coverage_slot=0
        if self.partial_coverage and 'partial' in state and 'coverage_slot' in state:
            self.partial[:]=state['partial']
            self.coverage_slot=state['coverage_slot']
        else:
            # At legacy cutover, balance in-flight ordinary clips without
            # resetting physics/history or rewriting their old replay entries.
            for i in range(len(self.clips)):
                self.assign_coverage(i)

    def sensor(self,i):
        d=self.worlds[i]
        return np.r_[d.qpos[UPPER_Q],d.qvel[UPPER_DQ],
                     d.qvel[3:6],self.previous[i]].astype(np.float32)

    def base_execution_context(self):
        """Training-only snapshot; inherited by Warp with device-local state."""
        return self.base_dr.snapshot() if self.base_dr is not None else None

    def full_state(self):
        values=np.stack([np.r_[d.qpos,d.qvel,self.previous[i]] for i,d in enumerate(self.worlds)])
        return torch.as_tensor(values,dtype=torch.float32,device=self.device)

    def targets(self):
        rows=[]
        for i,d in enumerate(self.worlds):
            c=self.clips[i].arrays
            t=int(self.ticks[i])
            root_p,root_r=world_pose(d.qpos)
            p=(c['p'][t]-root_p)@root_r
            r=np.einsum('ij,sjk->sik',root_r.T,c['r'][t])
            v=c['v'][t]@root_r
            base_v=body_linear(d.qvel,root_r)
            ref_root,ref_r=c['root'][t],c['root_r'][t]
            # Supervision only. Synthetic wrists bypass these labels in reward.
            p_local=(c['p'][t]-ref_root)@ref_r
            r_local=ref_r.T@c['r'][t]
            ref_vel=c['ref_root_vel'][t]  # world linear, body angular
            rows.append(dict(p=p,r=r,v=v,p_local=p_local,r_local=r_local,base_v=base_v,
                             ref_root_p=ref_root,ref_root_r=ref_r,ref_root_vel=ref_vel,
                             root_p=root_p,root_r=root_r.copy(),
                             wm_state=np.r_[d.qpos,d.qvel,self.previous[i]].astype(np.float32),
                             q_ref=c['q_ref'][t],reward_mask=c['reward_mask'][t],
                             is_hold=c['is_hold'][t],ref_vel_valid=self.clips[i].ref_vel_valid()[t],
                             is_smooth_hold=self.clips[i].smooth_hold_mask(t),
                             is_decoupled_synthetic=c['is_decoupled_synthetic'][t]))
        target={k:torch.as_tensor(np.stack([row[k] for row in rows]),dtype=torch.float32,device=self.device) for k in rows[0]}
        mask=target['reward_mask']
        if self.partial_coverage:
            mask=observation_mask(mask,torch.as_tensor(self.partial,device=self.device))
        return goal_features(target['p'],target['r'],mask),target

    def _base_drive_command(self, command):
        # Keep the delayed/filtered command in body axes. The shared MJCF
        # velocity servos saturate the wrench, not the command, at 500 Hz.
        base = command[:, BASE_ACTION]
        return base if self.base_dr is None else self.base_dr.apply(base)

    def step(self,raw,command):
        base=self._base_drive_command(command).detach().cpu().numpy()
        raw=raw.detach().cpu().numpy()
        commands=command.detach().cpu().numpy()
        previous_acceleration = None
        if self.upper is not None:
            previous_acceleration = self.upper.context[:, -18:].clone()
            old, new = self.upper.apply(command[:, UPPER_ACTION])
            delay = self.upper.context[:, :1]
            schedule = torch.stack([substep_target(old, new, delay, s) for s in range(SUBSTEPS)]).cpu().numpy()
            scales = self.upper.context[:, 1:3].cpu().numpy()
        for i,d in enumerate(self.worlds):
            cmd=commands[i]
            if self.upper is None:
                d.ctrl[:18]=cmd[UPPER_ACTION]
            else:
                scale_servo(self.model.actuator_gainprm, self.model.actuator_biasprm,
                            self.nominal_upper_gain, self.nominal_upper_bias, *scales[i])
                d.ctrl[:18]=schedule[0,i]
            d.ctrl[18:]=base[i]
            upper_gravity_feedforward(self.model,d)
            before=d.time
            for s in range(SUBSTEPS):
                if self.upper is not None:
                    d.ctrl[:18]=schedule[s,i]
                mujoco.mj_step(self.model,d)
            if abs(d.time-before-DT)>1e-9:
                raise RuntimeError('Physical clock drift')
            self.previous[i]=raw[i]
            self.commands[i]=cmd
            self.ticks[i]+=1
        force=torch.as_tensor(np.stack([d.actuator_force for d in self.worlds]),device=self.device,dtype=torch.float32)
        self.last_execution_saturation=execution_saturation(force,self.force_range,self.upper,previous_acceleration)
        state=torch.as_tensor(np.stack([self.sensor(i) for i in range(len(self.worlds))]),device=self.device)
        self.history=torch.cat((self.history[:,1:],state[:,None]),1)
        clip_end=self.ticks >= np.array([len(c)-1 for c in self.clips])
        terminal,truncated=episode_end(np.stack([d.qpos for d in self.worlds]),
                                       np.stack([d.qvel for d in self.worlds]),clip_end)
        self.last_terminated=torch.as_tensor(terminal,device=self.device)
        self.last_truncated=torch.as_tensor(truncated,device=self.device)
        return state,self.last_terminated | self.last_truncated
