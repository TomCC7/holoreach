"""Batched CUDA native collection. CPU worlds are reset-only RSI scratch."""
from contextlib import contextmanager
import numpy as np
import torch
from .config import DT,SUBSTEPS,UPPER_Q,UPPER_DQ,UPPER_JOINTS,UPPER_ACTION
from .environment import Environment, execution_saturation
from .upper_execution import MAX_DELAY, scale_servo, substep_target
from .data import goal_features, observation_mask
from .planar import body_linear, episode_end, world_pose


class WarpEnvironment(Environment):
    _labels=('p','r','v','root','root_r','ref_root_vel','q_ref','reward_mask','is_hold','ref_vel_valid','is_smooth_hold','is_decoupled_synthetic')

    def __init__(self,bank,num_envs=4,device='cuda:0',*,partial_coverage=False,base_dr=False,upper_shaper=False,upper_dr=False,seed=20261116):
        if not device.startswith('cuda'):
            raise ValueError('WarpEnvironment requires CUDA')
        import warp as wp
        import mujoco_warp as mjw
        self.wp,self.mjw=wp,mjw
        self.peak_contact_count=0
        wp.init()
        self._physics_stream=torch.cuda.Stream(device=device)
        super().__init__(bank,num_envs,device,partial_coverage=partial_coverage,base_dr=base_dr,upper_shaper=upper_shaper,upper_dr=upper_dr,seed=seed)
        with self._native_stream():
            self.wp_model=mjw.put_model(self.model)
            fields = ['actuator_biasprm']
            if upper_dr:
                fields.append('actuator_gainprm')
            for field in fields:
                array = getattr(self.wp_model, field)
                if array.shape[0] == 1 and num_envs > 1:
                    # These are scalar float arrays. Keep the Warp initializer and
                    # this Torch expansion on the same native stream.
                    tensor = wp.to_torch(array).repeat(num_envs, 1, 1)
                    setattr(self.wp_model, field, wp.from_torch(tensor, dtype=array.dtype))
            if upper_dr:
                self._gain = wp.to_torch(self.wp_model.actuator_gainprm)
                self._bias = wp.to_torch(self.wp_model.actuator_biasprm)
                self._nominal_gain = self._device(self.nominal_upper_gain, torch.float32)
                self._nominal_bias = self._device(self.nominal_upper_bias, torch.float32)
            if self.upper is not None:
                # Fixed capture-owned addresses; no temporary allocations in the Warp graph.
                self._upper_targets = torch.empty((MAX_DELAY+1,num_envs,18),device=device)
                self._upper_substeps = torch.arange(MAX_DELAY,device=device)[:,None,None]
            self.gravity_bias=wp.to_torch(self.wp_model.actuator_biasprm)[:,:18,0]
            self.wp_data=mjw.put_data(self.model,self.worlds[0],nworld=num_envs,naconmax=512*num_envs,njmax=512)
            self.qpos=wp.to_torch(self.wp_data.qpos)
            self.qvel=wp.to_torch(self.wp_data.qvel)
            self.ctrl=wp.to_torch(self.wp_data.ctrl)
            self.actuator_force=wp.to_torch(self.wp_data.actuator_force)
            self.native_time=wp.to_torch(self.wp_data.time).view(-1)
            self.warmstart=wp.to_torch(self.wp_data.qacc_warmstart)
            self._joints=UPPER_JOINTS
            self._bodies=self._device(self.model.jnt_bodyid[UPPER_JOINTS]).long()
            self._masses=self._device(self.model.body_subtreemass[self.model.jnt_bodyid[UPPER_JOINTS]],torch.float32)
            self._gravity=self._device(self.model.opt.gravity,torch.float32)
            self._lane=torch.arange(num_envs,device=device)
            self._label_capacity=max(len(c) for c in self.clips)
            self._clip={k:torch.empty((num_envs,self._label_capacity)+self.clips[0].arrays['is_hold' if k in ('ref_vel_valid', 'is_smooth_hold') else k].shape[1:],device=device)
                        for k in self._labels}
            self._length=torch.empty_like(self._lane)
            self.gpu_ticks=self._device(self.ticks)
            self.gpu_episode=self._device(self.episode)
            self.gpu_partial=self._device(self.partial)
            self.gpu_previous=self._device(self.previous)
            self._upload_resets(list(range(num_envs)))
        wp.synchronize_device(device)
        with self._native_stream():
            with wp.ScopedCapture() as capture:
                for s in range(SUBSTEPS):
                    if self.upper is not None and s <= MAX_DELAY:
                        self.ctrl[:, :18].copy_(self._upper_targets[s])
                    mjw.step(self.wp_model,self.wp_data)
            self.step_graph=capture.graph

    @contextmanager
    def _native_stream(self):
        caller=torch.cuda.current_stream(self.device)
        self._physics_stream.wait_stream(caller)
        try:
            with torch.cuda.stream(self._physics_stream), self.wp.ScopedDevice(self.device):
                with self.wp.ScopedStream(self.wp.stream_from_torch(self._physics_stream)):
                    yield
        finally:
            caller.wait_stream(self._physics_stream)

    def _device(self,x,dtype=None):
        return torch.as_tensor(x,device=self.device,dtype=dtype)

    def _upload_resets(self,indices,*,resample_base=True):
        ids=self._device(indices)
        if resample_base and self.base_dr is not None:
            self.base_dr.reset(ids)
        self.qpos[ids]=self._device(np.stack([self.worlds[i].qpos for i in indices]),torch.float32)
        self.qvel[ids]=self._device(np.stack([self.worlds[i].qvel for i in indices]),torch.float32)
        if self.upper is not None and resample_base:
            self.upper.reset(ids, self.qpos[ids, UPPER_Q])
            self._update_upper_gains()
        self.ctrl[ids]=0
        self.warmstart[ids]=0
        self.native_time[ids]=0
        self.gpu_ticks[ids]=self._device(self.ticks[indices])
        self.gpu_episode[ids]=self._device(self.episode[indices])
        self.gpu_partial[ids]=self._device(self.partial[indices])
        self.gpu_previous[ids]=0
        lengths=[len(self.clips[i]) for i in indices]
        if max(lengths)>self._label_capacity:
            raise ValueError('Reference exceeds GPU clip capacity')
        self._length[ids]=self._device(lengths)
        for k,table in self._clip.items():
            shape=(len(indices),)+table.shape[1:]
            rows=np.zeros(shape,np.float32)
            for j,i in enumerate(indices):
                clip = self.clips[i]
                if k == 'ref_vel_valid':
                    labels = clip.ref_vel_valid()
                elif k == 'is_smooth_hold':
                    labels = clip.smooth_hold_mask()
                else:
                    labels = clip.arrays[k]
                rows[j,:lengths[j]]=labels
            table[ids]=self._device(rows)
        # All reset rows in one native forward; untouched worlds keep their
        # integrated qpos/qvel, clocks, and qacc warmstart.
        self.mjw.forward(self.wp_model,self.wp_data)

    def reset(self,i,clip=None,start_frame=0):
        self._reset_world(i,clip,start_frame)
        if hasattr(self,'_clip'):
            with self._native_stream():
                self._upload_resets([i])

    def reset_done(self,done):
        # A single compact terminal-index transfer per tick. CPU archive/IK
        # work is confined to resetting lanes; no normal-step state mirror.
        indices=done.nonzero().flatten().cpu().tolist()
        if indices:
            for i in indices:
                self._reset_world(i)
            with self._native_stream():
                self._upload_resets(indices)

    def full_state(self):
        return torch.cat((self.qpos,self.qvel,self.gpu_previous),-1)

    def targets(self):
        t=torch.minimum(self.gpu_ticks,self._length-1)
        c={k:a[self._lane,t] for k,a in self._clip.items()}
        wm=self.full_state()
        root_p,root_r=world_pose(self.qpos)
        ref,ref_r=c['root'],c['root_r']
        p=(c['p']-root_p[:,None])@root_r
        r=root_r[:,None].transpose(-1,-2)@c['r']
        mask=c['reward_mask']
        if self.partial_coverage:
            mask=observation_mask(mask,self.gpu_partial)
        goal=goal_features(p,r,mask)
        target=dict(p=p,r=r,v=c['v']@root_r,p_local=(c['p']-ref[:,None])@ref_r,
                    r_local=ref_r[:,None].transpose(-1,-2)@c['r'],
                    base_v=body_linear(self.qvel,root_r),root_p=root_p,root_r=root_r,
                    ref_root_p=ref,ref_root_r=ref_r,ref_root_vel=c['ref_root_vel'],wm_state=wm,
                    q_ref=c['q_ref'],reward_mask=c['reward_mask'],is_hold=c['is_hold'],
                    ref_vel_valid=c['ref_vel_valid'],is_smooth_hold=c['is_smooth_hold'],
                    is_decoupled_synthetic=c['is_decoupled_synthetic'])
        return goal,target

    def _update_upper_gains(self):
        if self.upper is not None and self.upper.randomize:
            scale_servo(self._gain, self._bias, self._nominal_gain, self._nominal_bias,
                        self.upper.context[:, 1:2], self.upper.context[:, 2:3])

    def step(self,raw,command):
        self.gpu_previous.copy_(raw)
        previous_acceleration = None
        if self.upper is None:
            self.ctrl[:,:18]=command[:,UPPER_ACTION]
        else:
            previous_acceleration = self.upper.context[:, -18:].clone()
            old,new=self.upper.apply(command[:,UPPER_ACTION])
            self._upper_targets[:MAX_DELAY].copy_(substep_target(
                old, new, self.upper.context[:, :1], self._upper_substeps))
            self._upper_targets[MAX_DELAY].copy_(new)
        self.ctrl[:,18:]=self._base_drive_command(command)
        before=self.native_time.clone()
        with self._native_stream():
            self.mjw.kinematics(self.wp_model,self.wp_data)
            self.mjw.com_pos(self.wp_model,self.wp_data)
            centers=self.wp.to_torch(self.wp_data.subtree_com)[:,self._bodies]
            anchors=self.wp.to_torch(self.wp_data.xanchor)[:,self._joints]
            axes=self.wp.to_torch(self.wp_data.xaxis)[:,self._joints]
            moment=torch.linalg.cross(centers-anchors,self._masses[None,:,None]*self._gravity,dim=-1)
            self.gravity_bias.copy_(-(axes*moment).sum(-1))
            self.wp.capture_launch(self.step_graph)
        clock_ok=((self.native_time-before-DT).abs()<2e-6).all()
        count=self.wp.to_torch(self.wp_data.nacon).max()
        # Fail closed for physics integrity, with only two scalar host values.
        good,count=torch.stack([clock_ok.to(count.dtype),count]).tolist()
        if not good:
            raise RuntimeError('CUDA physical clock mismatch')
        self.peak_contact_count=max(self.peak_contact_count,count)
        if count>=self.wp_data.naconmax:
            raise RuntimeError('Native CUDA contact capacity reached')
        self.last_execution_saturation=execution_saturation(
            self.actuator_force,self.force_range,self.upper,previous_acceleration)
        self.gpu_ticks+=1
        self.last_terminated,self.last_truncated=episode_end(self.qpos,self.qvel,self.gpu_ticks>=self._length-1)
        state=torch.cat((self.qpos[:,UPPER_Q],self.qvel[:,UPPER_DQ],self.qvel[:,3:6],raw),-1)
        self.history=torch.cat((self.history[:,1:],state[:,None]),1)
        return state,self.last_terminated | self.last_truncated

    def checkpoint_state(self):
        state=dict(qpos=self.qpos,qvel=self.qvel,time=self.native_time,warmstart=self.warmstart,
                    history=self.history,clips=self.clips,ticks=self.gpu_ticks,episode=self.gpu_episode,
                    previous=self.gpu_previous,ctrl=self.ctrl,
                    bank_cycle=self.bank._cycle,bank_samples=self.bank.samples,gravity_bias=self.gravity_bias,
                    peak_contact_count=self.peak_contact_count,rsi_retry_count=self.rsi_retry_count,
                    rsi_fallback_count=self.rsi_fallback_count)

        if self.base_dr is not None:
            state['base_dr']=self.base_dr.checkpoint_state()
        if self.upper is not None:
            state['upper'] = self.upper.checkpoint_state()
        if self.partial_coverage:
            state.update(partial=self.partial.copy(),coverage_slot=self.coverage_slot)
        return state

    def restore_state(self,c):
        if (self.base_dr is not None) != ('base_dr' in c):
            raise ValueError('Collector base DR does not match checkpoint')
        if (self.upper is not None) != ('upper' in c):
            raise ValueError('Collector upper shaper does not match checkpoint')
        self.clips=c['clips']
        self.restore_coverage(c)
        self.ticks=np.asarray(c['ticks'],dtype=np.int64).copy()
        self.episode=np.asarray(c['episode'],dtype=np.int64).copy()
        with self._native_stream():
            self._upload_resets(list(range(len(self.worlds))),resample_base=False)
            if self.base_dr is not None:
                self.base_dr.restore_state(c['base_dr'])
            if self.upper is not None:
                self.upper.restore_state(c['upper'])
                self._update_upper_gains()
            for key,attr in [('qpos','qpos'),('qvel','qvel'),('time','native_time'),
                             ('previous','gpu_previous'),('ctrl','ctrl'),('history','history')]:
                getattr(self,attr).copy_(c[key])
            if 'gravity_bias' in c:
                self.gravity_bias.copy_(c['gravity_bias'])
            self.mjw.forward(self.wp_model,self.wp_data)
            self.warmstart.copy_(c['warmstart'])
        for key in ('peak_contact_count','rsi_retry_count','rsi_fallback_count'):
            if key in c:
                setattr(self,key,c[key])
        self.bank._cycle=list(c['bank_cycle'])
        self.bank.samples=c['bank_samples'].copy()
