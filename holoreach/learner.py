"""Real collector, seven-transition WM learning, 32-step differentiable actor."""
import math
import time
import copy
import gc
import numpy as np
import torch
from .config import BASE_ACTION, UPPER_ACTION, SENSOR_MOTION_DIM, PARTIAL_NUM, PARTIAL_DEN
from .planar import world_pose, tipped
from .config import Config, DT
from .upper_execution import CONTEXT_DIM as UPPER_CONTEXT_DIM
from .environment import summarize_saturation
from .policy import Actor, WorldModel, Critic, masked_sites
from .replay import Replay,CUDAReplay
from .rewards import base_acceleration, components, total
from .data import goal_features, observation_mask


from .capture import CapturedUpdate


def fine_wrist_weight_at(cfg, upcoming_update):
    return cfg.wrist_pos_fine_weight if upcoming_update >= cfg.fine_wrist_start_update else 0.


def target_critic_tau_at(cfg, upcoming_update):
    return 1.0 if upcoming_update < cfg.target_critic_tau_start_update else cfg.target_critic_tau


def actor_learning_rate(cfg, upcoming_update):
    """Absolute actor update index (including updates before a resume)."""
    return _cosine_learning_rate(cfg, upcoming_update, cfg.actor_lr_end)


def critic_learning_rate(cfg, upcoming_update):
    """Use a separate endpoint if set; otherwise retain legacy LR sync."""
    if cfg.critic_lr_end is not None:
        return _cosine_learning_rate(cfg, upcoming_update, cfg.critic_lr_end)
    return actor_learning_rate(cfg, upcoming_update) if cfg.sync_wm_critic_lr else cfg.lr


def _cosine_learning_rate(cfg, upcoming_update, end):
    if end is None or upcoming_update <= cfg.actor_lr_cosine_start:
        return cfg.lr
    if upcoming_update >= cfg.actor_lr_cosine_end:
        return end
    phase=(upcoming_update-cfg.actor_lr_cosine_start)/(cfg.actor_lr_cosine_end-cfg.actor_lr_cosine_start)
    return end + .5*(cfg.lr-end)*(1+math.cos(math.pi*phase))


def finite_step(loss,optimizer,parameters):
    params=list(parameters)
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    norm=torch.nn.utils.clip_grad_norm_(params,1.,foreach=True)
    # The total norm detects any nonfinite gradient; avoid one CUDA->CPU
    # synchronization for every parameter tensor. Never step on a bad loss.
    if not (torch.isfinite(loss.detach())&torch.isfinite(norm)):
        raise FloatingPointError('Nonfinite loss or optimizer gradient norm')
    post=torch.nn.utils.get_total_norm([p.grad for p in params if p.grad is not None],foreach=True)
    optimizer.step()
    return float(norm),float(post)


def coverage_counts(goal,synthetic):
    """Full, wrists-only, intermediate ordinary, and synthetic counts."""
    mask=goal.reshape(*goal.shape[:-1],6,10)[...,-1]
    ordinary=~synthetic.bool()
    full=mask.eq(1).all(-1)&ordinary
    partial=mask.eq(mask.new_tensor([0,1,1,0,0,0])).all(-1)&ordinary
    return torch.stack((full.sum(),partial.sum(),(ordinary & ~(full|partial)).sum(),(~ordinary).sum()))


def full_pose_label(target):
    """True critic pose, without actor visibility; retain synthetic label validity."""
    goal = goal_features(target['p'], target['r'], target['reward_mask'])
    pose, _ = masked_sites(goal)
    return pose.flatten(-2)


def td_lambda_labels(rewards, values, last, terminated, gamma, lam):
    """Mask successor value only on termination, not a clip/time-limit truncation.

    Replay fences both boundaries for continuity; imagined windows bootstrap at
    their last available label unless the predicted robot has fallen.
    """
    ret = last
    for t in reversed(range(len(rewards))):
        successor = torch.where(terminated[t], 0., (1-lam)*last+lam*ret)
        ret = rewards[t]+gamma*successor
        yield ret
        last = values[t]


class Learner:
    def __init__(self,env,config=None):
        self.env=env
        self.cfg=(config or Config()).validate()
        self.device=env.device
        torch.manual_seed(self.cfg.seed)
        self.actor=Actor(**self.cfg.actor_options()).to(self.device)
        self.privileged_base_dr=self.cfg.privileged_base_dr
        if self.privileged_base_dr and env.base_dr is None:
            raise ValueError("Privileged learner requires base execution DR in the environment")
        self.upper_shaper=self.cfg.upper_shaper
        self.upper_execution=self.cfg.upper_execution
        if self.upper_execution and (env.upper is None or
            (env.upper.shaper, env.upper.randomize) != (self.cfg.upper_shaper, self.cfg.upper_dr)):
            raise ValueError('Learner and environment upper execution options differ')
        self.wm=WorldModel(privileged_base_dr=self.privileged_base_dr, upper_shaper=self.upper_shaper,
                           upper_dr=self.cfg.upper_dr).to(self.device)
        # Stable address: the captured backward reads the live scalar each time.
        self.fine_wrist_weight = (torch.zeros((), device=self.device)
                                  if self.cfg.fine_wrist_start_update else None)
        self.critic=Critic(self.cfg).to(self.device)
        self.target_critic=copy.deepcopy(self.critic).requires_grad_(False)
        self.actor_opt=torch.optim.Adam(self.actor.parameters(),lr=self.cfg.lr,betas=(.9,self.cfg.actor_beta2),fused=self.device.startswith('cuda'))
        self.wm_opt=torch.optim.Adam(self.wm.parameters(),lr=self.cfg.lr,fused=self.device.startswith('cuda'))
        self.critic_opt=torch.optim.Adam(self.critic.parameters(),lr=self.cfg.lr,fused=self.device.startswith('cuda'))
        self.reward=components
        self.actor_grad_runner=CapturedUpdate(self._actor_gradients,self._actor_graph_state)
        self.device_replay=hasattr(env,'gpu_episode')
        args=(len(env.worlds),self.cfg.replay_ticks,self.cfg.seed)
        self.replay=CUDAReplay(*args,self.device) if self.device_replay else Replay(*args)
        self.partial_coverage=getattr(env,'partial_coverage',False)
        if self.partial_coverage and self.device_replay:
            self.replay.coverage_start_tick=0
        self.collection_coverage=torch.zeros(4,dtype=torch.int64,device=self.device) if self.partial_coverage else None
        self.execution_saturation=[]
        self.updates=0
        self.optimizer_updates={'actor':0,'critic':0,'wm':0}
        self.start=time.monotonic()
        self.collected=0

    @torch.no_grad()
    def collect(self,ticks=8,*,upcoming_update=None):
        if getattr(self.cfg, 'uses_largejump', False):
            update = self.updates + 1 if upcoming_update is None else upcoming_update
            self.env.bank.set_ratio(self.cfg.largejump_at(update))
            if (curriculum := getattr(self.cfg, 'large_step', None)) is not None:
                self.env.bank.step_max_m = curriculum.max_at(update)
        for _ in range(ticks):
            history=self.env.history.clone()
            state=history[:,-1]
            goal,target=self.env.targets()
            if self.partial_coverage:
                self.collection_coverage+=coverage_counts(goal,target['is_decoupled_synthetic'])
            raw=self.actor(history,goal)
            noise=torch.randn_like(raw)*raw.new_tensor(self.cfg.exploration_std)
            base_scale=self.actor.base_scale
            base=raw[:,BASE_ACTION]+noise[:,BASE_ACTION]/base_scale
            raw=torch.cat((base,raw[:,UPPER_ACTION]+noise[:,UPPER_ACTION]),-1)
            cmd=self.actor.commands(raw)
            if self.privileged_base_dr:
                target['base_context']=self.env.base_execution_context()
            if self.upper_execution:
                target['upper_context']=self.env.upper.context.clone()
            context=self.execution_context(target)
            episode=self.env.gpu_episode if self.device_replay else self.env.episode.copy()
            next_state,done=self.env.step(raw,cmd)
            self.execution_saturation.append(self.env.last_execution_saturation)
            full_next_state=self.env.full_state()
            self.replay.append(history,goal,target,raw,cmd,next_state,done,episode,full_next_state)
            # Explicit fresh TRAIN updates only; evaluate/imagined forward never
            # mutates statistics. Exported buffers freeze these exact moments.
            self.actor.obs_normalizer.update(state)
            rep=self.wm.representation(target['wm_state'])
            self.wm.state_normalizer.update(rep)
            self.critic.obs_normalizer.update(self.critic.inputs(rep, goal))
            command,_=self.wm.execution(raw,context)
            self.wm.action_normalizer.update(command)
            self.wm.delta_normalizer.update(self.wm.velocity_delta(target['wm_state'],full_next_state))
            self.collected+=len(raw)
            if self.device_replay:
                self.env.reset_done(done)
            else:
                for i in self.replay.last_done_indices:
                    self.env.reset(i)

    def execution_context(self, target, time=None):
        parts = []
        for enabled, key in ((self.privileged_base_dr, 'base_context'), (self.upper_execution, 'upper_context')):
            if enabled:
                value=target[key]
                parts.append(value if time is None else value[:,time])
        return torch.cat(parts,-1) if len(parts)>1 else parts[0] if parts else None

    def train_world_model(self):
        wm_batch=self.cfg.wm_batch_size or self.cfg.batch_size
        b=self.replay.sample(8,wm_batch,mode='wm') if self.device_replay else self.replay.sample(8,wm_batch)
        context=self.execution_context(b['target'],0)
        loss,delta_loss,state_loss=self.wm.rollout_loss(b['target']['wm_state'],b['action'],b['full_next_state'],context)
        norm,post=finite_step(loss,self.wm_opt,self.wm.parameters())
        self.optimizer_updates['wm']+=1
        return float(loss.detach()),norm,post,float(delta_loss.detach()),float(state_loss.detach())

    def _actor_graph_state(self):
        modules=(self.actor,self.wm,self.critic,self.target_critic)
        tensors=[t for module in modules for t in (*module.parameters(),*module.buffers())]
        if self.fine_wrist_weight is not None:
            tensors.append(self.fine_wrist_weight)
        return tensors+[p.grad for p in self.actor.parameters() if p.grad is not None]

    @staticmethod
    def anchor(targets,t,position,rotation):
        target={k:v[:,t] for k,v in targets.items() if k not in ('wm_state','base_context','upper_context')}
        recorded_r=target['root_r'];recorded_p=target['root_p']
        world_p=(recorded_r[:,None]@target['p'].unsqueeze(-1)).squeeze(-1)+recorded_p[:,None]
        rel=rotation.transpose(-1,-2)
        target['p']=(rel[:,None]@(world_p-position[:,None]).unsqueeze(-1)).squeeze(-1)
        target['r']=rel[:,None]@recorded_r[:,None]@target['r']
        target['v']=(rel[:,None]@recorded_r[:,None]@target['v'].unsqueeze(-1)).squeeze(-1)
        target['root_p'],target['root_r']=position,rotation
        # p_local/r_local and ref_root_* remain the exact clip labels.
        return target

    def _actor_gradients(self,b):
        history=b['history'][:,0]
        if self.cfg.dyn_aux_head or self.cfg.pose_head:
            real_z=self.actor.encode_history(history)
        if self.cfg.dyn_aux_head:
            real_state=history[:,-1]
            prediction=self.actor.dyn_aux(torch.cat((real_z,real_state,b['action'][:,0]),-1))
            label=(b['next_state'][:,0,:SENSOR_MOTION_DIM]-real_state[:,:SENSOR_MOTION_DIM]).detach()
            dyn_aux_loss=(prediction-label).square().mean()
            aux_loss = .01*dyn_aux_loss
        else:
            dyn_aux_loss = aux_loss = history.new_zeros(())
        pose_metrics = {}
        if self.cfg.pose_head:
            labels = b['target']
            full_goal = goal_features(labels['p'][:, 0], labels['r'][:, 0], labels['reward_mask'][:, 0]).detach()
            full, partial, align = self.actor.pose_supervision(real_z, full_goal, self.cfg.pose_latent_align_weight)
            pose_loss = (full+partial)*.5
            aux_loss = aux_loss+self.cfg.pose_loss_weight*pose_loss+self.cfg.pose_latent_align_weight*align
            pose_metrics = dict(pose_loss=pose_loss, pose_loss_full=full, pose_loss_partial=partial,
                                pose_latent_align_loss=align)
        # One modality mask is retained throughout the imagined sequence.
        masks=b['modality_mask']
        previous=self.actor.commands(history[:,-1,SENSOR_MOTION_DIM:])
        first=history[:,-1,SENSOR_MOTION_DIM:].abs().sum(-1)==0
        previous=torch.where(first[:,None],torch.cat((torch.zeros_like(previous[:,BASE_ACTION]),history[:,-1,:18]), -1),previous)
        rewards=[]
        states=[]
        goals=[]
        diagnostics=[]
        true_poses=[]
        falls=[]
        live=[]
        alive=torch.ones(history.shape[0],dtype=torch.bool,device=history.device)
        slew=[]
        hold_dq=[]
        # Freeze parameter updates, NOT input derivatives through WM/critic/FK.
        # Reconstruct world-fixed labels from replay's actual native root pose.
        # Recorded commands are NOT recorded root motion (lag/slip/contact).
        full_state=b['target']['wm_state'][:,0]
        exec_context=self.execution_context(b['target'],0)
        contexts=[]
        root_p,root_r=world_pose(full_state)
        def visible_goal(target):
            visible=masks*target['reward_mask']
            return goal_features(target['p'],target['r'],visible)
        for t in range(self.cfg.horizon):
            target=self.anchor(b['target'],t,root_p,root_r)
            g=visible_goal(target)
            state=history[:,-1]
            states.append(full_state);goals.append(g)
            if self.cfg.pose_critic:
                true_poses.append(full_pose_label(target))
            live.append(alive)
            pre_state=full_state
            raw=self.actor(history,g)
            command=self.actor.commands(raw)
            upper_before=exec_context[..., -UPPER_CONTEXT_DIM:] if self.upper_execution else None
            if exec_context is not None:
                contexts.append(exec_context)
                full_state,exec_context=self.wm(full_state,raw,exec_context)
            else:
                full_state=self.wm(full_state,raw)
            next_state=self.wm.sensor(full_state)
            root_p,root_r=world_pose(full_state)
            reward_target=self.anchor(b['target'],t+1,root_p,root_r)
            reward_target['base_v']=self.wm.body_velocity(full_state)
            falls.append(tipped(root_r))
            alive=alive & ~falls[-1]
            terms,diag=self.reward(self.actor.fk,state,next_state,command,previous,reward_target,g,
                                   acceleration=base_acceleration(pre_state,full_state),
                                   cfg=self.cfg, upper_before=upper_before, fine_wrist_weight=self.fine_wrist_weight,
                                   upper_after=exec_context[..., -UPPER_CONTEXT_DIM:] if self.upper_execution else None)
            diagnostics.append((terms,diag));rewards.append(total(terms))
            slew.append(((command-previous)/DT).square().mean())
            hold_dq.append((target['is_hold']*next_state[:,18:36].square().mean(-1)).mean())
            history=torch.cat((history[:,1:],next_state[:,None]),1)
            previous=command
        terminal_target=self.anchor(b['target'],self.cfg.horizon,root_p,root_r)
        terminal_goal=visible_goal(terminal_target)
        terminal_pose=full_pose_label(terminal_target) if self.cfg.pose_critic else None
        terminal=self.target_critic(full_state,terminal_goal,exec_context,terminal_pose).clamp(max=self.cfg.v_max)
        discounted=sum(self.cfg.gamma**t*torch.where(live[t],r,0.) for t,r in enumerate(rewards))
        main_actor_loss=-(discounted+self.cfg.gamma**self.cfg.horizon*torch.where(alive,terminal,0.)).mean()
        actor_loss=main_actor_loss+aux_loss
        # Audit main encoder gradients without doing the entire 32-step WM
        # backward twice: total gradient minus the real-transition auxiliary losses.
        encoder_params=list(self.actor.encoder.parameters())
        aux_grads=(torch.autograd.grad(aux_loss,encoder_params,retain_graph=True)
                   if aux_loss.requires_grad else None)
        self.actor_opt.zero_grad(set_to_none=False)
        actor_loss.backward()
        main_grads = ((p.grad-g for p,g in zip(encoder_params,aux_grads)) if aux_grads is not None
                      else (p.grad for p in encoder_params))
        main_encoder_norm=torch.sqrt(sum(g.square().sum() for g in main_grads))
        result=dict(actor_loss=actor_loss,dyn_aux_loss=dyn_aux_loss,main_encoder_norm=main_encoder_norm,
                    states=torch.stack(states),goals=torch.stack(goals),rewards=torch.stack(rewards),
                    terminal_state=full_state,terminal_goal=terminal_goal,
                    falls=torch.stack(falls),live=torch.stack(live),
                    wrist_pos=torch.stack([d['wrist_pos'] for _,d in diagnostics]),
                    wrist_ori=torch.stack([d['wrist_ori'] for _,d in diagnostics]),
                    upper_pos=torch.stack([d['upper_pos'] for _,d in diagnostics]),
                    upper_ori=torch.stack([d['upper_ori'] for _,d in diagnostics]),
                    slew=torch.stack(slew),hold_dq=torch.stack(hold_dq))
        if self.cfg.pose_critic:
            result.update(true_poses=torch.stack(true_poses), terminal_pose=terminal_pose)
        if exec_context is not None:
            result.update(execution_contexts=torch.stack(contexts), terminal_execution_context=exec_context)
        result.update(pose_metrics)
        result.update({k:torch.stack([terms[k] for terms,_ in diagnostics]).mean() for k in diagnostics[0][0]})
        return result

    def actor_batch(self):
        opts={'mode':'actor'} if self.device_replay else {}
        if self.partial_coverage:
            b=self.replay.sample(33,self.cfg.batch_size,coverage=True,**opts)
            partial=b.pop('coverage_partial')
            b['modality_mask']=observation_mask(torch.ones_like(b['target']['reward_mask'][:,0]),partial)
        else:
            b=self.replay.sample(33,self.cfg.batch_size,**opts)
            reward_mask=b['target']['reward_mask'][:,0]
            n_partial=(self.cfg.batch_size*PARTIAL_NUM+PARTIAL_DEN//2)//PARTIAL_DEN
            partial=torch.arange(self.cfg.batch_size,device=reward_mask.device)<n_partial
            b['modality_mask']=observation_mask(torch.ones_like(reward_mask),partial)
        return b

    def step_actor(self):
        # The gradient runner may be captured, but Adam consumes the LR eagerly.
        if self.cfg.actor_lr_end is not None:
            lr=actor_learning_rate(self.cfg,self.optimizer_updates['actor']+1)
            for group in self.actor_opt.param_groups:
                group['lr']=lr
        self.actor_opt.step()
        return self.actor_opt.param_groups[0]['lr']

    def optimizer_learning_rates(self):
        return dict(actor_lr=self.actor_opt.param_groups[0]['lr'],
                    wm_lr=self.wm_opt.param_groups[0]['lr'],
                    critic_lr=self.critic_opt.param_groups[0]['lr'])

    def update(self):
        # All minibatches in this outer update share the same absolute index.
        upcoming_update = self.optimizer_updates['actor'] + 1
        if self.cfg.sync_wm_critic_lr:
            lr = actor_learning_rate(self.cfg, upcoming_update)
            for group in self.wm_opt.param_groups:
                group['lr'] = lr
        if self.cfg.sync_wm_critic_lr or self.cfg.critic_lr_end is not None:
            lr = critic_learning_rate(self.cfg, upcoming_update)
            for group in self.critic_opt.param_groups:
                group['lr'] = lr
        wm_stats=[self.train_world_model() for _ in range(self.cfg.wm_batches)]
        wm_loss=float(np.mean([x[0] for x in wm_stats]))
        wm_grad=max(x[1] for x in wm_stats);wm_post=max(x[2] for x in wm_stats)
        # Target weights lag; coordinate systems must never lag. Moments are
        # copied, not averaged, so both critics see exactly the same features.
        with torch.no_grad():
            for dst,src in zip(self.target_critic.buffers(),self.critic.buffers()):dst.copy_(src)
        b=self.actor_batch()
        from tensordict import TensorDict
        for p in list(self.wm.parameters())+list(self.critic.parameters()):
            p.requires_grad_(False)
        if self.fine_wrist_weight is not None:
            self.fine_wrist_weight.fill_(fine_wrist_weight_at(self.cfg, self.optimizer_updates['actor']+1))
        capturing=self.device.startswith('cuda') and self.actor_grad_runner._graph is None and self.actor_grad_runner._warmup==0
        gc_enabled=gc.isenabled()
        if capturing:gc.collect();gc.disable()
        try:
            result=self.actor_grad_runner(TensorDict(b,batch_size=[self.cfg.batch_size]))
        finally:
            if capturing and gc_enabled:gc.enable()
        actor_loss=result['actor_loss'];dyn_aux_loss=result['dyn_aux_loss']
        main_encoder_norm=float(result['main_encoder_norm'])
        states=result['states'];goals=result['goals'];rewards=result['rewards']
        full_state=result['terminal_state'];terminal_goal=result['terminal_goal']
        if not torch.isfinite(actor_loss):
            raise FloatingPointError('Nonfinite actor loss')
        gradients={}
        for name,module in [('encoder',self.actor.encoder),('decoder',self.actor.decoder)]:
            grads=[p.grad for p in module.parameters() if p.grad is not None]
            if not grads:
                raise FloatingPointError(f'Invalid {name} gradient')
            gradients[name]=float(torch.nn.utils.get_total_norm(grads,foreach=True))
        actor_norm=float(torch.nn.utils.clip_grad_norm_(self.actor.parameters(),1.))
        if not np.isfinite(actor_norm):
            raise FloatingPointError('Nonfinite actor gradient')
        torch.nn.utils.clip_grad_value_(self.actor.parameters(),self.cfg.actor_grad_clip_value)
        actor_post=float(torch.nn.utils.get_total_norm([p.grad for p in self.actor.parameters() if p.grad is not None],foreach=True))
        encoder_post=float(torch.nn.utils.get_total_norm([p.grad for p in self.actor.encoder.parameters() if p.grad is not None],foreach=True))
        self.step_actor()
        for p in list(self.wm.parameters())+list(self.critic.parameters()):
            p.requires_grad_(True)
        # Fixed EMA-target imagined lambda returns, upper-only bounds;
        # retain 5 epochs x 4 minibatches and scalar MSE.
        critic_states=states.detach().flatten(0,1)
        critic_goals=goals.detach().flatten(0,1)
        critic_context=result['execution_contexts'].detach().flatten(0,1) if self.wm.has_context else None
        terminal_context=result['terminal_execution_context'].detach() if self.wm.has_context else None
        critic_pose=result['true_poses'].detach().flatten(0,1) if self.cfg.pose_critic else None
        terminal_pose=result['terminal_pose'].detach() if self.cfg.pose_critic else None
        live=result['live'].flatten()
        with torch.no_grad():
            values=self.target_critic(critic_states,critic_goals,critic_context,critic_pose).reshape_as(rewards)
            last=self.target_critic(full_state.detach(),terminal_goal.detach(),terminal_context,terminal_pose)
            labels=list(td_lambda_labels(rewards.detach(),values,last,result['falls'],self.cfg.gamma,self.cfg.lam))
            labels=torch.stack(labels[::-1]).clamp(max=self.cfg.v_max).flatten()
        permutation=torch.randperm(len(labels),device=self.device)
        critic_stats=[];critic_losses=[]
        for _ in range(self.cfg.critic_epochs):
            for index in permutation.chunk(self.cfg.critic_minibatches):
                value=self.critic(critic_states[index],critic_goals[index],
                                  critic_context[index] if critic_context is not None else None,
                                  critic_pose[index] if critic_pose is not None else None)
                mask=live[index]
                critic_loss=torch.where(mask,(value-labels[index]).square(),0.).sum()/mask.sum().clamp_min(1)
                critic_stats.append(finite_step(critic_loss,self.critic_opt,self.critic.parameters()))
                critic_losses.append(float(critic_loss.detach()))
        critic_loss=float(np.mean(critic_losses))
        critic_norm=max(x[0] for x in critic_stats);critic_post=max(x[1] for x in critic_stats)
        # EMA only at an optimizer boundary; target parameters remain fixed
        # across actor BPTT and all 20 critic minibatches in this update.
        tau = target_critic_tau_at(self.cfg, upcoming_update)
        with torch.no_grad():
            for target,online in zip(self.target_critic.parameters(),self.critic.parameters()):
                target.lerp_(online, tau)
            for target,online in zip(self.target_critic.buffers(),self.critic.buffers()):
                target.copy_(online)
        self.updates+=1
        self.optimizer_updates['actor']+=1
        self.optimizer_updates['critic']+=self.cfg.critic_epochs*self.cfg.critic_minibatches
        pos=result['wrist_pos'].detach().flatten()*1000
        ori=result['wrist_ori'].detach().flatten()*180/torch.pi
        upper_pos=result['upper_pos'].detach().flatten()*1000
        upper_ori=result['upper_ori'].detach().flatten()*180/torch.pi
        terms={key:float(value.detach()) for key,value in result.items() if key.startswith('r_')}
        elapsed=time.monotonic()-self.start
        vram=0
        if self.device.startswith('cuda'):
            free,total_memory=torch.cuda.mem_get_info(self.device)
            vram=total_memory-free
        coverage={}
        if self.partial_coverage:
            synthetic=b['target']['is_decoupled_synthetic'].T
            bptt=coverage_counts(goals.detach(),synthetic[:-1])+coverage_counts(terminal_goal.detach(),synthetic[-1])
            counts=torch.stack((self.collection_coverage,bptt)).tolist()
            self.collection_coverage.zero_()
            keys=('full','partial','intermediate','synthetic')
            coverage=dict(collection_coverage=dict(zip(keys,counts[0])),bptt_coverage=dict(zip(keys,counts[1])))
        pose_metrics={key:float(value.detach()) for key,value in result.items() if key.startswith('pose_')}
        saturation=summarize_saturation(self.execution_saturation)
        self.execution_saturation.clear()
        return dict(**coverage,**pose_metrics,execution_saturation=saturation,update=self.updates,wm_loss=wm_loss,wm_grad_norm=wm_grad,critic_loss=critic_loss,
                    wm_delta_loss=float(np.mean([x[3] for x in wm_stats])),wm_state_loss=float(np.mean([x[4] for x in wm_stats])),
                    real_transitions=self.collected,
                    native_contact_count_max=getattr(self.env,'peak_contact_count',0),
                    native_contact_capacity=self.env.wp_data.naconmax if hasattr(self.env,'wp_data') else 0,
                    **self.optimizer_learning_rates(),actor_loss=float(actor_loss.detach()),actor_grad_norm=actor_norm,critic_grad_norm=critic_norm,
                    main_encoder_grad_norm=main_encoder_norm,dyn_aux_loss=float(dyn_aux_loss.detach()),
                    encoder_grad_norm=gradients['encoder'],decoder_grad_norm=gradients['decoder'],
                    actor_grad_norm_post=actor_post,critic_grad_norm_post=critic_post,wm_grad_norm_post=wm_post,
                    encoder_grad_norm_post=encoder_post,
                    rsi_retry_count=self.env.rsi_retry_count,rsi_fallback_count=self.env.rsi_fallback_count,
                    wrist_pos_mm_mean=float(pos.mean()),wrist_pos_mm_p95=float(torch.quantile(pos,.95)),
                    wrist_ori_deg_mean=float(ori.mean()),wrist_ori_deg_p95=float(torch.quantile(ori,.95)),
                    imagined_upper_pos_mean_mm=float(upper_pos.mean()),imagined_upper_pos_p95_mm=float(torch.quantile(upper_pos,.95)),
                    imagined_upper_ori_mean_deg=float(upper_ori.mean()),imagined_upper_ori_p95_deg=float(torch.quantile(upper_ori,.95)),
                    cmd_slew_rms=float(result['slew'].mean().sqrt().detach()),hold_dq_rms=float(result['hold_dq'].mean().sqrt().detach()),
                    wall_time=elapsed,fps=self.collected/max(elapsed,1e-9),
                    vram_bytes=vram,torch_peak_vram_bytes=torch.cuda.max_memory_allocated() if self.device.startswith('cuda') else 0,
                    reward_terms=terms,optimizer_updates=self.optimizer_updates.copy(),v_max=self.cfg.v_max)
