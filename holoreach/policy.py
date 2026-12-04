"""Legacy and pose-completion actors; neither accepts q_ref as input."""
import torch
from torch import nn
from .kinematics import Kinematics, encode_position_xy, from_rot6d, rot6d
from .config import BASE_COMMAND_SCALE, ACTION_DIM, SENSOR_DIM, WM_REP_DIM, WM_ACTION_DIM, ACTOR_FEATURE_DIM, WM_STATE_DIM, BASE_ACTION, UPPER_ACTION, DT, NV, NQ, UPPER_Q, UPPER_DQ, WM_QVEL, WM_PREVIOUS, SENSOR_MOTION_DIM
from .config import (DEFAULT_ACTOR_HIDDEN_DIMS, POSE_ACTION_Z_MODES, validate_actor_hidden_dims,
                     validate_pose_action_features, validate_pose_completer)
from .planar import body_linear, integrate_quaternion, world_pose
from . import upper_execution as upper
from .base_execution import CONTEXT_DIM, context_scale, imagined_execution, normalize_context


class EmpiricalNormalizer(nn.Module):
    """Fresh TRAIN-only moments, explicit updates, immutable during forward."""
    def __init__(self,size):
        super().__init__()
        self.register_buffer('mean',torch.zeros(size))
        self.register_buffer('var',torch.ones(size))
        self.register_buffer('std',torch.ones(size))
        self.register_buffer('count',torch.zeros((),dtype=torch.long))

    @torch.no_grad()
    def update(self,x):
        if not self.training:
            return
        x=x.reshape(-1,self.mean.numel())
        n=len(x)
        self.count.add_(n)
        rate=n/self.count
        xm=x.mean(0);xv=x.var(0,unbiased=False)
        delta=xm-self.mean
        self.mean.add_(rate*delta)
        self.var.add_(rate*(xv-self.var+delta*(xm-self.mean)))
        self.std.copy_(self.var.clamp_min(0).sqrt())

    def forward(self,x):
        return (x-self.mean)/(self.std+.01)


def mlp(dims):
    layers=[]
    for i,(a,b) in enumerate(zip(dims[:-1],dims[1:])):
        layers.append(nn.Linear(a,b))
        if i<len(dims)-2:
            layers.extend((nn.LayerNorm(b),nn.GELU()))
    return nn.Sequential(*layers)


HISTORY_FEATURE_DIM = 64
POSE_LATENT_DIM = 64
FULL_POSE_DIM = 54  # six sites x (position3 + rotation6D); no visibility bits
POSE_ACTION_FEATURE_DIM = SENSOR_DIM + HISTORY_FEATURE_DIM + 2*FULL_POSE_DIM + 18 + POSE_LATENT_DIM
POSE_ACTION_DIMS = {
    'full': POSE_ACTION_FEATURE_DIM,
    'z_only': SENSOR_DIM + HISTORY_FEATURE_DIM + POSE_LATENT_DIM + 18,
    'residual_only': SENSOR_DIM + HISTORY_FEATURE_DIM + FULL_POSE_DIM,
    'completed_residual': SENSOR_DIM + HISTORY_FEATURE_DIM + 2*FULL_POSE_DIM,
    'completed_so3_residual': SENSOR_DIM + HISTORY_FEATURE_DIM + 2*FULL_POSE_DIM,
    'completed_residual_wrist': SENSOR_DIM + HISTORY_FEATURE_DIM + 2*FULL_POSE_DIM + 18,
    'residual_wrist_z': POSE_ACTION_FEATURE_DIM - FULL_POSE_DIM,
    'so3_residual_z': POSE_ACTION_FEATURE_DIM - FULL_POSE_DIM - 18,
    'measured_so3_residual_z': POSE_ACTION_FEATURE_DIM - 18,
}


def encode_goal_xy(goal, r0):
    if r0 == 0.:
        return goal
    return encode_position_xy(goal.reshape(*goal.shape[:-1], 6, 10), r0).flatten(-2)


def masked_sites(goal):
    sites = goal.reshape(*goal.shape[:-1], 6, 10)
    visible = sites[..., 9:10].bool()
    pose = torch.where(visible, sites[..., :9], 0.)
    return pose, visible


def pose_input(history_features, goal):
    pose, visible = masked_sites(goal)
    clean_goal = torch.cat((pose, visible.to(pose.dtype)), -1).flatten(-2)
    return torch.cat((history_features, clean_goal), -1)


class PoseEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = mlp([HISTORY_FEATURE_DIM+60, 128, POSE_LATENT_DIM])

    def forward(self, history_features, goal):
        return self.net(pose_input(history_features, goal))


class PoseDecoder(nn.Module):
    def __init__(self, r0=0.):
        super().__init__()
        self.net = mlp([POSE_LATENT_DIM, 128, FULL_POSE_DIM])
        self.r0 = r0

    def forward(self, z):
        return encode_completed_pose(self.net(z), self.r0)


def encode_completed_pose(pose, r0):
    if r0 == 0.:
        return pose
    return encode_position_xy(pose.reshape(*pose.shape[:-1], 6, 9), r0).flatten(-2)


class PoseCompleter(nn.Module):
    def __init__(self, r0=0.):
        super().__init__()
        self.net = mlp([HISTORY_FEATURE_DIM+60, 128, FULL_POSE_DIM])
        self.r0 = r0

    def forward(self, history_features, goal):
        return encode_completed_pose(self.net(pose_input(history_features, goal)), self.r0)


class ActionDecoder(nn.Sequential):
    def __init__(self, mode='full', hidden_dims=DEFAULT_ACTOR_HIDDEN_DIMS):
        super().__init__(*mlp([POSE_ACTION_DIMS[mode], *hidden_dims, ACTION_DIM]))


def pose_mse(prediction, target, valid):
    error = prediction.unflatten(-1, (6, 9)) - target
    error = torch.where(valid[..., None], error, 0.)
    return error.square().sum() / (9*valid.sum().clamp_min(1))


def latent_alignment(z_partial, z_full, valid):
    error = (z_partial-z_full.detach()).square().mean(-1)
    return torch.where(valid, error, 0.).sum() / valid.sum().clamp_min(1)


class Actor(nn.Module):
    def __init__(self, fk=None, *, pose_head=False, pose_z_rl_grad_scale=0., goal_xy_softsign_r0=0.,
                 pose_action_features='full', actor_hidden_dims=DEFAULT_ACTOR_HIDDEN_DIMS,
                 pose_completer_single=False, dyn_aux_head=True):
        validate_pose_action_features(pose_action_features, pose_head)
        validate_pose_completer(pose_completer_single, pose_head, pose_action_features)
        hidden_dims = validate_actor_hidden_dims(actor_hidden_dims)
        super().__init__()
        self.fk=Kinematics() if fk is None else fk
        self.encoder=nn.Sequential(nn.Conv1d(SENSOR_DIM,128,3),nn.SiLU(),nn.Conv1d(128,64,3),nn.SiLU(),nn.Flatten(),nn.Linear(64*6,64),nn.LayerNorm(64))
        self.obs_normalizer=EmpiricalNormalizer(SENSOR_DIM)
        self.register_buffer('base_scale',torch.tensor(BASE_COMMAND_SCALE))
        self.pose_head = pose_head
        self.pose_z_rl_grad_scale = pose_z_rl_grad_scale
        # Constructor state is saved in checkpoint config, not the tensor ABI.
        self.goal_xy_softsign_r0 = goal_xy_softsign_r0
        self.pose_action_features = pose_action_features
        self.actor_hidden_dims = hidden_dims
        self.pose_completer_single = pose_completer_single
        self.dyn_aux_head = dyn_aux_head
        self.decoder = (ActionDecoder(pose_action_features, hidden_dims) if pose_head else
                        mlp([ACTOR_FEATURE_DIM, *hidden_dims, ACTION_DIM]))
        # Completed-transition, goal-free auxiliary dynamics head trains E_psi
        # even when a freshly initialized WM has a tiny action Jacobian.
        self.dyn_aux = mlp([64+SENSOR_DIM+ACTION_DIM,128,SENSOR_MOTION_DIM]) if dyn_aux_head else None
        nn.init.zeros_(self.decoder[-1].weight)
        nn.init.zeros_(self.decoder[-1].bias)
        # Absolute bounded q_des, zero physical neutral at fresh initialization.
        mid=(self.fk.lower+self.fk.upper)*.5
        half=(self.fk.upper-self.fk.lower)*.5
        with torch.no_grad():
            self.decoder[-1].bias[UPPER_ACTION].copy_(torch.atanh((-mid/half).clamp(-.999999,.999999)))

        if pose_head:
            # Follow the actor's device without changing its checkpoint schema.
            self.register_buffer('_pose_wrist_mask', torch.tensor([False, True, True, False, False, False]),
                                 persistent=False)
            if pose_completer_single:
                self.pose_completer = PoseCompleter(goal_xy_softsign_r0)
            else:
                self.pose_encoder = PoseEncoder()
                self.pose_decoder = PoseDecoder(goal_xy_softsign_r0)

    def encode_history(self, history):
        return self.encoder(self.obs_normalizer(history).transpose(1,2))

    def complete_pose(self, goal, prediction):
        visible_pose, visible = masked_sites(goal)
        # Keep measured target channels live (e.g. actual-root goal anchoring)
        # but train the completion head only via supervised labels.
        return torch.where(visible, visible_pose, prediction.detach().reshape(*prediction.shape[:-1], 6, 9))

    def pose_supervision(self, history_features, label_goal, align_weight=0.):
        label_goal = encode_goal_xy(label_goal, self.goal_xy_softsign_r0)
        label, visible = masked_sites(label_goal)
        valid = visible.squeeze(-1)
        partial_goal = torch.where(self._pose_wrist_mask[:, None],
                                   label_goal.unflatten(-1, (6, 10)), 0.).flatten(-2)
        if self.pose_completer_single:
            full_loss = pose_mse(self.pose_completer(history_features, label_goal), label, valid)
            partial_loss = pose_mse(self.pose_completer(history_features, partial_goal), label, valid)
            return full_loss, partial_loss, full_loss.new_zeros(())
        z_full = self.pose_encoder(history_features, label_goal)
        z_partial = self.pose_encoder(history_features, partial_goal)
        # Full/Partial are paired views of the same native reference frame.
        # For synthetic clips, supervise only the sites with genuine labels.
        full_loss = pose_mse(self.pose_decoder(z_full), label, valid)
        partial_loss = pose_mse(self.pose_decoder(z_partial), label, valid)
        align = (latent_alignment(z_partial, z_full, valid.all(-1))
                 if align_weight else full_loss.new_zeros(()))
        return full_loss, partial_loss, align

    def features(self, history, urr_goal):
        current = history[:, -1, :]
        h = self.encode_history(history)
        r0 = self.goal_xy_softsign_r0
        encoded_goal = encode_goal_xy(urr_goal, r0)
        if not self.pose_head:
            wrist = self.fk.wrist_residual(current[:, :18], urr_goal)
            if r0:
                wrist = encode_position_xy(wrist.reshape(*wrist.shape[:-1], 2, 9), r0).flatten(-2)
            return torch.cat((self.obs_normalizer(current), h, encoded_goal, wrist), -1)
        mode = self.pose_action_features
        features = (self.obs_normalizer(current), h)
        if not self.pose_completer_single:
            z = self.pose_encoder(h, encoded_goal)
        goal, visible = masked_sites(urr_goal)
        p, r = self.fk(current[:, :18])
        tail = ()
        if mode in ('full', 'z_only', 'completed_residual_wrist', 'residual_wrist_z'):
            clean_goal = torch.cat((goal, visible.to(goal.dtype)), -1).flatten(-2)
            wrist = self.fk.wrist_residual_from_pose(p, r, clean_goal)
            if r0:
                wrist = encode_position_xy(wrist.reshape(*wrist.shape[:-1], 2, 9), r0).flatten(-2)
            tail = (wrist,)
        if mode in POSE_ACTION_Z_MODES:
            # A scaled straight-through estimator changes backward only.
            scale = self.pose_z_rl_grad_scale
            action_z = z.detach() if scale == 0 else z.detach() + scale * (z-z.detach())
            if mode == 'z_only':
                return torch.cat((*features, action_z, *tail), -1)
            tail = (*tail, action_z)

        prediction = (self.pose_completer(h, encoded_goal) if self.pose_completer_single else self.pose_decoder(z))
        completed = self.complete_pose(encoded_goal, prediction)
        measured = torch.cat((p, rot6d(r)), -1)
        residual = completed-measured
        if r0:
            # Visible: subtract in meters before encoding. Hidden: completion
            # already lives in encoded coordinates; compare in that same space.
            residual = torch.where(visible, encode_position_xy(goal-measured, r0),
                                   completed-encode_position_xy(measured, r0))
        if mode in ('completed_so3_residual', 'so3_residual_z', 'measured_so3_residual_z'):
            target_rotation = from_rot6d(completed[..., 3:9])
            relative_rotation = r.transpose(-1, -2) @ target_rotation
            residual = torch.cat((residual[..., :3], rot6d(relative_rotation)), -1)
        if mode == 'measured_so3_residual_z':
            features = (*features, measured.flatten(-2))
        elif mode not in ('residual_only', 'residual_wrist_z', 'so3_residual_z'):
            features = (*features, completed.flatten(-2))
        return torch.cat((*features, residual.flatten(-2), *tail), -1)

    def forward(self, state_history, urr_goal):
        residual=self.decoder(self.features(state_history,urr_goal))
        # Absolute command: neither a_prev nor measured-q autoregression.
        mid=(self.fk.lower+self.fk.upper)*.5
        half=(self.fk.upper-self.fk.lower)*.5
        q=mid+half*residual[:,UPPER_ACTION].tanh()
        return torch.cat((residual[:,BASE_ACTION],q),-1)

    def commands(self, raw):
        # Absolute MIT commands, never q_ref + delta.
        base=raw[...,BASE_ACTION].tanh()*self.base_scale
        return torch.cat((base,raw[...,UPPER_ACTION]),-1)


class WorldModel(nn.Module):
    """Free-root native state and previous action; predict 24 velocity deltas."""
    def __init__(self, *, privileged_base_dr=False, upper_shaper=False, upper_dr=False):
        super().__init__()
        self.register_buffer('base_scale',torch.tensor(BASE_COMMAND_SCALE))
        self.privileged_base_dr = privileged_base_dr
        self.upper_shaper = upper_shaper
        self.upper_execution = upper_shaper or upper_dr
        self.has_context = privileged_base_dr or self.upper_execution
        if self.upper_execution:
            self.register_buffer("upper_bounds", upper.limits(), persistent=False)
        if privileged_base_dr:
            self.register_buffer('base_context_scale', context_scale(), persistent=False)
        self.state_normalizer=EmpiricalNormalizer(WM_REP_DIM)
        self.action_normalizer=EmpiricalNormalizer(WM_ACTION_DIM)
        self.delta_normalizer=EmpiricalNormalizer(NV)
        self.dynamics=mlp([WM_REP_DIM+WM_ACTION_DIM+(CONTEXT_DIM if privileged_base_dr else 0)+(upper.CONTEXT_DIM if self.upper_execution else 0),2048,2048,2048,NV])
        nn.init.zeros_(self.dynamics[-1].weight)
        nn.init.zeros_(self.dynamics[-1].bias)

    @staticmethod
    def representation(state):
        assert state.shape[-1]==WM_STATE_DIM
        p,r=world_pose(state)
        dq=state[...,WM_QVEL]
        # Translation/heading invariant, but retain height and gravity direction.
        return torch.cat((body_linear(dq,r),dq[...,3:6],p[...,2:3],r[...,2,:],
                          state[...,UPPER_Q],dq[...,UPPER_DQ],state[...,WM_PREVIOUS]),-1)

    @staticmethod
    def sensor(state):
        dq=state[...,WM_QVEL]
        return torch.cat((state[...,UPPER_Q],dq[...,UPPER_DQ],dq[...,3:6],state[...,WM_PREVIOUS]),-1)

    @staticmethod
    def body_velocity(state):
        return body_linear(state[...,WM_QVEL],world_pose(state)[1])

    @staticmethod
    def velocity_delta(state,next_state):
        dv=next_state[...,WM_QVEL]-state[...,WM_QVEL]
        return torch.cat((body_linear(dv,world_pose(state)[1]),dv[...,3:]),-1)

    def proc(self, action):
        # Body-frame input is yaw-invariant; the plant rotates it when actuating.
        return torch.cat((action[...,BASE_ACTION].tanh()*self.base_scale,action[...,UPPER_ACTION]),-1)

    def execution(self, action, context):
        command = self.proc(action)
        if not self.has_context:
            return command, None
        base, target = command[..., BASE_ACTION], command[..., UPPER_ACTION]
        successors = []
        if self.privileged_base_dr:
            base, next_base = imagined_execution(base, context[..., :CONTEXT_DIM])
            successors.append(next_base)
        if self.upper_execution:
            upper_context = context[..., -upper.CONTEXT_DIM:]
            previous, current, next_upper = upper.execute(target, upper_context, self.upper_bounds, shaper=self.upper_shaper)
            # Tick-rate dynamics see a duration-weighted target; the native
            # servo sees the exact switch, not this approximation.
            target = upper.effective_target(previous, current, upper_context[..., :1])
            successors.append(next_upper)
        return torch.cat((base, target), -1), torch.cat(successors, -1)

    def forward(self,state,action,context=None):
        rep=self.representation(state)
        command,next_context=self.execution(action,context)
        features=(self.state_normalizer(rep),self.action_normalizer(command))
        if self.privileged_base_dr:
            features=(*features,normalize_context(context[..., :CONTEXT_DIM],self.base_context_scale))
        if self.upper_execution:
            features=(*features,upper.normalize(context[..., -upper.CONTEXT_DIM:], self.upper_bounds))
        delta=self.dynamics(torch.cat(features,-1))
        delta=delta*(self.delta_normalizer.std+.01)
        r=world_pose(state)[1]
        world_delta=torch.cat(((r@delta[...,:3,None]).squeeze(-1),delta[...,3:]),-1)
        q,dq=state[...,:NQ],state[...,WM_QVEL]
        integrated=dq+.55*world_delta
        q_next=torch.cat((q[...,:3]+DT*integrated[...,:3],
                          integrate_quaternion(q[...,3:7],integrated[...,3:6],DT),
                          q[...,UPPER_Q]+DT*integrated[...,UPPER_DQ]),-1)
        # The actor observes the issued action, never the executed target.
        state=torch.cat((q_next,dq+world_delta,action),-1)
        return (state,next_context) if self.has_context else state

    def rollout_loss(self,current,actions,future,context=None):
        state=current[:,0]
        losses=[];delta_losses=[];state_losses=[]
        for t in range(7):
            old=state
            if self.has_context:
                state,context=self(state,actions[:,t],context)
            else:
                state=self(state,actions[:,t])
            actual=future[:,t]
            label_delta=self.velocity_delta(current[:,t],actual)
            predicted_delta=self.velocity_delta(old,state)
            de=self.delta_normalizer(predicted_delta)-self.delta_normalizer(label_delta)
            se=self.state_normalizer(self.representation(state))[...,:-ACTION_DIM]-self.state_normalizer(self.representation(actual))[...,:-ACTION_DIM]
            delta_losses.append(de.square().mean());state_losses.append(se.square().mean())
            # Score integrated root pose, including XYZ and full orientation:
            # the translation-invariant input representation omits both and
            # cannot serve as a complete rollout supervision target.
            # Balanced root auxiliary; preserve unit-variance delta/state
            # supervision instead of starving upper-joint velocity Jacobians.
            p,pred_r=world_pose(state)
            ap,actual_r=world_pose(actual)
            root_pos=(p-ap)/.05
            from .kinematics import rot6d
            root_ori=(rot6d(pred_r)-rot6d(actual_r))/.05
            dynamics_loss=.5*(de.square().mean()+se.square().mean())
            root_loss=.25*(root_pos.square().mean()+root_ori.square().mean())
            losses.append(dynamics_loss+root_loss)
        return torch.stack(losses).mean(),torch.stack(delta_losses).mean(),torch.stack(state_losses).mean()


class Critic(nn.Module):
    def __init__(self,config):
        super().__init__()
        extra = CONTEXT_DIM if config.privileged_base_dr else 0
        if config.upper_execution:
            extra += upper.CONTEXT_DIM
            self.register_buffer('upper_bounds', upper.limits(), persistent=False)
        if config.privileged_base_dr:
            self.register_buffer('base_context_scale', context_scale(), persistent=False)
        self.net=mlp([WM_REP_DIM+60+extra+(FULL_POSE_DIM if config.pose_critic else 0),256,128,1])
        self.obs_normalizer=EmpiricalNormalizer(WM_REP_DIM+60)
        self.config=config

    @property
    def _v_max(self):
        return self.config.max_step_reward/(1-self.config.gamma)

    def inputs(self, representation, goal):
        assert goal.shape[-1] == 60
        return torch.cat((representation, encode_goal_xy(goal, self.config.goal_xy_softsign_r0)), -1)

    def forward(self,state,goal,context=None,true_full_pose=None):
        normalized=self.obs_normalizer(self.inputs(WorldModel.representation(state), goal))
        # Visibility bits are categorical, not continuous measurements. A
        # TRAIN-constant 1 bit otherwise turns a legitimate dropped goal into
        # -100 under std+0.01, an artificial critic OOD extrapolation.
        # Keep masked poses exactly zero after centering as well as before it.
        # All nine continuous coordinates of a hidden site are absent, not a
        # measurement of a zero pose. TRAIN-only Full moments cannot whiten
        # the zero sentinel (constant rotation axes otherwise become -100).
        sites=goal[..., :60].reshape(*goal.shape[:-1], 6, 10)
        poses=normalized[...,WM_REP_DIM:].reshape(*goal.shape[:-1],6,10)[...,:9]
        normalized=torch.cat((normalized[...,:WM_REP_DIM],
            torch.cat((poses*sites[...,9:10],sites[...,9:10]),-1).flatten(-2)),-1)
        if self.config.pose_critic:
            assert true_full_pose is not None and true_full_pose.shape[-1] == FULL_POSE_DIM
            if (r0 := self.config.goal_xy_softsign_r0):
                true_full_pose = encode_position_xy(true_full_pose.unflatten(-1, (6, 9)), r0).flatten(-2)
            normalized = torch.cat((normalized, true_full_pose), -1)
        if self.config.privileged_base_dr:
            normalized=torch.cat((normalized,normalize_context(context[..., :CONTEXT_DIM],self.base_context_scale)),-1)
        if self.config.upper_execution:
            normalized=torch.cat((normalized,upper.normalize(context[..., -upper.CONTEXT_DIM:], self.upper_bounds)),-1)
        return self.net(normalized).squeeze(-1)


def modality_dropout(goal, probability=.5, generator=None):
    g=goal.reshape(-1,6,10).clone()
    keep=torch.ones_like(g[...,-1])
    ids=[0,3,4,5]
    keep[:,ids]=(torch.rand((len(g),4),device=g.device,generator=generator)>probability).to(g.dtype)
    return (g*keep[...,None]).flatten(1)
