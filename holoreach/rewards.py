"""Global hands, local body URR, and global base tracking."""
import torch
from .config import (BASE_ACTION, UPPER_ACTION, BASE_VELOCITY_LIMIT,
                     BASE_ACCELERATION_LIMIT, SUBSTEPS, WM_QVEL)
from .planar import body_linear, world_pose
from .config import (DT, WRIST_ORI_WEIGHT, WRIST_POS_WEIGHT, WRIST_POS_SCALE,
                     WRIST_ORI_SCALE, Config,
                     BASE_PLANAR_VELOCITY_WEIGHT, BASE_YAW_VELOCITY_WEIGHT,
                     BASE_POSE_WEIGHT, UPPER_AUX_WEIGHT,
                     BASE_TWIST_COMMAND_WEIGHT, BASE_TWIST_MEASURED_WEIGHT)
from .kinematics import encode_position_xy, rotation_angle
from .support import centering_rate


def charb(error, epsilon, scale):
    return 1-((error.square()+epsilon**2).sqrt()-epsilon)/scale


def fine_wrist_position(error, weight, scale):
    sq_dist=error.square().sum(dim=-1)
    return weight*torch.expm1(-.5*sq_dist/scale**2).sum(dim=-1)


def yaw_error(actual, reference):
    # Wrapped signed heading error from projections of body x axes.
    a,b=actual[..., :2,0],reference[..., :2,0]
    return torch.atan2(b[...,0]*a[...,1]-b[...,1]*a[...,0],(a*b).sum(-1))


def joint_mask(actor_goal, decoupled, partial_joint_pos_mask=Config.partial_joint_pos_mask):
    g=actor_goal.reshape(-1,6,10)[...,-1]
    weights=torch.ones((len(g),18),device=g.device,dtype=g.dtype)
    visible_scale=1.-partial_joint_pos_mask
    weights[:,:4]=partial_joint_pos_mask+visible_scale*g[:,0:1]
    weights[:,4:11]=partial_joint_pos_mask+visible_scale*g[:,3:4]
    weights[:,11:]=partial_joint_pos_mask+visible_scale*g[:,4:5]
    return weights*(1-decoupled[:,None])


def base_acceleration(state, next_state):
    # Inertial finite difference projected onto the pre-step chassis axes.
    # Differencing local linear velocities instead would count frame rotation.
    dq, ndq = state[..., WM_QVEL], next_state[..., WM_QVEL]
    before, after = world_pose(state)[1], world_pose(next_state)[1]
    dv = body_linear(ndq-dq, before)[..., :2]
    omega_after = (before.transpose(-1,-2) @ after @ ndq[..., 3:6, None]).squeeze(-1)
    dw = omega_after[..., 2:3]-dq[..., 5:6]
    return torch.cat((dv, dw), -1)/DT


def base_motion_excess(velocity, acceleration):
    # Scalar constants (no host-to-device tensors inside CUDA graph capture).
    def excess(x, limits):
        return sum((x[..., i].abs()/limit-1).relu().square() for i,limit in enumerate(limits))
    # Doubling one limit costs 1/s, ~5% of the 19.1/s tracking ceiling.
    return -excess(velocity, BASE_VELOCITY_LIMIT)-excess(acceleration, BASE_ACCELERATION_LIMIT)


def upright(root_r):
    # Smooth at all tilts, independent of the episode termination threshold.
    # At 45 degrees: ~0.586/s, ~3% of the positive tracking ceiling.
    return -2.*(1-root_r[..., 2, 2])


def servo_costs(fk, q, dq, target, *, upper_before=None, upper_after=None):
    """Tick-entry pre-clamp PD proxy (excludes separate gravity feedforward).

    With transport, score each executed target using its native dwell fraction;
    applying nonlinear costs to the averaged target would hide opposing loads.
    """
    kp, kd = fk.kp, fk.kd
    if upper_before is not None:
        kp = kp * upper_before[..., 1:2]
        kd = kd * upper_before[..., 2:3]
        target = upper_after[..., 3:21]

    def cost(cmd):
        tau = kp * (cmd - q) - kd * dq
        effort = -.02 * (tau / fk.effort).square().mean(-1)
        # Torso J1–J4 rating; independent of the ±180 N·m hard limit.
        rated = -.75 * ((tau[..., :4].abs() - 108.).relu() / 108.).square().sum(-1)
        return effort, rated

    current = cost(target)
    if upper_before is None:
        return current
    old = cost(upper_before[..., 3:21])
    dwell = upper_before[..., 0] / SUBSTEPS
    return tuple(torch.lerp(now, before, dwell) for now, before in zip(current, old))


def components(fk, state, next_state, command, previous_command, target, actor_goal, *, acceleration=None,
               upper_before=None, upper_after=None, cfg=Config(), fine_wrist_weight=None):
    q,dq=state[:,:18],state[:,18:36]
    nq,ndq=next_state[:,:18],next_state[:,18:36]
    p,r=fk(nq)
    oldp,_=fk(q)
    gp,gr=target['p'],target['r']
    synthetic=target['is_decoupled_synthetic']
    hold = target['is_hold'].float()
    if cfg.hold_damp_only_smooth_hold:
        smooth_hold = target.get('is_smooth_hold')
        hold = torch.zeros_like(hold) if smooth_hold is None else smooth_hold.float()
    # Global wrist errors expressed in the actual root frame. Orthogonal
    # re-expression preserves both metrics; the anchored targets stay live.
    wrist_error=p[:,1:3]-gp[:,1:3]
    ep_raw=torch.linalg.vector_norm(wrist_error,dim=-1)
    encode_xy=cfg.reward_xy_softsign and cfg.goal_xy_softsign_r0 > 0
    ep_reward=(torch.linalg.vector_norm(encode_position_xy(wrist_error, cfg.goal_xy_softsign_r0), dim=-1)
               if encode_xy else ep_raw)
    ea=rotation_angle(r[:,1:3].transpose(-1,-2)@gr[:,1:3])
    lp,lr=target['p_local'],target['r_local']
    ep_local=torch.linalg.vector_norm(p-lp,dim=-1)
    ea_local=rotation_angle(r.transpose(-1,-2)@lr)
    # Basic slices avoid materializing a CPU index tensor during capture.
    def non_wrist(x):
        return torch.cat((x[:, :1], x[:, 3:5]), dim=-1)
    m=non_wrist(target['reward_mask'])
    upper_aux=((charb(non_wrist(ep_local),.01,.15)+.5*charb(non_wrist(ea_local),.02,.50))*m).sum(-1)/m.sum(-1).clamp_min(1)
    footprint_visible = actor_goal.reshape(-1, 6, 10)[:, 5, -1]

    def partial_gate(scale):
        return scale + (1.0 - scale) * footprint_visible

    q_ref = target['q_ref']
    if cfg.partial_joint_pos_target == 'neutral':
        # MJCF qpos0[7:25]: 4 torso, 7 left arm, 7 right arm, all 0 rad.
        q_ref = torch.where(footprint_visible[:, None] == 0, 0., q_ref)
    g=joint_mask(actor_goal,synthetic,cfg.partial_joint_pos_mask)
    # Fixed J=18 denominator preserves the configured Partial gradient scale.
    posture=(g*charb(nq-q_ref,.02,.50)).mean(-1)
    u=command[:,UPPER_ACTION]
    pu=previous_command[:,UPPER_ACTION]
    change=(command-previous_command)/DT
    # Rotate same-tick physical world velocity into B; do not interpret a
    # moving-frame finite difference as world velocity.
    base_v=target['base_v']
    velocity=(p-oldp)/DT+base_v[:,None]+torch.linalg.cross(next_state[:,36:39,None].transpose(1,2).expand_as(p),p,dim=-1)
    overshoot=((p[:,1:3]-gp[:,1:3])*(velocity[:,1:3]-target['v'][:,1:3])).sum(-1).relu().mean(-1)
    root_r,ref_r=target['root_r'],target['ref_root_r']
    want_xy=target['ref_root_p'][:,:2]-target['root_p'][:,:2]
    yaw_err=yaw_error(ref_r,root_r)
    if encode_xy:
        want_xy=encode_position_xy(want_xy, cfg.goal_xy_softsign_r0)
    xy_norm=torch.linalg.vector_norm(want_xy,dim=-1)
    base_pose=cfg.base_pose_reward_scale*BASE_POSE_WEIGHT*(.7*charb(xy_norm,.01,cfg.base_position_scale)+.3*charb(yaw_err,.01,.20))
    ref_vel=target['ref_root_vel']
    actual_world_v=(root_r@base_v[...,None]).squeeze(-1)
    actual_yaw_rate=(root_r[:,2,:]*next_state[:,36:39]).sum(-1)
    ref_yaw_rate=(ref_r[:,2,:]*ref_vel[:,3:6]).sum(-1)
    vel_xy=torch.linalg.vector_norm(actual_world_v[:,:2]-ref_vel[:,:2],dim=-1)
    vel_yaw=actual_yaw_rate-ref_yaw_rate
    base_velocity=(BASE_PLANAR_VELOCITY_WEIGHT*(charb(vel_xy,.02,.20)-1)
                  +BASE_YAW_VELOCITY_WEIGHT*(charb(vel_yaw,.02,.4)-1))
    # Compare local chassis components. Reference linear rates arrive in
    # world axes; angular rates already use the reference chassis axes.
    base_motion=torch.cat((base_v[:,:2],next_state[:,38:39]),-1)
    ref_motion=torch.cat((body_linear(ref_vel,ref_r)[:,:2],ref_vel[:,5:6]),-1)
    base_twist=(-BASE_TWIST_COMMAND_WEIGHT*(command[:,BASE_ACTION]-ref_motion).square().mean(-1)
                -BASE_TWIST_MEASURED_WEIGHT*(base_motion-ref_motion).square().mean(-1))
    pose_scale = cfg.partial_base_tracking_scale
    vel_scale = pose_scale if cfg.partial_base_vel_scale is None else cfg.partial_base_vel_scale
    if pose_scale != 1.0:
        base_pose = base_pose * partial_gate(pose_scale)
    if vel_scale != 1.0:
        vel_gate = partial_gate(vel_scale)
        base_velocity = base_velocity * vel_gate
        base_twist = base_twist * vel_gate
    if cfg.mask_missing_ref_vel:
        valid = target.get('ref_vel_valid')
        if valid is None:  # Older targets lack the explicit label.
            valid = 1.0 - hold
        base_velocity = base_velocity * valid
        base_twist = base_twist * valid
    body = cfg.body_reward_scale * UPPER_AUX_WEIGHT * upper_aux
    if cfg.partial_body_scale != 1.0:
        body = body * partial_gate(cfg.partial_body_scale)
    limit=(fk.lower-nq).relu().square()+(nq-fk.upper).relu().square()
    effort, rated = servo_costs(fk, q, dq, u, upper_before=upper_before, upper_after=upper_after)
    out={
        'r_wrist_pos':WRIST_POS_WEIGHT*charb(ep_reward,.005,WRIST_POS_SCALE).sum(-1),
        'r_wrist_ori':WRIST_ORI_WEIGHT*charb(ea,.01,WRIST_ORI_SCALE).sum(-1),
        'r_body':body,
        'r_base_pose':base_pose,
        'r_base_vel':base_velocity,
        'r_joint_pos':cfg.joint_pos_weight*posture,
        'r_cmd_slew':-.40*((u-pu)/DT).square().mean(-1)-.10*change[:,BASE_ACTION].square().mean(-1),
        'r_overshoot':-2.*overshoot,
        'r_acc_hold_damp':-.015*((ndq-dq)/DT).square().mean(-1)-cfg.hold_damp_weight*hold*ndq.square().mean(-1),
        'r_base_twist':base_twist,
        'r_limit_effort':-2.*limit.mean(-1)+effort,
        'r_upright':upright(root_r),
        'r_base_motion_excess':base_motion_excess(base_motion, torch.zeros_like(base_motion) if acceleration is None else acceleration),
        'r_torso_rated_excess':rated,
    }
    if cfg.wrist_pos_fine_weight or fine_wrist_weight is not None:
        weight = cfg.wrist_pos_fine_weight if fine_wrist_weight is None else fine_wrist_weight
        out['r_wrist_pos_fine']=fine_wrist_position(wrist_error,weight,cfg.wrist_pos_fine_scale)
    if cfg.com_center_weight:
        xy = fk.com(nq)[..., :2]
        cx = fk.support_center[0] if cfg.com_target_x is None else cfg.com_target_x
        cy = fk.support_center[1] if cfg.com_target_y is None else cfg.com_target_y
        out['r_com_center'] = centering_rate(xy, (cx, cy), cfg.com_center_weight, cfg.com_center_scale)
    return {k:DT*v for k,v in out.items()}, {'wrist_pos':ep_raw, 'wrist_ori':ea,
                                              'upper_pos':ep_local[:,1:3], 'upper_ori':ea_local[:,1:3]}


def total(terms):
    return torch.stack(list(terms.values()),-1).sum(-1)
