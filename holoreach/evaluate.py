"""Deterministic isolated DEV + dedicated stationary Hold, Full/Partial URR."""
import os
from pathlib import Path
import numpy as np
import torch
from .config import atomic_json,output_path
from .data import ReferenceBank,Clip
from .environment import Environment, summarize_saturation
from .kinematics import rotation_angle
from .rewards import yaw_error
from .video import Video

DEV_MANIFEST=Path(os.environ.get('HOLOREACH_EVAL_MANIFEST', 'local-inputs/dev/manifest.json'))
DEV_EPISODES=1240


def stationary_hold(clip):
    mid=len(clip)//2
    arrays={k:np.repeat(v[mid:mid+1],len(clip),axis=0) for k,v in clip.arrays.items()}
    arrays['dq_ref'][:]=0
    # Hold removes all six root rates and upper rates, not just planar motion.
    arrays['native_qvel'][:]=0
    arrays['ref_root_vel'][:]=0
    arrays['v'][:]=0
    arrays['is_hold'][:]=1
    arrays['ref_vel_valid']=np.zeros_like(arrays['is_hold'])
    return Clip('hold-dev-'+clip.episode_id,'dev_hold',arrays,'eval_hold')


@torch.no_grad()
def long_range_case(bank):
    best=None
    best_distance=-1.
    for index in np.linspace(0,len(bank.rows)-1,64,dtype=int):
        try:
            clip=bank.load(int(index),start=10)
        except ValueError:
            continue
        distance=float(np.linalg.norm(np.ptp(clip.arrays['root'][:,:2],axis=0)))
        if distance>best_distance:
            best,best_distance=clip,distance
    if best is None:
        raise RuntimeError('No valid deterministic DEV travel case')
    return best,best_distance


def tracking_errors(p,r,target):
    """Per-wrist pose errors and per-tick chassis errors in output units."""
    p,r=p[:,1:3],r[:,1:3]
    rp,rr=target['root_p'],target['root_r']
    fp,fr=target['ref_root_p'],target['ref_root_r']
    diff=rp-fp
    base_wrist=((rr-fr)[:,None]@p[...,None]).squeeze(-1)+diff[:,None]
    norm=lambda x: torch.linalg.vector_norm(x,dim=-1)*1000
    angle=lambda goal: torch.rad2deg(rotation_angle(r.transpose(-1,-2)@goal[:,1:3]))
    return {'pos_mm':norm(p-target['p'][:,1:3]),'ori_deg':angle(target['r']),
            'upper_pos_mm':norm(p-target['p_local'][:,1:3]),'upper_ori_deg':angle(target['r_local']),
            'base_xy_mm':norm(diff[:,:2]),'base_yaw_deg':torch.rad2deg(yaw_error(rr,fr).abs()),
            'base_wrist_pos_mm':norm(base_wrist)}


def summarize_errors(errors):
    result={}
    for key,values in errors.items():
        name,unit=key.rsplit('_',1)
        result[f'{name}_mean_{unit}']=float(np.mean(values))
        result[f'{name}_p95_{unit}']=float(np.percentile(values,95))
    return result


def reset_slew_previous(history):
    """At episode entry compare to a stationary base and measured upper pose."""
    q = history[:, -1, :18]
    return torch.cat((torch.zeros_like(q[:, :3]), q), -1)


@torch.no_grad()
def evaluate(actor,directory,steps=2000,video_frames=0,*,upper_shaper=False,eval_base_dr=False,eval_upper_dr=False,dev_manifest=DEV_MANIFEST):
    if steps<2000:
        raise ValueError('At least 2000 evaluation steps required')
    out=output_path(directory)
    device=str(next(actor.parameters()).device)
    results={}
    video_receipt=None
    actual_steps=0
    training=actor.training
    actor.eval()
    for suite in ['dev_full','dev_partial','hold_full','hold_partial']:
        bank=ReferenceBank(dev_manifest,split='dev',seed=771)
        if len(bank.rows)!=DEV_EPISODES:
            raise ValueError(f'Expected the canonical {DEV_EPISODES} DEV episodes in {dev_manifest}, got {len(bank.rows)}')
        env=Environment(bank,1,device,base_dr=eval_base_dr,upper_shaper=upper_shaper,upper_dr=eval_upper_dr)
        travel_distance=None
        if suite.startswith('hold'):
            env.reset(0,stationary_hold(bank.sample()))
        else:
            case,travel_distance=long_range_case(bank)
            env.reset(0,case)
        initial_rsi=[env.reset_receipts[0]]
        episode_ids=set()
        errors={};slew=[];dq=[];departure=[];saturation=[]
        base_commands=[];base_velocities=[];base_distance=0.;ref_distance=0.
        previous=reset_slew_previous(env.history)
        video=Video(out/'preview.webm',env.model) if suite=='dev_full' and video_frames else None
        for t in range(steps//4):
            episode_ids.add(env.clips[0].episode_id)
            g,_=env.targets()
            clip=env.clips[0].arrays
            tick=int(env.ticks[0])
            if suite.endswith('partial'):
                g=g.reshape(1,6,10).clone()
                g[:,[0,3,4,5]]=0
                g=g.flatten(1)
            raw=actor(env.history,g)
            command=actor.commands(raw)
            prior_root=env.worlds[0].qpos[:2].copy()
            state,done=env.step(raw,command)
            saturation.append(env.last_execution_saturation)
            base_distance+=float(np.linalg.norm(env.worlds[0].qpos[:2]-prior_root))
            ref_distance+=float(np.linalg.norm(clip['root'][tick+1,:2]-clip['root'][tick,:2]))
            base_commands.append(command[:,:3].cpu().numpy())
            base_velocities.append(env.worlds[0].qvel[:2].copy())
            _,target=env.targets()
            p,r=actor.fk(state[:,:18])
            tick_errors=tracking_errors(p,r,target)
            for key,value in tick_errors.items():
                errors.setdefault(key,[]).extend(value.flatten().cpu().tolist())
            ep,ea=tick_errors['pos_mm'],tick_errors['ori_deg']
            slew.append(float(((command-previous)/.02).square().mean()))
            if suite.startswith('hold'):
                dq.extend(state[:,18:36].square().flatten().cpu().tolist())
            departure.append(bool((ep>250).any() or (ea>45).any()))
            if video is not None and t<video_frames:
                video.frame(env.worlds[0],env.clips[0],int(env.ticks[0]),dict(pos_mm=float(ep.mean()),ori_deg=float(ea.mean())))
            previous=command
            actual_steps+=1
            if done[0]:
                clip=bank.sample()
                env.reset(0,stationary_hold(clip) if suite.startswith('hold') else clip)
                initial_rsi.append(env.reset_receipts[0])
                previous=reset_slew_previous(env.history)
        if video is not None:
            video_receipt=video.close()
        results[suite]=dict(**summarize_errors(errors),
                            execution_saturation=summarize_saturation(saturation),
                            hold_dq_rms=float(np.sqrt(np.mean(dq))) if dq else None,
                            slew_rms=float(np.sqrt(np.mean(slew))),departure_rate=float(np.mean(departure)),steps=steps//4,
                            actual_base_travel_m=base_distance,ref_base_travel_m=ref_distance,base_command_rms=float(np.sqrt(np.mean(np.square(base_commands)))),
                            actual_base_speed_rms=float(np.sqrt(np.mean(np.square(base_velocities)))),
                            initial_rsi=initial_rsi,
                            evaluated_episode_ids=sorted(episode_ids),long_range_reference_displacement_m=travel_distance)
    actor.train(training)
    receipt=dict(steps=actual_steps,suites=results,video=video_receipt,dev_episodes=DEV_EPISODES,dev_manifest=str(dev_manifest),
                 isolation='DEV-only reader; no training replay/normalizer writes',
                 upper_shaper=upper_shaper,eval_base_dr=eval_base_dr,eval_upper_dr=eval_upper_dr,
                 departure_definition='either wrist >250mm or >45deg',
                 metric_frames=dict(upper='actual FK vs wrist goal in reference base frame',
                    base_wrist='measured-root wrist vs reference-root wrist, same measured joints',
                    base='native root xy and wrapped heading; travel sums within-episode planar steps, excluding resets',
                    combined='measured-root wrist vs world wrist goal'))
    atomic_json(out/'RESULT.json',receipt)
    return receipt


if __name__ == '__main__':
    import argparse
    from .checkpoint import actor_from_checkpoint

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkpoint', type=Path)
    parser.add_argument('--dev-manifest', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    if (args.output / 'RESULT.json').exists():
        parser.error('Refusing to overwrite an existing evaluation')
    torch.set_num_threads(1)
    actor = actor_from_checkpoint(torch.load(args.checkpoint, weights_only=True, map_location='cpu'))
    evaluate(actor, args.output, dev_manifest=args.dev_manifest)
