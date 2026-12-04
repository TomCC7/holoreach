"""Read-only checkpoint/real-physics diagnostic; outputs only to requested run."""
import argparse, json
from pathlib import Path
import numpy as np
import torch
from .planar import world_pose
from .config import UPPER_Q
import mujoco
from .policy import Actor, WorldModel, Critic
from .config import Config, output_path, atomic_json, ABI_ID, ABI_SHA
from .data import ReferenceBank
from .evaluate import DEV_MANIFEST, long_range_case
from .environment import Environment
from .kinematics import rotation_angle, rot6d
from .rewards import base_acceleration, components


def gradient_audit(actor,wm,critic,trajectory,index):
    actions=torch.cat([r['action'] for r in trajectory[index:index+32]],0).detach().requires_grad_()
    state=trajectory[index]['state'];previous=actor.commands(trajectory[index]['history'][:,-1,39:]);sums={}
    for t in range(32):
        row=trajectory[index+t+1]
        target={k:v.clone() for k,v in row['target'].items()}
        pre=state;old=wm.sensor(state);state=wm(state,actions[t:t+1]);np_,nr=world_pose(state)
        worldp=(target['root_r'][:,None]@target['p'].unsqueeze(-1)).squeeze(-1)+target['root_p'][:,None]
        target['p']=(nr.transpose(-1,-2)[:,None]@(worldp-np_[:,None]).unsqueeze(-1)).squeeze(-1)
        target['r']=nr.transpose(-1,-2)[:,None]@target['root_r'][:,None]@target['r']
        target['v']=(nr.transpose(-1,-2)[:,None]@target['root_r'][:,None]@target['v'].unsqueeze(-1)).squeeze(-1)
        target['root_p'],target['root_r']=np_,nr
        target['base_v']=wm.body_velocity(state)
        visible=row['goal'].reshape(1,6,10)[...,9:10]
        goal=(torch.cat((target['p'],rot6d(target['r']),target['reward_mask'][...,None]),-1)*visible).flatten(1)
        command=actor.commands(actions[t:t+1]);terms,_=components(actor.fk,old,wm.sensor(state),command,previous,target,goal, acceleration=base_acceleration(pre,state))
        for k,v in terms.items():sums[k]=sums.get(k,0)+(Config().gamma**t)*v
        previous=command
    sums['terminal']=Config().gamma**32*critic(state,goal)
    grads={k:torch.autograd.grad(v.sum(),actions,retain_graph=True)[0].detach()[:,3:21] for k,v in sums.items()}
    sums['total_reward']=sum(v for k,v in sums.items() if k!='terminal')
    grads['total_reward']=sum(v for k,v in grads.items() if k!='terminal')
    grads['total_objective']=grads['total_reward']+grads['terminal']
    reference=grads['r_wrist_ori']
    return dict(values={k:float(v.detach()) for k,v in sums.items()},norms={k:float(v.norm()) for k,v in grads.items()},orientation_cosines={k:float(torch.nn.functional.cosine_similarity(reference.flatten(),v.flatten(),dim=0)) for k,v in grads.items()})


def run(path, out):
    payload=torch.load(path,map_location='cpu',weights_only=False)
    if (payload.get('abi_id'),payload.get('abi_sha256'))!=(ABI_ID,ABI_SHA):
        raise ValueError('Checkpoint ABI mismatch; use its archived source for historical diagnostics')
    actor=Actor().eval();wm=WorldModel().eval();critic=Critic(Config()).eval()
    actor.load_state_dict(payload['actor']);wm.load_state_dict(payload['wm'])
    critic.load_state_dict(payload.get('target_critic',payload['critic']))
    records=[]
    for mode in ('full','partial'):
        bank=ReferenceBank(DEV_MANIFEST,split='dev',seed=771)
        env=Environment(bank,1)
        clip,_=long_range_case(bank);env.reset(0,clip)
        trajectory=[]; summaries=[]
        def full_state():return env.full_state()
        with torch.no_grad():
            for t in range(500):
                goal,target=env.targets()
                if mode=='partial':
                    goal=goal.reshape(1,6,10).clone();goal[:,[0,3,4,5]]=0;goal=goal.flatten(1)
                raw=actor(env.history,goal);command=actor.commands(raw)
                trajectory.append(dict(state=full_state().clone(),history=env.history.clone(),goal=goal,target=target,action=raw.clone(),qpos=env.worlds[0].qpos.copy(),qvel=env.worlds[0].qvel.copy(),tick=env.ticks.copy(),previous=env.previous.copy()))
                state,done=env.step(raw,command)
                trajectory[-1]['next']=full_state().clone()
                _,nt=env.targets();p,r=actor.fk(state[:,:18])
                summaries.append(dict(episode=env.clips[0].episode_id,ori=float(rotation_angle(r[:,1:3].transpose(-1,-2)@nt['r'][:,1:3]).mean()*180/torch.pi),pos=float((p[:,1:3]-nt['p'][:,1:3]).norm(dim=-1).mean()*1000),goal_abs=float(goal.abs().max()),q_abs=float(state[:,:18].abs().max())))
                if done[0]:env.reset(0,bank.sample())
        for index in (50,150,250,350,450):
            row=trajectory[index]; full=row['state']; predicted=[];ori_errors=[];q_errors=[]
            gradient=gradient_audit(actor,wm,critic,trajectory,index)
            records.append(dict(mode=mode,index=index,gradient_audit=gradient))
            with torch.no_grad():
                for h in range(32):
                    nxt=trajectory[index+h]
                    full=wm(full,nxt['action']);predicted.append(full)
                    _,pr=actor.fk(wm.sensor(full)[:,:18]);_,rr=actor.fk(wm.sensor(nxt['next'])[:,:18])
                    ori_errors.append(float(rotation_angle(pr[:,1:3].transpose(-1,-2)@rr[:,1:3]).mean()*180/torch.pi))
                    q_errors.append(float((full[:,UPPER_Q]-nxt['next'][:,UPPER_Q]).square().mean().sqrt()))
            action=row['action'].detach().requires_grad_(); pred=wm(row['state'],action)
            jac=torch.stack([torch.autograd.grad(pred[0,UPPER_Q.start+k],action,retain_graph=True)[0][0,3:21] for k in range(18)])
            target=row['target'];goal=row['goal']; next_sensor=wm.sensor(pred)
            terms,_=components(actor.fk,row['history'][:,-1],next_sensor,actor.commands(action),actor.commands(row['history'][:,-1,39:]),target,goal, acceleration=base_acceleration(row['state'],pred))
            grads={k:torch.autograd.grad(v.sum(),action,retain_graph=True)[0][0,3:21].detach().tolist() for k,v in terms.items()}
            v=critic(row['state'],goal);input_goal=goal.detach().requires_grad_();cv=critic(row['state'],input_goal)
            cg=torch.autograd.grad(cv.sum(),input_goal)[0]
            real=[];eps=.001
            for k in range(18):
                sides=[]
                for sign in (-1,1):
                    env.worlds[0].qpos[:]=row['qpos'];env.worlds[0].qvel[:]=row['qvel'];env.ticks[:]=row['tick'];env.previous[:]=row['previous'];env.history=row['history'].clone()
                    mujoco.mj_forward(env.model,env.worlds[0])
                    act=row['action'].clone();act[0,3+k]+=sign*eps
                    ns,_=env.step(act,actor.commands(act));sides.append(ns[0,:18].detach())
                real.append((sides[1]-sides[0])/(2*eps))
            real=torch.stack(real,1)
            g=goal.reshape(1,6,10)
            normalized=critic.obs_normalizer(torch.cat((wm.representation(row['state']),goal),-1))
            records.append(dict(mode=mode,index=index,episode=summaries[index]['episode'],real_ori_deg=summaries[index]['ori'],goal_positions=g[0,:,:3].tolist(),goal_abs_max=float(goal.abs().max()),wrist_residual_abs_max=float(actor.fk.wrist_residual(row['state'][:,UPPER_Q],goal).abs().max()),critic_value=float(v),critic_goal_gradient_norm=float(cg.norm()),critic_goal_normalized_abs_max=float(normalized[:,wm.state_normalizer.mean.numel():].abs().max()),wm_ori_error_deg={str(h):ori_errors[h-1] for h in (1,7,16,32)},wm_joint_rmse={str(h):q_errors[h-1] for h in (1,7,16,32)},wm_root_error_m=float((predicted[-1][:,:2]-trajectory[index+31]['next'][:,:2]).norm()),jacobian_relative_error=float((jac-real).norm()/real.norm()),jacobian_cosine=float(torch.nn.functional.cosine_similarity(jac.flatten(),real.flatten(),dim=0)),jacobian_wm_norm=float(jac.norm()),jacobian_real_norm=float(real.norm()),reward_action_gradient=grads))
        records.append(dict(mode=mode,summary=dict(ori_mean_deg=float(np.mean([s['ori'] for s in summaries])),pos_mean_mm=float(np.mean([s['pos'] for s in summaries])),episodes=sorted(set(s['episode'] for s in summaries)),max_goal_abs=max(s['goal_abs'] for s in summaries))))
    result=dict(checkpoint=str(path),step=payload['step'],records=records)
    atomic_json(out/f'audit-{payload["step"]}.json',result)
    print(json.dumps(result),flush=True)


def main():
    p=argparse.ArgumentParser();p.add_argument('--checkpoint',required=True);p.add_argument('--output',required=True);a=p.parse_args()
    torch.set_num_threads(2);run(Path(a.checkpoint),output_path(a.output))

if __name__=='__main__':main()
