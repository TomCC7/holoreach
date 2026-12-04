"""Real CPU/CUDA optimizer, FK, ABI, export, eval and shutdown smoke checks."""
import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import numpy as np
import torch
import mujoco
from .config import UPPER_Q, WM_STATE_DIM, WM_REP_DIM, output_path,atomic_json,Config
from .train import build,source_digest
from .checkpoint import save_checkpoint
from .evaluate import evaluate
from .rewards import components,joint_mask


def fk_check(actor):
    m=actor.fk
    from .config import load_model,controller_spec
    model=load_model();d=mujoco.MjData(model)
    spec=controller_spec();upper=UPPER_Q
    rng=np.random.default_rng(616)
    q=rng.uniform(np.array(spec['lower'])*.3,np.array(spec['upper'])*.3,size=(8,18)).astype(np.float32)
    qt=torch.tensor(q,device=next(actor.parameters()).device,requires_grad=True)
    p,r=m(qt)
    errors=[]
    for i,angles in enumerate(q):
        d.qpos[:]=model.qpos0
        d.qpos[upper]=angles
        mujoco.mj_forward(model,d)
        for s,name in enumerate(['chest','left_wrist','right_wrist','left_elbow','right_elbow']):
            sid=model.site(name).id
            errors.extend([float(np.abs(p[i,s].detach().cpu().numpy()-d.site_xpos[sid]).max()),float(np.abs(r[i,s].detach().cpu().numpy()-d.site_xmat[sid].reshape(3,3)).max())])
    grad=torch.autograd.grad(p.square().sum()+r.square().sum(),qt)[0]
    assert torch.isfinite(grad).all() and grad.abs().sum()>0
    maximum=max(errors)
    assert maximum<1e-6,maximum
    return dict(max_pose_absolute_error=maximum,gradient_norm=float(grad.norm()),samples=8)


def mask_check(actor):
    device=next(actor.parameters()).device
    goals=torch.ones(3,6,10,device=device)
    goals[1,[0,3,4,5],:]=0
    decoupled=torch.tensor([0.,0.,1.],device=device)
    weights=joint_mask(goals.flatten(1),decoupled)
    x=torch.full((3,18),.1,device=device,requires_grad=True)
    from .rewards import charb
    prior=.6*(weights*charb(x,.02,.50)).mean(-1)
    grad=torch.autograd.grad(prior.sum(),x)[0]
    ratio=float((grad[1]/grad[0]).mean())
    assert abs(ratio-.2)<1e-6
    assert float(prior[2].detach())==0 and float(grad[2].abs().max())==0
    return dict(full_partial_gradient_ratio=ratio,decoupled_reward=float(prior[2].detach()),decoupled_gradient_max=float(grad[2].abs().max()),denominator=18)


def signal_check(directory,device='cpu'):
    out=output_path(directory)
    log=(out/'child.log').open('w')
    command=[sys.executable,'-m','holoreach.train','--output',str(out),'--device',device,'--envs','2','--batch-size','2','--updates','20','--wm-warmup','0','--diagnostic']
    process=subprocess.Popen(command,stdout=log,stderr=subprocess.STDOUT,env=os.environ.copy())
    try:
        deadline=time.monotonic()+180
        while time.monotonic()<deadline:
            if process.poll() is not None:
                raise RuntimeError(f'Child exited before SIGTERM ({process.returncode}), see {out}/child.log')
            status=out/'status.json'
            if status.exists():
                data=json.loads(status.read_text())
                if data.get('pid')==process.pid and data.get('update',0)>=1:
                    break
            time.sleep(.1)
        else:
            raise TimeoutError('Child not ready')
        process.send_signal(signal.SIGTERM)
        code=process.wait(timeout=120)
        state=json.loads((out/'status.json').read_text())
        assert code==0 and state['state']=='stopped'
        snapshot=Path(state['checkpoint'])
        loaded=torch.load(snapshot,map_location='cpu',weights_only=False)
        assert loaded['step']==state['update']
        return dict(exit_code=code,state=state['state'],step=loaded['step'],snapshot=str(snapshot))
    finally:
        if process.poll() is None:
            process.kill();process.wait()
        log.close()


def run(device,directory):
    out=output_path(directory)
    learner=build(device,2,2)
    fk=fk_check(learner.actor)
    masks=mask_check(learner.actor)
    initial_rsi=list(learner.env.reset_receipts)
    assert all(r['passed'] for r in initial_rsi)
    if device.startswith('cuda'):
        np.testing.assert_allclose(learner.env.qpos.cpu().numpy(),np.stack([d.qpos for d in learner.env.worlds]),atol=1e-6)
    learner.collect(48)
    metrics=[]
    for _ in range(10):
        learner.collect(4)
        row=learner.update()
        metrics.append(row)
        print(json.dumps(row,allow_nan=False),flush=True)
    assert min(learner.optimizer_updates.values())>=10
    assert all(row['encoder_grad_norm']>1e-6 and row['main_encoder_grad_norm']>1e-6 and row['decoder_grad_norm']>1e-6 for row in metrics[1:])
    # Native zero output-head initialization blocks main encoder gradient only
    # on the first actor update; the auxiliary encoder path remains trainable.
    # Check the exact 202D path, including FK residual and no privileged input.
    g,_=learner.env.targets()
    features=learner.actor.features(learner.env.history,g)
    assert features.shape==(2,202)
    h=learner.env.history.detach().clone().requires_grad_(True)
    full=learner.env.targets()[1]['wm_state']
    predicted=learner.wm.sensor(learner.wm(full,learner.actor(h,g)))
    p,_=learner.actor.fk(predicted[:,:18])
    encoder_params=list(learner.actor.encoder.parameters())
    wm_params=list(learner.wm.parameters())
    derivatives=torch.autograd.grad(p.square().sum(),[h]+encoder_params+wm_params)
    assert all(torch.isfinite(d).all() for d in derivatives)
    derivative=derivatives[0]
    encoder_chain=float(torch.sqrt(sum(d.square().sum() for d in derivatives[1:1+len(encoder_params)])))
    wm_chain=float(torch.sqrt(sum(d.square().sum() for d in derivatives[1+len(encoder_params):])))
    assert derivative.abs().sum()>0 and encoder_chain>0 and wm_chain>0
    checkpoint=save_checkpoint(learner,out,export=True)
    evaluation=evaluate(learner.actor,out/'eval-10',steps=2000,video_frames=200)
    result=dict(device=device,physics='mujoco_warp_cuda' if device.startswith('cuda') else 'native_mujoco_cpu',
                gpu_name=torch.cuda.get_device_name(0) if device.startswith('cuda') else None,
                optimizer_updates=learner.optimizer_updates,metrics_last=metrics[-1],fk=fk,joint_prior=masks,
                input_stream_dims=[60,64,60,18],decoder_input=202,action_dim=21,wm_state_dim=WM_STATE_DIM,wm_rep_dim=WM_REP_DIM,wm_action_dim=21,horizon=32,wm_frames=8,
                gamma=learner.cfg.gamma,lam=learner.cfg.lam,max_step_reward=learner.cfg.max_step_reward,v_max=learner.cfg.v_max,
                history_wm_fk_gradient_norm=float(derivative.norm()),chain_encoder_gradient_norm=encoder_chain,chain_wm_gradient_norm=wm_chain,checkpoint=checkpoint,evaluation=evaluation,
                initial_rsi=initial_rsi,component_checks_passed=True,passed=True,production_ready=False,source_digest=source_digest())
    atomic_json(out/'device_receipt.json',result)
    return result


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--output',required=True)
    p.add_argument('--device',choices=['cpu','cuda:0'],required=True)
    p.add_argument('--signal-test',action='store_true')
    args=p.parse_args()
    result=run(args.device,args.output)
    if args.signal_test:
        result['sigterm']=signal_check(Path(args.output)/'sigterm',args.device)
        atomic_json(Path(args.output)/'device_receipt.json',result)
    print(json.dumps(result,indent=2,allow_nan=False))


if __name__=='__main__':
    main()
