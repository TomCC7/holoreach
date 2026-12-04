"""Native zero-base-command regression for stiff servo integration."""
import argparse
import numpy as np
from .planar import world_pose
import torch
import mujoco
from .data import ReferenceBank
from .evaluate import DEV_MANIFEST,stationary_hold
from .environment import Environment
from .config import output_path,atomic_json,ACTION_DIM
from .train import source_digest


def run(device,out):
    if device.startswith('cuda'):
        from .warp_environment import WarpEnvironment
        klass=WarpEnvironment
    else:
        klass=Environment
    bank=ReferenceBank(DEV_MANIFEST,split='dev',seed=771)
    env=klass(bank,1,device)
    env.reset(0,stationary_hold(bank.sample()))
    if device.startswith('cuda'):
        def plant(): return env.qpos[0].cpu().numpy().copy(),env.qvel[0].cpu().numpy().copy()
    else:
        def plant(): return env.worlds[0].qpos.copy(),env.worlds[0].qvel.copy()
    origin=plant()[0][:2]
    raw=torch.zeros(1,ACTION_DIM,device=device)
    positions=[];velocities=[];yaw=[]
    prior=origin.copy();travel=0.
    for t in range(400):
        env.step(raw,raw)
        qpos,qvel=plant()
        positions.append(qpos[:2])
        velocities.append(qvel[:2])
        yaw.append(world_pose(qpos)[1][2] @ qvel[3:6])
        travel+=float(np.linalg.norm(qpos[:2]-prior));prior=qpos[:2]
    rms=float(np.sqrt(np.mean(np.square(velocities[-100:]))))
    yaw_rms=float(np.sqrt(np.mean(np.square(yaw[-100:]))))
    net=float(np.linalg.norm(positions[-1]-origin))
    result=dict(passed=net<.01 and travel<.10 and rms<.001 and yaw_rms<.02,
        device=device,source_digest=source_digest(),integrator=str(mujoco.mjtIntegrator(env.model.opt.integrator)),
        ticks=400,seconds=8.,base_command_max=0.,net_planar_displacement_m=net,
        actual_base_travel_m=travel,late_base_speed_rms=rms,late_yaw_rate_rms=yaw_rms,
        maximum_base_speed=float(np.linalg.norm(velocities,axis=-1).max()),
        reset=env.reset_receipts[0])
    atomic_json(out/f'zero-base-{device.replace(":","-")}.json',result)
    print(result,flush=True)
    return result


def main():
    p=argparse.ArgumentParser();p.add_argument('--output',required=True)
    p.add_argument('--device',choices=['cpu','cuda:0'],required=True);a=p.parse_args()
    return 0 if run(a.device,output_path(a.output))['passed'] else 2


if __name__=='__main__':
    raise SystemExit(main())
