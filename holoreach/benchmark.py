"""Bounded steady-state RTX 3090 audit, including native collection and BPTT."""
import argparse
import time
import numpy as np
import torch
from .train import build,source_digest
from .config import output_path,atomic_json,disk_guard,PRODUCTION_CONFIG


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--output',required=True)
    p.add_argument('--envs',type=int,default=64)
    p.add_argument('--batch-size',type=int,default=64)
    p.add_argument('--wm-batch-size',type=int,default=0)
    p.add_argument('--collector-steps',type=int,default=2)
    p.add_argument('--warmup',type=int,default=12)
    p.add_argument('--measure',type=int,default=12)
    a=p.parse_args()
    out=output_path(a.output)
    learner=build('cuda:0',a.envs,a.batch_size,a.wm_batch_size)
    learner.collect(40)
    for _ in range(a.warmup):
        learner.collect(a.collector_steps)
        learner.update()
    torch.cuda.synchronize()
    durations=[];rows=[]
    for _ in range(a.measure):
        start=time.monotonic()
        learner.collect(a.collector_steps)
        row=learner.update()
        torch.cuda.synchronize()
        durations.append(time.monotonic()-start)
        rows.append(row)
    mean=float(np.mean(durations))
    peak=max(row['vram_bytes'] for row in rows)
    result=dict(device=torch.cuda.get_device_name(0),envs=a.envs,batch_size=a.batch_size,
        wm_batch_size=a.wm_batch_size,collector_steps=a.collector_steps,warmup_updates=a.warmup,measured_updates=a.measure,
        update_seconds=durations,updates_per_second=1/mean,eta_2000_updates_seconds=2000*mean,
        peak_device_vram_bytes=peak,peak_torch_vram_bytes=torch.cuda.max_memory_allocated(),
        main_encoder_gradient_norm_min=min(row['main_encoder_grad_norm'] for row in rows),
        encoder_gradient_norm_min=min(row['encoder_grad_norm'] for row in rows),
        decoder_gradient_norm_min=min(row['decoder_grad_norm'] for row in rows),
        source_digest=source_digest(),reset_receipts=learner.env.reset_receipts,
        notes='Excludes initial compile and WM warmup; includes collection and full 32-step main/aux actor, WM and critic optimization. Eval/checkpoint overhead not included.')
    # Approved fresh-data regime: 64 x 20 = 1280 transitions/update,
    # versus 128 in the historical two-tick benchmark. Do not penalize
    # collecting ten times more native transitions as optimizer regression.
    fresh=a.envs*a.collector_steps
    eta_limit=2700 if fresh>=1280 else 1200
    result['fresh_transitions_per_update']=fresh
    result['env_steps_per_second']=fresh/mean
    result['eta_limit_seconds']=eta_limit
    production=(a.envs,a.batch_size,a.wm_batch_size,a.collector_steps)==PRODUCTION_CONFIG[:4]
    if production:
        # Preserve the previous fresh-data rate floor (1280/(2700/2000)).
        # Report optimizer wall time as well; the BPTT batch is eightfold larger.
        result['eta_limit_seconds']=2700*fresh/1280
    result['production_config']=production
    result['peak_limit_bytes']=(21 if production else 14)*1024**3
    result['passed']=bool(300<=result['eta_2000_updates_seconds']<=result['eta_limit_seconds']
                           and peak<result['peak_limit_bytes'] and result['main_encoder_gradient_norm_min']>1e-6)
    result['free_disk_bytes_after']=disk_guard(out)
    atomic_json(out/'throughput_receipt.json',result)
    print({k:v for k,v in result.items() if k!='reset_receipts'},flush=True)
    return 0 if result['passed'] else 2

if __name__=='__main__':
    raise SystemExit(main())
