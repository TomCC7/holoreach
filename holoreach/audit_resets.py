"""Broad TRAIN/DEV reset reachability and bounded retry audit."""
import argparse
import numpy as np
import mujoco
from .config import output_path,atomic_json,load_model,controller_spec
from .data import ReferenceBank
from .evaluate import DEV_MANIFEST
from .environment import Environment
from .rsi import align_wrists
from .train import source_digest


def main():
    p=argparse.ArgumentParser();p.add_argument('--output',required=True);a=p.parse_args()
    out=output_path(a.output);rng=np.random.default_rng(20261117)
    rows=[];model=load_model();data=mujoco.MjData(model);spec=controller_spec()
    for split in ('train','dev'):
        bank=ReferenceBank(seed=812) if split=='train' else ReferenceBank(DEV_MANIFEST,split='dev',seed=812)
        env=Environment(bank,1)
        for k in range(256):
            for attempt in range(100):
                try:
                    clip=bank.load(int(rng.integers(len(bank.rows))))
                    break
                except ValueError:
                    pass
            else:
                raise RuntimeError('No valid clip window')
            tick=int(rng.integers(len(clip)))
            mujoco.mj_resetData(model,data)
            data.qpos[:]=clip.arrays['native_qpos'][tick]
            data.qvel[:]=clip.arrays['native_qvel'][tick]
            direct=align_wrists(model,data,spec,clip,tick)
            env.reset(0,clip,tick)
            rows.append(dict(split=split,episode_id=clip.episode_id,tick=tick,direct=direct,reset=env.reset_receipts[0]))
        print(split,'complete',flush=True)
    result=dict(passed=len(rows)==512 and all(r['reset']['passed'] or r['reset']['fallback'] for r in rows),
        source_digest=source_digest(),samples=len(rows),direct_passed=sum(r['direct']['passed'] for r in rows),
        retries=sum(r['reset']['attempts']-1 for r in rows),fallbacks=sum(r['reset']['fallback'] for r in rows),reset_crashes=0,
        correction_max_rad=max(r['direct']['upper_q_correction_max_rad'] for r in rows),rows=rows)
    atomic_json(out/'rsi_receipt.json',result)
    print({k:v for k,v in result.items() if k!='rows'})
    return 0 if result['passed'] else 2


if __name__=='__main__':
    raise SystemExit(main())
