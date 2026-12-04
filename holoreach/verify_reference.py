"""Independent C2 and same-rate derivative audit on >=64 real TRAIN clips."""
import argparse
import hashlib
import numpy as np
from scipy.interpolate import CubicSpline
from .config import MANIFEST, DT, output_path, atomic_json
from .data import ReferenceBank, quaternion_spline


def verify(clips=64):
    if clips<64:
        raise ValueError('At least 64 clips required')
    bank=ReferenceBank(MANIFEST,seed=1106)
    records=[]
    rms=lambda x: float(np.sqrt(np.mean(np.square(x))))
    for index,row in enumerate(bank.rows):
        try:
            clip=bank.load(index,start=10)
        except ValueError:
            continue
        reader=bank.reader(row['object_path'],cache_bytes=2*1024**2)
        raw=reader.read_window(10,853)
        t=np.arange(853)*.01
        q=raw['native_qpos'][:,7+bank.upper].astype(np.float64)
        dq=raw['native_qvel'][:,6+bank.upper].astype(np.float64)
        spline=CubicSpline(t,q,axis=0,bc_type='not-a-knot',extrapolate=False)
        times=np.arange(427)*DT
        velocity=spline(times,1)
        a50=np.diff(velocity,axis=0)/DT
        knots=t[1:-1]
        eps=1e-9
        # These finite-offset differences include physical jerk/acceleration;
        # record them separately from mathematical one-sided knot limits.
        left=spline(knots-eps,2);right=spline(knots+eps,2)
        raw_acc_jump=float(np.abs(right-left).max())
        raw_vel_jump=float(np.abs(spline(knots+eps,1)-spline(knots-eps,1)).max())
        # Cubic second derivatives are linear on each interval. Extrapolating
        # +/-eps to the knot removes only genuine continuous physical change.
        left_limit=left+eps*spline(knots-eps,3)
        right_limit=right-eps*spline(knots+eps,3)
        left_v=spline(knots-eps,1)+eps*left+.5*eps**2*spline(knots-eps,3)
        right_v=spline(knots+eps,1)-eps*right+.5*eps**2*spline(knots+eps,3)
        quat=quaternion_spline(t,raw['r'],times)
        records.append(dict(episode_id=row['id'],archive_pose_sha256=reader.canonical_pose_sha256,
            knot_position_error_50hz_max=float(np.abs(clip.arrays['q_ref']-q[::2]).max()),
            knot_velocity_jump_max=float(np.abs(right_v-left_v).max()),
            knot_acceleration_jump_max=float(np.abs(right_limit-left_limit).max()),
            raw_velocity_difference_at_plus_minus_1e_minus9=raw_vel_jump,
            raw_acceleration_difference_at_plus_minus_1e_minus9=raw_acc_jump,
            velocity_50hz_rms=rms(velocity),velocity_native50_rms=rms(np.diff(q[::2],axis=0)/DT),
            velocity_diff_vs_archive_dq_rms=rms(velocity-dq[::2]),
            acceleration_50hz_rms=rms(a50),acceleration_native_50hz_rms=rms(np.diff(dq[::2],axis=0)/DT),
            acceleration_native_100hz_rms=rms(np.diff(dq,axis=0)/.01),
            acceleration_native50_position_second_difference_rms=rms(np.diff(q[::2],n=2,axis=0)/DT**2),
            quaternion_norm_error_max=float(np.abs(np.linalg.norm(quat,axis=-1)-1).max()),
            finite=bool(all(np.isfinite(a).all() for a in clip.arrays.values()))))
        if len(records)==clips:
            break
    if len(records)!=clips:
        raise RuntimeError(f'Only {len(records)} valid clips')
    maximum=lambda key:max(r[key] for r in records)
    pooled=lambda key:float(np.sqrt(np.mean([r[key]**2 for r in records])))
    result=dict(clips=len(records),train_episodes=len(bank.rows),dt=DT,
        source_manifest_sha256=hashlib.sha256(MANIFEST.read_bytes()).hexdigest(),
        interpolation='CubicSpline(q), not-a-knot; analytical dq; archive backward dq unchanged',
        finite=all(r['finite'] for r in records),records=records,
        knot_continuity_method='Exact one-sided cubic limits extrapolated from knots +/-1e-9; raw finite-offset differences reported independently')
    for k in ['knot_position_error_50hz_max','knot_velocity_jump_max','knot_acceleration_jump_max','quaternion_norm_error_max',
              'raw_velocity_difference_at_plus_minus_1e_minus9','raw_acceleration_difference_at_plus_minus_1e_minus9']:
        result[k]=maximum(k)
    for k in ['velocity_50hz_rms','velocity_native50_rms','velocity_diff_vs_archive_dq_rms',
              'acceleration_50hz_rms','acceleration_native_50hz_rms','acceleration_native_100hz_rms',
              'acceleration_native50_position_second_difference_rms']:
        result[k]=pooled(k)
    result['velocity_rms_ratio_vs_native50']=result['velocity_50hz_rms']/result['velocity_native50_rms']
    result['acceleration_rms_ratio_50_vs_native50']=result['acceleration_50hz_rms']/result['acceleration_native_50hz_rms']
    result['acceleration_rms_ratio_50_vs_native100']=result['acceleration_50hz_rms']/result['acceleration_native_100hz_rms']
    gates=dict(knot_position=result['knot_position_error_50hz_max']<1e-6,
        c1=result['knot_velocity_jump_max']<1e-6,c2=result['knot_acceleration_jump_max']<1e-6,
        velocity_parity=.95<=result['velocity_rms_ratio_vs_native50']<=1.05,
        acceleration_rms_parity_same_rate=.90<=result['acceleration_rms_ratio_50_vs_native50']<=1.10,
        acceleration_native100_accounting=.75<=result['acceleration_rms_ratio_50_vs_native100']<=1.05,
        quaternion=result['quaternion_norm_error_max']<1e-6,finite=result['finite'])
    result.update(gates=gates,acceleration_rms_parity_same_rate=gates['acceleration_rms_parity_same_rate'],passed=all(gates.values()))
    return result


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--output',required=True)
    p.add_argument('--clips',type=int,default=64)
    args=p.parse_args()
    out=output_path(args.output)
    result=verify(args.clips)
    from .train import source_digest
    result['source_digest']=source_digest()
    atomic_json(out/'reference_receipt.json',result)
    print({k:v for k,v in result.items() if k!='records'},flush=True)
    return 0 if result['passed'] else 2

if __name__=='__main__':
    raise SystemExit(main())
