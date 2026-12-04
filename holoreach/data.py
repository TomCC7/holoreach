"""Bounded, float32 50 Hz reference pipeline over immutable WBT archives.

No bulk duplicate dataset. Each worker retains at most 16 resampled windows.
TRAIN admission is enforced before synthetic derivation; DEV is read separately.
"""
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
import json
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.spatial.transform import Rotation
import torch
from .config import BASE_Z, DT, MANIFEST, controller_spec, reference_controller_spec
from .pose_archive import PoseArchive
from .kinematics import rot6d
from .planar import yaw_quaternion


def archive_class():
    return PoseArchive


def signed_quaternions(q):
    q=np.array(q,dtype=np.float64,copy=True)
    signs=np.where((q[1:]*q[:-1]).sum(-1)<0,-1.,1.)
    q*=np.concatenate((np.ones_like(signs[:1]),np.cumprod(signs,axis=0)),axis=0)[...,None]
    return q/np.linalg.norm(q,axis=-1,keepdims=True)


def quaternion_spline(t,q,times):
    out=CubicSpline(t,signed_quaternions(q),axis=0,extrapolate=False)(times)
    norm=np.linalg.norm(out,axis=-1,keepdims=True)
    if np.any(norm<.5):
        raise ValueError('Degenerate quaternion interpolation')
    return out/norm


def quat_matrix(q):
    q=np.asarray(q)
    return Rotation.from_quat(q.reshape(-1,4)[:,[1,2,3,0]]).as_matrix().reshape(q.shape[:-1]+(3,3))


def smooth_hold_clock(times,ramp_start,ramp=1.):
    """C2 wall-time -> source-time map and its first two derivatives."""
    times=np.asarray(times,dtype=np.float64)
    x=np.clip((times-ramp_start)/ramp,0,1)
    effective=ramp_start+ramp*(x-x**3+.5*x**4)
    source=np.where(times<ramp_start,times,effective)
    rate=1-3*x*x+2*x*x*x
    acceleration=(-6*x+6*x*x)/ramp
    return source,rate,acceleration,x>=1


@dataclass
class Clip:
    episode_id: str
    split: str
    arrays: dict
    kind: str='wbt'

    def __len__(self):
        return len(self.arrays['q_ref'])

    def ref_vel_valid(self):
        valid = self.arrays.get('ref_vel_valid')
        # Clip objects embedded in old checkpoints predate the label.
        return 1.0 - self.arrays['is_hold'] if valid is None else valid

    def smooth_hold_mask(self, tick=slice(None)):
        hold = self.arrays['is_hold'][tick]
        return hold if self.kind == 'smooth_hold' else np.zeros_like(hold)


class ReferenceBank:
    def __init__(self,manifest=MANIFEST,split='train',seed=20261116):
        with open(manifest) as stream:
            data=json.load(stream)
        self.rows=[e for e in data['episodes'] if e.get('split')==split and not e.get('metadata',{}).get('synthetic')]
        if not self.rows:
            raise ValueError(f'No {split} episodes in {manifest}')
        directory = Path(manifest).absolute().parent
        for row in self.rows:
            path = Path(row['object_path'])
            if not path.is_absolute():
                resolved = (directory / path).resolve()
                if not resolved.is_relative_to(directory.resolve()):
                    raise ValueError(f'Archive path escapes manifest directory: {path}')
                row['object_path'] = str(resolved)
        self.split=split
        self.rng=np.random.default_rng(seed)
        self.reader=archive_class()
        self.upper=np.array(reference_controller_spec()['upper_ids'])
        self.cache=OrderedDict()
        self.samples={'wbt':0,'smooth_hold':0,'decoupled':0}
        self._cycle=[]

    def load(self,index,start=None,seconds=8.52,kind='wbt'):
        row=self.rows[index]
        if kind!='wbt' and self.split!='train' and kind!='eval_hold':
            raise ValueError('Synthetic training inputs must originate in TRAIN')
        n=int(round(seconds/DT))+1
        source_n=int(round(seconds/.01))+1
        lo=max(10,int(row['metadata'].get('minimum_train_start_frame',10)))
        hi=int(row['frames'])-source_n
        if hi<lo:
            raise ValueError('Clip shorter than requested physical window')
        start=int(self.rng.integers(lo,hi+1)) if start is None else int(start)
        if not lo<=start<=hi:
            raise ValueError('Warmup/boundary violation')
        key=(index,start,n,kind)
        if key in self.cache:
            self.cache.move_to_end(key)
            return self.cache[key]
        reader=self.reader(row['object_path'],cache_bytes=2*1024**2)
        raw=reader.read_window(start,source_n)
        valid=np.asarray(raw['pose_valid'])&np.asarray(raw['derivative_valid'])
        # Never bridge reset_suspicious/invalid intervals with interpolation.
        if not valid.all():
            raise ValueError('Invalid or reset-suspicious source frame in window')
        t=np.arange(source_n,dtype=np.float64)*.01
        times=np.arange(n,dtype=np.float64)*DT
        rate=np.ones(n)
        hold=np.zeros(n)
        if kind in ('smooth_hold','eval_hold'):
            # C2 time warp: velocity 1 -> 0 with zero endpoint acceleration.
            ramp_start=max(.5,seconds-2.5)
            times,rate,_,held=smooth_hold_clock(times,ramp_start)
            hold=held.astype(float)
        q=np.asarray(raw['native_qpos'])[:,7+self.upper]
        # Archive dq is backward-difference, not an analytical knot derivative.
        spline=CubicSpline(t,q,axis=0,bc_type='not-a-knot',extrapolate=False)
        pos_spline=CubicSpline(t,raw['p'],axis=0,extrapolate=False)
        p=pos_spline(times)
        v=pos_spline(times,1)*rate[:,None,None]
        r=quat_matrix(quaternion_spline(t,raw['r'],times))
        root=CubicSpline(t,np.asarray(raw['native_qpos'])[:,:3],axis=0)(times)
        root_r=quat_matrix(quaternion_spline(t,np.asarray(raw['native_qpos'])[:,3:7],times))
        root_q=quaternion_spline(t,np.asarray(raw['native_qpos'])[:,3:7],times)
        fp=CubicSpline(t,raw['fp'],axis=0)(times)
        fp_r=Rotation.from_euler('z',fp[:,2]).as_matrix()
        footprint=np.concatenate((fp[:,:2],np.zeros((n,1))),-1)
        p=np.concatenate((p,footprint[:,None,:]),1)
        r=np.concatenate((r,fp_r[:,None,:,:]),1)
        fpv=CubicSpline(t,raw['fp'],axis=0)(times,1)
        fpv[:,2]=0
        v=np.concatenate((v,(fpv*rate[:,None])[:,None,:]),1)
        root_spline=CubicSpline(t,np.asarray(raw['native_qpos'])[:,:3],axis=0,extrapolate=False)
        root_quat_spline=CubicSpline(t,signed_quaternions(np.asarray(raw['native_qpos'])[:,3:7]),axis=0,extrapolate=False)
        quat_raw=root_quat_spline(times)
        quat_dot=root_quat_spline(times,1)
        quat_norm=np.linalg.norm(quat_raw,axis=-1,keepdims=True)
        quat_dot=(quat_dot-root_q*np.sum(root_q*quat_dot,axis=-1,keepdims=True))/quat_norm
        # 2 * vec(conjugate(root_q) * root_q_dot): body-frame angular rate.
        w,xyz=root_q[:,:1],root_q[:,1:]
        dw,dxyz=quat_dot[:,:1],quat_dot[:,1:]
        omega=2*(w*dxyz-dw*xyz-np.cross(xyz,dxyz))
        ref_root_vel=np.concatenate((root_spline(times,1),omega),axis=-1)*rate[:,None]
        arrays=dict(q_ref=spline(times),dq_ref=spline(times,1)*rate[:,None],p=p,r=r,v=v,
                    root=root,root_r=root_r,root_q=root_q,ref_root_vel=ref_root_vel,
                    is_hold=hold,ref_vel_valid=1.0-hold,is_decoupled_synthetic=np.zeros(n),reward_mask=np.ones((n,6)))
        if kind=='decoupled':
            # Six base-arm decoupling families. Wrist targets remain world-fixed.
            family=int(self.rng.integers(8))
            u=np.arange(n)*DT
            move=.08*np.sin(.5*u)**2
            axes=((1,0,0),(0,1,0),(0,0,1),(1,1,0),(1,0,1),(0,1,1),(0,0,0),(0,0,0))[family]
            arrays['root']=np.repeat(root[:1],n,0)
            arrays['root'][:,:2]+=move[:,None]*np.asarray(axes[:2])[None,:]
            yaw=move*axes[2]
            arrays['root_r']=np.einsum('tij,jk->tik',Rotation.from_euler('z',yaw).as_matrix(),root_r[0])
            arrays['root_q']=Rotation.from_matrix(arrays['root_r']).as_quat()[:,[3,0,1,2]]
            arrays['p']=np.repeat(p[:1],n,0)
            arrays['r']=np.repeat(r[:1],n,0)
            arrays['v']=np.zeros_like(v)
            arrays['is_decoupled_synthetic']=np.ones(n)
            arrays['reward_mask'][:,[0,3,4]]=0
            # A moving footprint makes decoupling a task, not an unused root
            # trajectory: wrists remain world-fixed while the base must move.
            arrays['p'][:,5,:2]=arrays['root'][:,:2]
            arrays['p'][:,5,2]=0
            arrays['r'][:,5]=arrays['root_r']
            arrays['v'][:,5,:2]=np.gradient(arrays['root'][:,:2],DT,axis=0)
            arrays['q_ref']=np.repeat(arrays['q_ref'][:1],n,0)
            arrays['dq_ref']=np.zeros_like(arrays['dq_ref'])
            if family>=6:
                # Kinematically reachable joint-boundary reaches. These are
                # simulation references, not collision-certified robot plans.
                from .kinematics import Kinematics
                fk=Kinematics()
                initial=arrays['q_ref'][0].copy()
                endpoint=initial.copy()
                shoulder=4 if family==6 else 11
                lower,upper=np.asarray(controller_spec()['lower']),np.asarray(controller_spec()['upper'])
                joint=shoulder+int(self.rng.integers(4))
                endpoint[joint]=(lower[joint]+.02*(upper[joint]-lower[joint])) if self.rng.random()<.5 else (upper[joint]-.02*(upper[joint]-lower[joint]))
                x=np.clip(u/2.,0,1)
                ramp=10*x**3-15*x**4+6*x**5
                q_boundary=initial[None,:]+ramp[:,None]*(endpoint-initial)[None,:]
                with torch.no_grad():
                    pb,rb=fk(torch.as_tensor(q_boundary,dtype=torch.float32))
                arrays['p']=np.einsum('ij,tsj->tsi',root_r[0],pb.numpy())+root[0,None,:]
                arrays['r']=np.einsum('ij,tsjk->tsik',root_r[0],rb.numpy())
                arrays['v']=np.gradient(arrays['p'],DT,axis=0)
                arrays['q_ref']=q_boundary
                arrays['dq_ref']=(30*x*x-60*x**3+30*x**4)[:,None]/2.*(endpoint-initial)[None,:]
            arrays['ref_root_vel'][:]=0
            arrays['ref_root_vel'][:,:3]=np.gradient(arrays['root'],DT,axis=0)
            # R(t) = Rz(yaw(t)) @ R(0); convert world-z rate to body axes.
            yaw_rate=.04*np.sin(u)*axes[2]
            arrays['ref_root_vel'][:,3:6]=yaw_rate[:,None]*arrays['root_r'][:,2,:]
        # Project only the native reset state; retain original Cartesian task labels.
        r=arrays['root_r']
        v=arrays['ref_root_vel']
        yaw=np.unwrap(np.arctan2(r[:,1,0],r[:,0,0]))
        x=r[:,:,0]
        dx=np.cross((r@v[:,3:,None]).squeeze(-1),x)
        yaw_rate=(x[:,0]*dx[:,1]-x[:,1]*dx[:,0])/(x[:,:2]**2).sum(-1)
        arrays['native_qpos']=np.column_stack((arrays['root'][:,:2],np.full_like(yaw,BASE_Z),
                                             yaw_quaternion(yaw),arrays['q_ref']))
        arrays['native_qvel']=np.column_stack((v[:,:2],np.zeros((len(yaw),3)),yaw_rate,arrays['dq_ref']))
        arrays={k:np.asarray(a,dtype=np.float32) for k,a in arrays.items()}
        if not all(np.isfinite(a).all() for a in arrays.values()):
            raise ValueError('Nonfinite reference')
        clip=Clip(row['id'],self.split,arrays,kind)
        self.cache[key]=clip
        while len(self.cache)>16:
            self.cache.popitem(last=False)
        return clip

    def sample(self,seconds=8.52,kind=None):
        if kind is None:
            if self.split!='train':
                kind='wbt'
            else:
                if not self._cycle:
                    self._cycle=list(self.rng.permutation(['wbt']*17+['smooth_hold']*2+['decoupled']))
                kind=str(self._cycle.pop())
        for _ in range(256):
            index=int(self.rng.integers(len(self.rows)))
            try:
                clip=self.load(index,seconds=seconds,kind=kind)
                if kind in self.samples:
                    self.samples[kind]+=1
                return clip
            except ValueError:
                continue
        raise RuntimeError('No valid window found in 256 attempts')


def observation_mask(reward_mask, partial):
    """Hide non-wrist sites without changing the clip's reward labels."""
    wrists=reward_mask.new_tensor([0,1,1,0,0,0])
    return torch.where(partial[...,None],reward_mask*wrists,reward_mask)


def goal_features(p,r,mask):
    mask=mask[...,None]
    return torch.cat((p*mask,rot6d(r)*mask,mask),-1).flatten(-2)


def frame(clip,tick,base_pos,base_rotation,device='cpu'):
    """World reference -> current actual base_link, not reference base_link."""
    a=clip.arrays
    p=torch.as_tensor(a['p'][tick],device=device)
    r=torch.as_tensor(a['r'][tick],device=device)
    rt=base_rotation.transpose(-1,-2)
    p=(rt@(p-base_pos).unsqueeze(-1)).squeeze(-1)
    r=rt@r
    mask=torch.as_tensor(a['reward_mask'][tick],device=device)
    goal=goal_features(p,r,mask)
    out={k:torch.as_tensor(a[k][tick],device=device) for k in ['q_ref','is_hold','is_decoupled_synthetic','reward_mask']}
    out.update(ref_vel_valid=torch.as_tensor(clip.ref_vel_valid()[tick],device=device),
               is_smooth_hold=torch.as_tensor(clip.smooth_hold_mask(tick),device=device),
               p=p,r=r,v=(rt@torch.as_tensor(a['v'][tick],device=device).unsqueeze(-1)).squeeze(-1))
    return goal,out
