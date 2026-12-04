"""Reset-only wrist projection of an approximate retarget seed.

Archive p/r are mapped G1 URR truth, not achieved R1 FK. Do not rewrite these
labels. Seed native RSI exactly, then refine only upper qpos to match wrists.
This is initialization, never an actor command or privileged actor feature.
"""
import numpy as np
import mujoco
from .config import UPPER_Q
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation


def align_wrists(model,data,spec,clip,tick):
    upper=UPPER_Q
    ids=[model.site(n).id for n in ('left_wrist','right_wrist')]
    q0=data.qpos[upper].copy()
    target_p=clip.arrays['p'][tick,1:3].astype(np.float64)
    target_r=clip.arrays['r'][tick,1:3].astype(np.float64)

    def error(q):
        data.qpos[upper]=q
        mujoco.mj_kinematics(model,data)  # IK needs FK, not contacts/dynamics
        p=(data.site_xpos[ids]-target_p).flatten()
        r=Rotation.from_matrix(target_r.transpose(0,2,1)@data.site_xmat[ids].reshape(2,3,3)).as_rotvec().flatten()
        return np.r_[10*p,r,.01*(q-q0)]

    def metrics(e):
        return float(np.linalg.norm(e[:6].reshape(2,3),axis=-1).max()*100),float(np.linalg.norm(e[6:12].reshape(2,3),axis=-1).max()*180/np.pi)

    initial=metrics(error(q0))
    if initial[0]>=.5 or initial[1]>=.1:
        lower=np.maximum(np.asarray(spec['lower']),q0-.75)
        upper_bound=np.minimum(np.asarray(spec['upper']),q0+.75)
        fit=least_squares(error,np.clip(q0,lower+1e-8,upper_bound-1e-8),
            bounds=(lower,upper_bound),max_nfev=200,ftol=1e-8,gtol=1e-8,xtol=1e-8)
        final=metrics(error(fit.x))
    else:
        final=initial
    # A reference posture can put an upper collision hull through the floor
    # even when its wheel seed is upright. Clear it before publishing a reset;
    # the wrist gate below scores the actual lifted pose and can request a retry.
    mujoco.mj_fwdPosition(model,data)
    floor=model.geom('r1pro_floor').id
    depth=min((c.dist for c in data.contact if floor in c.geom),default=0.)
    lift=-depth+1e-7 if depth < -1e-8 else 0.
    if lift:
        data.qpos[2]+=lift
        final=metrics(error(data.qpos[upper].copy()))
    result=dict(floor_lift_m=lift,native_pos_max_mm=initial[0],native_ori_max_deg=initial[1],
        aligned_pos_max_mm=final[0],aligned_ori_max_deg=final[1],
        upper_q_correction_max_rad=float(np.abs(data.qpos[upper]-q0).max()),
        passed=bool(final[0]<5 and final[1]<1))
    # Caller owns retry/fallback policy; failed reachability is data, not a
    # production-killing exception. Never rewrite target arrays.
    return result
