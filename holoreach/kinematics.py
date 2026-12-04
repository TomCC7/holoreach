"""Analytical differentiable R1 FK from the hash-checked compiled MJCF.

All online poses are base_link-relative. Only the 18 upper hinge angles enter
this graph. Constants are registered buffers and travel in compact checkpoints.
"""
import numpy as np
import torch
from torch import nn
from .config import UPPER_JOINTS, SITES, controller_spec, load_model
from .support import support_triangle


def rot6d(r):
    return r[..., :, :2].transpose(-1, -2).flatten(-2)


def encode_position_xy(features, r0):
    """Radial softsign for leading XY channels; Z and any tail pass through."""
    if r0 == 0.:
        return features
    xy = features[..., :2]
    radius = (xy.square().sum(-1, keepdim=True) + 1e-12).sqrt()
    return torch.cat((xy / (1. + radius / r0), features[..., 2:]), -1)


def from_rot6d(x):
    a, b = x[..., :3], x[..., 3:]
    a = torch.nn.functional.normalize(a, dim=-1, eps=1e-8)
    b = torch.nn.functional.normalize(b - (a*b).sum(-1, keepdim=True)*a, dim=-1, eps=1e-8)
    return torch.stack((a, b, torch.linalg.cross(a, b, dim=-1)), -1)


def rotation_angle(r):
    # atan2 is the true geodesic and has finite gradients at identity; unlike
    # acos(trace), it does not multiply an infinite derivative by zero there.
    skew = torch.stack((r[..., 2, 1]-r[..., 1, 2], r[..., 0, 2]-r[..., 2, 0],
                        r[..., 1, 0]-r[..., 0, 1]), -1) * .5
    sine = torch.linalg.vector_norm(skew, dim=-1)
    cosine = ((r.diagonal(dim1=-2, dim2=-1).sum(-1)-1)*.5).clamp(-1, 1)
    return torch.atan2(sine, cosine)


class Kinematics(nn.Module):
    def __init__(self, model=None):
        super().__init__()
        import mujoco
        m = load_model() if model is None else model
        spec = controller_spec()
        self.joints = list(range(UPPER_JOINTS.start,UPPER_JOINTS.stop))
        self.root = int(m.jnt_bodyid[0])
        self.parents = list(map(int, m.body_parentid))
        self.cols = {int(m.jnt_bodyid[j]): k for k, j in enumerate(self.joints)}
        ids = [m.site(s).id for s in SITES[:-1]]
        self.site_bodies = list(map(int, m.site_bodyid[ids]))
        needed = set(self.site_bodies)
        for b in tuple(needed):
            while b != self.root:
                b = self.parents[b]
                if b == 0:
                    raise ValueError('Tracked site not below root')
                needed.add(b)
        self.bodies = sorted(needed - {self.root})
        self._com_constants(m, mujoco)
        # Fixed wheel modules are appended outside the upper FK tree. Keep
        # the historical upper/FK buffer shape for compact actor weights.
        fk_body_count = m.body('steer_motor_link1').id
        axes = np.zeros((fk_body_count, 3), dtype=np.float32)
        for j in self.joints:
            assert np.allclose(m.jnt_pos[j], 0), 'Only zero-offset hinges admitted'
            axes[m.jnt_bodyid[j]] = m.jnt_axis[j]
        def matrices(quats):
            out=[]
            for q in quats:
                r=np.empty(9); mujoco.mju_quat2Mat(r, q); out.append(r.reshape(3,3))
            return np.asarray(out)
        for name, a in [('offset', m.body_pos[:fk_body_count]), ('rotation', matrices(m.body_quat[:fk_body_count])),
                        ('axis', axes), ('site_offset', m.site_pos[ids]),
                        ('site_rotation', matrices(m.site_quat[ids])),
                        ('lower', spec['lower']), ('upper', spec['upper']),
                        ('kp', spec['kp']), ('kd', spec['kd']), ('effort', spec['effort'])]:
            self.register_buffer(name, torch.tensor(np.array(a), dtype=torch.float32))
        # Fixed fallback for an invisible wrist, resident before graph capture.
        self.register_buffer('_identity_rot6d', torch.tensor([1., 0., 0., 0., 1., 0.]), persistent=False)

    def _com_constants(self, model, mj):
        """Fold rigid descendants into their nearest moving ancestor's inertia."""
        data = mj.MjData(model)
        mj.mj_fwdPosition(model, data)
        groups = (self.root, *self.cols)
        if not set(self.cols) <= set(self.bodies):
            raise ValueError('CoM requires FK for every upper hinge')
        mass = np.zeros(len(groups))
        moments = np.zeros((len(groups), 3))
        for b in range(1, model.nbody):
            parent = b
            while parent not in groups and parent != 0:
                if model.body_jntnum[parent]:
                    raise ValueError('Unexpected moving body in CoM model')
                parent = self.parents[parent]
            if parent == 0:
                continue
            i = groups.index(parent)
            local = (data.xipos[b] - data.xpos[parent]) @ data.xmat[parent].reshape(3, 3)
            mass[i] += model.body_mass[b]
            moments[i] += model.body_mass[b] * local
        np.testing.assert_allclose(mass.sum(), model.body_subtreemass[self.root])
        self._com_groups = groups
        _, _, center, _ = support_triangle(model, data)
        for name, value in [('support_center', center), ('_com_moments', moments / mass.sum()),
                            ('_com_mass', mass / mass.sum())]:
            self.register_buffer(name, torch.tensor(value, dtype=torch.float32), persistent=False)

    def _frames(self, q):
        eye = torch.eye(3, device=q.device, dtype=q.dtype).expand(q.shape[:-1]+(3,3))
        zero = q[..., :3]*0
        p, r = {self.root:zero}, {self.root:eye}
        for b in self.bodies:
            parent = self.parents[b]
            p[b] = p[parent]+(r[parent]@self.offset[b].unsqueeze(-1)).squeeze(-1)
            rb = r[parent]@self.rotation[b]
            if b in self.cols:
                a = self.axis[b]
                x,y,z=a.unbind(-1)
                k=torch.stack((x*0,-z,y,z,x*0,-x,-y,x,x*0)).reshape(3,3)
                angle=q[..., self.cols[b]][...,None,None]
                rb = rb@(eye+angle.sin()*k+(1-angle.cos())*(k@k))
            r[b]=rb
        return p, r, zero, eye

    def forward(self, q):
        p,r,zero,eye = self._frames(q)
        ps=[p[b]+(r[b]@self.site_offset[i].unsqueeze(-1)).squeeze(-1) for i,b in enumerate(self.site_bodies)]
        rs=[r[b]@self.site_rotation[i] for i,b in enumerate(self.site_bodies)]
        return torch.stack(ps+[zero],-2), torch.stack(rs+[eye],-3)

    def com(self, q):
        """Whole-body COM in base_link axes, from the same hinge FK as sites."""
        p,r,_,_ = self._frames(q)
        positions = torch.stack([p[b] for b in self._com_groups], -2)
        rotations = torch.stack([r[b] for b in self._com_groups], -3)
        return (positions * self._com_mass[:, None]
                + (rotations @ self._com_moments[..., None]).squeeze(-1)).sum(-2)

    def wrist_residual(self, q, goal):
        p, r = self(q)
        return self.wrist_residual_from_pose(p, r, goal)

    def wrist_residual_from_pose(self, p, r, goal):
        g=goal.reshape(*goal.shape[:-1],6,10)
        masks=g[...,1:3,9:10]
        rg=from_rot6d(torch.where(masks.bool(),g[...,1:3,3:9],self._identity_rot6d))
        relative=r[...,1:3,:,:].transpose(-1,-2)@rg
        # ABI v0.6: [left_dp3,left_dr6,right_dp3,right_dr6].
        return (torch.cat((g[...,1:3,:3]-p[...,1:3,:],rot6d(relative)),-1)*masks).flatten(-2)
