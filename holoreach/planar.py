"""Frame transforms shared by MuJoCo, Warp and the learned plant."""
import numpy as np
import torch


def rotate_twist(twist, yaw):
    """Rotate XY by yaw, leave the Z angular rate unchanged (NumPy or Torch)."""
    xp = torch if torch.is_tensor(twist) else np
    c, s = xp.cos(yaw), xp.sin(yaw)
    x, y, w = (twist[..., i] for i in range(3))
    return xp.stack((c*x-s*y, s*x+c*y, w), -1)


def rotation(yaw):
    xp = torch if torch.is_tensor(yaw) else np
    c, s = xp.cos(yaw), xp.sin(yaw)
    z = yaw*0
    return xp.stack((c,-s,z,s,c,z,z,z,z+1),-1).reshape(yaw.shape+(3,3))


def yaw_quaternion(yaw):
    xp = torch if torch.is_tensor(yaw) else np
    c, s = xp.cos(yaw*.5), xp.sin(yaw*.5)
    return xp.stack((c, s*0, s*0, s), -1)


def world_pose(q):
    """Read actual base_link pose from MuJoCo XYZ / wxyz free-joint state."""
    return q[..., :3], quaternion_rotation(q[..., 3:7])


def quaternion_rotation(quat):
    xp = torch if torch.is_tensor(quat) else np
    quat = quat / xp.linalg.norm(quat, axis=-1, keepdims=True)
    w, x, y, z = (quat[..., i] for i in range(4))
    return xp.stack((1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w),
                     2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w),
                     2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)), -1).reshape(quat.shape[:-1]+(3,3))


# cos(pi/4); same post-integration root-quaternion criterion on both backends.
TIP_RZZ = 2**-.5


def tipped(root_r):
    return root_r[..., 2, 2] < TIP_RZZ


def terminated(qpos, qvel):
    xp = torch if torch.is_tensor(qpos) else np
    return tipped(world_pose(qpos)[1]) | ~xp.isfinite(qpos).all(-1) | ~xp.isfinite(qvel).all(-1)


def episode_end(qpos, qvel, clip_end):
    """A physical termination takes precedence over a simultaneous time limit."""
    terminal = terminated(qpos, qvel)
    return terminal, clip_end & ~terminal


def body_linear(qvel, root_r):
    # Native free-joint linear velocity is in world axes; angular is body axes.
    return (qvel[..., None, :3] @ root_r).squeeze(-2)


def integrate_quaternion(quat, body_omega, dt):
    """Torch quaternion exponential in body axes, right-multiplied (wxyz)."""
    half = body_omega * (.5*dt)
    angle = torch.linalg.vector_norm(half, dim=-1, keepdim=True)
    v = half * torch.sinc(angle / np.pi)
    w = angle.cos()
    q_w, q_v = quat[..., :1], quat[..., 1:]
    result = torch.cat((q_w*w-(q_v*v).sum(-1,keepdim=True),
                        q_w*v+w*q_v+torch.linalg.cross(q_v,v,dim=-1)), -1)
    return torch.nn.functional.normalize(result, dim=-1)
