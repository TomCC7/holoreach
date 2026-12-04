"""Learner CPU contracts; no dependency on a training GPU."""
import mujoco as mj
import numpy as np
import pytest
import torch
from scipy.spatial.transform import Rotation

from .config import BASE_ACCELERATION_LIMIT, BASE_COMMAND_SCALE, BASE_FORCE_LIMIT, DT, ROBOT_MASS, SUBSTEPS, UPPER_Q, ZERO_POSE_IZZ, load_model
from .data import ReferenceBank
from .environment import Environment, upper_gravity_feedforward
from .learner import td_lambda_labels
from .planar import episode_end, world_pose, yaw_quaternion
from .policy import WorldModel
from .rewards import base_acceleration, base_motion_excess, upright


def mass_calibration():
    model = load_model()
    data = mj.MjData(model)
    mj.mj_forward(model, data)
    base, battery = model.body('base_link'), model.body('chassis_battery')
    assert battery.parentid.item() == base.id
    assert battery.geomnum.item() == battery.jntnum.item() == 0
    mass = mj.mj_getTotalmass(model)
    base_mass, battery_mass = base.mass.item(), battery.mass.item()
    com = data.subtree_com[base.id]
    # Sum rotated central inertias and parallel-axis terms about the CoM.
    world_z = data.ximat.reshape(-1, 3, 3)[:, 2, :]
    izz = np.sum((world_z**2 * model.body_inertia).sum(-1) +
                 model.body_mass * ((data.xipos[:, :2]-com[:2])**2).sum(-1))
    np.testing.assert_allclose(mass, ROBOT_MASS, atol=1e-12, rtol=0)
    np.testing.assert_allclose([base_mass, battery_mass, com[2], izz],
                               [47.63, 33.16887862, .4281250645278228, ZERO_POSE_IZZ], atol=1e-12, rtol=0)
    np.testing.assert_allclose(data.site('base_drive').xpos, [*com[:2], 0.], atol=1e-12, rtol=0)
    return dict(total_kg=mass, base_link_kg=base_mass, battery_kg=battery_mass,
                base_plus_battery_kg=base_mass+battery_mass, com_m=com.tolist(), izz_kg_m2=izz,
                drive_limits=BASE_FORCE_LIMIT)


def test_battery_mass_com_and_inertia():
    mass_calibration()


def planar_rates(model, data):
    mj.mj_kinematics(model, data)
    mj.mj_comPos(model, data)
    mj.mj_comVel(model, data)
    mj.mj_subtreeVel(model, data)
    r = world_pose(data.qpos)[1]
    return np.r_[data.subtree_linvel[1, :2], r[2] @ data.qvel[3:6]]


def chassis_probe():
    model = load_model()
    data = mj.MjData(model)
    limits = np.asarray(BASE_FORCE_LIMIT)
    np.testing.assert_array_equal(limits, [315., 252., 16.87])
    np.testing.assert_array_equal(model.actuator_forcerange[18:], np.stack((-limits, limits), -1))
    assert model.actuator_forcelimited[18:].all() and not model.actuator_ctrllimited[18:].any()
    rows = []
    for heading in (0., np.pi/4, np.pi/2):
        for sign in (-1, 1):
            mj.mj_resetData(model, data)
            data.qpos[3:7] = yaw_quaternion(np.array(heading))
            data.ctrl[18:] = sign*3
            mj.mj_forward(model, data)
            r = world_pose(data.qpos)[1]
            np.testing.assert_allclose(data.actuator_force[18:], sign*limits, atol=1e-10)
            force = sign*np.r_[limits[:2], 0.]
            torque = np.cross(model.site('base_drive').pos, force) + [0., 0., sign*limits[2]]
            np.testing.assert_allclose(data.qfrc_actuator[:3], r @ force, atol=1e-10)
            np.testing.assert_allclose(data.qfrc_actuator[3:6], torque, atol=1e-10)
        for axis in range(3):
            mj.mj_resetData(model, data)
            data.qpos[3:7] = yaw_quaternion(np.array(heading))
            for i in range(250):
                if i % 10 == 0:
                    upper_gravity_feedforward(model, data)
                mj.mj_step(model, data)
            start = planar_rates(model, data)
            data.ctrl[18+axis] = 3.
            heading_r = world_pose(data.qpos)[1][:2, :2]
            def advance(first, last):
                for i in range(first, last):
                    if i % 10 == 0:
                        upper_gravity_feedforward(model, data)
                    mj.mj_step(model, data)
                    assert data.actuator_force[18+axis] == limits[axis]
                return planar_rates(model, data)

            dv = (advance(0, 10)-start)/DT
            initial_a = np.r_[heading_r.T @ dv[:2], dv[2]]
            v = advance(10, 175)
            r = world_pose(data.qpos)[1][:2, :2]
            dv = (advance(175, 225)-v)/.1
            accel = np.r_[r.T @ dv[:2], dv[2]]
            expected = np.eye(3)[axis]*BASE_ACCELERATION_LIMIT[axis]
            # Loaded wheel contacts and moving upper joints make the yaw
            # response differ slightly from torque / locked zero-pose Izz.
            np.testing.assert_allclose(accel, expected, atol=.02, rtol=.01)
            rows.append(dict(heading_deg=float(np.degrees(heading)), axis=axis,
                             acceleration_350_450ms=accel.tolist(), acceleration_first_tick=initial_a.tolist()))
    return rows


def test_body_frame_hard_limits_and_step_response():
    rows = chassis_probe()
    for group in (rows[3:6], rows[6:]):
        for a, b in zip(rows[:3], group):
            np.testing.assert_allclose(a['acceleration_350_450ms'], b['acceleration_350_450ms'], atol=2e-5)
            np.testing.assert_allclose(a['acceleration_first_tick'], b['acceleration_first_tick'], atol=2e-5)


def standard_steps():
    model = load_model()
    data = mj.MjData(model)
    rows = []
    for heading in (0., np.pi/2):
        for axis, target in enumerate(BASE_COMMAND_SCALE):
            for sign in (-1, 1):
                mj.mj_resetData(model, data)
                data.qpos[3:7] = yaw_quaternion(np.array(heading))
                for _ in range(25):
                    upper_gravity_feedforward(model, data)
                    mj.mj_step(model, data, nstep=SUBSTEPS)
                data.ctrl[18+axis] = sign * target
                t90, max_tilt = None, 0.
                for i in range(100):
                    upper_gravity_feedforward(model, data)
                    mj.mj_step(model, data, nstep=SUBSTEPS)
                    mj.mj_kinematics(model, data)
                    mj.mj_fwdPosition(model, data)
                    mj.mj_fwdVelocity(model, data)
                    tilt = np.degrees(np.arccos(np.clip(data.xmat[1, 8], -1, 1)))
                    max_tilt = max(max_tilt, tilt)
                    if t90 is None and sign * data.actuator_velocity[18+axis] >= .9 * target:
                        t90 = (i+1)*DT
                assert np.isfinite(data.qpos).all() and max_tilt < 45.
                assert t90 is not None
                rows.append(dict(heading_deg=float(np.degrees(heading)), axis=axis, sign=sign,
                                 t90_s=t90, max_tilt_deg=float(max_tilt)))
    return rows


def test_standard_signed_steps_do_not_tip():
    standard_steps()


def test_base_motion_penalty_quadratic_c1_and_wm_gradient():
    for on_acceleration, limits in [(False, [1.5,1.5,3.]), (True, [2.5,2.,3.])]:
        for scale, expected in ((.9,0.), (1.,0.), (1.25,-3*.25**2), (1.5,-3*.5**2)):
            x = (torch.tensor(limits)*scale).requires_grad_()
            blank = torch.zeros_like(x)
            reward = base_motion_excess(blank,x) if on_acceleration else base_motion_excess(x,blank)
            assert reward.item() == pytest.approx(expected)
            assert (x.grad if x.grad is not None else torch.autograd.grad(reward,x)[0]).tolist() == pytest.approx(
                [-2*max(scale-1,0.)/limit for limit in limits])
    wm = WorldModel()
    env = Environment(ReferenceBank(seed=42),1)
    state = env.full_state()
    action = torch.zeros(1,21,requires_grad=True)
    with torch.no_grad():
        wm.dynamics[-1].bias[0] = 20.
        wm.dynamics[-1].weight[0].normal_(std=.03)
    pred = wm(state,action)
    accel = base_acceleration(state,pred)
    reward = base_motion_excess(torch.zeros_like(accel),accel).sum()
    grad, = torch.autograd.grad(reward,action)
    assert reward < 0 and torch.isfinite(grad).all() and grad[:, :3].norm() > 0


def tipping_probe():
    env = Environment(ReferenceBank(seed=42),2)
    env.ticks[:] = [len(c)-2 for c in env.clips]
    for world, angle in zip(env.worlds, [44.,46.]):
        world.qpos[2] += 1. # isolate the angle from instantaneous floor collision
        world.qpos[3:7] = Rotation.from_euler('x',angle,degrees=True).as_quat(scalar_first=True)
        world.qvel[:] = 0.
    command = torch.cat((torch.zeros(2,3), env.full_state()[:,UPPER_Q]), -1)
    _,done = env.step(command,command)
    assert done.tolist() == [True, True]
    assert env.last_truncated.tolist() == [True, False]
    assert env.last_terminated.tolist() == [False, True]
    terminal,truncated = episode_end(torch.tensor(np.stack([d.qpos for d in env.worlds])),
                                     torch.tensor(np.stack([d.qvel for d in env.worlds])),
                                     torch.ones(2,dtype=torch.bool))
    torch.testing.assert_close(terminal, env.last_terminated)
    torch.testing.assert_close(truncated, env.last_truncated)
    return dict(angles_deg=[44,46],done=done.tolist(),terminated=terminal.tolist(),truncated=truncated.tolist())


def test_tilt_upright_and_td_bootstrap():
    flags = tipping_probe()
    angles = torch.tensor([0., .7, .8], requires_grad=True)
    c, s = angles.cos(), angles.sin()
    o, z = torch.ones_like(c), torch.zeros_like(c)
    r = torch.stack((o,z,z,z,c,-s,z,s,c),-1).reshape(-1,3,3)
    torch.testing.assert_close(upright(r), -2*(1-c))
    derivative, = torch.autograd.grad(upright(r).sum(), angles)
    torch.testing.assert_close(derivative, -2*s)
    rewards = torch.tensor([[1.,1.],[2.,2.]])
    values = torch.full_like(rewards, 10.)
    falls = torch.stack((torch.zeros(2,dtype=torch.bool), torch.tensor(flags['terminated'])))
    last = torch.tensor([4.,4.])
    labels = list(td_lambda_labels(rewards, values, last, falls, .9, 1.))
    torch.testing.assert_close(labels[0], torch.tensor([5.6,2.]))
    torch.testing.assert_close(labels[1], 1.+.9*labels[0])


if __name__ == '__main__':
    import json
    assert not torch.cuda.is_available()
    print(json.dumps(dict(mass=mass_calibration(), chassis=chassis_probe(), tilt=tipping_probe()), indent=2))
