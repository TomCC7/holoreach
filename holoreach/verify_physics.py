"""Bounded headless 6-DoF acceptance: python -m holoreach.verify_physics."""
import json

import mujoco as mj
import numpy as np
import torch
from scipy.spatial.transform import Rotation

from .config import DT, NQ, NV, UPPER_Q, WM_STATE_DIM, load_model
from .data import ReferenceBank
from .environment import Environment, upper_gravity_feedforward
from .planar import body_linear, world_pose, yaw_quaternion
from .policy import WorldModel


def floor_contacts(model, data):
    floor = model.geom('r1pro_floor').id
    return [(max(c.geom), float(c.dist)) for c in data.contact if floor in c.geom]


def tilt(data):
    return float(np.degrees(np.arccos(np.clip(world_pose(data.qpos)[1][2, 2], -1, 1))))


def rest_and_drive():
    model = load_model()
    data = mj.MjData(model)
    # Use position servos for nominal upper posture, and zero drive for rest.
    result = {}
    for name, twist in [('rest', [0, 0, 0]), ('vx', [.6, 0, 0]),
                        ('vy', [0, .5, 0]), ('yaw', [0, 0, .7])]:
        mj.mj_resetData(model, data)
        data.qpos[3:7] = yaw_quaternion(np.array(1.04))
        trace, clearances = [], []
        for i in range(1500):
            if i % 10 == 0:
                data.ctrl[18:] = twist
                upper_gravity_feedforward(model, data)
            mj.mj_step(model, data)
            _, r = world_pose(data.qpos)
            # Velocity servo measures the offset drive site, not base_link.
            velocity = body_linear(data.qvel, r) + np.cross(data.qvel[3:6], model.site('base_drive').pos)
            trace.append([data.qpos[2], tilt(data), *velocity[:2], data.qvel[5]])
            contacts = floor_contacts(model, data)
            clearances.extend(z for _, z in contacts)
            if i >= 1000 and name == 'rest':
                assert {model.geom(j).name for j, _ in contacts} == {'tire_1', 'tire_2', 'tire_3'}
        trace = np.array(trace)
        tail = trace[-500:]
        rates = tail[:, 2:]
        error, jitter = np.abs(rates.mean(0) - twist).max(), rates.std(0).max()
        assert np.isfinite(trace).all() and min(clearances) >= -1e-7
        assert abs(tail[:, 0].mean()) < .002 and np.ptp(tail[:, 0]) < .00015, (name, tail[:, 0].mean(), np.ptp(tail[:, 0]))
        assert trace[:, 1].max() < 2.
        assert error < .025 and jitter < .015, (name, error, jitter)
        result[name] = dict(z_mm=float(tail[:, 0].mean()*1000),
                            z_span_mm=float(np.ptp(tail[:, 0])*1000),
                            max_tilt_deg=float(trace[:, 1].max()),
                            mean_rates=rates.mean(0).tolist(),
                            max_rate_error=float(error), max_rate_std=float(jitter),
                            min_floor_clearance_mm=min(clearances)*1000)
    return result


def step_and_stop():
    model = load_model()
    data = mj.MjData(model)
    result = {}
    for name, twist in [('forward', [1., 0, 0]), ('reverse', [-1., 0, 0]),
                        ('left', [0, .5, 0]), ('right', [0, -1., 0]),
                        ('diagonal', [np.sqrt(.5), np.sqrt(.5), .4])]:
        mj.mj_resetData(model, data)
        data.qpos[3:7] = yaw_quaternion(np.array(1.04))
        trace, clearances = [], []
        for i in range(2250):
            if i % 10 == 0:
                target = twist if 250 <= i < 950 else [0., 0., 0.]
                data.ctrl[18:] = target
                upper_gravity_feedforward(model, data)
            mj.mj_step(model, data)
            r = world_pose(data.qpos)[1]
            trace.append([tilt(data), *body_linear(data.qvel, r)[:2], r[2] @ data.qvel[3:6]])
            contacts = floor_contacts(model, data)
            assert all(model.geom(j).name in ('tire_1', 'tire_2', 'tire_3')
                       for j, _ in contacts), (name, i, contacts)
            clearances.extend(z for _, z in contacts)
        trace = np.array(trace)
        peak = trace[:, 0].max()
        tracking_error = np.abs(trace[850:950, 1:].mean(0) - twist).max()
        stopped_rate = np.abs(trace[-100:, 1:]).max()
        assert np.isfinite(trace).all() and min(clearances) >= -1e-7
        # Allow transient chassis lean, but require recovery without a body strike.
        assert peak < 20. and trace[-1, 0] < 2., (name, peak, trace[-1, 0])
        assert tracking_error < .05 and stopped_rate < .025, (name, tracking_error, stopped_rate)
        result[name] = dict(max_tilt_deg=float(peak), final_tilt_deg=float(trace[-1, 0]),
                            max_rate_error=float(tracking_error), stopped_rate=float(stopped_rate),
                            min_floor_clearance_mm=min(clearances)*1000)
    return result


def falls():
    model = load_model()
    data = mj.MjData(model)
    tires = [model.geom(f'tire_{i}').id for i in range(1, 4)]
    cases = {}
    for name, axis, direction, required in (
        ('roll_right', (1, 0, 0), (0, -1, 0), ('base_link', 'right_arm')),
        ('roll_left', (-1, 0, 0), (0, 1, 0), ('base_link', 'left_arm')),
        ('pitch_forward', (0, 1, 0), (1, 0, 0), ('base_link', 'torso_link', 'head_link')),
    ):
        mj.mj_resetData(model, data)
        # Ballasted chassis may recover from the old 37° release. Start each
        # free-fall case beyond its static support; the env's trip is separate.
        data.qpos[3:7] = Rotation.from_rotvec(np.array(axis)*np.deg2rad(50)).as_quat(scalar_first=True)
        mj.mj_forward(model, data)
        # Place the tilted robot just above its lowest tire, with no initial
        # velocity or external force. Cylinder support in the vertical axis.
        vertical = data.geom_xmat[tires].reshape(3, 3, 3)[:, 2, 2]
        radius, half_width = model.geom_size[tires, :2].T
        bottom = data.geom_xpos[tires, 2] - radius*np.sqrt(1 - vertical**2) - half_width*abs(vertical)
        data.qpos[2] += -bottom.min() + .0001
        mj.mj_forward(model, data)
        support = [np.dot(c.pos, direction) for c in data.contact if max(c.geom) in tires]
        com_outside = float(data.subtree_com[1] @ direction - max(support))
        assert com_outside > .04 and min(z for _, z in floor_contacts(model, data)) > -1e-7
        initial = tilt(data)
        clearances = {}
        peak = initial
        for _ in range(1800):
            mj.mj_step(model, data)
            peak = max(peak, tilt(data))
            for j, z in floor_contacts(model, data):
                body = model.body(model.geom_bodyid[j]).name
                clearances[body] = min(z, clearances.get(body, np.inf))
        assert tilt(data) > 75 and peak > initial + 25, (name, initial, peak, tilt(data))
        for prefix in required:
            assert any(b.startswith(prefix) for b in clearances), (name, prefix, clearances)
        assert min(clearances.values()) >= -1e-7, (name, clearances)
        cases[name] = dict(initial_deg=initial, peak_deg=peak, final_deg=tilt(data),
                           com_outside_mm=com_outside*1000,
                           min_clearance_by_body_mm={k: v*1000 for k, v in sorted(clearances.items())})
    return cases


def actuator_and_warp():
    import mujoco_warp as mjw
    import warp as wp

    model = load_model()
    data = mj.MjData(model)
    for sign in [-1, 1]:
        data.ctrl[:4] = sign*100
        mj.mj_forward(model, data)
        np.testing.assert_array_equal(data.actuator_force[:4], sign*180.)
        np.testing.assert_array_equal(data.qfrc_actuator[6:10], sign*180.)
    mj.mj_resetData(model, data)
    data.qpos[3:7] = Rotation.from_euler('xyz', [.52, -.67, 1.2]).as_quat(scalar_first=True)
    data.ctrl[18:] = [.3, -.1, .2]
    mj.mj_forward(model, data)
    # All three wrench axes rotate with the chassis even when tilted.
    np.testing.assert_allclose(world_pose(data.qpos)[1].T @ data.qfrc_actuator[:3],
                               [*data.actuator_force[18:20], 0], atol=1e-12)
    force_body = np.r_[data.actuator_force[18:20], 0.]
    torque_body = np.cross(model.site('base_drive').pos, force_body) + [0, 0, data.actuator_force[20]]
    np.testing.assert_allclose(data.qfrc_actuator[3:6], torque_body, atol=1e-12)
    with wp.ScopedDevice('cpu'):
        wm = mjw.put_model(model)
        wd = mjw.put_data(model, data, nworld=2, naconmax=1024, njmax=512)
        assert wd.qpos.shape == (2, NQ) and wd.qvel.shape == (2, NV) and wd.ctrl.shape == (2, 21)
        np.testing.assert_allclose(wd.qpos.numpy()[0], data.qpos, atol=1e-7)
        np.testing.assert_array_equal(wm.actuator_trntype.numpy(), model.actuator_trntype)
        np.testing.assert_allclose(wm.actuator_forcerange.numpy().reshape(-1, 2),
                                   model.actuator_forcerange, rtol=1e-7)
        np.testing.assert_allclose(wm.site_pos.numpy().reshape(-1, 3), model.site_pos, atol=1e-7)
    return dict(torso_limits_nm=[-180, 180], warp_layout=[list(wd.qpos.shape),
                list(wd.qvel.shape), list(wd.ctrl.shape)], warp_cuda_executed=False)


def rsi_rollout():
    bank = ReferenceBank(seed=42)
    env = Environment(bank, 2)
    max_pos = max_ori = max_lift = 0.
    for i in range(8):
        lane = i % 2
        env.reset(lane, bank.load(i, start=10), start_frame=17+i)
        receipt = env.reset_receipts[lane]
        assert receipt['passed'], receipt
        assert all(z >= -1e-7 for _, z in floor_contacts(env.model, env.worlds[lane]))
        max_pos = max(max_pos, receipt['aligned_pos_max_mm'])
        max_ori = max(max_ori, receipt['aligned_ori_max_deg'])
        max_lift = max(max_lift, receipt['floor_lift_m'])
    cmd = torch.cat((torch.tensor([[.2, .05, .1], [0., .2, -.1]]),
                     torch.tensor(np.stack([d.qpos[UPPER_Q] for d in env.worlds]), dtype=torch.float32)), -1)
    for _ in range(100):
        sensor, done = env.step(cmd, cmd)
        goal, target = env.targets()
        assert not done.any() and torch.isfinite(goal).all()
        assert target['wm_state'].shape == (2, WM_STATE_DIM)
        torch.testing.assert_close(sensor, WorldModel.sensor(target['wm_state']))
        for i, d in enumerate(env.worlds):
            mj.mj_kinematics(env.model, d)
            np.testing.assert_allclose(target['root_p'][i], d.xpos[env.base_body], atol=1e-7)
            np.testing.assert_allclose(target['root_r'][i], d.xmat[env.base_body].reshape(3, 3), atol=1e-7)
    np.testing.assert_allclose([d.time for d in env.worlds], 100*DT, atol=1e-10)
    return dict(resets=8, rollout_ticks_per_world=100, worlds=2, max_wrist_error_mm=max_pos,
                max_wrist_error_deg=max_ori, max_floor_lift_mm=max_lift*1000)


if __name__ == '__main__':
    assert not torch.cuda.is_available(), 'Run with CUDA_VISIBLE_DEVICES=""'
    print(json.dumps(dict(rest_and_drive=rest_and_drive(), step_and_stop=step_and_stop(), falls=falls(),
                         actuator_and_warp=actuator_and_warp(), rsi_rollout=rsi_rollout()), indent=2))
