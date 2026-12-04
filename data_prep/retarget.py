"""Pure in-memory measured G1 -> original URR poses and bounded native R1 IK."""
import hashlib
import json
from pathlib import Path
import time
import xml.etree.ElementTree as ET

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation, Slerp


DT = .01
NAMES = tuple(['torso_joint'+str(i) for i in range(1, 5)] +
              [s+'_arm_joint'+str(i) for s in ('left', 'right') for i in range(1, 8)])
SITES = ('chest', 'left_wrist', 'right_wrist', 'left_elbow', 'right_elbow')
FIELDS = {'observation.state.lower_body': 15, 'observation.state.left_arm': 7,
          'observation.state.right_arm': 7, 'observation.state.state_base_pose': 7}
WEIGHTS = dict(chest_position=20., chest_orientation=2/.35, wrist_position=10.,
               wrist_orientation=np.sqrt(1.5)/.5, elbow_direction=np.sqrt(.5)/.5,
               temporal=np.sqrt(.02)/.1, weak_neutral=np.sqrt(.002))


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _model(path):
    import mujoco
    tree = ET.parse(path)
    root = tree.getroot()
    for parent in root.iter():
        for child in list(parent):
            if child.tag in ('asset', 'geom', 'contact'):
                parent.remove(child)
    return mujoco.MjModel.from_xml_string(ET.tostring(root, encoding='unicode'))


def _runs(mask):
    edges = np.diff(np.r_[False, mask, False].astype(np.int8))
    return [[int(a), int(b)] for a, b in zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1))]


def _validate_source(arrays, source):
    if 'timestamp' not in arrays:
        raise ValueError('Missing measured timestamp')
    t = np.asarray(arrays['timestamp'], dtype=np.float64).reshape(-1)
    if (len(t) < 2 or len(t) != int(source['length']) or not np.isfinite(t).all()
            or not (np.diff(t) > 0).all()):
        raise ValueError('Source length, finite values and increasing timestamps are required')
    fps = float(source['fps'])
    if not np.isfinite(fps) or fps <= 0:
        raise ValueError('Invalid source fps')
    measured = {}
    for name, width in FIELDS.items():
        if name not in arrays:
            raise ValueError('Missing measured field: '+name)
        value = np.asarray(arrays[name], dtype=np.float64)
        if value.shape != (len(t), width) or not np.isfinite(value).all():
            raise ValueError('Invalid measured field: '+name)
        measured[name] = value
    base = measured['observation.state.state_base_pose']
    if np.max(np.abs(np.linalg.norm(base[:, 3:7], axis=1)-1)) > 1e-4:
        raise ValueError('Source XYZW root quaternions must be normalized')
    grid = t[0] + np.arange(int(np.floor((t[-1]-t[0])*100))+1)*DT
    return measured, t, grid


def _quality(t, grid, base, fps):
    """Label confirmed signatures; arbitrary motion speed never invalidates data."""
    interpolation = np.zeros(len(grid), dtype=bool)
    velocity = np.arange(len(grid)) < 10
    discontinuities = []
    identity = np.all(base[:, 3:6] == 0, axis=1) & (np.abs(base[:, 6]) == 1)
    zero_root = np.all(base[:, :2] == 0, axis=1) & identity
    changes = (np.linalg.norm(np.diff(base[:, :2], axis=0), axis=1) > 0)
    changes |= ~identity[:-1]
    for i in range(1, len(t)):
        reasons = []
        if t[i]-t[i-1] > 1.5/fps:
            reasons.append('timestamp_gap_over_1.5_nominal_periods')
        if zero_root[i] and not zero_root[i-1] and changes[i-1]:
            reasons.append('exact_odometry_zero_identity_rebase')
        if not reasons:
            continue
        cross = (grid > t[i-1]) & (grid < t[i])
        predecessor = grid-DT
        derivative_cross = (grid > t[i-1]) & (predecessor < t[i])
        if 'exact_odometry_zero_identity_rebase' in reasons:
            interpolation |= cross
        velocity |= derivative_cross
        discontinuities.append(dict(source_edge=[i-1, i], source_time_s=[float(t[i-1]), float(t[i])],
                                    reasons=reasons, interpolation_crossing_runs=_runs(cross),
                                    invalid_derivative_runs=_runs(derivative_cross)))
    speed = np.linalg.norm(np.diff(base[:, :2], axis=0), axis=1)/np.diff(t)
    angular = Rotation.from_quat(base[1:, 3:7]) * Rotation.from_quat(base[:-1, 3:7]).inv()
    yaw_speed = angular.magnitude()/np.diff(t)
    return dict(detector='exact-odometry-rebase-and-clock-gap-v1',
                discontinuities=discontinuities, invalid_pose_runs=_runs(interpolation),
                invalid_derivative_runs=_runs(velocity), minimum_train_start_frame=10,
                velocity_prefix_policy='first .1s acquisition prefix invalid; no speed-based admission filter',
                source_planar_speed_max_m_s=float(speed.max()),
                source_angular_speed_max_rad_s=float(yaw_speed.max()),
                source_speed_over_action_cap_fraction=float(np.mean(speed > .15)))


def source_quality(arrays: dict, source: dict) -> dict:
    """Validate numeric input and return clock/quality metadata without FK or IK."""
    measured, t, grid = _validate_source(arrays, source)
    return dict(source_frame_count=len(t), frames=len(grid), dt=DT, time_origin_s=0.,
                source_time_origin_s=float(t[0]), source_time_end_s=float(t[-1]),
                reference_time_end_s=float(grid[-1]-grid[0]), source_timestamps_s=t.tolist(),
                source_grid='source_t0 + arange(floor((last-first)*100)+1)*.01; no padding',
                source_fps=float(source['fps']), nominal_source_seconds=len(t)/float(source['fps']),
                measured_dimensions={key: list(value.shape) for key, value in measured.items()},
                **_quality(t, grid, measured['observation.state.state_base_pose'], float(source['fps'])))


def _mapped_targets(measured, t, grid, helper, urdf, mapping, planar):
    import mujoco
    fk = helper.FK(urdf)
    q = helper.joint_values(measured, False)
    qi = {k: np.interp(grid, t, v) for k, v in q.items()}
    base = measured['observation.state.state_base_pose']
    b = np.c_[np.stack([np.interp(grid, t, base[:, j]) for j in range(3)], -1),
              Slerp(t, Rotation.from_quat(base[:, 3:7]))(grid).as_quat()]
    yaw0 = Rotation.from_quat(base[0, 3:7]).as_euler('xyz')[2]
    align = Rotation.from_euler('z', -yaw0).as_matrix()
    origin = np.r_[base[0, :2], 0.]
    b[:, :3] = (b[:, :3]-origin) @ align.T
    b[:, 3:7] = (Rotation.from_matrix(align)*Rotation.from_quat(b[:, 3:7])).as_quat()
    poses = fk.poses(qi, b)
    zero = {j['name']: np.zeros(1) for j in fk.joints if j['type'] != 'fixed'}
    root0 = np.array([[0, 0, mapping['G1_neutral_standing_pelvis_z_m'], 0, 0, 0, 1.]])
    g0 = fk.poses(zero, root0)
    offset = np.asarray(mapping['G1_chest_offset_in_torso'])
    gchest0 = g0['torso_link'][0][0] + g0['torso_link'][1][0] @ offset
    rd = mujoco.MjData(planar)
    rd.qpos[:] = 0
    mujoco.mj_forward(planar, rd)
    sites = [planar.site(s).id for s in SITES]
    rP = rd.site_xpos[sites].copy()
    rR = rd.site_xmat[sites].reshape(5, 3, 3).copy()
    rBase = rd.xpos[planar.body('base_link').id].copy()
    gC = poses['torso_link'][0] + np.einsum('nij,j->ni', poses['torso_link'][1], offset)
    rootR = Rotation.from_quat(b[:, 3:7]).as_matrix()
    yaw = np.unwrap(np.arctan2(rootR[:, 1, 0], rootR[:, 0, 0]))
    H = Rotation.from_euler('z', yaw[:, None]).as_matrix()
    C = gC.copy()
    C[:, :2] = (b[:, :2] + np.einsum('nij,j->ni', H, rP[0]-rBase)[:, :2] +
                (gC-b[:, :3]-np.einsum('nij,j->ni', H, gchest0-root0[0, :3]))[:, :2])
    C[:, 2] = rP[0, 2]+gC[:, 2]-gchest0[2]
    CR = poses['torso_link'][1] @ rR[0]
    P = np.zeros((len(grid), 5, 3))
    R = np.tile(np.eye(3), (len(grid), 5, 1, 1))
    P[:, 0], R[:, 0] = C, CR
    for h, side in enumerate(('left', 'right')):
        c = mapping['limbs'][side]
        gs = poses[side+'_shoulder_roll_link'][0]
        ge = poses[side+'_elbow_link'][0]
        gw = poses[side+'_wrist_yaw_link'][0] + np.einsum(
            'nij,j->ni', poses[side+'_wrist_yaw_link'][1], np.array([.11, 0, 0]))
        shoulder = C + np.einsum('nij,j->ni', CR, np.asarray(c['shoulder_local']))
        u, f = ge-gs, gw-ge
        un, fn = np.linalg.norm(u, axis=1), np.linalg.norm(f, axis=1)
        if np.any(un <= 0) or np.any(fn <= 0):
            raise ValueError('Degenerate measured arm segment')
        u, f = u/un[:, None], f/fn[:, None]
        P[:, 3+h] = shoulder+c['upper_length_m']*u
        P[:, 1+h] = P[:, 3+h]+c['fore_length_m']*f
        R[:, 1+h] = poses[side+'_wrist_yaw_link'][1] @ np.asarray(c['wrist_rotation_offset'])
    quat = Rotation.from_matrix(R.reshape(-1, 3, 3)).as_quat().reshape(len(grid), 5, 4)[..., [3, 0, 1, 2]]
    return P, quat, np.c_[b[:, :2], yaw], dict(source_xy_origin=origin[:2].tolist(), source_yaw_origin_rad=float(yaw0))


def _log_jac(e):
    theta = np.linalg.norm(e)
    x, y, z = e
    K = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    a = 1/12 if theta < 1e-4 else (1-.5*theta/np.tan(.5*theta))/(theta*theta)
    return np.eye(3)-.5*K+a*K@K


class _Summary:
    def __init__(self):
        self.count, self.total, self.maximum = 0, 0., 0.

    def add(self, values):
        a = np.asarray(values)
        self.count += a.size
        self.total += float(a.sum())
        self.maximum = max(self.maximum, float(a.max()))

    def result(self):
        return dict(count=self.count, mean=self.total/self.count, max=self.maximum)


def _solve(P, quat, fp, grid, mapping, config, planar, native):
    import mujoco
    started = time.monotonic()
    targetR = Rotation.from_quat(quat[..., [1, 2, 3, 0]].reshape(-1, 4)).as_matrix().reshape(-1, 5, 3, 3)
    d, nd = mujoco.MjData(planar), mujoco.MjData(native)
    cols = np.array([planar.jnt_qposadr[planar.joint(n).id] for n in NAMES])
    dofs = np.array([planar.jnt_dofadr[planar.joint(n).id] for n in NAMES])
    spec = config['limits']
    lo, hi = np.asarray(spec['lower']), np.asarray(spec['upper'])
    rates = np.asarray(config.get('upper_rates', [2.]*18))
    seed_upper = np.asarray(config['seed_upper'])
    if any(a.shape != (18,) or not np.isfinite(a).all() for a in (lo, hi, rates, seed_upper)) or np.any(rates <= 0) or np.any(lo >= hi):
        raise ValueError('Invalid upper joint limits, rates or seed')
    if native.nq != 31 or native.nv != 30:
        raise ValueError('Expected native qpos31/qvel30 model')
    sites = [planar.site(n).id for n in SITES]
    shoulders = [planar.body(s+'_arm_link2').id for s in ('left', 'right')]
    native_cols, planar_cols = [], []
    for j in range(native.njnt):
        if native.jnt_type[j] != mujoco.mjtJoint.mjJNT_FREE:
            native_cols.append(native.jnt_qposadr[j])
            planar_cols.append(planar.jnt_qposadr[planar.joint(native.joint(j).name).id])
    body = planar.body('base_link').id
    neutral = np.clip(seed_upper, lo+1e-8, hi-1e-8)
    prev = neutral.copy()
    nativeQ = np.empty((len(grid), native.nq), dtype=np.float64)
    summaries = {k: _Summary() for k in ('chest_position_cm', 'chest_orientation_deg',
                 'wrists_position_cm', 'wrists_orientation_deg', 'elbows_position_cm', 'solver_nfev')}
    max_step = max_rate = 0.
    jac_error = None
    eye3, eye18 = np.eye(3), np.eye(18)
    neutral_jac = np.diag(WEIGHTS['weak_neutral']/(hi-lo))
    shoulder_local = [np.asarray(mapping['limbs'][side]['shoulder_local']) for side in ('left', 'right')]
    for k in range(len(grid)):
        target_p, target_r = P[k], targetR[k]
        desired_directions = []
        for h in range(2):
            desired_shoulder = target_p[0]+target_r[0] @ shoulder_local[h]
            v = target_p[3+h]-desired_shoulder
            if np.linalg.norm(v) <= 0:
                raise ValueError('Degenerate IK elbow direction')
            desired_directions.append(v/np.linalg.norm(v))
        wt = WEIGHTS['temporal'] if k else .02
        d.qpos[:3] = fp[k]

        cache_q, cache_result = None, None
        def evaluate(q, needjac):
            nonlocal cache_q, cache_result
            if cache_q is not None and np.array_equal(q, cache_q):
                return cache_result[1 if needjac else 0]
            d.qpos[cols] = q
            mujoco.mj_forward(planar, d)
            residuals, jacobians = [], []
            jp = np.zeros((3, planar.nv))
            jr = np.zeros_like(jp)
            rotation_errors = Rotation.from_matrix(d.site_xmat[sites[:3]].reshape(3,3,3) @ target_r[:3].transpose(0,2,1)).as_rotvec()
            for i in range(3):
                mujoco.mj_jacSite(planar, d, jp, jr, sites[i])
                ep = d.site_xpos[sites[i]]-target_p[i]
                er = rotation_errors[i]
                wp = WEIGHTS['chest_position' if i == 0 else 'wrist_position']
                wr = WEIGHTS['chest_orientation' if i == 0 else 'wrist_orientation']
                residuals.extend((wp*ep, wr*er))
                jacobians.extend((wp*jp[:, dofs], wr*_log_jac(er) @ jr[:, dofs]))
            for h in range(2):
                mujoco.mj_jacSite(planar, d, jp, jr, sites[3+h])
                je = jp[:, dofs].copy()
                mujoco.mj_jacBody(planar, d, jp, jr, shoulders[h])
                u = d.site_xpos[sites[3+h]]-d.xpos[shoulders[h]]
                length = np.linalg.norm(u)
                if length <= 0:
                    raise ValueError('Degenerate IK elbow direction')
                u, v = u/length, desired_directions[h]
                w = WEIGHTS['elbow_direction']
                residuals.append(w*(u-v))
                jacobians.append(w*(eye3-u[:, None]*u[None, :])/length @ (je-jp[:, dofs]))
            residuals.extend((wt*(q-prev), WEIGHTS['weak_neutral']*(q-neutral)/(hi-lo)))
            jacobians.extend((wt*eye18, neutral_jac))
            cache_q = q.copy()
            cache_result = (np.concatenate(residuals), np.vstack(jacobians))
            return cache_result[1 if needjac else 0]

        if k == 0:
            test = np.clip(neutral+.01, lo+1e-6, hi-1e-6)
            analytical = evaluate(test, True)
            finite_difference = np.stack([(evaluate(test+np.eye(18)[j]*1e-6, False)-evaluate(test-np.eye(18)[j]*1e-6, False))/2e-6 for j in range(18)], 1)
            jac_error = float(np.abs(analytical-finite_difference).max())
            if jac_error >= 2e-4:
                raise ValueError(f'IK analytical Jacobian mismatch: {jac_error}')
        lower, upper = lo.copy(), hi.copy()
        if k:
            lower = np.maximum(lower, prev-rates*(grid[k]-grid[k-1]))
            upper = np.minimum(upper, prev+rates*(grid[k]-grid[k-1]))
        seed = np.clip(prev, lower+1e-10, upper-1e-10)
        solution = least_squares(lambda q: evaluate(q, False), seed,
                                 jac=lambda q: evaluate(q, True), bounds=(lower, upper),
                                 max_nfev=150 if k == 0 else 35, ftol=1e-6, xtol=1e-6, gtol=1e-6)
        if not np.isfinite(solution.x).all() or np.any(solution.x < lower-1e-8) or np.any(solution.x > upper+1e-8):
            raise ValueError('IK produced nonfinite or out-of-bounds state')
        if k:
            step = np.abs(solution.x-prev)
            max_step = max(max_step, float(step.max()))
            max_rate = max(max_rate, float((step/(grid[k]-grid[k-1])).max()))
        prev = solution.x.copy()
        evaluate(prev, False)
        ep = np.linalg.norm(d.site_xpos[sites]-P[k], axis=1)
        actual_r = d.site_xmat[sites].reshape(5, 3, 3)
        er = np.rad2deg(Rotation.from_matrix(actual_r[:3] @ targetR[k, :3].transpose(0, 2, 1)).magnitude())
        for name, value in [('chest_position_cm', ep[0]*100), ('chest_orientation_deg', er[0]),
                            ('wrists_position_cm', ep[1:3]*100), ('wrists_orientation_deg', er[1:3]),
                            ('elbows_position_cm', ep[3:5]*100), ('solver_nfev', solution.nfev)]:
            summaries[name].add(value)
        nd.qpos[:] = native.qpos0
        nd.qpos[native_cols] = d.qpos[planar_cols]
        nd.qpos[:3] = d.xpos[body]
        mujoco.mju_mat2Quat(nd.qpos[3:7], d.xmat[body])
        nativeQ[k] = nd.qpos
    return nativeQ, dict(weights=WEIGHTS.copy(), **{k: v.result() for k, v in summaries.items()},
                        residual_summary='exact streaming count/mean/max; no retained achieved FK arrays',
                        upper_rate_limits_rad_s=rates.tolist(), joint_lower=lo.tolist(), joint_upper=hi.tolist(),
                        seed_upper=seed_upper.tolist(), joint_names=list(NAMES),
                        max_joint_step_rad=max_step, max_joint_rate_rad_s=max_rate,
                        jacobian_max_abs_error=jac_error, solver_seconds=time.monotonic()-started,
                        base_fixed_to_URR=True, physics_steps=0, optimizer_updates=0,
                        normalization='metres*position weights; radians*orientation weights; elbow unit vectors; summed squares')
