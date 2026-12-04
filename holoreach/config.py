"""Explicit timing, lineage and safety configuration (no frozen-source patches)."""
from copy import copy
from functools import lru_cache
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import ClassVar
import hashlib
import json
import math
import os
import shutil

ABI_ID = 'r1pro-teleop-actor-input-v0.8'
ABI_PATH = Path(__file__).with_name('actor-abi-v0.8.json')
ACTION_DIM = 21
SENSOR_DIM = 60
WM_REP_DIM = 67
WM_ACTION_DIM = 21
ACTOR_FEATURE_DIM = 202
POSE_ACTION_FEATURE_MODES = (
    'full', 'z_only', 'residual_only', 'completed_residual',
    'completed_so3_residual', 'completed_residual_wrist',
    'residual_wrist_z', 'so3_residual_z', 'measured_so3_residual_z',
)
POSE_ACTION_Z_MODES = ('full', 'z_only', 'residual_wrist_z', 'so3_residual_z', 'measured_so3_residual_z')
ABI_SHA = '4995d5fa7e936f998a5b5b4759dfd0b4025ce5ce594052f556d76dee7b93ad6e'
DT = .02
WRIST_POS_WEIGHT = 2.5
WRIST_POS_SCALE = .065
WRIST_ORI_WEIGHT = 6.
BODY_MAX_RATE = 1.5
POSTURE_WEIGHT = .6
WRIST_ORI_SCALE = .35
BASE_PLANAR_VELOCITY_WEIGHT = 2.0
BASE_YAW_VELOCITY_WEIGHT = 0.8
BASE_TWIST_COMMAND_WEIGHT = 6.
BASE_TWIST_MEASURED_WEIGHT = 3.
LARGEJUMP_MIN_DISPLACEMENT, LARGEJUMP_MAX_DISPLACEMENT = .38, 1.12
LARGEJUMP_MIN_BASE_SHIFT, LARGEJUMP_MAX_BASE_SHIFT = .46, 1.02
BASE_POSITION_SCALE = .150     # m; global planar pose shaping
BASE_POSE_WEIGHT = 1.0
UPPER_AUX_WEIGHT = (BODY_MAX_RATE-BASE_POSE_WEIGHT)/1.5
# Body-frame simulation command limits (m/s, m/s, rad/s): margin over
# DEV P99.5 (0.73, 0.60, 1.83) and both fixed eval windows, not archive peaks.
BASE_COMMAND_SCALE = (1.5, 1.5, 2.5)
# Base motion envelope: physical readings, not policy output clipping.
BASE_VELOCITY_LIMIT = (1.5, 1.5, 3.)
BASE_ACCELERATION_LIMIT = (2.5, 2., 3.)
ROBOT_MASS = 126.
# Locked-joint zero-pose yaw inertia about the whole-robot CoM (kg m²).
ZERO_POSE_IZZ = 5.624114284235667
BASE_FORCE_LIMIT = (ROBOT_MASS*BASE_ACCELERATION_LIMIT[0], ROBOT_MASS*BASE_ACCELERATION_LIMIT[1],
                    round(ZERO_POSE_IZZ*BASE_ACCELERATION_LIMIT[2], 2))
# Ordinary RL episodes and imagined batches only; joint pose supervision
# retains both views of every sampled target, with equal loss weights.
PARTIAL_NUM, PARTIAL_DEN = 4, 5
BASE_Z = 0.0  # exact nominal base_link height in the source MJCF and archive
BASE_ACTION = slice(0, 3)
UPPER_ACTION = slice(3, 21)
UPPER_JOINTS = slice(1, 19)
UPPER_Q = slice(7, 25)
UPPER_DQ = slice(6, 24)
NQ, NV = UPPER_Q.stop, UPPER_DQ.stop
WM_QVEL = slice(NQ, NQ + NV)
WM_PREVIOUS = slice(NQ + NV, None)
WM_STATE_DIM = NQ + NV + ACTION_DIM
SENSOR_MOTION_DIM = 39
MAX_STEP_REWARD = round((2*WRIST_POS_WEIGHT+2*WRIST_ORI_WEIGHT+BODY_MAX_RATE+POSTURE_WEIGHT)*DT, 12)
PHYSICS_DT = .002
SUBSTEPS = 10
# SuperMimic's discounts are already per 50 Hz control tick.
GAMMA = .99
LAMBDA = .95
HORIZON = 32
WM_FRAMES = 8
REPLAY_TICKS = 426
PRODUCTION_ENVS = 512
PRODUCTION_BATCH = 4096
PRODUCTION_WM_BATCH = 2048
PRODUCTION_COLLECTOR_STEPS = 4
PRODUCTION_WARMUP = 2000
PRODUCTION_CONFIG = (PRODUCTION_ENVS, PRODUCTION_BATCH, PRODUCTION_WM_BATCH, PRODUCTION_COLLECTOR_STEPS, PRODUCTION_WARMUP)
SITES = ('chest', 'left_wrist', 'right_wrist', 'left_elbow', 'right_elbow', 'footprint')


def env_path(name, default):
    value = os.environ.get(name)
    return Path(value).expanduser().absolute() if value else Path(default)


PACKAGE = Path(__file__).resolve().parent
ASSET_DIR = PACKAGE.parent / 'assets'
MODEL_PATH = env_path('HOLOREACH_MODEL', ASSET_DIR / 'r1pro-holonomic.xml')
MODEL_SHA = '193b27ed29b99b68947dbc6dab6e57ae4e8aef2d3badefaf03296eddcf67c939'
RELOCATED_MODEL_SHA = '650388ef5e711d473ac896a07ccffcba0fdbc34c7b9bb5561e75e037e5ed0796'
MANIFEST = Path(os.environ.get('HOLOREACH_TRAIN_MANIFEST', 'local-inputs/train/manifest.json'))
RUN_ROOT = Path(os.environ.get('HOLOREACH_OUTPUT_ROOT', 'outputs')).absolute()
def validate_pose_action_features(mode, pose_head):
    if mode not in POSE_ACTION_FEATURE_MODES:
        raise ValueError(f'pose_action_features must be one of {POSE_ACTION_FEATURE_MODES}')
    if mode != 'full' and not pose_head:
        raise ValueError('Non-full pose_action_features requires pose_head')


DEFAULT_ACTOR_HIDDEN_DIMS = (512, 256, 128)
ACTOR_ARCH_OPTIONS = ('actor_hidden_dims', 'pose_completer_single', 'dyn_aux_head')


def validate_actor_hidden_dims(dims):
    if (not isinstance(dims, (tuple, list)) or not dims
            or any(type(width) is not int or width <= 0 for width in dims)):
        raise ValueError('actor_hidden_dims must be a nonempty sequence of positive integers')
    return tuple(dims)


def validate_pose_completer(single, pose_head, mode, align_weight=0.):
    if single and (not pose_head or mode in POSE_ACTION_Z_MODES or align_weight > 0):
        raise ValueError('pose_completer_single requires pose_head, a pose_action_features mode without z, '
                         'and zero pose_latent_align_weight')


@dataclass(frozen=True)
class Config:
    dt: float = DT
    physics_integrator: str = 'implicitfast'
    gamma: float = GAMMA
    lam: float = LAMBDA
    horizon: int = HORIZON
    replay_ticks: int = REPLAY_TICKS
    wm_frames: int = WM_FRAMES
    wm_prefill_ticks: int = REPLAY_TICKS
    max_step_reward: float = MAX_STEP_REWARD
    lr: float = 1e-4
    wm_batches: int = 10
    critic_epochs: int = 5
    critic_minibatches: int = 4
    target_critic_tau: float = 1.
    target_critic_tau_start_update: int = 0
    actor_beta2: float = .95
    actor_grad_clip_value: float = .1
    batch_size: int = 16
    wm_batch_size: int = 0  # 0 aliases batch_size for small checks
    num_envs: int = 4
    seed: int = 20261116
    eval_every: int = 2000
    partial_joint_pos_mask: float = 0.2
    partial_base_tracking_scale: float = 1.0
    largejump_min_displacement: float = LARGEJUMP_MIN_DISPLACEMENT
    largejump_min_base_shift: float = LARGEJUMP_MIN_BASE_SHIFT
    # Keep opt-in policy/physics fields out of the base checkpoint schema.
    pose_head: ClassVar[bool] = False
    pose_loss_weight: ClassVar[float] = 1.
    pose_z_rl_grad_scale: ClassVar[float] = 0.
    pose_latent_align_weight: ClassVar[float] = 0.
    pose_critic: ClassVar[bool] = False
    pose_action_features = 'full'
    base_dr: ClassVar[bool] = False
    privileged_base_dr: ClassVar[bool] = False
    upper_shaper: ClassVar[bool] = False
    upper_dr: ClassVar[bool] = False
    upper_execution = False
    fine_wrist_start_update = 0
    wrist_pos_fine_weight = 0.
    wrist_pos_fine_scale = .010
    com_center_weight = 0.
    com_center_scale = .10
    com_target_x = None
    com_target_y = None
    body_reward_scale = 1.
    base_pose_reward_scale = 1.
    base_position_scale = BASE_POSITION_SCALE
    actor_lr_end = None
    actor_lr_cosine_start = 0
    actor_lr_cosine_end = 0
    # Base m/s,m/s,rad/s, then q_des rad.
    exploration_std: tuple = (.0018, .0018, .0036) + (.03,) * 18
    sync_wm_critic_lr: bool = False
    joint_pos_weight: float = POSTURE_WEIGHT
    partial_base_vel_scale: float | None = None
    partial_body_scale: float = 1.0
    partial_joint_pos_target: str = 'ref'
    goal_xy_softsign_r0: float = 0.
    hold_damp_weight: float = 0.8
    hold_damp_only_smooth_hold: bool = False
    reward_xy_softsign: bool = False
    mask_missing_ref_vel: bool = False
    critic_lr_end: float | None = None
    actor_hidden_dims: tuple[int, ...] = DEFAULT_ACTOR_HIDDEN_DIMS
    pose_completer_single: bool = False
    dyn_aux_head: bool = True

    def __post_init__(self):
        object.__setattr__(self, 'actor_hidden_dims', validate_actor_hidden_dims(self.actor_hidden_dims))

    def actor_options(self):
        return dict(pose_head=self.pose_head, pose_z_rl_grad_scale=self.pose_z_rl_grad_scale,
                    goal_xy_softsign_r0=self.goal_xy_softsign_r0, pose_action_features=self.pose_action_features,
                    **{key: getattr(self, key) for key in ACTOR_ARCH_OPTIONS})

    @property
    def v_max(self):
        # Retain the legacy critic cap when an ablation only removes reward.
        extra = max(0., self.joint_pos_weight - POSTURE_WEIGHT) * self.dt
        return (self.max_step_reward + extra) / (1 - self.gamma)

    def validate(self):
        validate_pose_completer(self.pose_completer_single, self.pose_head, self.pose_action_features,
                                self.pose_latent_align_weight)
        assert self.dt == DT and self.horizon == 32 and self.wm_frames == 8
        assert self.physics_integrator == 'implicitfast'
        assert self.replay_ticks == 426 and self.eval_every == 2000
        assert self.max_step_reward == MAX_STEP_REWARD
        assert self.batch_size>0 and self.wm_batch_size>=0
        assert 0 < self.gamma < 1 and 0 < self.lam < 1
        if not 0. < self.target_critic_tau <= 1.:
            raise ValueError('target_critic_tau must be in (0, 1]')
        if type(self.target_critic_tau_start_update) is not int or self.target_critic_tau_start_update < 0:
            raise ValueError('target_critic_tau_start_update must be a nonnegative integer')
        if self.critic_lr_end is not None and not 0. < self.critic_lr_end < math.inf:
            raise ValueError('critic_lr_end must be finite and positive')
        if not 0. <= self.partial_joint_pos_mask <= 1.:
            raise ValueError('partial_joint_pos_mask must be in [0, 1]')
        if not 0. <= self.partial_base_tracking_scale <= 1.:
            raise ValueError('partial_base_tracking_scale must be in [0, 1]')
        if self.partial_base_vel_scale is not None and not 0. <= self.partial_base_vel_scale <= 1.:
            raise ValueError('partial_base_vel_scale must be in [0, 1] or None')
        if not 0. <= self.partial_body_scale <= 1.:
            raise ValueError('partial_body_scale must be in [0, 1]')
        if not math.isfinite(self.joint_pos_weight) or self.joint_pos_weight < 0.:
            raise ValueError('joint_pos_weight must be finite and nonnegative')
        if self.partial_joint_pos_target not in ('ref', 'neutral'):
            raise ValueError('partial_joint_pos_target must be ref or neutral')
        if not 0. <= self.hold_damp_weight < math.inf:
            raise ValueError('hold_damp_weight must be finite and nonnegative')
        if not 0. <= self.goal_xy_softsign_r0 < math.inf:
            raise ValueError('goal_xy_softsign_r0 must be finite and nonnegative')
        validate_largejump_minima(self.largejump_min_displacement, self.largejump_min_base_shift)
        return self


@dataclass(frozen=True)
class PoseConfig(Config):
    """Option B recipe; only this config serializes pose-specific options."""
    pose_head: bool = False
    pose_loss_weight: float = 1.
    pose_z_rl_grad_scale: float = 0.
    pose_latent_align_weight: float = 0.
    pose_critic: bool = False
    pose_action_features: str = 'full'

    def validate(self):
        super().validate()
        validate_pose_action_features(self.pose_action_features, self.pose_head)
        if not math.isfinite(self.pose_loss_weight) or self.pose_loss_weight <= 0:
            raise ValueError('pose_loss_weight must be finite and positive')
        if not 0 <= self.pose_z_rl_grad_scale <= 1:
            raise ValueError('pose_z_rl_grad_scale must be in [0, 1]')
        if not math.isfinite(self.pose_latent_align_weight) or self.pose_latent_align_weight < 0:
            raise ValueError('pose_latent_align_weight must be finite and nonnegative')
        if not self.pose_head and (self.pose_critic or self.pose_z_rl_grad_scale or self.pose_latent_align_weight):
            raise ValueError('Pose ablations require pose_head')
        return self


@dataclass(frozen=True)
class BaseDRConfig(PoseConfig):
    """Serialize execution DR only for recipes that opt into it."""
    base_dr: bool = False
    privileged_base_dr: bool = False

    def validate(self):
        super().validate()
        if self.privileged_base_dr and not self.base_dr:
            raise ValueError("Privileged execution requires base DR")
        return self


@dataclass(frozen=True)
class UpperExecutionConfig(BaseDRConfig):
    """Explicit upper execution switches; shaping adds privileged model inputs."""
    upper_shaper: bool = True
    upper_dr: bool = True

    @property
    def upper_execution(self):
        return self.upper_shaper or self.upper_dr


@dataclass(frozen=True)
class FineWristConfig(UpperExecutionConfig):
    """Unified fine-tracking and actor-only finish, used by the training recipe."""
    upper_shaper: bool = False
    upper_dr: bool = False
    wrist_pos_fine_weight: float = .60
    wrist_pos_fine_scale: float = .010
    body_reward_scale: float = .70
    base_pose_reward_scale: float = .60
    base_position_scale: float = .200
    actor_lr_end: float = 2e-5
    actor_lr_cosine_start: int = 2200
    actor_lr_cosine_end: int = 3800

    def validate(self):
        super().validate()
        if not 0 <= self.wrist_pos_fine_weight < math.inf:
            raise ValueError('Invalid fine wrist weight')
        if any(not 0 <= w <= 1 for w in (self.body_reward_scale, self.base_pose_reward_scale)):
            raise ValueError('Invalid tracking multiplier')
        if any(not math.isfinite(s) or s <= 0 for s in (self.wrist_pos_fine_scale, self.base_position_scale)):
            raise ValueError('Invalid tracking length scale')
        if self.actor_lr_end is not None and not (
            0 < self.actor_lr_end <= self.lr < math.inf
            and 0 <= self.actor_lr_cosine_start < self.actor_lr_cosine_end
        ):
            raise ValueError('Invalid actor LR schedule')
        return self


@dataclass(frozen=True)
class StagedConfig(FineWristConfig):
    """Opt-in cold-start recipe; historical serialized fields stay unchanged."""
    wrist_pos_fine_weight: float = 0.
    body_reward_scale: float = 1.
    base_pose_reward_scale: float = 1.
    base_position_scale: float = BASE_POSITION_SCALE
    actor_lr_end: float | None = None
    actor_lr_cosine_start: int = 0
    actor_lr_cosine_end: int = 0
    fine_wrist_start_update: int = 0
    largejump_ratio: float = 0.
    largejump_start_update: int = 0
    largejump_end_update: int = 0
    largejump_after_end_ratio: float = 0.

    def validate(self):
        super().validate()
        for update in (self.fine_wrist_start_update, self.largejump_start_update, self.largejump_end_update):
            if not isinstance(update, int) or update < 0:
                raise ValueError('Stage boundary must be a nonnegative update index')
        for key in ('largejump_ratio', 'largejump_after_end_ratio'):
            if not 0. <= getattr(self, key) <= 1.:
                raise ValueError(f'{key} must be in [0, 1]')
        if self.actor_lr_end is None and (self.actor_lr_cosine_start or self.actor_lr_cosine_end):
            raise ValueError('Actor LR window requires a minimum LR')
        return self

    @property
    def uses_largejump(self):
        return bool(self.largejump_ratio or (self.largejump_end_update and self.largejump_after_end_ratio))

    def largejump_at(self, update):
        if self.largejump_end_update > 0 and update >= self.largejump_end_update:
            return self.largejump_after_end_ratio
        return self.largejump_ratio if update >= self.largejump_start_update else 0.


@dataclass(frozen=True)
class ComCenterConfig(StagedConfig):
    """Opt-in geometry-only reward; old recipe serialization stays unchanged."""
    com_center_weight: float = 0.
    com_center_scale: float = .10
    com_target_x: float | None = None
    com_target_y: float | None = None

    def validate(self):
        super().validate()
        if not 0 <= self.com_center_weight < math.inf:
            raise ValueError('COM center weight must be finite and nonnegative')
        if not 0 < self.com_center_scale < math.inf:
            raise ValueError('COM center scale must be finite and positive')
        if any(x is not None and not math.isfinite(x) for x in (self.com_target_x, self.com_target_y)):
            raise ValueError('COM target coordinates must be finite')
        return self


@dataclass(frozen=True)
class LargeStepCurriculum:
    min_m: float = .30
    initial_max_m: float = .80
    max_m: float = 2.
    ramp_start: int = 0
    ramp_end: int = 3000
    forward_fraction: float = .5
    reversal_fraction: float = .20
    reversal_s: float = 2.
    omni_reversal: bool = False
    reversal_min_interval_s: float = .8
    reversal_max_interval_s: float = 1.8
    posture_jump_fraction: float = 0.0

    def validate(self):
        if not 0 < self.min_m <= self.initial_max_m <= self.max_m <= 2.:
            raise ValueError('Large-step bounds must satisfy 0 < min <= initial max <= max <= 2 m')
        if not 0 <= self.ramp_start < self.ramp_end:
            raise ValueError('Large-step ramp requires 0 <= start < end (absolute updates)')
        if not all(0. <= f <= 1. for f in (self.forward_fraction, self.reversal_fraction)):
            raise ValueError('Large-step fractions must be in [0, 1]')
        if not 0. <= self.posture_jump_fraction <= 1.:
            raise ValueError('posture_jump_fraction must be in [0, 1]')
        if not .24 < self.reversal_s < 8.52 or abs(self.reversal_s / DT - round(self.reversal_s / DT)) > 1e-8:
            raise ValueError('Reversal time must be a 50 Hz tick strictly between 0.24 and 8.52 s')
        lo, hi = self.reversal_min_interval_s, self.reversal_max_interval_s
        if (not DT <= lo <= hi or .24 + 2 * hi >= 8.52 or
                any(abs(s / DT - round(s / DT)) > 1e-8 for s in (lo, hi))):
            raise ValueError('Rapid reversal intervals must be valid 50 Hz ticks fitting three stages')
        return self

    def max_at(self, update):
        fraction = min(1., max(0., (update - self.ramp_start) / (self.ramp_end - self.ramp_start)))
        return self.initial_max_m + fraction * (self.max_m - self.initial_max_m)


@dataclass(frozen=True)
class LargeStepTrainConfig(ComCenterConfig):
    """Separate checkpoint schema only when the curriculum is enabled."""
    large_step: LargeStepCurriculum = LargeStepCurriculum()

    def __post_init__(self):
        super().__post_init__()
        if isinstance(self.large_step, dict):
            object.__setattr__(self, 'large_step', LargeStepCurriculum(**self.large_step))

    def validate(self):
        super().validate()
        self.large_step.validate()
        if not self.uses_largejump:
            raise ValueError('Large-step curriculum requires a nonzero large-jump sampling ratio')
        return self


def validate_largejump_minima(min_displacement, min_base_shift):
    if not 0. < min_displacement <= LARGEJUMP_MAX_DISPLACEMENT:
        raise ValueError(f'largejump_min_displacement must be in (0, {LARGEJUMP_MAX_DISPLACEMENT}]')
    if not 0. < min_base_shift <= LARGEJUMP_MAX_BASE_SHIFT:
        raise ValueError(f'largejump_min_base_shift must be in (0, {LARGEJUMP_MAX_BASE_SHIFT}]')


def reference_controller_spec():
    return json.loads((PACKAGE / 'reference-controller.json').read_text())


def controller_spec():
    source = reference_controller_spec()
    return {k: source[k] for k in ('lower','upper','kp','kd','effort')}


def load_model():
    # Reuse immutable compiled geometry, but never share mutable actuator state.
    return copy(_model_template())


@lru_cache(maxsize=1)
def _model_template():
    import mujoco
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(f'Set HOLOREACH_MODEL to the relocated model XML (see README): {MODEL_PATH}')
    if hashlib.sha256(MODEL_PATH.read_bytes()).hexdigest() != RELOCATED_MODEL_SHA:
        raise RuntimeError('Relocated R1 model hash mismatch')
    for name, digest in json.loads((PACKAGE / 'native-meshes.json').read_text()).items():
        with (MODEL_PATH.parent / name).open('rb') as stream:
            if hashlib.file_digest(stream, 'sha256').hexdigest() != digest:
                raise RuntimeError(f'R1 mesh hash mismatch: {name}')
    model = mujoco.MjModel.from_xml_path(str(MODEL_PATH))
    spec = controller_spec()
    for i, (kp, kd) in enumerate(zip(spec['kp'], spec['kd'])):
        model.actuator_gainprm[i, 0] = kp
        model.actuator_biasprm[i, 1:3] = (-kp, -kd)
    return model


def disk_guard(path=RUN_ROOT, reserve=0):
    path = Path(path)
    existing = path
    while not existing.exists():
        existing = existing.parent
    free = shutil.disk_usage(existing).free
    if free - reserve < 15 * 1024**3:
        raise RuntimeError(f'disk reserve violation: {free=} {reserve=}')
    return free


def output_path(path, *, create=True):
    path = Path(os.path.abspath(path))
    resolved = path.resolve()
    staging = os.environ.get('HOLOREACH_VERIFICATION_STORAGE_ROOT')
    if not path.is_relative_to(RUN_ROOT) or not (
        resolved.is_relative_to(RUN_ROOT.resolve()) or
        (staging and resolved.is_relative_to(Path(staging).resolve()))
    ):
        raise ValueError(f'Generated artifacts must be under {RUN_ROOT} or its explicitly authorized local storage')
    disk_guard(resolved)
    if create:
        resolved.mkdir(parents=True, exist_ok=True)
    return path


def atomic_json(path, value):
    path = Path(path)
    disk_guard(path)
    tmp = path.with_name(path.name + '.partial')
    with tmp.open('w') as f:
        json.dump(value, f, indent=2, allow_nan=False)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)
    disk_guard(path)
