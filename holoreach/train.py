"""Simulation-only training/export entrypoint. Artifacts live outside Git."""
import argparse
from dataclasses import asdict, fields
import hashlib
import json
import os
from pathlib import Path
import signal
import time
import torch
from .config import LargeStepCurriculum, LargeStepTrainConfig, Config, PoseConfig, BaseDRConfig, UpperExecutionConfig, FineWristConfig, StagedConfig, ComCenterConfig, output_path, atomic_json, disk_guard, ABI_ID, ABI_SHA, ABI_PATH, SENSOR_DIM, PRODUCTION_CONFIG, MODEL_PATH, MANIFEST
from .config import ACTOR_ARCH_OPTIONS, POSE_ACTION_FEATURE_MODES, validate_actor_hidden_dims
from .data import ReferenceBank
from .environment import Environment
from .large_jump import LargeJumpBank
from .learner import Learner
from .checkpoint import save_checkpoint,export_onnx,actor_from_checkpoint
from .ara_telemetry import RunTelemetry, add_ara_options, write_metric


def active_gpu_uuid(device):
    if torch.device(device).type != 'cuda':
        return None
    raw = getattr(torch.cuda.get_device_properties(device), 'uuid', None)
    if raw is None:
        return None
    try:
        from uuid import UUID
        return 'GPU-' + str(UUID(str(raw).removeprefix('GPU-')))
    except ValueError:
        return None


def source_digest():
    h=hashlib.sha256()
    for p in sorted([*Path(__file__).parent.glob('*.py'),ABI_PATH,MODEL_PATH]):
        h.update(p.name.encode());h.update(p.read_bytes())
    return h.hexdigest()


POSE_OPTIONS = ('pose_head', 'pose_loss_weight', 'pose_z_rl_grad_scale', 'pose_latent_align_weight', 'pose_critic',
                'goal_xy_softsign_r0') + ACTOR_ARCH_OPTIONS
RECIPE_ACTOR_OVERRIDES = ('pose_action_features', 'pose_critic') + ACTOR_ARCH_OPTIONS


def parse_actor_hidden_dims(text):
    try:
        return validate_actor_hidden_dims(tuple(int(part) for part in text.split(',')))
    except ValueError as exc:
        raise argparse.ArgumentTypeError('expected comma-separated positive integers') from exc


def add_pose_options(parser, *, feature_default: str | None = Config.pose_action_features):
    parser.add_argument('--pose-head', action='store_true')
    parser.add_argument('--pose-action-features', choices=POSE_ACTION_FEATURE_MODES, default=feature_default,
                        help='Pose-head action decoder inputs (default: full, or the saved recipe on convergence)')
    parser.add_argument('--pose-loss-weight', type=float, default=Config.pose_loss_weight)
    parser.add_argument('--pose-z-rl-grad-scale', type=float, default=Config.pose_z_rl_grad_scale)
    parser.add_argument('--pose-latent-align-weight', type=float, default=Config.pose_latent_align_weight)
    parser.add_argument('--pose-critic', action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument('--actor-hidden-dims', type=parse_actor_hidden_dims, metavar='WIDTH[,WIDTH...]')
    parser.add_argument('--pose-completer-single', action='store_true', default=None,
                        help='Predict pose directly (requires a non-latent pose feature mode)')
    parser.add_argument('--no-dyn-aux', dest='dyn_aux_head', action='store_false', default=None,
                        help='Disable the goal-free actor dynamics auxiliary head and loss')
    parser.add_argument('--goal-xy-softsign-r0', type=float, default=0.,
                        help='Radial XY goal encoding radius in meters (0 disables)')


def pose_options(args):
    opts = {k: value for k in POSE_OPTIONS if (value := getattr(args, k, None)) is not None
            and (k == 'pose_critic' or value != getattr(Config, k))}
    mode = getattr(args, 'pose_action_features', None)
    if mode is not None and mode != Config.pose_action_features:
        opts['pose_action_features'] = mode
    return opts


def add_upper_options(parser):
    parser.add_argument('--upper-shaper', action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument('--upper-dr', action=argparse.BooleanOptionalAction, default=None)


COM_OPTIONS = (
    ('com_center_weight', float, '--com-center-weight'),
    ('com_center_scale', float, '--com-center-scale'),
    ('com_target_x', float, '--com-target-x'),
    ('com_target_y', float, '--com-target-y'),
)
BASE_TRACKING_OPTIONS = (
    ('partial_base_tracking_scale', float, '--partial-base-tracking-scale'),
    ('largejump_min_displacement', float, '--largejump-min-displacement'),
    ('largejump_min_base_shift', float, '--largejump-min-base-shift'),
)
CRITIC_SCHEDULE_OPTIONS = (
    ('critic_lr_end', float, '--critic-lr-min'),
    ('sync_wm_critic_lr', bool, '--sync-wm-critic-lr'),
)
STAGED_OPTIONS = (
    ('fine_wrist_start_update', int, '--fine-wrist-start-update'),
    ('wrist_pos_fine_weight', float, '--wrist-pos-fine-weight'),
    ('wrist_pos_fine_scale', float, '--wrist-pos-fine-scale'),
    ('largejump_ratio', float, '--largejump-ratio'),
    ('largejump_start_update', int, '--largejump-start-update'),
    ('largejump_end_update', int, '--largejump-end-update'),
    ('largejump_after_end_ratio', float, '--largejump-after-end-ratio'),
    ('actor_lr_cosine_start', int, '--actor-lr-cosine-start'),
    ('actor_lr_cosine_end', int, '--actor-lr-cosine-end'),
    ('actor_lr_end', float, '--actor-lr-min'),
) + CRITIC_SCHEDULE_OPTIONS + COM_OPTIONS + BASE_TRACKING_OPTIONS


def add_target_critic_option(parser, *, default=Config.target_critic_tau):
    def tau_value(text):
        tau = float(text)
        if not 0. < tau <= 1.:
            raise argparse.ArgumentTypeError('must be in (0, 1]')
        return tau

    parser.add_argument('--target-critic-tau', type=tau_value, default=default,
                        help='Target critic parameter EMA weight per update (1.0 is a hard copy)')
    parser.add_argument('--target-critic-tau-start-update', type=int,
                        default=None if default is None else Config.target_critic_tau_start_update,
                        help='First absolute update using the configured EMA weight; hard copy before it')


def add_staged_options(parser, options=STAGED_OPTIONS):
    for key, kind, flag in options:
        if kind is bool:
            parser.add_argument(flag, dest=key, action='store_true',
                                help='Use the actor cosine schedule for WM and, unless overridden, critic')
        else:
            parser.add_argument(flag, dest=key, type=kind)


def staged_options(args):
    return {key: value for key, kind, _ in STAGED_OPTIONS
            if (value := getattr(args, key, None)) is not None and (kind is not bool or value)}


UNIFORM_REWARD_OPTIONS = ('hold_damp_weight', 'hold_damp_only_smooth_hold',
                          'reward_xy_softsign', 'mask_missing_ref_vel')
REWARD_OPTIONS = (
    'joint_pos_weight', 'partial_base_vel_scale', 'partial_body_scale', 'partial_joint_pos_target',
) + UNIFORM_REWARD_OPTIONS


def add_uniform_reward_options(parser):
    parser.add_argument('--hold-damp-weight', type=float)
    parser.add_argument('--hold-damp-only-smooth-hold', action=argparse.BooleanOptionalAction, default=None,
                        help='Apply hold velocity damping only to the stationary tail of smooth_hold clips')
    parser.add_argument('--reward-xy-softsign', action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument('--mask-missing-ref-vel', action=argparse.BooleanOptionalAction, default=None)


def uniform_reward_options(args):
    return {key: value for key in UNIFORM_REWARD_OPTIONS
            if (value := getattr(args, key, None)) is not None}


def add_reward_options(parser):
    add_uniform_reward_options(parser)
    parser.add_argument('--partial-joint-pos-mask', type=float, default=Config.partial_joint_pos_mask,
                        help='Joint-position reward mask for hidden joints (default: %(default)s)')
    parser.add_argument('--joint-pos-weight', type=float, default=Config.joint_pos_weight,
                        help='Joint-position reward weight (default: %(default)s)')
    parser.add_argument('--partial-base-vel-scale', type=float, default=Config.partial_base_vel_scale,
                        help='Partial base velocity and twist multiplier (default: inherit pose multiplier)')
    parser.add_argument('--partial-body-scale', type=float, default=Config.partial_body_scale,
                        help='Partial body reward multiplier (default: %(default)s)')
    parser.add_argument('--partial-joint-pos-target', choices=('ref', 'neutral'), default=Config.partial_joint_pos_target,
                        help='Partial posture reward target (default: %(default)s)')


def reward_options(args):
    return {key: value for key in REWARD_OPTIONS
            if (value := getattr(args, key, None)) is not None and value != getattr(Config, key)}


def add_manifest_options(parser):
    parser.add_argument('--train-manifest', type=Path, default=MANIFEST,
                        help='Reference manifest for the TRAIN sampler')
    parser.add_argument('--eval-manifest', type=Path,
                        help='Reference manifest for the canonical DEV and derived Hold suites')


def add_large_step_options(parser):
    parser.add_argument('--large-step-curriculum', action='store_true', help='Replace legacy jumps with linked translations')
    for field in fields(LargeStepCurriculum):
        default = getattr(LargeStepCurriculum, field.name)
        kwargs = dict(action='store_true', default=None) if isinstance(default, bool) else dict(type=type(default))
        parser.add_argument('--large-step-' + field.name.replace('_', '-'), dest='step_' + field.name,
                            help=f'Curriculum {field.name} (default: {default})', **kwargs)


def large_step_options(args):
    overrides = {f.name: v for f in fields(LargeStepCurriculum)
                 if (v := getattr(args, 'step_' + f.name, None)) is not None}
    if overrides.get('omni_reversal'):
        overrides.setdefault('forward_fraction', 0.)
    if getattr(args, 'large_step_curriculum', False) or overrides.get('omni_reversal'):
        return dict(large_step=LargeStepCurriculum(**overrides).validate())
    if overrides:
        raise ValueError('Large-step options require --large-step-curriculum')
    return {}


def build(device,envs,batch,wm_batch=0,*,partial_coverage=False,base_dr=False,upper_shaper=None,upper_dr=None,
          fine_wrist=False,large_jump=False,expected_gpu='NVIDIA GeForce RTX 3090',train_manifest=MANIFEST,
          partial_joint_pos_mask=Config.partial_joint_pos_mask,target_critic_tau=Config.target_critic_tau,
          target_critic_tau_start_update=Config.target_critic_tau_start_update,large_step=None,**pose_config):
    explicit_upper = upper_shaper is not None or upper_dr is not None
    base_tracking = {key: pose_config.pop(key) for key, _, _ in BASE_TRACKING_OPTIONS if key in pose_config}
    reward_config = {key: pose_config.pop(key) for key in REWARD_OPTIONS if key in pose_config}
    staged = any(key in pose_config for key, _, _ in STAGED_OPTIONS)
    com_center = any(key in pose_config for key, _, _ in COM_OPTIONS)
    config_type = (ComCenterConfig if com_center else StagedConfig if staged else FineWristConfig if fine_wrist else
                   UpperExecutionConfig if explicit_upper else BaseDRConfig if base_dr else
                   PoseConfig if set(pose_config) - set(ACTOR_ARCH_OPTIONS) else Config)
    if large_step is not None:
        config_type = LargeStepTrainConfig
        pose_config.update(large_step=large_step)
        pose_config.setdefault('largejump_ratio', .08)
    if staged and large_jump:
        pose_config.setdefault('largejump_ratio', .08)
    if explicit_upper:
        pose_config.update(upper_shaper=bool(upper_shaper), upper_dr=bool(upper_dr))
    if base_dr:
        pose_config['base_dr']=True
        pose_config.setdefault('privileged_base_dr', True)
    cfg=config_type(num_envs=envs,batch_size=batch,wm_batch_size=wm_batch,
                    partial_joint_pos_mask=partial_joint_pos_mask,target_critic_tau=target_critic_tau,
                    target_critic_tau_start_update=target_critic_tau_start_update,**pose_config,**base_tracking,**reward_config).validate()
    return build_from_config(device, cfg, partial_coverage=partial_coverage, train_manifest=train_manifest,
                             legacy_large_jump=large_jump and not staged, expected_gpu=expected_gpu)


def build_from_config(device, cfg, *, partial_coverage=False, train_manifest=MANIFEST,
                      legacy_large_jump=False, expected_gpu='NVIDIA GeForce RTX 3090', update=0):
    cfg.validate()
    torch.backends.cudnn.allow_tf32=False  # ONNX/CPU strict FP32 parity
    torch.backends.cuda.matmul.allow_tf32=False
    if device.startswith('cuda'):
        if expected_gpu is not None and torch.cuda.get_device_name(0) != expected_gpu:
            raise RuntimeError(f'Expected CUDA device {expected_gpu}')
        from .warp_environment import WarpEnvironment
        klass=WarpEnvironment
    else:
        klass=Environment
    jump_minima = dict(min_displacement=cfg.largejump_min_displacement, min_base_shift=cfg.largejump_min_base_shift)
    if isinstance(cfg, StagedConfig) and cfg.uses_largejump:
        bank = LargeJumpBank(train_manifest, seed=cfg.seed, ratio=cfg.largejump_at(update), **jump_minima,
                             curriculum=getattr(cfg, 'large_step', None), update=update)
    elif legacy_large_jump:
        bank = LargeJumpBank(train_manifest, seed=cfg.seed, **jump_minima)
    else:
        bank = ReferenceBank(train_manifest, seed=cfg.seed)
    learner=Learner(klass(bank,cfg.num_envs,device,partial_coverage=partial_coverage,
                          base_dr=cfg.base_dr,upper_shaper=cfg.upper_shaper,upper_dr=cfg.upper_dr,seed=cfg.seed),cfg)
    if device.startswith('cuda'):
        import torch._dynamo.config as dynamo_config
        dynamo_config.recompile_limit=32  # smoke/eval/real/imagined FK shape contexts
        import torch._functorch.config as functorch_config
        functorch_config.donated_buffer=False  # explicit retained-graph gradient audit
        learner.actor.fk.forward=torch.compile(learner.actor.fk.forward,fullgraph=True)
        learner.actor.forward=torch.compile(learner.actor.forward,fullgraph=True)
        learner.wm.forward=torch.compile(learner.wm.forward,fullgraph=True)
        learner.wm.rollout_loss=torch.compile(learner.wm.rollout_loss,fullgraph=True)
        learner.critic.forward=torch.compile(learner.critic.forward,fullgraph=True)
        learner.target_critic.forward=torch.compile(learner.target_critic.forward,fullgraph=True)
        learner.reward=torch.compile(learner.reward,fullgraph=True)
    return learner


def preflight(out):
    out=Path(out)
    disk_guard(out)
    digest=source_digest()
    for name in ('reference','smoke','throughput','convergence'):
        r=json.loads((out/f'verification/{name}_receipt.json').read_text())
        if not r.get('passed') or r.get('source_digest')!=digest:
            raise RuntimeError(f'Matching passed {name} receipt required')
        if name=='smoke' and not r.get('production_ready'):
            raise RuntimeError('Production smoke gate closed')
    if hashlib.sha256(ABI_PATH.read_bytes()).hexdigest()!=ABI_SHA:
        raise RuntimeError('Authoritative ABI checksum changed')
    if torch.cuda.get_device_name(0)!='NVIDIA GeForce RTX 3090':
        raise RuntimeError('Only local RTX 3090 authorized')
    return dict(passed=True,source_digest=digest,abi_id=ABI_ID,abi_sha256=ABI_SHA)


def run(args):
    options=pose_options(args) | staged_options(args) | reward_options(args) | large_step_options(args)
    options.update({k: getattr(args, k) for k in ('upper_shaper', 'upper_dr') if getattr(args, k, None) is not None})
    custom_recipe = (args.partial_coverage or args.partial_joint_pos_mask != Config.partial_joint_pos_mask
                     or args.train_manifest != MANIFEST or args.eval_manifest is not None
                     or args.target_critic_tau != Config.target_critic_tau
                     or args.target_critic_tau_start_update != Config.target_critic_tau_start_update)
    if (options or getattr(args, 'base_dr', False) or custom_recipe) and not args.diagnostic:
        raise ValueError('Pose and execution options require diagnostics or a separately verified launcher')
    out=output_path(args.output)
    if not args.diagnostic:
        if (args.envs,args.batch_size,args.wm_batch_size,args.collector_steps,args.wm_warmup)!=PRODUCTION_CONFIG:
            raise RuntimeError('Requested training config differs from verified production config')
        preflight(out)
    if not args.diagnostic:
        import socket
        if socket.gethostname()!='ccdesktop' or not args.device.startswith('cuda'):
            raise RuntimeError('Production requires ccdesktop RTX 3090 CUDA')
    if (out/'status.json').exists():
        prior=json.loads((out/'status.json').read_text())
        pid=prior.get('pid')
        if pid and Path(f'/proc/{pid}').exists():
            raise RuntimeError(f'Run has live PID {pid}')
    if getattr(args, 'base_dr', False):
        options['base_dr']=True
    learner=build(args.device,args.envs,args.batch_size,args.wm_batch_size,partial_coverage=args.partial_coverage,
                  partial_joint_pos_mask=args.partial_joint_pos_mask,train_manifest=args.train_manifest,
                  target_critic_tau=args.target_critic_tau,
                  target_critic_tau_start_update=args.target_critic_tau_start_update,**options)
    eval_options = {} if args.eval_manifest is None else {'dev_manifest': args.eval_manifest}
    stopped=False
    def stop(signum,frame):
        nonlocal stopped
        stopped=True
    signal.signal(signal.SIGTERM,stop)
    signal.signal(signal.SIGINT,stop)
    # The handler only sets a flag; all writes occur at coherent optimizer boundaries.
    recipe = asdict(learner.cfg)
    launch = dict(pid=os.getpid(), source_digest=source_digest(), config=recipe,
                  total_updates=args.updates, collector_steps=args.collector_steps, **learner.optimizer_learning_rates())
    atomic_json(out/'launch.json', launch)
    atomic_json(out/'status.json',dict(launch,state='initializing',update=0))
    telemetry = RunTelemetry.start(out, args, gpu_uuid=lambda: active_gpu_uuid(learner.device))
    learner.collect(learner.cfg.wm_prefill_ticks, upcoming_update=0)
    for warmup in range(args.wm_warmup):
        if stopped:break
        learner.train_world_model()
        if warmup%10==0:
            atomic_json(out/'status.json',dict(state='wm_warmup',config=recipe,wm_updates=warmup+1,update=0,pid=os.getpid(),
                                               **learner.optimizer_learning_rates()))
    with (out/'metrics.jsonl').open('a',buffering=1) as metrics:
        while not stopped and (args.updates==0 or learner.updates<args.updates):
            learner.collect(args.collector_steps)
            row=learner.update()
            disk_guard(out)
            write_metric(metrics, row)
            disk_guard(out)
            atomic_json(out/'status.json',dict(state='training',config=recipe,pid=os.getpid(),**row))
            print(json.dumps(dict(update=learner.updates, **learner.optimizer_learning_rates())), flush=True)
            if learner.updates%2000==0:
                save_checkpoint(learner,out,export=False)
                from .evaluate import evaluate
                evaluate(learner.actor,out/f'eval-{learner.updates}',video_frames=0,**eval_options)
    if stopped:
        saved=save_checkpoint(learner,out,prefix=f'stopped-{learner.updates}',export=False)
        exact=out/f'stopped-{learner.updates}.pt'
        os.link(saved['full'],exact)
        from .evaluate import evaluate
        evaluate(learner.actor,out/f'eval-stopped-{learner.updates}',video_frames=0,**eval_options)
        atomic_json(out/'status.json',dict(state='stopped',config=recipe,update=learner.updates,pid=os.getpid(),checkpoint=str(exact),
                                           **learner.optimizer_learning_rates()))
    else:
        saved=save_checkpoint(learner,out,export=False)
        atomic_json(out/'status.json',dict(state='finished',config=recipe,update=learner.updates,pid=os.getpid(),checkpoint=saved['full'],
                                           **learner.optimizer_learning_rates()))
        if telemetry is not None:
            telemetry.complete()
    return learner


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--output',required=True)
    p.add_argument('--device',default='cuda:0')
    p.add_argument('--envs',type=int,default=16)
    p.add_argument('--batch-size',type=int,default=32)
    p.add_argument('--wm-batch-size',type=int,default=0)
    p.add_argument('--updates',type=int,default=0,help='0 means continuous')
    p.add_argument('--collector-steps',type=int,default=20)
    p.add_argument('--wm-warmup',type=int,default=2000)
    p.add_argument('--diagnostic',action='store_true',help='Bounded diagnostics only; no production gate bypass')
    p.add_argument('--export-onnx',metavar='CHECKPOINT')
    add_ara_options(p)
    add_pose_options(p)
    add_upper_options(p)
    add_staged_options(p)
    add_large_step_options(p)
    add_target_critic_option(p)
    add_reward_options(p)
    add_manifest_options(p)
    p.add_argument('--partial-coverage', action='store_true')
    p.add_argument('--base-dr', action='store_true', help='Randomize base execution; expose its state only to training WM and critic')
    args=p.parse_args()
    if args.export_onnx:
        payload=torch.load(args.export_onnx,map_location='cpu',weights_only=False)
        actor=actor_from_checkpoint(payload)
        out=output_path(args.output)
        print(export_onnx(actor,out/'policy.onnx',torch.zeros(2,10,SENSOR_DIM),torch.randn(2,60)))
        return
    if args.diagnostic and not 0<args.updates<=20:
        p.error('--diagnostic requires --updates in [1,20]')
    run(args)


if __name__=='__main__':
    main()
