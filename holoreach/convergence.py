"""Bounded real CUDA convergence gate; fixed isolated DEV suites before/after."""
import argparse
from dataclasses import asdict, replace
import json
import os
import random
import math
import time
from pathlib import Path
import numpy as np
import torch
from .train import (REWARD_OPTIONS, build, build_from_config, source_digest, add_pose_options,
                    pose_options, add_large_step_options, large_step_options,
                    UNIFORM_REWARD_OPTIONS, add_uniform_reward_options, uniform_reward_options,
                    CRITIC_SCHEDULE_OPTIONS, COM_OPTIONS, STAGED_OPTIONS, add_staged_options,
                    add_target_critic_option, staged_options, active_gpu_uuid,
                    RECIPE_ACTOR_OVERRIDES, POSE_OPTIONS)
from .ara_telemetry import RunTelemetry, add_ara_options, write_metric
from .config import (ABI_ID, ABI_SHA, MODEL_SHA, output_path, atomic_json, disk_guard,
                     PRODUCTION_CONFIG, Config, StagedConfig, ComCenterConfig,
                     ACTOR_ARCH_OPTIONS, LargeStepCurriculum, LargeStepTrainConfig, validate_actor_hidden_dims)
from .large_jump import LargeJumpBank
from .learner import actor_learning_rate, critic_learning_rate
from .evaluate import evaluate
from .checkpoint import save_checkpoint
from .warmup_cache import DEFAULT_WARMUP_CACHE,warmup

FAST_CONFIG=(512,1024,1024,4,2000)
LONG_UPDATES=3000
LONG_EVAL_STEPS=(0,400,1000,2000,3000)
ABLATION_RESUME_FIELDS = ('partial_base_tracking_scale', 'com_center_weight', 'com_center_scale',
                          'largejump_min_displacement', 'largejump_min_base_shift')


def fast_actor_lr_scale(update):
    """Keep the initial LR through eval-400, then cosine taper to 20% by update 600."""
    if update <= 400:
        return 1.
    phase = min((update - 400) / 200, 1.)
    return .2 + .8 * (.5 + .5 * math.cos(math.pi * phase))


def staged_resume_config(source_cfg, step, *, largejump_after_end_ratio=None,
                         sync_wm_critic_lr=None, target_critic_tau=None, critic_lr_end=None,
                         target_critic_tau_start_update=None,
                         partial_base_tracking_scale=None, com_center_weight=None, com_center_scale=None,
                         largejump_min_displacement=None, largejump_min_base_shift=None):
    """Allow only the named staged sampling, reward, LR and target overrides."""
    ablation = locals()
    changes = {key: ablation[key] for key in ABLATION_RESUME_FIELDS
               if ablation[key] is not None and ablation[key] != getattr(source_cfg, key)}
    if changes and not isinstance(source_cfg, StagedConfig):
        raise ValueError('Resume reward and jump bounds require a staged checkpoint')
    for key, value in (('target_critic_tau', target_critic_tau), ('critic_lr_end', critic_lr_end),
                       ('target_critic_tau_start_update', target_critic_tau_start_update)):
        if value is not None and value != getattr(source_cfg, key):
            if not isinstance(source_cfg, StagedConfig):
                raise ValueError(f'Changing {key} requires a staged checkpoint')
            changes[key] = value
    if sync_wm_critic_lr is not None and sync_wm_critic_lr != source_cfg.sync_wm_critic_lr:
        if not isinstance(source_cfg, StagedConfig) or sync_wm_critic_lr is not True:
            raise ValueError('Resume can only enable WM/critic LR sync on a staged checkpoint')
        changes['sync_wm_critic_lr'] = True
    if largejump_after_end_ratio is not None:
        if not isinstance(source_cfg, StagedConfig) or not source_cfg.largejump_end_update >= step > 0:
            raise ValueError('Large-jump override requires a staged boundary at or after the checkpoint')
        changes['largejump_after_end_ratio'] = largejump_after_end_ratio
    if not changes:
        return source_cfg
    base = source_cfg
    if not isinstance(base, ComCenterConfig) and changes.keys() & {'com_center_weight', 'com_center_scale'}:
        base = ComCenterConfig(**asdict(base))
    active = replace(base, **changes).validate()
    if active.uses_largejump != source_cfg.uses_largejump:
        raise ValueError('Resume cannot change the sampler bank type')
    return active


def large_step_config(source_cfg, curriculum, ratio=None):
    """Copy the source recipe byte-for-value apart from sampling knobs."""
    if not isinstance(source_cfg, ComCenterConfig) or not source_cfg.uses_largejump:
        raise ValueError('Large-step continuation requires a staged large-jump recipe')
    options = asdict(source_cfg)
    options['large_step'] = curriculum
    if ratio is not None:
        options['largejump_ratio'] = ratio
    return LargeStepTrainConfig(**options).validate()


def validate_full_checkpoint(payload, cfg, budget, *, cuda_device_count,
                             source_cfg=None, source_actor_lr=None):
    """Validate a CPU-mapped checkpoint without constructing a CUDA learner."""
    source_cfg = source_cfg or cfg
    staged = isinstance(source_cfg, StagedConfig)
    recipe = PRODUCTION_CONFIG if staged else FAST_CONFIG
    if (payload.get('schema'),payload.get('abi_id'),payload.get('abi_sha256'))!=(
            'r1pro-superreach-50hz-v0.8',ABI_ID,ABI_SHA):
        raise ValueError('Incompatible checkpoint ABI')
    if payload.get('model_sha') != MODEL_SHA:
        raise ValueError('Incompatible checkpoint physics model; 6-DoF requires fresh replay and WM')
    saved_config = dict(payload.get('config') or {})
    saved_config.setdefault('partial_joint_pos_mask', Config.partial_joint_pos_mask)
    saved_config.setdefault('sync_wm_critic_lr', Config.sync_wm_critic_lr)
    saved_config.setdefault('critic_lr_end', Config.critic_lr_end)
    saved_config.setdefault('target_critic_tau_start_update', Config.target_critic_tau_start_update)
    saved_config.setdefault('goal_xy_softsign_r0', Config.goal_xy_softsign_r0)
    if 'pose_action_features' in asdict(source_cfg):
        saved_config.setdefault('pose_action_features', Config.pose_action_features)
    for key in ACTOR_ARCH_OPTIONS:
        saved_config.setdefault(key, getattr(Config, key))
    saved_config['actor_hidden_dims'] = validate_actor_hidden_dims(saved_config['actor_hidden_dims'])
    for key in RECIPE_ACTOR_OVERRIDES:
        if getattr(cfg, key) != getattr(source_cfg, key):
            raise ValueError(f'Changing {key} requires a cold start')
    if 'large_step' in saved_config:
        saved_config['large_step'] = asdict(LargeStepCurriculum(**saved_config['large_step']))
    if any(getattr(cfg, key) != getattr(source_cfg, key) for key in UNIFORM_REWARD_OPTIONS):
        raise ValueError('Changing uniform reward settings requires a cold start')
    if cfg.goal_xy_softsign_r0 != source_cfg.goal_xy_softsign_r0:
        raise ValueError('Changing goal encoding requires a cold start')
    for key in REWARD_OPTIONS:
        saved_config.setdefault(key, getattr(Config, key))
    for key in ABLATION_RESUME_FIELDS:
        if key not in ('com_center_weight', 'com_center_scale'):
            saved_config.setdefault(key, getattr(Config, key))
    if cfg is None or source_cfg is None or saved_config!=asdict(source_cfg):
        raise ValueError('Resume requires the same CUDA learner configuration')
    required={'actor','critic','target_critic','wm','actor_opt','critic_opt','wm_opt',
              'step','optimizer_updates','torch_rng','cuda_rng','numpy_rng','collector','device_replay'}
    if not required.issubset(payload):
        raise ValueError(f'Full checkpoint required; missing {sorted(required-payload.keys())}')
    step=payload['step']; counters=payload['optimizer_updates']; replay=payload['device_replay']
    if (type(step) is not int or not 1000<=step<budget or step%1000
            or counters!={'actor':step,'critic':step*cfg.critic_epochs*cfg.critic_minibatches,
                          'wm':recipe[-1]+step*cfg.wm_batches}):
        raise ValueError('Checkpoint optimizer counters do not match a prior milestone')
    if isinstance(cfg, LargeStepTrainConfig):
        sampling_cfg = large_step_config(source_cfg, cfg.large_step, cfg.largejump_ratio)
        if cfg != staged_resume_config(sampling_cfg, step, target_critic_tau=cfg.target_critic_tau,
                                       critic_lr_end=cfg.critic_lr_end,
                                       target_critic_tau_start_update=cfg.target_critic_tau_start_update):
            raise ValueError('Large-step continuation may only change sampling and critic fields')
    elif staged and cfg != source_cfg:
        if not isinstance(cfg, StagedConfig) or cfg != staged_resume_config(
                source_cfg, step, sync_wm_critic_lr=cfg.sync_wm_critic_lr,
                target_critic_tau=cfg.target_critic_tau, critic_lr_end=cfg.critic_lr_end,
                target_critic_tau_start_update=cfg.target_critic_tau_start_update,
                largejump_after_end_ratio=(cfg.largejump_after_end_ratio
                                           if cfg.largejump_after_end_ratio != source_cfg.largejump_after_end_ratio else None),
                **{key: getattr(cfg, key) for key in ABLATION_RESUME_FIELDS}):
            raise ValueError('Staged resume may only change the allowed reward, sampling, LR, or EMA fields')
    elif not staged and any(getattr(cfg, key) != getattr(source_cfg, key)
                            for key in ABLATION_RESUME_FIELDS + REWARD_OPTIONS):
        raise ValueError('Resume reward and jump bounds require a staged checkpoint')
    elif not staged and cfg.target_critic_tau != source_cfg.target_critic_tau:
        raise ValueError('Changing target_critic_tau requires a staged checkpoint')
    elif not staged and cfg.target_critic_tau_start_update != source_cfg.target_critic_tau_start_update:
        raise ValueError('Changing target_critic_tau_start_update requires a staged checkpoint')
    elif not staged and cfg.critic_lr_end != source_cfg.critic_lr_end:
        raise ValueError('Changing critic_lr_end requires a staged checkpoint')
    elif not staged and (source_cfg.sync_wm_critic_lr or cfg.sync_wm_critic_lr):
        raise ValueError('Full resume with WM/critic LR sync requires a staged checkpoint')
    if staged:
        expected_lr = actor_learning_rate(source_cfg, step)
    else:
        expected_lr = cfg.lr*fast_actor_lr_scale(step) if source_actor_lr is None else source_actor_lr
    groups = payload['actor_opt']['param_groups']
    if not groups or any(g['lr'] != expected_lr for g in groups):
        raise ValueError('Checkpoint actor LR does not match the schedule')
    aux_rates = {}
    if staged:
        aux_rates['wm_opt'] = expected_lr if source_cfg.sync_wm_critic_lr else source_cfg.lr
    if staged or source_cfg.critic_lr_end is not None:
        aux_rates['critic_opt'] = critic_learning_rate(source_cfg, step)
    for key, lr in aux_rates.items():
        groups = payload[key]['param_groups']
        if not groups or any(g['lr'] != lr for g in groups):
            raise ValueError(f'Checkpoint {key} LR does not match the saved schedule')
    if (len(payload['cuda_rng'])!=cuda_device_count
            or replay['episodes'].shape!=(cfg.num_envs,cfg.replay_ticks)
            or replay['ticks']<step*recipe[3]):
        raise ValueError('Incompatible CUDA RNG topology or replay state')
    # Every collection tick appends exactly once to the device ring and adds
    # num_envs to both collected and the actor normalizer's sample count.
    collected=replay['ticks']*cfg.num_envs
    if payload['actor']['obs_normalizer.count'].item()!=collected:
        raise ValueError('Replay tick counter disagrees with actor normalizer count')
    return collected


def restore_full(learner, payload, budget, *, source_cfg=None, source_actor_lr=None):
    """Restore a trusted full CUDA checkpoint before the first collection tick."""
    collected = validate_full_checkpoint(payload, getattr(learner, 'cfg', None), budget,
                                         cuda_device_count=torch.cuda.device_count(),
                                         source_cfg=source_cfg, source_actor_lr=source_actor_lr)
    if not learner.device_replay:
        raise ValueError('Resume requires a CUDA learner with device replay')
    source_cfg = source_cfg or learner.cfg
    bank = learner.env.bank
    if isinstance(source_cfg, StagedConfig):
        # Bootstrap-only cache entries are not checkpoint state. Restore the saved
        # quota cycle at its original ratio; collect() applies any new ratio at u+1.
        bank.cache.clear()
        if source_cfg.uses_largejump:
            bank.set_ratio(source_cfg.largejump_at(payload['step']))
    for name in ('actor','critic','target_critic','wm','actor_opt','critic_opt','wm_opt'):
        getattr(learner,name).load_state_dict(payload[name])
    if isinstance(learner.cfg, LargeStepTrainConfig):
        bank.step_max_m = learner.cfg.large_step.max_at(payload['step'])
    learner.env.restore_state(payload['collector'])
    learner.replay.restore_state(payload['device_replay'])
    learner.updates=payload['step']
    learner.optimizer_updates=payload['optimizer_updates'].copy()
    learner.collected=collected
    learner.env.bank.rng.bit_generator.state=payload['numpy_rng']
    torch.set_rng_state(payload['torch_rng'])
    torch.cuda.set_rng_state_all(payload['cuda_rng'])
    if 'python_rng' in payload:
        random.setstate(payload['python_rng'])
    if 'numpy_global_rng' in payload:
        np.random.set_state(payload['numpy_global_rng'])
    learner.start=time.monotonic()


def resume_history(checkpoint, source, eval_steps, step):
    """Read completed predecessor evaluations and the exact metric prefix."""
    source=source or checkpoint.parent.parent
    saved=json.loads((source/'milestones.json').read_text())
    milestones={str(u):saved[str(u)] for u in eval_steps if u<=step}
    checkpoints={}
    for u in milestones:
        path=checkpoint.parent/f'checkpoint-{u}-parity.json'
        if path.is_file():
            checkpoints[u]=json.loads(path.read_text())
    checkpoints.setdefault(str(step),dict(step=step,full=str(checkpoint)))
    rows=[]
    with (source/'metrics.jsonl').open() as f:
        for u in range(1,step+1):
            line=f.readline()
            row=json.loads(line) if line else {}
            if row.get('update')!=u or row.get('optimizer_updates',{}).get('actor')!=u:
                raise ValueError(f'Incomplete predecessor metrics at update {u}')
            rows.append(row)
    if rows[-1]['actor_lr']!=2e-5:
        raise ValueError('Predecessor metric LR does not match checkpoint schedule')
    return milestones,checkpoints,rows


def read_large_step_recipe(path, curriculum, ratio, *, r0=None, **reward_overrides):
    """Use a recorded production recipe instead of the fast screen defaults."""
    recipe = json.loads(path.read_text())
    options = recipe['config'].copy()
    options['exploration_std'] = tuple(options['exploration_std'])
    cls = LargeStepTrainConfig if 'large_step' in options else ComCenterConfig
    source = cls(**options).validate()
    cadence = (source.num_envs, source.batch_size, source.wm_batch_size,
               recipe['collector_steps'], recipe['wm_warmup_updates'])
    if cadence != PRODUCTION_CONFIG or recipe['model_sha'] != MODEL_SHA:
        raise ValueError('Expected a matching staged production recipe')
    cfg = source if curriculum is None else large_step_config(source, curriculum, ratio)
    if r0 is not None:
        reward_overrides['goal_xy_softsign_r0'] = r0
    if reward_overrides:
        cfg = replace(cfg, **reward_overrides).validate()
    return recipe, source, cfg


def large_step_run_configs(a, curriculum):
    recipe, source, cfg = read_large_step_recipe(a.recipe, curriculum, a.largejump_ratio,
                                                r0=a.goal_xy_softsign_r0 or None, **uniform_reward_options(a))
    overrides = staged_options(a)
    for key in ('target_critic_tau', 'target_critic_tau_start_update') + RECIPE_ACTOR_OVERRIDES:
        if (value := getattr(a, key, None)) is not None:
            overrides[key] = value
    if overrides:
        cfg = replace(cfg, **overrides).validate()
    return recipe, source, cfg


def run_large_step(a, curriculum, *, resolved=None):
    """Run the production-shaped curriculum, with optional trusted full resume."""
    recipe, source, cfg = resolved if resolved is not None else large_step_run_configs(a, curriculum)
    out = output_path(a.output)
    if any(out.iterdir()):
        raise ValueError('Large-step fork requires an empty output directory')
    if a.resume:
        payload = torch.load(a.resume, map_location='cpu', mmap=True, weights_only=False)
        validate_full_checkpoint(payload, cfg, a.updates, source_cfg=source,
                                 cuda_device_count=torch.cuda.device_count())
        if 'partial' not in payload['collector'] or 'coverage_slot' not in payload['collector']:
            raise ValueError('Expected checkpointed Full/Partial assignment')
    else:
        payload = None
    start = payload['step'] if payload is not None else 0
    random.seed(cfg.seed)
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    expected_gpu = os.environ.get('HOLOREACH_EXPECTED_GPU')
    learner = build_from_config('cuda:0', cfg, partial_coverage=recipe['partial_coverage'],
                                train_manifest=Path(recipe['train_manifest']), expected_gpu=expected_gpu,
                                update=start)
    if payload is not None:
        restore_full(learner, payload, a.updates, source_cfg=source)
        del payload
    eval_every = cfg.eval_every if a.recipe_eval_cadence else 1000
    meta = dict(config=asdict(cfg), recipe=str(a.recipe.resolve()), source_digest=source_digest(),
                resume=str(a.resume.resolve()) if a.resume else None, start_update=start,
                total_updates=a.updates, eval_every=eval_every, pid=os.getpid(),
                partial_coverage=recipe['partial_coverage'],
                train_manifest=recipe['train_manifest'], eval_manifest=recipe['eval_manifest'], model_sha=MODEL_SHA,
                collector_steps=recipe['collector_steps'], wm_warmup_updates=recipe['wm_warmup_updates'],
                **({'banks': recipe['banks']} if 'banks' in recipe else {}),
                **{key: recipe.get(key, False) for key in ('eval_upper_shaper', 'eval_base_dr', 'eval_upper_dr')})
    atomic_json(out/'launch.json', meta)
    telemetry = RunTelemetry.start(out, a, gpu_uuid=lambda: active_gpu_uuid(learner.device))
    evaluations = {}

    def snapshot(save):
        step = learner.updates
        checkpoint = save_checkpoint(learner, out, export=False) if save else None
        with torch.random.fork_rng(devices=[learner.device]):
            result = evaluate(learner.actor, out/f'eval-{step}', video_frames=0,
                              dev_manifest=Path(recipe['eval_manifest']),
                              upper_shaper=recipe.get('eval_upper_shaper', False),
                              eval_base_dr=recipe.get('eval_base_dr', False),
                              eval_upper_dr=recipe.get('eval_upper_dr', False))
        evaluations[step] = dict(checkpoint=checkpoint, evaluation=result)
        atomic_json(out/'milestones.json', evaluations)

    print(f'Large-step run: start={start} target={a.updates} envs={cfg.num_envs} eval_every={eval_every}', flush=True)
    print(f'EVAL {learner.updates} started', flush=True)
    snapshot(False)
    if not a.resume:
        print(f'PREFILL start: {cfg.wm_prefill_ticks} ticks', flush=True)
        learner.collect(cfg.wm_prefill_ticks, upcoming_update=0)
        print('PREFILL complete', flush=True)
        for i in range(1, recipe['wm_warmup_updates'] + 1):
            losses = learner.train_world_model()
            if not all(math.isfinite(v) for v in losses):
                raise RuntimeError(f'Nonfinite WM warmup loss at step {i}: {losses}')
            if i == 1 or i % 100 == 0:
                print(f'WM warmup {i}/{recipe["wm_warmup_updates"]} loss={losses[0]:.7g}', flush=True)
        if learner.collection_coverage is not None:
            learner.collection_coverage.zero_()
        learner.execution_saturation.clear()
    with (out/'metrics.jsonl').open('x', buffering=1) as metrics:
        while learner.updates < a.updates:
            learner.collect(recipe['collector_steps'])
            row = learner.update()
            bank = learner.env.bank
            if isinstance(bank, LargeJumpBank):
                row['largejump_ratio'] = bank.ratio
                if bank.curriculum is not None:
                    row['large_step_max_m'] = bank.step_max_m
            write_metric(metrics, row)
            if learner.updates == start+1 or learner.updates % 25 == 0 or learner.updates == a.updates:
                atomic_json(out/'status.json', meta | row)
                print(json.dumps(row, allow_nan=False), flush=True)
            if learner.updates % eval_every == 0 or learner.updates == a.updates:
                disk_guard(out)
                snapshot(True)
    atomic_json(out/'RESULT.json', meta | dict(state='finished', update=learner.updates, milestones=evaluations))
    if telemetry is not None:
        telemetry.complete()
    return 0


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--output',required=True)
    p.add_argument('--updates',type=int,default=400)
    p.add_argument('--envs',type=int,default=64)
    p.add_argument('--batch-size',type=int,default=64)
    p.add_argument('--wm-batch-size',type=int,default=0)
    p.add_argument('--wm-warmup',type=int,default=2000)
    p.add_argument('--collector-steps',type=int,default=20)
    p.add_argument('--probe',action='store_true',help='100-update diagnostic only; never a production convergence receipt')
    p.add_argument('--warmup-cache',type=Path,default=DEFAULT_WARMUP_CACHE)
    p.add_argument('--no-warmup-cache',dest='warmup_cache',action='store_const',const=None)
    p.add_argument('--require-warmup-cache',action='store_true',help='fail on a cache miss without rebuilding')
    p.add_argument('--checkpoint-dir',type=Path,help='optional local storage for checkpoint artifacts')
    p.add_argument('--resume',type=Path,help='continue from a trusted full CUDA fast milestone checkpoint')
    p.add_argument('--seed-evals-from',type=Path,help='predecessor metrics/evaluations (default: checkpoint grandparent)')
    p.add_argument('--recipe', type=Path, help='Recorded staged launch.json for a reward-identical ablation')
    p.add_argument('--recipe-eval-cadence', action='store_true',
                   help='Use recipe config.eval_every instead of the legacy 1000-update recipe cadence')
    p.add_argument('--largejump-ratio', type=float, help='Override the large-jump quota in the recorded recipe')
    add_ara_options(p)
    add_pose_options(p, feature_default=None)
    add_uniform_reward_options(p)
    add_large_step_options(p)
    cold_reward_options = COM_OPTIONS + tuple(option for option in STAGED_OPTIONS
                                             if option[0].startswith('wrist_pos_fine_')
                                             or option[0] == 'fine_wrist_start_update')
    add_staged_options(p, CRITIC_SCHEDULE_OPTIONS + cold_reward_options)
    add_target_critic_option(p, default=None)
    a=p.parse_args()
    if a.resume:
        for key in RECIPE_ACTOR_OVERRIDES:
            if getattr(a, key) is not None:
                p.error(f'Use the saved {key} for --resume; overrides require a cold start')
    if a.resume and uniform_reward_options(a):
        p.error('Use the saved uniform reward settings for --resume')
    if a.resume and any(getattr(a, key) is not None for key, _, _ in cold_reward_options):
        p.error('Use the saved CoM and fine wrist settings for --resume')
    step_options = large_step_options(a)
    if a.largejump_ratio is not None and not step_options:
        p.error('--largejump-ratio requires a large-step curriculum')
    if step_options or a.recipe:
        if not a.recipe or a.updates < 1 or a.probe or a.seed_evals_from or a.require_warmup_cache or a.checkpoint_dir:
            p.error('Recipe run requires --recipe and positive --updates; no legacy probe/cache/history/output overrides')
        if set(pose_options(a)) - {'goal_xy_softsign_r0', *RECIPE_ACTOR_OVERRIDES}:
            p.error('Recipe run takes all other actor options from --recipe')
        if a.resume and a.goal_xy_softsign_r0:
            p.error('Use the saved goal encoding for --resume; the r0 override is cold-start only')
        return run_large_step(a, step_options.get('large_step'))
    if (staged_options(a) or a.target_critic_tau is not None
            or a.target_critic_tau_start_update is not None or a.recipe_eval_cadence):
        p.error('Critic schedule, target, CoM, fine wrist and recipe cadence options require --recipe')
    if a.updates<1 or a.wm_warmup<0:
        p.error('requires positive updates and nonnegative WM warmup')
    if a.probe and a.updates!=100:
        p.error('--probe requires exactly --updates 100')
    if a.seed_evals_from and not a.resume:
        p.error('--seed-evals-from requires --resume')
    if a.resume and (a.probe or a.require_warmup_cache or a.updates<2000 or a.updates%1000):
        p.error('--resume requires a fast 1000-update boundary and no warmup-cache requirement')
    long_screen=a.updates==LONG_UPDATES or bool(a.resume)
    fast_recipe=a.updates==1000 or long_screen
    if long_screen and (a.envs,a.batch_size,a.wm_batch_size,a.collector_steps,a.wm_warmup)!=FAST_CONFIG:
        p.error('Long fast screens require the supported fast configuration')
    eval_steps=(0,400,*range(1000,a.updates+1,1000)) if long_screen else ((0,400,a.updates) if a.updates>400 else (0,a.updates))
    out=output_path(a.output)
    digest=source_digest()
    uniform_options = uniform_reward_options(a)
    actor_options = pose_options(a)
    if a.resume:
        # Legacy full checkpoints contain serialized collector Clip objects.
        payload=torch.load(a.resume,map_location='cpu',mmap=True,weights_only=False)
        saved_options = payload['config']
        uniform_options = {k: v for k in UNIFORM_REWARD_OPTIONS
                           if (v := saved_options.get(k, getattr(Config, k))) != getattr(Config, k)}
        actor_options = {k: v for k in (*POSE_OPTIONS, 'pose_action_features')
                         if (v := saved_options.get(k, getattr(Config, k))) != getattr(Config, k)}
        if 'pose_head' in saved_options:
            actor_options.setdefault('pose_head', saved_options['pose_head'])
    learner=build('cuda:0',a.envs,a.batch_size,a.wm_batch_size,
                  **actor_options, **uniform_options)
    if learner.cfg.pose_head and a.warmup_cache == DEFAULT_WARMUP_CACHE:
        a.warmup_cache = DEFAULT_WARMUP_CACHE.with_stem(DEFAULT_WARMUP_CACHE.stem+'_pose_head')
    ckpt_dir=a.checkpoint_dir or out
    ckpt_dir.mkdir(parents=True,exist_ok=True)
    disk_guard(ckpt_dir)
    rows=[];durations=[];milestones={};checkpoints={};prior_rows=[];resume=None
    if a.resume:
        if any((out/name).exists() for name in ('metrics.jsonl','milestones.json','status.json','RESULT.json')):
            raise ValueError('Resume requires a fresh output directory')
        if any(ckpt_dir.glob('checkpoint-*')):
            raise ValueError('Resume requires a fresh checkpoint directory')
        restore_full(learner,payload,a.updates)
        del payload
        milestones,checkpoints,prior_rows=resume_history(a.resume,a.seed_evals_from,eval_steps,learner.updates)
        if prior_rows[-1]['optimizer_updates']!=learner.optimizer_updates or prior_rows[-1]['real_transitions']!=learner.collected:
            raise ValueError('Predecessor metrics disagree with checkpoint counters')
        resume=dict(checkpoint=str(a.resume.resolve()),update=learner.updates,
                    optimizer_updates=learner.optimizer_updates.copy(),real_transitions=learner.collected,
                    actor_lr=learner.actor_opt.param_groups[0]['lr'],seeded_evaluations=list(map(int,milestones)),
                    seeded_from=str(a.seed_evals_from or a.resume.parent.parent))
        atomic_json(out/'resume.json',resume)
        atomic_json(out/'milestones.json',milestones)
        print('RESUME '+json.dumps(resume),flush=True)
    def snapshot(save=False):
        step=learner.updates
        print(f'EVAL {step} started',flush=True)
        with torch.random.fork_rng(devices=[learner.device]):
            result=evaluate(learner.actor,out/f'eval-{step}',video_frames=0)
            checkpoint=save_checkpoint(learner,ckpt_dir,export=False) if save else None
        if checkpoint is not None:
            checkpoints[str(step)]=checkpoint
        milestones[str(step)]=result
        atomic_json(out/'milestones.json',milestones)
        print(f'EVAL{step} '+json.dumps(result),flush=True)
        return result,checkpoint
    telemetry = RunTelemetry.start(out, a, gpu_uuid=lambda: active_gpu_uuid(learner.device))
    if resume:
        before=milestones['0']
        cache_result='skipped (full resume)'
    else:
        before,_=snapshot(save=long_screen)
        cache_result=warmup(learner,a.wm_warmup,a.warmup_cache,require_hit=a.require_warmup_cache)
    start_update=learner.updates
    with (out/'metrics.jsonl').open('x' if resume else 'w',buffering=1) as f:
        # Preserve predecessor evidence, not live samples from this producer.
        for row in prior_rows:
            f.write(json.dumps(row,allow_nan=False)+'\n')
        for _ in range(start_update,a.updates):
            start=time.monotonic()
            learner.collect(a.collector_steps)
            # Adam.step is outside actor CUDA graph capture; keep WM/critic LR fixed.
            if fast_recipe:
                for group in learner.actor_opt.param_groups:
                    group['lr'] = learner.cfg.lr * fast_actor_lr_scale(learner.updates + 1)
            row=learner.update()
            row['actor_lr'] = learner.actor_opt.param_groups[0]['lr']
            rows.append(row)
            write_metric(f, row)
            if learner.updates == start_update+1 or learner.updates % 25 == 0 or learner.updates == a.updates:
                row['pid']=os.getpid()
                torch.cuda.synchronize()
                atomic_json(out/'status.json',row)
                print(json.dumps(row),flush=True)
            durations.append(time.monotonic()-start)
            if learner.updates in eval_steps[1:-1]:
                snapshot(save=True)
    after,checkpoint=snapshot(save=True)
    if tuple(map(int,milestones))!=eval_steps or learner.updates!=a.updates:
        raise RuntimeError("Incomplete evaluation schedule or actor budget")
    if long_screen and tuple(u for u in map(int,checkpoints) if u>start_update)!=tuple(u for u in eval_steps if u>start_update):
        raise RuntimeError('Incomplete checkpoint schedule')
    def aggregate(e,key):
        return float(np.mean([s[key] for s in e['suites'].values()]))
    improvement={k:dict(before=aggregate(before,k),after=aggregate(after,k)) for k in ('pos_mean_mm','ori_mean_deg','slew_rms')}
    factor=1. if a.probe else .8
    # Preserve the original screen checks at 1000u; the extension is observational.
    gate_after=milestones["1000"] if long_screen else after
    gate_rows=(prior_rows+rows)[:1000] if long_screen else rows
    checks=dict(updates=a.updates>=(100 if a.probe else 400),
        position=aggregate(gate_after,'pos_mean_mm')<factor*improvement['pos_mean_mm']['before'],
        orientation=aggregate(gate_after,'ori_mean_deg')<factor*improvement['ori_mean_deg']['before'],
        moving_orientation=gate_after['suites']['dev_full']['ori_mean_deg']<before['suites']['dev_full']['ori_mean_deg'],
        gradients=all(max(r[k] for r in gate_rows)<=1.00001 for k in ('actor_grad_norm_post','critic_grad_norm_post','wm_grad_norm_post')),
        bounded_slew=max(r['cmd_slew_rms'] for r in gate_rows)<10.,
        reset_crashes=True)
    if a.updates>=2000 and not long_screen:
        checks['moving_2000_below_42']=all(after['suites'][s]['ori_mean_deg']<42 for s in ('dev_full','dev_partial'))
    if fast_recipe or a.updates>=2000:
        expected=FAST_CONFIG if fast_recipe else PRODUCTION_CONFIG
        checks['production_config']=(a.envs,a.batch_size,a.wm_batch_size,a.collector_steps,a.wm_warmup)==expected
        checks['moving_monotonic']=all(
            before['suites'][s][key]>milestones['400']['suites'][s][key]>gate_after['suites'][s][key]
            for s in ('dev_full','dev_partial') for key in ('pos_mean_mm','ori_mean_deg'))
        checks['400_pooled']=all(np.mean([x[key] for x in milestones['400']['suites'].values()])<.8*np.mean([x[key] for x in before['suites'].values()]) for key in ('pos_mean_mm','ori_mean_deg'))
    if fast_recipe:
        for split in ('dev_full','dev_partial'):
            for key in ('base_yaw_p95_deg','ori_p95_deg','upper_pos_p95_mm'):
                checks[f'{split}_{key}_no_400_to_1000_regression']=(
                    gate_after['suites'][split][key]<=milestones['400']['suites'][split][key])
        for split in ('hold_full','hold_partial'):
            checks[f'{split}_world_ori_p95_below_20']=(gate_after['suites'][split]['ori_p95_deg']<20.)
    checks['source_unchanged']=source_digest()==digest
    result=dict(passed=all(checks.values()),checks=checks,updates=a.updates,probe_only=a.probe,
        envs=a.envs,batch_size=a.batch_size,wm_batch_size=a.wm_batch_size,collector_steps=a.collector_steps,wm_warmup=a.wm_warmup,wm_prefill_ticks=learner.cfg.wm_prefill_ticks,new_transitions_per_update=a.envs*a.collector_steps,
        source_digest=digest,warmup_cache=cache_result,fast_screen=a.updates==1000,gpu=torch.cuda.get_device_name(0),evaluation=improvement,
        before=before,after=after,milestones=milestones,checkpoints=checkpoints,
        evaluation_steps=list(eval_steps),gate_update=1000 if long_screen else a.updates,
        long_screen=long_screen,first=rows[0],last=rows[-1],
        max_norms={k:max(r[k] for r in rows) for k in ('actor_grad_norm','critic_grad_norm','encoder_grad_norm','actor_grad_norm_post','critic_grad_norm_post','encoder_grad_norm_post')},
        updates_per_second=1/float(np.mean(durations[3:] or durations)),rsi_retry_count=learner.env.rsi_retry_count,
        rsi_fallback_count=learner.env.rsi_fallback_count,reset_crashes=0,checkpoint=checkpoint,free_disk_bytes=disk_guard(out))
    atomic_json(out/'RESULT.json',result)
    if result['fast_screen']:
        # Retain a diagnostic receipt even on gate failure; never a release receipt.
        atomic_json(out/'fast_convergence_receipt.json',result)
    if telemetry is not None:
        telemetry.complete()
    print(json.dumps(result,indent=2),flush=True)
    # In the observational extension a missed 1000u gate is a result, not a process crash.
    return 0 if long_screen or result['passed'] else 2


if __name__=='__main__':
    raise SystemExit(main())
