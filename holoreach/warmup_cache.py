"""Local post-prefill/WM-warmup snapshots for convergence verification."""
import hashlib
import json
from pathlib import Path
import pickle

import torch

from .checkpoint import atomic_torch
from .config import ACTOR_ARCH_OPTIONS, ABI_SHA, MANIFEST, MODEL_SHA, RUN_ROOT, controller_spec, env_path
from .data import Clip

DEFAULT_WARMUP_CACHE = env_path(
    'HOLOREACH_WARMUP_CACHE', RUN_ROOT / 'shared_wm_warmup_v0.8_holonomic_6dof.pt')


def warmup_key(cfg, steps):
    # Ignore convergence/evaluation-only changes, but invalidate on any change
    # to collection, WM math, normalization, or replay implementation.
    root=Path(__file__).parent
    modules=('planar', 'config', 'data', 'environment', 'kinematics',
             'learner', 'capture', 'pose_archive', 'policy', 'replay', 'rsi', 'warp_environment')
    digest=hashlib.sha256()
    for name in modules:
        digest.update((root/f'{name}.py').read_bytes())
    digest.update(MANIFEST.read_bytes())
    digest.update(json.dumps(controller_spec(),sort_keys=True).encode())
    warmup_sha=digest.hexdigest()
    return dict(schema=1, envs=cfg.num_envs, wm_prefill_ticks=cfg.wm_prefill_ticks,
                wm_warmup=steps, ABI_SHA=ABI_SHA, model_sha=MODEL_SHA,
                warmup_sha=warmup_sha, wm_batch=cfg.wm_batch_size or cfg.batch_size,
                replay_ticks=cfg.replay_ticks, lr=cfg.lr, seed=cfg.seed,
                exploration_std=cfg.exploration_std, pose_head=cfg.pose_head, pose_critic=cfg.pose_critic,
                pose_action_features=cfg.pose_action_features,
                **{key: getattr(cfg, key) for key in ACTOR_ARCH_OPTIONS})


def snapshot(learner, key):
    env=learner.env
    collector=env.checkpoint_state()
    # Keep the payload compatible with weights_only=True (no custom pickles).
    collector['clips']=[(c.episode_id,c.split,{k:torch.from_numpy(v) for k,v in c.arrays.items()},c.kind)
                        for c in collector['clips']]
    collector['bank_cycle']=[str(x) for x in collector['bank_cycle']]
    if 'gravity_bias' in collector:
        collector['gravity_bias']=collector['gravity_bias'].clone()
    return dict(key=key, wm=learner.wm.state_dict(), wm_opt=learner.wm_opt.state_dict(),
                actor_obs=learner.actor.obs_normalizer.state_dict(),
                critic_obs=learner.critic.obs_normalizer.state_dict(), collector=collector,
                replay=learner.replay.checkpoint_state(), collected=learner.collected,
                optimizer_updates=learner.optimizer_updates.copy(),
                torch_rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state(learner.device),
                numpy_rng=env.bank.rng.bit_generator.state)


def restore(learner, payload):
    learner.wm.load_state_dict(payload['wm'])  # Includes all three WM normalizers.
    learner.wm_opt.load_state_dict(payload['wm_opt'])
    learner.actor.obs_normalizer.load_state_dict(payload['actor_obs'])
    learner.critic.obs_normalizer.load_state_dict(payload['critic_obs'])
    learner.target_critic.obs_normalizer.load_state_dict(payload['critic_obs'])
    collector=dict(payload['collector'])
    collector['clips']=[Clip(e,s,{k:v.numpy().copy() for k,v in arrays.items()},kind)
                        for e,s,arrays,kind in collector['clips']]
    learner.env.restore_state(collector)
    learner.replay.restore_state(payload['replay'])
    learner.env.bank.rng.bit_generator.state=payload['numpy_rng']
    learner.collected=payload['collected']
    learner.optimizer_updates=payload['optimizer_updates'].copy()
    torch.set_rng_state(payload['torch_rng'])
    torch.cuda.set_rng_state(payload['cuda_rng'],learner.device)


def read_cache(path, key):
    try:
        payload=torch.load(path,map_location='cpu',weights_only=True,mmap=True)
    except FileNotFoundError:
        return None
    except (EOFError, RuntimeError, ValueError, pickle.UnpicklingError) as e:
        print(f'WARMUP cache unreadable; rebuilding: {e}',flush=True)
        return None
    return payload if isinstance(payload,dict) and payload.get('key')==key else None


def warmup(learner, steps, path, *, require_hit=False):
    key=warmup_key(learner.cfg,steps) if path else None
    if path:
        path=Path(path).expanduser().resolve()  # Allow an explicit local storage symlink.
        payload=read_cache(path,key)
        if payload is not None:
            print(f'WARMUP restoring {path}',flush=True)
            restore(learner,payload)
            print('WARMUP cache hit; prefill and WM warmup skipped',flush=True)
            return 'hit'
    if require_hit:
        raise RuntimeError(f'Required WARMUP cache missing, unreadable or incompatible: {path}')
    print(f'WARMUP collecting {learner.cfg.wm_prefill_ticks} prefill ticks',flush=True)
    learner.collect(learner.cfg.wm_prefill_ticks)
    print(f'WARMUP training WM for {steps} steps',flush=True)
    for i in range(steps):
        learner.train_world_model()
        if (i+1)%250==0 or i+1==steps:
            print(f'WARMUP WM {i+1}/{steps}',flush=True)
    if path:
        path.parent.mkdir(parents=True,exist_ok=True)
        atomic_torch(path,snapshot(learner,key))
        print(f'WARMUP saved {path}',flush=True)
    return 'built' if path else 'disabled'
