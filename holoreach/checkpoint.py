"""Atomic full/compact checkpoints and q_ref-free deployment ONNX export."""
from dataclasses import asdict
from pathlib import Path
import os
import random
import tempfile
import numpy as np
import torch
from .config import LargeStepTrainConfig, Config, PoseConfig, BaseDRConfig, UpperExecutionConfig, FineWristConfig, StagedConfig, ComCenterConfig, atomic_json, disk_guard, ABI_ID, ABI_SHA, MODEL_SHA, ACTION_DIM, SENSOR_DIM
from .config import ACTOR_ARCH_OPTIONS
from .policy import Actor


def atomic_torch(path,payload):
    path=Path(path)
    disk_guard(path,reserve=512*1024**2)
    tmp=None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent,prefix=path.name+'.',suffix='.partial',delete=False) as f:
            tmp=Path(f.name)
            torch.save(payload,f)
            f.flush();os.fsync(f.fileno())
        os.replace(tmp,path)
    finally:
        if tmp is not None:
            tmp.unlink(missing_ok=True)
    disk_guard(path)


def config_from_checkpoint(payload):
    """Restore serialized options; absent fields use historical dataclass defaults."""
    if (payload.get('abi_id'), payload.get('abi_sha256')) != (ABI_ID, ABI_SHA):
        raise ValueError('Incompatible checkpoint ABI; no silent adaptation')
    if payload.get('model_sha', MODEL_SHA) != MODEL_SHA:
        raise ValueError('Checkpoint model identity mismatch')
    options = payload.get('config', {})
    config_type = LargeStepTrainConfig if 'large_step' in options else ComCenterConfig if 'com_center_weight' in options else StagedConfig if 'fine_wrist_start_update' in options else FineWristConfig if 'wrist_pos_fine_weight' in options else UpperExecutionConfig if 'upper_shaper' in options else BaseDRConfig if 'base_dr' in options else PoseConfig if 'pose_head' in options else Config
    return config_type(**options).validate()


def actor_from_checkpoint(payload):
    actor = Actor(**config_from_checkpoint(payload).actor_options())
    actor.load_state_dict(payload['actor'])
    return actor


def export_onnx(actor,path,history,goal):
    # Export the same weights through eager FK, not a Dynamo-wrapped method.
    cpu=Actor(pose_head=actor.pose_head, pose_z_rl_grad_scale=actor.pose_z_rl_grad_scale,
              goal_xy_softsign_r0=actor.goal_xy_softsign_r0,
              pose_action_features=actor.pose_action_features,
              **{key: getattr(actor, key) for key in ACTOR_ARCH_OPTIONS}).eval()
    cpu.load_state_dict({k:v.detach().cpu() for k,v in actor.state_dict().items()})
    h,g=history.detach().cpu(),goal.detach().cpu()
    path=Path(path)
    disk_guard(path,reserve=64*1024**2)
    tmp=path.with_name(path.name+'.partial')
    torch.onnx.export(cpu,(h,g),str(tmp),input_names=['state_history','urr_goal'],output_names=['raw_action'],
                      dynamic_axes={'state_history':{0:'N'},'urr_goal':{0:'N'},'raw_action':{0:'N'}},
                      opset_version=18,dynamo=False)
    import onnx
    model=onnx.load(str(tmp))
    onnx.checker.check_model(model)
    import onnxruntime as ort
    session=ort.InferenceSession(str(tmp),providers=['CPUExecutionProvider'])
    observations=session.get_inputs()
    outputs=session.get_outputs()
    if [x.shape[1:] for x in observations]!=[[10,SENSOR_DIM],[60]] or len(outputs)!=1 or outputs[0].shape[1:]!=[ACTION_DIM]:
        raise AssertionError('ONNX ABI shape mismatch')
    diffs=[]
    for batch in [1,len(h),3]:
        hh=h[:1].repeat(batch,1,1)
        gg=g[:1].repeat(batch,1)
        with torch.no_grad():
            expected=cpu(hh,gg).numpy()
        got=session.run(None,{'state_history':hh.numpy(),'urr_goal':gg.numpy()})[0]
        diffs.append(float(np.max(np.abs(got-expected))))
    with torch.no_grad():
        device_expected=actor(history,goal).detach().cpu().numpy()
    device_got=session.run(None,{'state_history':h.numpy(),'urr_goal':g.numpy()})[0]
    diffs.append(float(np.max(np.abs(device_got-device_expected))))
    maximum=max(diffs)
    if maximum>=1e-6:
        raise AssertionError(f'ONNX parity {maximum}')
    os.replace(tmp,path)
    disk_guard(path)
    return dict(max_action_diff=maximum,batches=[1,len(h),3],inputs=[x.name for x in session.get_inputs()])


# Compiled CUDA and eager CUDA can round equivalent float32 operations
# differently. Serialization itself is still required to be exact.
CHECKPOINT_ACTION_ATOL = 5e-6


def checkpoint_action_diff(expected, actual):
    if expected.shape != actual.shape or expected.dtype != actual.dtype:
        raise AssertionError('Checkpoint action shape or dtype mismatch')
    maximum = float((actual - expected).abs().max())
    if not np.isfinite(maximum) or maximum > CHECKPOINT_ACTION_ATOL:
        raise AssertionError(f'Checkpoint action difference {maximum} exceeds {CHECKPOINT_ACTION_ATOL}')
    return maximum


@torch.no_grad()
def verify_checkpoint(learner, fullpath, compactpath, step, export=False):
    h = learner.env.history
    g, _ = learner.env.targets()
    expected = learner.actor(h, g)
    state = {k: v.detach().cpu() for k, v in learner.actor.state_dict().items()}
    differences = []
    # Reconstructing an Actor must not advance the learner's RNG stream.
    with torch.random.fork_rng(devices=[]):
        for path in (fullpath, compactpath):
            payload = torch.load(path, map_location='cpu', weights_only=False, mmap=True)
            saved = payload['actor']
            if payload['step'] != step or saved.keys() != state.keys() or any(
                saved[k].dtype != v.dtype or not torch.equal(saved[k], v) for k, v in state.items()
            ):
                raise AssertionError(f'Checkpoint actor state mismatch: {path}')
            a = actor_from_checkpoint(payload).to(learner.device)
            differences.append(checkpoint_action_diff(expected, a(h, g)))
        onnx_result = export_onnx(learner.actor, fullpath.parent/f'policy-{step}.onnx', h, g) if export else None
    receipt = dict(step=step, full=str(fullpath), compact=str(compactpath), max_action_diff=max(differences),
                   action_atol=CHECKPOINT_ACTION_ATOL, actor_state_exact=True, onnx=onnx_result)
    stem = fullpath.name.removesuffix('-full.pt')
    atomic_json(fullpath.parent/f'{stem}-parity.json', receipt)
    return receipt


def save_checkpoint(learner,directory,prefix=None,export=False):
    out=Path(directory)
    step=learner.updates
    stem=f'checkpoint-{step}' if prefix is None else prefix
    compact={'schema':'r1pro-superreach-50hz-v0.8','abi_id':ABI_ID,'abi_sha256':ABI_SHA,
             'state_layout':['q_u18','dq_u18','omega_B3','a_prev21'],
             'actor':learner.actor.state_dict(),'step':step,'config':asdict(learner.cfg),'model_sha':MODEL_SHA}
    compact['config'] = {k: v for k, v in compact['config'].items()
                         if k not in ('base_dr', 'privileged_base_dr', 'upper_shaper', 'upper_dr')}
    full={**compact,'config':asdict(learner.cfg),'model_sha':MODEL_SHA,'wm':learner.wm.state_dict(),'critic':learner.critic.state_dict(),
          'target_critic':learner.target_critic.state_dict(),
          'actor_opt':learner.actor_opt.state_dict(),'wm_opt':learner.wm_opt.state_dict(),
          'critic_opt':learner.critic_opt.state_dict(),'optimizer_updates':learner.optimizer_updates,
          'torch_rng':torch.get_rng_state(),'cuda_rng':torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
          'numpy_rng':learner.env.bank.rng.bit_generator.state,
          'python_rng':random.getstate(),'numpy_global_rng':np.random.get_state(),
          'collector':learner.env.checkpoint_state() if learner.device_replay else dict(qpos=[d.qpos.copy() for d in learner.env.worlds],qvel=[d.qvel.copy() for d in learner.env.worlds],
                           time=[d.time for d in learner.env.worlds],history=learner.env.history,
                           clips=learner.env.clips,ticks=learner.env.ticks,episode=learner.env.episode,
                           previous=learner.env.previous,commands=learner.env.commands)}
    if learner.device_replay:
        full['device_replay']=learner.replay.checkpoint_state()
    else:
        full.update(replay_rng=learner.replay.rng.bit_generator.state,replay=learner.replay.lanes)
        if learner.cfg.base_dr:
            full['collector']['base_dr']=learner.env.base_dr.checkpoint_state()
        if learner.cfg.upper_execution:
            full['collector']['upper']=learner.env.upper.checkpoint_state()
    fullpath=out/f'{stem}-full.pt'
    compactpath=out/f'{stem}-compact.pt'
    atomic_torch(fullpath,full)
    atomic_torch(compactpath,compact)
    return verify_checkpoint(learner,fullpath,compactpath,step,export=export)
