"""Fast and staged continuation contract tests (no CUDA required)."""
from contextlib import nullcontext
from dataclasses import asdict, replace
import json
import sys
from types import SimpleNamespace as NS
from unittest.mock import Mock

import numpy as np
import pytest
import torch

from . import convergence as driver
from .config import ComCenterConfig, Config, LargeStepCurriculum, LargeStepTrainConfig, StagedConfig
from .learner import Learner
from .replay import CUDAReplay


MODELS=('actor','critic','target_critic','wm')
OPTIMIZERS=('actor_opt','critic_opt','wm_opt')


def learner_fixture():
    cfg=Config(num_envs=2)
    learner=NS(cfg=cfg,device_replay=True,device='cuda:0',updates=0,collected=0)
    for name in MODELS:
        model=torch.nn.Linear(2,1)
        model.obs_normalizer=torch.nn.Module()
        model.obs_normalizer.register_buffer('count',torch.zeros((),dtype=torch.long))
        setattr(learner,name,model)
    for name in OPTIMIZERS:
        model=getattr(learner,name[:-4])
        optimizer=torch.optim.Adam(model.parameters(),lr=2e-5 if name=='actor_opt' else cfg.lr)
        setattr(learner,name,optimizer)
    learner.env=NS(restore_state=Mock(),bank=NS(rng=np.random.default_rng()),rsi_retry_count=0,rsi_fallback_count=0)
    learner.replay=CUDAReplay(cfg.num_envs,cfg.replay_ticks,cfg.seed,'cpu')
    return learner


def make_payload(step):
    source=learner_fixture()
    for name in OPTIMIZERS:
        getattr(source,name[:-4])(torch.randn(1,2)).sum().backward()
        getattr(source,name).step()
    source.target_critic.obs_normalizer.count.fill_(33)
    replay=source.replay
    replay.ticks=426+step*4
    replay.episodes.fill_(13)
    replay.storage={'example':torch.randn_like(replay.episodes,dtype=torch.float32)}
    torch.rand(3,generator=replay.rng)
    source.actor.obs_normalizer.count.fill_(replay.ticks*source.cfg.num_envs)
    source.env.bank.rng.integers(7)
    return dict(schema='r1pro-superreach-50hz-v0.8',abi_id=driver.ABI_ID,abi_sha256=driver.ABI_SHA,model_sha=driver.MODEL_SHA,
                config=asdict(source.cfg),step=step,optimizer_updates=dict(actor=step,critic=step*20,wm=2000+step*10),
                torch_rng=torch.get_rng_state(),cuda_rng=[torch.arange(3,dtype=torch.uint8)],
                numpy_rng=source.env.bank.rng.bit_generator.state,collector={'history':torch.randn(2,10,60)},
                device_replay=replay.checkpoint_state(),
                **{name:getattr(source,name).state_dict() for name in MODELS+OPTIMIZERS})


def test_full_restore_preserves_tensors_moments_and_rng(tmp_path,monkeypatch):
    checkpoint=tmp_path/'checkpoint-1000-full.pt'
    torch.save(make_payload(1000),checkpoint)
    payload=torch.load(checkpoint,map_location='cpu',mmap=True,weights_only=False)
    learner=learner_fixture()
    set_cuda=Mock()
    monkeypatch.setattr(torch.cuda,'device_count',lambda:1)
    monkeypatch.setattr(torch.cuda,'set_rng_state_all',set_cuda)
    with torch.random.fork_rng(devices=[]):
        driver.restore_full(learner,payload,3000)
        assert torch.equal(torch.get_rng_state(),payload['torch_rng'])
    assert set_cuda.call_args.args[0] is payload['cuda_rng']
    assert learner.updates==1000 and learner.collected==8852
    assert learner.optimizer_updates==payload['optimizer_updates']
    assert learner.optimizer_updates is not payload['optimizer_updates']
    for name in MODELS+OPTIMIZERS:
        torch.testing.assert_close(getattr(learner,name).state_dict(),payload[name],rtol=0,atol=0)
    torch.testing.assert_close(learner.replay.checkpoint_state(),payload['device_replay'],rtol=0,atol=0)
    assert learner.env.bank.rng.bit_generator.state==payload['numpy_rng']
    assert learner.env.restore_state.call_args.args[0] is payload['collector']


@pytest.mark.parametrize('bad', ['compact','abi','physics','budget','lr','count'])
def test_rejects_incompatible_full_state(bad,monkeypatch):
    payload=make_payload(1000)
    learner=learner_fixture()
    monkeypatch.setattr(torch.cuda,'device_count',lambda:1)
    if bad=='compact': del payload['wm_opt']
    if bad=='abi': payload['abi_sha256']='wrong'
    if bad=='physics': del payload['model_sha']
    if bad=='lr': payload['actor_opt']['param_groups'][0]['lr']=1e-4
    if bad=='count': payload['actor']['obs_normalizer.count']+=1
    with pytest.raises(ValueError):
        driver.restore_full(learner,payload,1000 if bad=='budget' else 3000)
    learner.env.restore_state.assert_not_called()
    assert learner.updates==0


@pytest.mark.parametrize('start,budget', [(1000,3000),(3000,5000)])
def test_resume_runs_only_future_updates_and_evaluations(start,budget,tmp_path,monkeypatch):
    source=tmp_path/'predecessor'; source.mkdir()
    checkpoints=source/'checkpoints'; checkpoints.mkdir()
    checkpoint=checkpoints/f'checkpoint-{start}-full.pt'
    payload=make_payload(start)
    torch.save(payload,checkpoint)
    learner=learner_fixture()
    out=tmp_path/'successor'; out.mkdir()
    sessions=[]; saves=[]; rates=[]
    eval_steps=(0,400,*range(1000,budget+1,1000))

    def suite(u):
        grade={0:80,400:30,1000:10}.get(u,8)
        metrics=dict.fromkeys(('pos_mean_mm','ori_mean_deg','slew_rms','base_yaw_p95_deg','ori_p95_deg','upper_pos_p95_mm'),grade)
        return dict(suites=dict.fromkeys(('dev_full','dev_partial','hold_full','hold_partial'),metrics))

    (source/'milestones.json').write_text(json.dumps({str(u):suite(u) for u in eval_steps if u<=start}))

    def row(u):
        return dict(dict.fromkeys(('actor_grad_norm','critic_grad_norm','encoder_grad_norm','actor_grad_norm_post',
                                  'critic_grad_norm_post','encoder_grad_norm_post','wm_grad_norm_post','cmd_slew_rms'),.1),
                    update=u,optimizer_updates=dict(actor=u,critic=u*20,wm=2000+u*10),real_transitions=(426+u*4)*2,
                    actor_lr=1e-4*driver.fast_actor_lr_scale(u))

    (source/'metrics.jsonl').write_text(''.join(json.dumps(row(u))+'\n' for u in range(1,start+1)))

    def update():
        learner.updates+=1
        rates.append(learner.actor_opt.param_groups[0]['lr'])
        return row(learner.updates)

    def evaluate(actor,path,video_frames):
        sessions.append(learner.updates)
        assert path.name==f'eval-{learner.updates}' and video_frames==0
        return suite(learner.updates)

    def save(learner,path,export):
        saves.append(learner.updates)
        assert not export
        return {'step':learner.updates}

    learner.update=update
    learner.collect=Mock()
    warmup=Mock(side_effect=AssertionError('resume must not warm up'))
    for name,value in dict(build=lambda *a:learner, output_path=PathLike, source_digest=lambda:'test',
                           evaluate=evaluate,save_checkpoint=save,warmup=warmup).items():
        monkeypatch.setattr(driver,name,value)
    monkeypatch.setattr(torch.random,'fork_rng',lambda **kw:nullcontext())
    for name,value in dict(device_count=lambda:1,set_rng_state_all=Mock(),synchronize=Mock(),get_device_name=lambda i:'mock').items():
        monkeypatch.setattr(torch.cuda,name,value)
    monkeypatch.setattr(sys,'argv',['convergence','--output',str(out),'--updates',str(budget),
                                   '--envs','512','--batch-size','1024','--wm-batch-size','1024',
                                   '--collector-steps','4','--wm-warmup','2000','--resume',str(checkpoint)])
    assert driver.main()==0
    warmup.assert_not_called()
    assert learner.collect.call_count==budget-start
    assert rates==[2e-5]*(budget-start)
    assert sessions==saves==[start+1000,budget]
    result=json.loads((out/'RESULT.json').read_text())
    assert result['passed'] and result['evaluation_steps']==list(eval_steps)
    assert result['first']['update']==start+1 and result['last']['update']==budget
    assert json.loads((out/'resume.json').read_text())['update']==start
    assert json.loads((out/'status.json').read_text())['actor_lr']==2e-5
    rows=map(json.loads,(out/'metrics.jsonl').read_text().splitlines())
    assert [r['update'] for r in rows]==list(range(1,budget+1))


def staged_payload():
    cfg=StagedConfig(num_envs=2, actor_lr_cosine_start=6500, actor_lr_cosine_end=9500,
                     actor_lr_end=2e-5, largejump_ratio=.04, largejump_start_update=5000,
                     largejump_end_update=8000).validate()
    payload=make_payload(8000)
    payload['config']=asdict(cfg)
    payload['actor_opt']['param_groups'][0]['lr']=6.000000000000001e-5
    return cfg,payload


@pytest.mark.parametrize('ratio,sync,tau,critic_end', [(.04, False, None, None), (0., False, None, None),
                                                      (0., True, None, None), (0., True, .05, 1e-4)])
def test_staged_resume_uses_saved_lr_then_absolute_live_schedule(ratio,sync,tau,critic_end,monkeypatch):
    cfg,payload=staged_payload()
    learner=object.__new__(Learner)
    vars(learner).update(vars(learner_fixture()))
    learner.cfg=driver.staged_resume_config(cfg,8000,largejump_after_end_ratio=ratio,
                                           sync_wm_critic_lr=sync,target_critic_tau=tau,critic_lr_end=critic_end)
    assert learner.cfg.critic_lr_end == critic_end
    assert learner.cfg.sync_wm_critic_lr is sync
    assert learner.cfg.target_critic_tau == (1.0 if tau is None else tau)
    assert payload['config']['target_critic_tau'] == cfg.target_critic_tau == 1.0
    if tau is not None:
        with pytest.raises(ValueError, match='same CUDA learner configuration'):
            driver.validate_full_checkpoint(payload,learner.cfg,10000,cuda_device_count=1)
        with pytest.raises(ValueError, match='target_critic_tau'):
            driver.validate_full_checkpoint(payload,replace(learner.cfg,target_critic_tau=0.),10000,
                                            source_cfg=cfg,cuda_device_count=1)
    if sync:
        del payload['config']['sync_wm_critic_lr']  # Legacy checkpoint schema
    bank=learner.env.bank
    bank.cache={'bootstrap': object()}
    bank.set_ratio=Mock()
    monkeypatch.setattr(torch.cuda,'device_count',lambda:1)
    monkeypatch.setattr(torch.cuda,'set_rng_state_all',Mock())
    with torch.random.fork_rng(devices=[]):
        driver.restore_full(learner,payload,10000,source_cfg=cfg)
    assert learner.updates==8000 and not bank.cache
    assert learner.optimizer_updates==payload['optimizer_updates']
    for name in MODELS+OPTIMIZERS:
        torch.testing.assert_close(getattr(learner,name).state_dict(),payload[name],rtol=0,atol=0)
    assert isinstance(learner.replay,CUDAReplay)
    torch.testing.assert_close(learner.replay.checkpoint_state(),payload['device_replay'],rtol=0,atol=0)
    bank.set_ratio.assert_called_once_with(0.)  # restore ratio at the source checkpoint
    Learner.collect(learner,0)
    assert bank.set_ratio.call_args.args==(ratio,)  # apply to the next collection
    assert [learner.cfg.largejump_at(u) for u in (7999,8000,10000)]==[.04,ratio,ratio]
    for u,expected in [(6500,1e-4),(8001,5.995811210559017e-5),(9500,2e-5),(10000,2e-5)]:
        learner.optimizer_updates['actor']=u-1
        assert Learner.step_actor(learner)==pytest.approx(expected,rel=1e-10)
    assert {'sync_wm_critic_lr': False, **payload['config']} == asdict(cfg)
    assert cfg.largejump_after_end_ratio == 0.


@pytest.mark.parametrize('source_type', [StagedConfig, ComCenterConfig])
def test_staged_resume_allows_base_and_com_ablation_with_legacy_schema(source_type):
    staged, payload = staged_payload()
    source = source_type(**asdict(staged))
    payload['config'] = asdict(source)
    for key in ('partial_base_tracking_scale', 'largejump_min_displacement', 'largejump_min_base_shift',
                'joint_pos_weight', 'partial_base_vel_scale', 'partial_body_scale', 'partial_joint_pos_target'):
        del payload['config'][key]
    original = payload['config'].copy()
    active = driver.staged_resume_config(
        source, 8000, sync_wm_critic_lr=True, largejump_after_end_ratio=.06,
        partial_base_tracking_scale=0., com_center_weight=1.5, com_center_scale=.12,
        largejump_min_base_shift=.15, largejump_min_displacement=.15)
    assert isinstance(active, ComCenterConfig)
    assert (source.com_center_weight, source.partial_base_tracking_scale) == (0., 1.)
    assert (active.com_center_weight, active.com_center_scale, active.partial_base_tracking_scale) == (1.5, .12, 0.)
    assert (active.largejump_min_base_shift, active.largejump_min_displacement) == (.15, .15)
    assert [active.largejump_at(u) for u in (7999, 8000, 8001, 10000)] == [.04, .06, .06, .06]
    driver.validate_full_checkpoint(payload, active, 10000, cuda_device_count=1, source_cfg=source)
    with pytest.raises(ValueError, match='only change'):
        driver.validate_full_checkpoint(payload, replace(active, com_target_x=.05), 10000,
                                        cuda_device_count=1, source_cfg=source)
    assert payload['config'] == original


def test_synced_checkpoint_validated_using_saved_auxiliary_rates():
    cfg, payload = staged_payload()
    cfg = replace(cfg, sync_wm_critic_lr=True)
    payload['config'] = asdict(cfg)
    actor_lr = payload['actor_opt']['param_groups'][0]['lr']
    payload['wm_opt']['param_groups'][0]['lr'] = actor_lr
    with pytest.raises(ValueError, match='critic_opt LR'):
        driver.validate_full_checkpoint(payload, cfg, 10000, cuda_device_count=1)
    payload['critic_opt']['param_groups'][0]['lr'] = actor_lr
    driver.validate_full_checkpoint(payload, cfg, 10000, cuda_device_count=1)


def test_staged_resume_rejects_fast_lr_and_unrelated_recipe_change():
    cfg,payload=staged_payload()
    with pytest.raises(ValueError,match='only change'):
        driver.validate_full_checkpoint(payload,replace(cfg,actor_lr_cosine_end=9600),10000,
                                        source_cfg=cfg,cuda_device_count=1)
    with pytest.raises(ValueError,match='at or after'):
        driver.staged_resume_config(cfg,9000,largejump_after_end_ratio=.04)
    payload['actor_opt']['param_groups'][0]['lr']=2e-5
    with pytest.raises(ValueError,match='actor LR'):
        driver.validate_full_checkpoint(payload,cfg,10000,cuda_device_count=1)


@pytest.mark.parametrize('source_end', [None, 4e-5])
def test_large_step_resume_cli_critic_overrides_validate_source_lr(source_end, tmp_path, monkeypatch):
    step = 6000
    source = LargeStepTrainConfig(large_step=LargeStepCurriculum(omni_reversal=True, forward_fraction=0.,
                                                               reversal_fraction=1.),
                                  actor_lr_end=2e-5, actor_lr_cosine_start=5500, actor_lr_cosine_end=9500,
                                  num_envs=2, largejump_ratio=.10, sync_wm_critic_lr=True,
                                  critic_lr_end=source_end,
                                  target_critic_tau_start_update=5000 if source_end is not None else 0).validate()
    payload = make_payload(step)
    payload['config'] = asdict(source)
    if source_end is None:
        del payload['config']['critic_lr_end']  # legacy schema
        del payload['config']['target_critic_tau_start_update']
    actor_lr = driver.actor_learning_rate(source, step)
    for opt in ('actor_opt', 'wm_opt'):
        payload[opt]['param_groups'][0]['lr'] = actor_lr
    payload['critic_opt']['param_groups'][0]['lr'] = driver.critic_learning_rate(source, step)
    monkeypatch.setattr(driver, 'read_large_step_recipe', lambda *args, **kwargs: ({}, source, source))

    def validate(a, curriculum):
        _, saved, active = driver.large_step_run_configs(a, curriculum)
        assert saved is source and active == replace(source, target_critic_tau=.05, critic_lr_end=1e-4,
                                                     target_critic_tau_start_update=5500)
        assert driver.validate_full_checkpoint(payload, active, 10000, cuda_device_count=1,
                                               source_cfg=saved) == payload['device_replay']['ticks'] * source.num_envs
        with pytest.raises(ValueError, match='only change sampling and critic'):
            driver.validate_full_checkpoint(payload, replace(active, sync_wm_critic_lr=False), 10000,
                                            cuda_device_count=1, source_cfg=saved)
        payload['critic_opt']['param_groups'][0]['lr'] = active.critic_lr_end
        with pytest.raises(ValueError, match='critic_opt LR'):
            driver.validate_full_checkpoint(payload, active, 10000, cuda_device_count=1, source_cfg=saved)
        return 0

    monkeypatch.setattr(driver, 'run_large_step', validate)
    monkeypatch.setattr(sys, 'argv', ['convergence', '--output', str(tmp_path / 'out'), '--updates', '10000',
                                     '--recipe', 'recipe.json', '--resume', 'checkpoint-6000-full.pt',
                                     '--sync-wm-critic-lr', '--target-critic-tau', '0.05',
                                     '--target-critic-tau-start-update', '5500', '--critic-lr-min', '1e-4'])
    assert driver.main() == 0


def PathLike(path):
    from pathlib import Path
    return Path(path)
