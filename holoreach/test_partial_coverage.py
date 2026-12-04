"""Exact observed/imagined modality coverage and physics-checkpoint isolation."""
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from .config import Config
from .data import ReferenceBank, goal_features
from .environment import Environment
from .learner import Learner, coverage_counts
from .replay import CUDAReplay, Replay
from .warp_environment import WarpEnvironment


@pytest.mark.parametrize('device', ['cpu', 'cuda:0'])
def test_online_exact_episode_coverage_and_reward_masks(device):
    if device.startswith('cuda') and not torch.cuda.is_available():
        pytest.skip('Warp requires CUDA')
    bank=ReferenceBank(seed=42)
    env_cls=WarpEnvironment if device.startswith('cuda') else Environment
    env=env_cls(bank,4,device,partial_coverage=True)
    full=bank.sample(kind='wbt')
    synthetic=bank.sample(kind='decoupled')
    env.coverage_slot=0
    # Include a synthetic reset between ordinary admissions: it must not
    # consume a mode slot. Replace it last with an ordinary Full/Partial pair.
    for lane,clip in enumerate((full,synthetic,full,synthetic)):
        env.reset(lane,clip)
    assert env.partial.tolist()==[False,False,True,False]
    learner=Learner(env,Config(num_envs=4))
    learner.collect(2)
    assert learner.collection_coverage.tolist()==[2,2,0,4]
    g,t=env.targets()
    expected=g.new_tensor([[1,1,1,1,1,1],[0,1,1,0,0,1],[0,1,1,0,0,0],[0,1,1,0,0,1]])
    torch.testing.assert_close(g.reshape(4,6,10)[...,-1],expected)
    assert not g.reshape(4,6,10)[expected==0].any()
    reward=expected.clone();reward[2]=1
    torch.testing.assert_close(t['reward_mask'],reward)
    b=learner.replay.sample(2,64)
    mask=b['goal'].reshape(64,2,6,10)[...,-1]
    assert torch.equal(mask[:,0],mask[:,1])
    assert not (b['target']['reward_mask']==0).any(-1)[mask[...,5]==0].any()
    assert expected[2].eq(0).sum().item()==4
    observed = []
    for _ in range(10):
        env.reset(0,full)
        observed.append(env.partial[0])
    assert sum(observed) == 8


@pytest.mark.parametrize('backend',['cpu','cuda-ring','legacy-ring'])
def test_bptt_exact_strata_and_reward_labels(backend):
    reward=torch.tensor([[1.,1,1,1,1,1],[1.,1,1,1,1,1],[0.,1,1,0,0,1]])
    legacy=backend=='legacy-ring'
    visibility=reward.clone()
    if not legacy:
        visibility[1]=torch.tensor([0.,1,1,0,0,0])
    p=torch.ones(3,6,3);r=torch.eye(3).expand(3,6,3,3)
    goal=goal_features(p,r,visibility)
    device_replay=backend!='cpu'
    ring=(CUDAReplay(3,36,77,'cpu') if device_replay else Replay(3,36,77))
    for tick in range(37):  # exercise wrapped ring and 33-frame episode windows
        x=torch.ones(3,1)
        ring.append(x,goal,dict(p=p,r=r,reward_mask=reward,wm_state=x,
                    is_decoupled_synthetic=torch.tensor([0.,0,1])),x,x,x,
                    torch.zeros(3,dtype=torch.bool),torch.arange(3),x)
    if legacy:
        clone=CUDAReplay(3,36,99,'cpu')
        clone.coverage_start_tick=0
        clone.restore_state(ring.checkpoint_state())
        ring=clone
        assert ring.coverage_start_tick==37
    learner=SimpleNamespace(replay=ring,cfg=Config(batch_size=128),device_replay=device_replay,partial_coverage=True)
    for _ in range(4):
        b=Learner.actor_batch(learner)
        t=b['target']; synthetic=t['is_decoupled_synthetic'].bool()
        effective=b['modality_mask'][:,None]*t['reward_mask']
        imagined=goal_features(t['p'],t['r'],effective)
        full,partial,intermediate,synth=coverage_counts(imagined,synthetic).tolist()
        assert abs(4*full-partial)<=66 and min(full,partial)>0 and intermediate==0 and synth>0
        assert (full+partial+synth)==128*33
        assert torch.equal(effective[:,0,None].expand_as(effective),effective)
        assert t['reward_mask'][~synthetic].eq(1).all()
        assert effective[synthetic].eq(reward[2]).all()
        if not legacy:
            assert torch.equal(effective[:,0],b['goal'][:,0].reshape(-1,6,10)[...,-1])
        else:
            assert b['goal'][:,0].reshape(-1,6,10)[~synthetic[:,0],5,-1].eq(1).all()


def test_planar_checkpoint_rejected_before_mutation():
    from . import convergence
    payload=dict(schema='r1pro-superreach-50hz-v0.8',abi_id=convergence.ABI_ID,
                 abi_sha256=convergence.ABI_SHA)
    with pytest.raises(ValueError,match='physics model'):
        convergence.restore_full(SimpleNamespace(),payload,8000)
