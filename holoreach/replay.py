"""Episode-fenced native replay with batched device ring writes/gathers.

Sampling order, RNG draws and windows match the deque implementation. Only
storage/transfer scheduling differs: no per-lane CUDA clone or bool sync.
"""
from collections import deque
import numpy as np
import torch
from .config import PARTIAL_DEN, PARTIAL_NUM


def coverage_starts(candidates,batch,full,synthetic,legacy,draw):
    """Keep the usual synthetic quota; stratify ordinary starts by recorded mode.

    Legacy starts can supply either stratum. The caller passes candidate-aligned
    first-frame goal/reward metadata; valid windows already share one episode.
    """
    initial=draw(len(candidates),batch)
    synth=initial[synthetic[initial]]
    ordinary=batch-len(synth)
    full_pool=(~synthetic & (legacy | full)).nonzero().flatten()
    partial_pool=(~synthetic & (legacy | ~full)).nonzero().flatten()
    if ordinary and (not len(full_pool) or not len(partial_pool)):
        raise RuntimeError('Exact ordinary coverage requires both replay strata')
    n_partial=(ordinary*PARTIAL_NUM+PARTIAL_DEN//2)//PARTIAL_DEN
    n_full=ordinary-n_partial
    def sample(pool,n):
        return pool[draw(len(pool),n)] if n else pool[:0]
    selected=torch.cat((sample(full_pool,n_full),sample(partial_pool,n_partial)))
    partial=torch.arange(ordinary,device=full.device)>=n_full
    return candidates[torch.cat((selected,synth))],torch.cat((partial,partial.new_zeros(len(synth))))


class Replay:
    def __init__(self,lanes,capacity=426,seed=20261116):
        self._metadata=[deque(maxlen=capacity) for _ in range(lanes)]
        self.rng=np.random.default_rng(seed)
        self.capacity=capacity
        self._storage={}
        self._ticks=0
        self._candidate_cache={}
        self.last_done_indices=[]

    @torch.no_grad()
    def append(self,history,goal,target,action,command,next_state,done,episodes,full_next_state=None):
        fields=dict(history=history,goal=goal,action=action,command=command,next_state=next_state,done=done)
        fields.update({'target:'+k:v for k,v in target.items()})
        if full_next_state is not None:
            fields['full_next_state']=full_next_state
        if self._storage and set(fields)!=set(self._storage):
            raise ValueError('Replay tensor schema changed within a run')
        slot=self._ticks%self.capacity
        for key,value in fields.items():
            if key not in self._storage:
                self._storage[key]=value.new_zeros((len(self._metadata),self.capacity)+value.shape[1:])
            self._storage[key][:,slot].copy_(value.detach())
        # A single batched synchronization, not one GPU bool conversion per lane.
        flags=done.detach().cpu().numpy()
        self.last_done_indices=np.flatnonzero(flags).tolist()
        for i,lane in enumerate(self._metadata):
            lane.append(dict(done=bool(flags[i]),episode=int(episodes[i])))
        self._ticks+=1
        self._candidate_cache.clear()

    @property
    def lanes(self):
        """Materialize the original full checkpoint schema only when saving."""
        result=[]
        for i,lane in enumerate(self._metadata):
            rows=deque(maxlen=self.capacity)
            first=(self._ticks-len(lane))%self.capacity
            for j,meta in enumerate(lane):
                slot=(first+j)%self.capacity
                row=dict(meta,target={})
                for key,buffer in self._storage.items():
                    if key=='done':
                        continue
                    if key.startswith('target:'):
                        row['target'][key[7:]]=buffer[i,slot]
                    else:
                        row[key]=buffer[i,slot]
                rows.append(row)
            result.append(rows)
        return result

    def candidates(self,frames):
        if frames in self._candidate_cache:
            return self._candidate_cache[frames]
        result=[]
        for i,lane in enumerate(self._metadata):
            rows=list(lane)
            n=len(rows)-frames+1
            if n<=0:
                continue
            episodes=np.fromiter((r['episode'] for r in rows),dtype=np.int64)
            prefix=np.r_[0,np.cumsum([r['done'] for r in rows])]
            starts=np.arange(n)
            valid=(episodes[starts]==episodes[starts+frames-1])&(prefix[starts+frames-1]==prefix[starts])
            result.extend((i,int(j)) for j in starts[valid])
        self._candidate_cache[frames]=result
        return result

    def sample(self,frames,batch,*,coverage=False):
        choices=self.candidates(frames)
        if not choices:
            raise RuntimeError(f'No contiguous {frames}-frame within-episode replay')
        device=self._storage['history'].device
        first=(self._ticks-len(self._metadata[0]))%self.capacity
        if coverage:
            candidates=torch.as_tensor(np.asarray(choices,dtype=np.int64),device=device)
            lane,start=candidates.unbind(1)
            slot=(first+start)%self.capacity
            indices,partial=coverage_starts(candidates,batch,self._storage['goal'][lane,slot,9].bool(),
                self._storage['target:is_decoupled_synthetic'][lane,slot].bool(),torch.zeros_like(lane,dtype=torch.bool),
                lambda high,n:torch.as_tensor(self.rng.integers(high,size=n),device=device))
        else:
            selected=np.asarray(choices,dtype=np.int64)[self.rng.integers(len(choices),size=batch)]
            indices=torch.as_tensor(selected,device=device)
        lanes=indices[:,0,None]
        slots=(indices[:,1,None]+first+torch.arange(frames,device=device))%self.capacity
        out={};target={}
        for key,buffer in self._storage.items():
            value=buffer[lanes,slots]
            if key.startswith('target:'):
                target[key[7:]]=value
            else:
                out[key]=value
        out['target']=target
        if coverage:
            out['coverage_partial']=partial
        return out


class CUDAReplay:
    """Device ring with batched episode-fenced starts and selective gathers."""
    def __init__(self,lanes,capacity,seed,device):
        self.num_lanes=lanes
        self.capacity=capacity
        self.device=device
        self.rng=torch.Generator(device=device).manual_seed(seed)
        self.storage={}
        self.episodes=torch.empty((lanes,capacity),dtype=torch.int64,device=device)
        self.ticks=0
        self.coverage_start_tick=None
        self.cache={}

    @torch.no_grad()
    def append(self,history,goal,target,action,command,next_state,done,episodes,full_next_state):
        fields=dict(history=history,goal=goal,action=action,command=command,next_state=next_state,done=done,full_next_state=full_next_state)
        fields.update({'target:'+k:v for k,v in target.items()})
        slot=self.ticks%self.capacity
        for k,v in fields.items():
            if k not in self.storage:
                self.storage[k]=v.new_zeros((self.num_lanes,self.capacity)+v.shape[1:])
            self.storage[k][:,slot].copy_(v)
        self.episodes[:,slot].copy_(episodes)
        self.ticks+=1
        self.cache.clear()

    def candidates(self,frames):
        if frames not in self.cache:
            n=min(self.ticks,self.capacity)
            if n<frames:
                raise RuntimeError(f'No contiguous {frames}-frame replay')
            slots=(self.ticks-n+torch.arange(n,device=self.device))%self.capacity
            episodes=self.episodes[:,slots]
            done=self.storage['done'][:,slots]
            left=episodes[:,:n-frames+1]
            right=episodes[:,frames-1:]
            prefix=torch.nn.functional.pad(done.long().cumsum(-1),(1,0))
            bad=(prefix[:,frames-1:n]-prefix[:,:n-frames+1])!=0
            starts=(~bad&(left==right)).nonzero()
            if starts.shape[0]==0:
                raise RuntimeError(f'No contiguous {frames}-frame replay')
            self.cache[frames]=(starts,slots)
        return self.cache[frames]

    def sample(self,frames,batch,mode=None,*,coverage=False):
        starts,slots=self.candidates(frames)
        def draw(high,n):
            return torch.randint(high,(n,),generator=self.rng,device=self.device)
        if coverage:
            lane,start=starts.unbind(1)
            slot=slots[start]
            legacy=(self.ticks-len(slots)+start)<(self.coverage_start_tick or 0)
            choice,partial=coverage_starts(starts,batch,self.storage['goal'][lane,slot,9].bool(),
                self.storage['target:is_decoupled_synthetic'][lane,slot].bool(),legacy,draw)
        else:
            choice=starts[draw(len(starts),batch)]
        lanes=choice[:,0,None]
        idx=slots[choice[:,1,None]+torch.arange(frames,device=self.device)]
        fields={}
        target={}
        for k,v in self.storage.items():
            if mode=='wm' and k not in ('target:wm_state','target:base_context','target:upper_context','action','full_next_state'):
                continue
            if mode=='actor' and k in ('done','command','full_next_state'):
                continue
            if mode=='actor' and k in ('history','goal','action','next_state','target:wm_state','target:base_context','target:upper_context'):
                # Only index zero is consumed by actor BPTT (including aux loss).
                # Retain the singleton time axis for parity with CPU sample().
                value=v[lanes,idx[:,:1]]
            else:
                value=v[lanes,idx]
            if k.startswith('target:'): target[k[7:]]=value
            else: fields[k]=value
        fields['target']=target
        if coverage:
            fields['coverage_partial']=partial
        return fields

    def checkpoint_state(self):
        state=dict(storage=self.storage,episodes=self.episodes,ticks=self.ticks,rng=self.rng.get_state())
        if self.coverage_start_tick is not None:
            state['coverage_start_tick']=self.coverage_start_tick
        return state

    def restore_state(self,state):
        self.storage={k:v.to(self.device) for k,v in state['storage'].items()}
        if 'target:is_hold' in self.storage and 'target:ref_vel_valid' not in self.storage:
            self.storage['target:ref_vel_valid'] = 1.0 - self.storage['target:is_hold']
        if 'target:is_hold' in self.storage and 'target:is_smooth_hold' not in self.storage:
            # Legacy replay cannot distinguish jump holds; legacy configs ignore this mask.
            self.storage['target:is_smooth_hold'] = torch.zeros_like(self.storage['target:is_hold'])
        self.episodes.copy_(state['episodes'])
        self.ticks=state['ticks']
        if self.coverage_start_tick is not None:
            self.coverage_start_tick=state.get('coverage_start_tick',self.ticks)
        self.rng.set_state(state['rng'])
        self.cache.clear()
