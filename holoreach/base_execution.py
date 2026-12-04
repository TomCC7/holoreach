"""Per-episode body-frame base actuator dynamics, shared by CPU and Warp."""
import torch

from .config import BASE_COMMAND_SCALE, DT


MAX_DELAY = 3
PARAM_DIM = 8
CONTEXT_DIM = PARAM_DIM + (MAX_DELAY + 2) * 3


def execution_step(command, delay, tau, gain, deadband, history, filtered):
    """Functional actuator recurrence; same hard deadband as native collection."""
    history = torch.cat((command.unsqueeze(-2), history[..., :-1, :]), dim=-2)
    index = delay[..., None, None].expand(*delay.shape, 1, 3)
    delayed = history.gather(-2, index).squeeze(-2)
    alpha = DT / (tau + DT)
    filtered = (1 - alpha) * filtered + alpha * delayed
    velocity = filtered * gain
    return torch.where(velocity.abs() < deadband, 0., velocity), history, filtered


def imagined_execution(command, context):
    params = context[..., :PARAM_DIM]
    effective, history, filtered = execution_step(
        command, params[..., 0].long(), params[..., 1:2], params[..., 2:5],
        params[..., 5:8], context[..., PARAM_DIM:-3].unflatten(-1, (MAX_DELAY + 1, 3)),
        context[..., -3:])
    return effective, torch.cat((params, history.flatten(-2), filtered), -1)


def context_scale():
    return torch.tensor((MAX_DELAY, .20, .20, .20, .20, .03, .03, .04)
                        + tuple(BASE_COMMAND_SCALE) * (MAX_DELAY + 2))


def normalize_context(context, scale):
    return torch.cat((context[..., :2], context[..., 2:5] - 1., context[..., 5:]), -1) / scale


class BaseExecution:
    max_delay = MAX_DELAY
    _fields = ('delay', 'tau', 'gain', 'deadband', 'history', 'filtered')

    def __init__(self, num_envs, device, seed):
        self.lanes = torch.arange(num_envs, device=device)
        self.rng = torch.Generator(device=device).manual_seed(seed)
        self.delay = torch.zeros_like(self.lanes)
        self.tau = torch.zeros(num_envs, 1, device=device, dtype=torch.float32)
        self.gain = torch.ones(num_envs, 3, device=device, dtype=torch.float32)
        self.deadband = torch.zeros_like(self.gain)
        self.max_deadband = self.gain.new_tensor([.03, .03, .04])
        self.history = torch.zeros(num_envs, self.max_delay + 1, 3, device=device, dtype=torch.float32)
        self.filtered = torch.zeros_like(self.gain)

    def reset(self, ids):
        n = len(ids)
        device = self.lanes.device
        self.delay[ids] = torch.randint(self.max_delay + 1, (n,), device=device, generator=self.rng)
        u = torch.rand((n, 6), device=device, dtype=torch.float32, generator=self.rng)
        self.tau[ids] = .20 * u[:, :1]
        self.gain[ids, :2] = .80 + .40 * u[:, 1:2]
        self.gain[ids, 2] = .80 + .40 * u[:, 2]
        self.deadband[ids] = self.max_deadband * u[:, 3:]
        self.history[ids] = 0
        self.filtered[ids] = 0

    def snapshot(self):
        """Independent pre-command context, not part of any actor observation."""
        return torch.cat((self.delay[:, None].to(self.tau.dtype), self.tau, self.gain,
                          self.deadband, self.history.flatten(-2), self.filtered), -1)

    @torch.no_grad()
    def apply(self, command):
        velocity, history, filtered = execution_step(
            command, self.delay, self.tau, self.gain, self.deadband, self.history, self.filtered)
        self.history.copy_(history)
        self.filtered.copy_(filtered)
        return velocity

    def checkpoint_state(self):
        return dict({k: getattr(self, k) for k in self._fields}, rng=self.rng.get_state())

    def restore_state(self, state):
        for key in self._fields:
            getattr(self, key).copy_(state[key])
        self.rng.set_state(state['rng'].cpu())
