"""50 Hz independent-joint OTG and 500 Hz upper servo transport."""
import torch

from .config import DT, SUBSTEPS

V_MAX = (1.5,) * 4 + ((3.,) * 4 + (5.,) * 3) * 2
A_MAX = tuple(1.5 * v for v in V_MAX)
J_MAX = A_MAX
MAX_DELAY = 5
# Archived stress endpoints, not a measured hardware distribution.
KP_RANGE = (.5, 3.)
KD_RANGE = (.5**.5, 3.**.5)
CONTEXT_DIM = 3 + 3 * 18


def limits():
    return torch.tensor((V_MAX, A_MAX, J_MAX))


def _stop_distance(v, a, amax):
    """Time-optimal stop displacement at unit jerk, including accel plateau."""
    direction = torch.where(v + .5 * a * a.abs() >= 0, 1., -1.)
    v, a = v * direction, a * direction
    peak = (v + .5 * a.square()).clamp_min(1e-12).sqrt().minimum(amax)
    t = (a + peak).clamp_min(0.)
    plateau = ((v + .5 * a.square() - peak.square()) / peak).clamp_min(0.)
    v1 = v + t * (a - .5 * t)
    return direction * (t * (v + t * (.5 * a - t / 6))
                        + plateau * (v1 - .5 * peak * plateau) + peak.pow(3) / 6)


def shape(target, q, v, a, bound):
    """One constant-jerk segment; fixed-size tensor math, piecewise differentiable.

    Project the desired final acceleration into the jerk/acceleration bounds
    and the velocity viability envelope (enough room to ramp acceleration to
    zero). Interpolate between feasible jerk endpoints on the stopping surface.
    A local critically damped law settles within the sampled switching region.
    This is an online approximation, not a general time-optimal solver.
    """
    vmax, amax, jmax = bound.unbind(0)
    # Unit jerk with a small FP32 margin, including for sampled jerk differences.
    j = jmax * .99998
    v, a = v / j, a / j
    vmax, amax = vmax * .9999 / j, amax * .99998 / j
    h = DT

    def cap(velocity, acceleration):
        room = vmax - velocity - .5 * h * acceleration
        positive = room.clamp_min(0.)
        # If acceleration crosses zero before the endpoint, enforce the
        # interior velocity maximum as well as the end-of-step envelope.
        crossing = acceleration - .5*h*acceleration.square() / (vmax-velocity).clamp_min(1e-9)
        negative = torch.where(acceleration > 0, crossing, 2 * room / h)
        return torch.where(room >= 0, 2 * positive / (.5 * h + (.25 * h*h + 2*positive).sqrt()), negative)

    jerk_lo, jerk_hi = (a - h).maximum(-amax), (a + h).minimum(amax)
    # Roundoff near the velocity barrier must not demand infeasible jerk.
    hi = jerk_hi.minimum(cap(v, a)).maximum(jerk_lo)
    lo = jerk_lo.maximum(-cap(-v, -a)).minimum(hi)

    def integrate(an):
        return h * (v + h * (2*a + an) / 6), v + .5 * h * (a + an)

    dx_lo, v_lo = integrate(lo)
    dx_hi, v_hi = integrate(hi)
    stop_lo = dx_lo + _stop_distance(v_lo, lo, amax)
    stop_hi = dx_hi + _stop_distance(v_hi, hi, amax)
    error = (target - q) / j
    blend = ((error - stop_lo) / (stop_hi - stop_lo).clamp_min(1e-9)).clamp(0., 1.)
    far = lo + blend * (hi - lo)
    w = 12.
    local = (a + h * (w**3 * error - 3*w*w*v - 3*w*a)).maximum(lo).minimum(hi)
    # Smoothly transition to the linear controller near rest.
    size = torch.maximum(error.abs()*w**3, torch.maximum(v.abs()*w*w, a.abs()*w))
    mix = ((size - .25) / .5).clamp(0., 1.)
    an = local + mix * (far - local)
    dx, vn = integrate(an)
    return q + j * dx, j * vn, j * an


def execute(target, context, bound, *, shaper=True):
    params, q, v, a = context.split((3, 18, 18, 18), -1)
    if not shaper:
        return q, target, torch.cat((params, target, v, a), -1)
    next_q, next_v, next_a = shape(target, q, v, a, bound)
    # q is BOTH the shaper position and the previous shaped target at tick entry.
    return q, next_q, torch.cat((params, next_q, next_v, next_a), -1)


def substep_target(previous, current, delay, substep):
    return torch.where(substep < delay, previous, current)


def effective_target(previous, current, delay):
    return current + (previous-current) * (delay / SUBSTEPS)


def normalize(context, bound):
    params, q, v, a = context.split((3, 18, 18, 18), -1)
    return torch.cat((params[..., :1] / MAX_DELAY, params[..., 1:], q / 3.14,
                      v / bound[0], a / bound[1]), -1)


def scale_servo(gain, bias, nominal_gain, nominal_bias, kp, kd):
    """Scale only affine servo coefficients (not constant gravity bias)."""
    gain[..., :18, 0] = nominal_gain * kp
    bias[..., :18, 1] = nominal_bias[..., 0] * kp
    bias[..., :18, 2] = nominal_bias[..., 1] * kd


class UpperExecution:
    def __init__(self, num_envs, device, seed, randomize, *, shaper=True):
        self.lanes = torch.arange(num_envs, device=device)
        self.rng = torch.Generator(device=device).manual_seed(seed + 1)
        self.context = torch.zeros(num_envs, CONTEXT_DIM, device=device)
        self.bound = limits().to(device)
        self.randomize = randomize
        self.shaper = shaper

    def reset(self, ids, q):
        self.context[ids, 0] = 0
        self.context[ids, 1:3] = 1
        if self.randomize:
            n, device = len(ids), self.context.device
            self.context[ids, 0] = torch.randint(MAX_DELAY + 1, (n,), device=device, generator=self.rng).float()
            u = torch.rand((n, 2), device=device, generator=self.rng)
            for column, (low, high) in enumerate((KP_RANGE, KD_RANGE)):
                self.context[ids, 1+column] = low + (high-low) * u[:, column]
        self.context[ids, 3:21] = q
        self.context[ids, 21:] = 0

    @torch.no_grad()
    def apply(self, target):
        previous, current, context = execute(target, self.context, self.bound, shaper=self.shaper)
        # previous aliases the mutable context; retain the pre-tick target.
        previous = previous.clone()
        self.context.copy_(context)
        return previous, current

    def checkpoint_state(self):
        return dict(context=self.context, rng=self.rng.get_state(), randomize=self.randomize)

    def restore_state(self, state):
        if state['randomize'] != self.randomize:
            raise ValueError('Collector upper DR does not match checkpoint')
        self.context.copy_(state['context'])
        self.rng.set_state(state['rng'].cpu())
