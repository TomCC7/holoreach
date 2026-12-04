"""Target critic EMA through the real CPU learner and training CLI."""
from argparse import ArgumentParser
from dataclasses import asdict

import pytest
import torch

from .config import Config
from .train import add_target_critic_option, build


@pytest.mark.parametrize('tau', ['0', '-0.05', '1.00001', 'nan', 'inf', '-inf'])
def test_target_critic_tau_bounds(tau):
    parser = ArgumentParser()
    add_target_critic_option(parser)
    with pytest.raises(SystemExit):
        parser.parse_args([f'--target-critic-tau={tau}'])
    with pytest.raises(ValueError, match='target_critic_tau'):
        Config(target_critic_tau=float(tau)).validate()


@pytest.mark.parametrize('flags, tau', [([], 1.0), (['--target-critic-tau', '0.05'], 0.05)])
def test_target_critic_tau_per_outer_update(flags, tau):
    parser = ArgumentParser()
    add_target_critic_option(parser)
    learner = build('cpu', 2, 4, **vars(parser.parse_args(flags)))
    assert type(learner.cfg) is Config
    assert asdict(learner.cfg)['target_critic_tau'] == tau
    learner.collect(48)
    pairs = list(zip(learner.target_critic.parameters(), learner.critic.parameters()))
    for update in (1, 2):
        before = [target.detach().clone() for target, _ in pairs]
        assert learner.update()['update'] == update
        assert any(not torch.equal(old, online) for old, (_, online) in zip(before, pairs))
        for old, (target, online) in zip(before, pairs):
            if tau == 1.0:
                torch.testing.assert_close(target, online, rtol=0, atol=0)
            else:
                torch.testing.assert_close(target, old + (online.detach() - old) * tau)
        for target, online in zip(learner.target_critic.buffers(), learner.critic.buffers()):
            torch.testing.assert_close(target, online, rtol=0, atol=0)
