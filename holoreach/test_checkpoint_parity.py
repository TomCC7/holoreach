import pytest
import torch
from holoreach.checkpoint import checkpoint_action_diff


def test_checkpoint_fp32_roundoff():
    expected = torch.tensor([0., 2.], dtype=torch.float32)
    actual = expected + 1.1920928955078125e-6
    assert checkpoint_action_diff(expected, actual) == 1.1920928955078125e-6


@pytest.mark.parametrize('value', [1e-4, float('nan'), float('inf')])
def test_checkpoint_rejects_bad_actions(value):
    with pytest.raises(AssertionError, match='Checkpoint action difference'):
        checkpoint_action_diff(torch.zeros(1), torch.tensor([value]))


def test_checkpoint_rejects_shape_change():
    with pytest.raises(AssertionError):
        checkpoint_action_diff(torch.zeros(1), torch.zeros(1, 1))
