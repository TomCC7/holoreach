"""Export a HoloReach compact checkpoint and verify ONNX Runtime CPU parity."""
import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import tempfile

INPUTS = ['state_history', 'urr_goal']
OUTPUTS = ['raw_action', 'command']


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()

def run(checkpoint, model, report_path, check_only=False, expected_sha256=None):
    os.environ['CUDA_VISIBLE_DEVICES'] = ''
    import numpy as np
    import onnx
    import onnxruntime as ort
    import torch

    assert os.environ.get('CUDA_VISIBLE_DEVICES') == '' and not torch.cuda.is_available()
    torch.set_num_threads(1)
    from holoreach import config as C
    from holoreach.checkpoint import actor_from_checkpoint
    from holoreach.data import goal_features
    from holoreach.kinematics import encode_position_xy

    checkpoint_sha = sha(checkpoint)
    if expected_sha256 is not None and checkpoint_sha != expected_sha256:
        raise ValueError('Checkpoint SHA-256 mismatch')
    payload = torch.load(checkpoint, map_location='cpu', weights_only=True)
    actor = actor_from_checkpoint(payload).eval()
    assert actor.obs_normalizer.count > 0
    assert all(torch.isfinite(t).all() for t in actor.state_dict().values())

    # The hash-pinned compact checkpoint predates an explicit model_sha field.
    assert payload['abi_id'] == C.ABI_ID and payload.get('model_sha', C.MODEL_SHA) == C.MODEL_SHA
    from holoreach.eval_large_step import BENCHMARK_HOME

    class Export(torch.nn.Module):
        def __init__(self, policy):
            super().__init__()
            self.actor = policy

        def forward(self, state_history, urr_goal):
            raw = self.actor(state_history, urr_goal)
            return raw, self.actor.commands(raw)

    module = Export(actor).eval()
    control = copy.deepcopy(module)
    control.actor.goal_xy_softsign_r0 = 0.
    if control.actor.pose_head:
        control.actor.pose_decoder.r0 = 0.
    rng = torch.Generator().manual_seed(5410000)
    n = 24
    history = torch.randn(n, 10, 60, generator=rng)*actor.obs_normalizer.std + actor.obs_normalizer.mean
    q = torch.tensor(BENCHMARK_HOME) + .12*torch.randn(n, 18, generator=rng)
    history[:, -1, :18] = q.clamp(actor.fk.lower, actor.fk.upper)
    masks = {'full': torch.ones(6), 'partial': torch.tensor([0., 1., 1., 0., 0., 0.])}
    theta = torch.arange(n)*torch.pi/12
    direction = torch.stack((theta.cos(), theta.sin(), torch.zeros_like(theta)), -1)
    with torch.no_grad():
        p, r = actor.fk(history[:, -1, :18])
        cases = {(dist, mode): goal_features(p + dist*direction[:, None, :], r, mask.expand(n, -1))
                 for dist in (.05, 1.5, 2., 3., 5.) for mode, mask in masks.items()}
        for dist in (.05, 1.5, 2., 3., 5.):
            delta = direction * dist
            encoded = encode_position_xy(delta, actor.goal_xy_softsign_r0)
            torch.testing.assert_close(encoded[..., :2], delta[..., :2] / (1. + dist / actor.goal_xy_softsign_r0) if actor.goal_xy_softsign_r0 > 0 else delta[..., :2], atol=1e-7, rtol=1e-6)
            torch.testing.assert_close(encoded[..., 2:], delta[..., 2:], atol=0., rtol=0.)

    model.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.export-holoreach-', dir=model.parent) as tmp:
        candidate = model if check_only else Path(tmp) / model.name
        if not check_only:
            torch.onnx.export(module, (history[:2], cases[.05, 'full'][:2]), str(candidate),
                              input_names=INPUTS, output_names=OUTPUTS,
                              dynamic_axes={name: {0: 'N'} for name in INPUTS+OUTPUTS},
                              opset_version=18, dynamo=False, external_data=False)
        graph = onnx.load(candidate, load_external_data=False)
        onnx.checker.check_model(graph, full_check=True)
        assert graph.graph.initializer and all(not t.external_data for t in graph.graph.initializer)
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = opts.inter_op_num_threads = 1
        session = ort.InferenceSession(str(candidate), opts, providers=['CPUExecutionProvider'])
        for items, names, dims in [(session.get_inputs(), INPUTS, [[10, 60], [60]]),
                                  (session.get_outputs(), OUTPUTS, [[21], [21]])]:
            assert [(x.name, x.type, x.shape) for x in items] == [(name, 'tensor(float)', ['N', *d]) for name, d in zip(names, dims)]

        def max_abs(a, b):
            assert all(np.isfinite(x).all() for x in (*a, *b))
            return {name: float(np.max(np.abs(x-y))) for name, x, y in zip(OUTPUTS, a, b)}

        results = {}
        with torch.inference_mode():
            for (dist, mode), goal in cases.items():
                errors = []
                for batch in (1, 7, n):
                    h, g = history[:batch], goal[:batch]
                    got = session.run(OUTPUTS, dict(zip(INPUTS, (h.numpy(), g.numpy()))))
                    expected = tuple(x.numpy() for x in module(h, g))
                    errors.append(max_abs(got, expected))
                disabled = tuple(x.numpy() for x in control(h, g))
                effect = max_abs(got, disabled)
                if dist >= 2. and actor.goal_xy_softsign_r0 == 1.:
                    assert min(effect.values()) > 1e-3, (dist, mode, effect)
                results[f'{dist:g}m/{mode}'] = dict(
                    pytorch_vs_onnx_max_abs={name: max(e[name] for e in errors) for name in OUTPUTS},
                    onnx_vs_r0_disabled_max_abs=effect)
        maximum = max(v for row in results.values() for v in row['pytorch_vs_onnx_max_abs'].values())
        assert maximum < 1e-5, results
        report = dict(checkpoint=checkpoint.name, checkpoint_sha256=checkpoint_sha, step=payload['step'],
                      actor_hidden_dims=list(actor.actor_hidden_dims), pose_action_features=actor.pose_action_features,
                      decoder_input=actor.decoder[0].in_features, goal_xy_softsign_r0=actor.goal_xy_softsign_r0,
                      model_sha256=C.MODEL_SHA, source_scope='HoloReach portable exporter',
                      onnx_path=model.name, onnx_sha256=sha(candidate),
                      onnx_bytes=candidate.stat().st_size, abi=payload['abi_id'], abi_sha256=payload['abi_sha256'],
                      batches=[1, 7, n], max_abs_diff=maximum, tolerance=1e-5, results=results)
        if not check_only:
            candidate.replace(model)
        if report_path is not None:
            report_path.parent.mkdir(parents=True, exist_ok=True)
            with report_path.open('x') as f:
                f.write(json.dumps(report, indent=2, allow_nan=False) + '\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--onnx', type=Path, required=True)
    parser.add_argument('--report', type=Path)
    parser.add_argument('--check', action='store_true', help='Check an existing ONNX without rewriting it')
    parser.add_argument('--checkpoint-sha256', help='Require this checkpoint SHA-256 before loading')
    args = parser.parse_args()
    if (not args.check and args.onnx.exists()) or (args.report and args.report.exists()):
        parser.error('refusing to overwrite an existing artifact')
    run(args.checkpoint, args.onnx, args.report, args.check, args.checkpoint_sha256)
