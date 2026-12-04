import argparse
from datetime import datetime, timedelta
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

from . import ara_telemetry as ara


@pytest.fixture(autouse=True)
def clear_ara_env(monkeypatch):
    for name in ('ARA_NODE', 'ARA_PROJECT', 'ARA_NAME'):
        monkeypatch.delenv(name, raising=False)


def args(*argv, updates=2):
    parser = argparse.ArgumentParser()
    ara.add_ara_options(parser)
    return parser.parse_args(argv, namespace=argparse.Namespace(updates=updates))


def load(out):
    return json.loads((out / 'ara-run.json').read_text())


def assert_utc(value):
    assert value.endswith('Z')
    assert datetime.fromisoformat(value).utcoffset() == timedelta(0)


def emit(out):
    rows = [dict(update=1, wrist_pos_mm_mean=8.0, wrist_ori_deg_mean=6.0, pose_loss=0.04,
                 actor_loss=2.0, optimizer_updates={'actor': 1}),
            dict(update=2, wrist_pos_mm_mean=4.0, wrist_ori_deg_mean=3.0, actor_loss=1.0,
                 real_transitions=256)]
    path = out / 'metrics.jsonl'
    with path.open('x', buffering=1024 * 1024) as stream:
        for i, row in enumerate(rows, 1):
            ara.write_metric(stream, row)
            # Verify visibility before close even if the producer uses buffering.
            lines = path.read_bytes().splitlines(keepends=True)
            assert len(lines) == i and lines[-1].endswith(b'\n')
            sample = json.loads(lines[-1])
            assert sample['step'] == row['update'] == i
            assert sample['pid'] == os.getpid()
            assert_utc(sample.pop('timestamp'))
            assert {k: v for k, v in sample.items() if k not in ('step', 'pid')} == row
            assert 'timestamp' not in row and 'step' not in row and 'pid' not in row


def test_lifecycle_and_precedence(tmp_path, monkeypatch):
    monkeypatch.setenv('ARA_NODE', 'Nenv')
    monkeypatch.setenv('ARA_PROJECT', 'env-project')
    monkeypatch.setenv('ARA_NAME', 'Env name')
    monkeypatch.setattr(ara, 'git_commit', lambda: 'a' * 40)
    telemetry = ara.RunTelemetry.start(tmp_path, args('--ara-node', 'Ncli', '--ara-name', 'CLI name'),
                                       gpu_uuid=lambda: 'GPU-example')
    assert telemetry is not None
    initial = load(tmp_path)
    assert_utc(initial['started_at'])
    assert initial == dict(schema='ara-run/v1', ara_node='Ncli', project='env-project', name='CLI name',
                           total_steps=2, step_unit='update', pid=os.getpid(), gpu_uuid='GPU-example',
                           chart_keys=['wrist_pos_mm_mean', 'wrist_ori_deg_mean', 'pose_loss', 'actor_loss'],
                           started_at=initial['started_at'], git_commit='a' * 40)
    emit(tmp_path)
    # A reader holding the startup inode sees the old snapshot across replacement.
    with (tmp_path / 'ara-run.json').open() as old:
        telemetry.complete()
        assert json.load(old) == initial
    assert load(tmp_path) == dict(initial, status='completed')
    assert not list(tmp_path.glob('.ara-run-*'))


def test_no_registration_still_emits_rows(tmp_path):
    assert ara.RunTelemetry.start(tmp_path, args('--ara-name', 'Name only'), gpu_uuid=None) is None
    emit(tmp_path)
    assert not (tmp_path / 'ara-run.json').exists()


def test_project_only_unbounded(tmp_path, monkeypatch):
    out = tmp_path / 'run-slug' / 'outputs'
    out.mkdir(parents=True)
    monkeypatch.setenv('ARA_PROJECT', 'env-project')
    monkeypatch.setattr(ara, 'git_commit', lambda: None)
    ara.RunTelemetry.start(out, args('--ara-project', 'cli-project', updates=0), gpu_uuid=lambda: None)
    meta = load(out)
    assert meta['name'] == 'run-slug'
    assert meta['project'] == 'cli-project'
    assert not {'ara_node', 'total_steps', 'gpu_uuid', 'git_commit', 'metrics_format'} & meta.keys()


def test_failed_completion_keeps_initial_sidecar(tmp_path, monkeypatch):
    telemetry = ara.RunTelemetry.start(tmp_path, args('--ara-node', 'N42'), gpu_uuid=lambda: None)
    assert telemetry is not None
    initial = load(tmp_path)
    assert initial['name'] == tmp_path.name

    def fail(*_):
        raise OSError('replace failed')

    monkeypatch.setattr(ara.os, 'replace', fail)
    with pytest.raises(OSError, match='replace failed'):
        telemetry.complete()
    assert load(tmp_path) == initial
    assert not list(tmp_path.glob('.ara-run-*'))


@pytest.mark.parametrize('linked, checkpoint_error', [(False, False), (True, False), (True, True)])
def test_train_lifecycle(tmp_path, monkeypatch, linked, checkpoint_error):
    from . import train

    class Learner:
        cfg = train.Config()
        device = 'cpu'
        updates = 0

        def collect(self, *_args, **_kwargs):
            pass

        def update(self):
            self.updates += 1
            return dict(update=self.updates, actor_loss=1.0)

        def optimizer_learning_rates(self):
            return {}

    def save(*_args, **_kwargs):
        if linked:
            assert 'status' not in load(tmp_path)
        if checkpoint_error:
            raise RuntimeError('checkpoint failed')
        return {'full': str(tmp_path / 'checkpoint.pt')}

    monkeypatch.setattr(train, 'build', lambda *_args, **_kwargs: Learner())
    monkeypatch.setattr(train, 'output_path', Path)
    monkeypatch.setattr(train.signal, 'signal', lambda *_args: None)
    monkeypatch.setattr(train, 'save_checkpoint', save)
    argv = ['train', '--output', str(tmp_path), '--diagnostic', '--device', 'cpu', '--updates', '1', '--wm-warmup', '0']
    monkeypatch.setattr(sys, 'argv', argv + (['--ara-node', 'N42'] if linked else []))
    if checkpoint_error:
        with pytest.raises(RuntimeError, match='checkpoint failed'):
            train.main()
        assert 'status' not in load(tmp_path)
    else:
        train.main()
        assert json.loads((tmp_path / 'status.json').read_text())['state'] == 'finished'
        if linked:
            assert load(tmp_path)['status'] == 'completed'
        else:
            assert not (tmp_path / 'ara-run.json').exists()
    sample = json.loads((tmp_path / 'metrics.jsonl').read_text())
    assert sample['step'] == sample['update'] == 1
    assert sample['pid'] == os.getpid()
    assert_utc(sample['timestamp'])


def test_real_collector(tmp_path):
    checkout = os.environ.get('ARA_VIEWER_CHECKOUT')
    if not checkout:
        pytest.skip('Set ARA_VIEWER_CHECKOUT to opt into the external collector test')
    viewer = Path(checkout).resolve()
    if not (viewer / 'collector.py').is_file():
        pytest.fail('ARA_VIEWER_CHECKOUT does not contain collector.py')
    producer = ara.RunTelemetry.start(tmp_path, args('--ara-node', 'N42'), gpu_uuid=lambda: None)
    assert producer is not None
    emit(tmp_path)
    with (tmp_path / 'metrics.jsonl').open('a') as stream:
        stream.write('{"step": 2')  # An in-flight partial line must not hide the last complete sample.
    producer.complete()
    # Isolate same-named modules and use the real collector with no fleet/network calls.
    subprocess.run([sys.executable, '-c', '''
import json
from pathlib import Path
import sys
import ara_telemetry
import collector

out = Path(sys.argv[1])
assert collector.__file__ == str(Path.cwd() / 'collector.py')
meta = ara_telemetry.validate_metadata(json.loads((out / 'ara-run.json').read_text()))
assert meta['status'] == 'completed'
run = {'pid': int(sys.argv[2]), 'observed_at': meta['started_at']}
assert collector.telemetry_metrics(run, out, meta)
assert run['telemetry_schema'] == 'ara-run/v1'
progress = run['progress']
assert (progress['current'], progress['total'], progress['first_update'], progress['unit']) == (2, 2, 1, 'update')
assert progress['elapsed_seconds'] >= 0
assert [p['step'] for p in run['series']] == [1, 2]
assert run['series'][0]['pose_loss'] == 0.04 and 'pose_loss' not in run['series'][1]
assert run['metrics_summary'] == dict(wrist_pos_mm_mean=4., wrist_ori_deg_mean=3., actor_loss=1., real_transitions=256)
''', str(tmp_path), str(os.getpid())], cwd=viewer.resolve(), check=True)
