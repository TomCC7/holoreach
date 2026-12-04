"""Local, dependency-free ara-run/v1 producer for the R1Pro trainer."""
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile


CHART_KEYS = ('wrist_pos_mm_mean', 'wrist_ori_deg_mean', 'pose_loss', 'actor_loss')
MAX_STEP = 2**53 - 1
NODE_ID = re.compile(r'[A-Za-z0-9][A-Za-z0-9_.-]{0,127}')


def add_ara_options(parser):
    parser.add_argument('--ara-node', help='ARA manifest node ID (default: ARA_NODE)')
    parser.add_argument('--ara-project', help='ARA project (default: ARA_PROJECT)')
    parser.add_argument('--ara-name', help='ARA display name (default: ARA_NAME or output slug)')


def utc_now():
    return datetime.now(timezone.utc).isoformat().replace('+00:00', 'Z')


def write_metric(stream, row):
    """Keep native diagnostic fields and publish a complete live JSONL sample."""
    step = row['update']
    if type(step) is not int or not 0 <= step <= MAX_STEP:
        raise ValueError('Invalid telemetry update')
    sample = dict(row, step=step, timestamp=utc_now(), pid=os.getpid())
    stream.write(json.dumps(sample, allow_nan=False) + '\n')
    stream.flush()


def git_commit():
    try:
        commit = subprocess.check_output(
            ['git', 'rev-parse', 'HEAD'], cwd=Path(__file__).resolve().parent,
            text=True, stderr=subprocess.DEVNULL, timeout=2,
        ).strip()
    except (OSError, subprocess.SubprocessError):
        return None
    return commit if re.fullmatch(r'(?:[0-9a-f]{40}|[0-9a-f]{64})', commit) else None


class RunTelemetry:
    def __init__(self, out, data):
        self.path = out / 'ara-run.json'
        self.data = data
        self._publish(data)

    @classmethod
    def start(cls, out, args, *, gpu_uuid):
        def option(key):
            cli = getattr(args, key, None)
            return cli if cli is not None else os.environ.get(key.upper()) or None

        node, project = option('ara_node'), option('ara_project')
        if node is None and project is None:
            return None
        if node is not None and not NODE_ID.fullmatch(node):
            raise ValueError('Invalid ARA node ID')
        if type(args.updates) is not int or not 0 <= args.updates <= MAX_STEP:
            raise ValueError('Invalid ARA update budget')
        slug = out.parent.name if out.name == 'outputs' else out.name
        name = option('ara_name')
        data = dict(schema='ara-run/v1', pid=os.getpid(), step_unit='update',
                    chart_keys=list(CHART_KEYS), started_at=utc_now())
        for key, value in (('name', slug if name is None else name), ('project', project),
                           ('gpu_uuid', gpu_uuid()), ('git_commit', git_commit())):
            if value is not None:
                if not (0 < len(value) <= 256 and value.isprintable()):
                    raise ValueError(f'Invalid ARA {key}')
                data[key] = value
        if node is not None:
            data['ara_node'] = node
        if args.updates:  # Continuous training has no known total.
            data['total_steps'] = args.updates
        return cls(out, data)

    def _publish(self, data):
        with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8', dir=self.path.parent,
                                         prefix='.ara-run-', delete=False) as stream:
            stage = Path(stream.name)
            try:
                json.dump(data, stream, indent=2, allow_nan=False)
                stream.write('\n')
                stream.flush()
                os.fsync(stream.fileno())
                stream.close()
                os.replace(stage, self.path)
            finally:
                stage.unlink(missing_ok=True)

    def complete(self):
        self._publish(dict(self.data, status='completed'))
