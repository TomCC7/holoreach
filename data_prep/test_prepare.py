import json
from collections import Counter

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from holoreach.data import ReferenceBank
from holoreach.pose_archive import PoseArchive, write_episode
from . import prepare
from .retarget import FIELDS


def test_pinned_inventory_is_disjoint_and_complete():
    doc = json.loads((prepare.ROOT / 'wbt-inventory.json').read_text())
    rows = doc['episodes']
    assert len(doc['sources']) == 55
    assert Counter(row[-1] for row in rows) == {'train': 10324, 'dev': 1240}
    for i in (5, 6):
        assert len({r[i] for r in rows}) == len(rows)
    assert not ({r[7] for r in rows if r[-1] == 'train'} & {r[7] for r in rows if r[-1] == 'dev'})
    assert len({tuple(r[:3]) for r in rows}) == len(rows)
    for source, shard, *_ in rows:
        _, revision, files = doc['sources'][source]
        filename, digest = files[shard]
        assert len(bytes.fromhex(revision)) == 20 and len(bytes.fromhex(digest)) == 32
        assert filename.startswith('data/') and filename.endswith('.parquet')


def test_parquet_selects_complete_episode_across_row_groups(tmp_path):
    path = tmp_path / 'raw.parquet'
    values = {k: [[0.] * n for _ in range(5)] for k, n in FIELDS.items()}
    pq.write_table(pa.table(dict(timestamp=[0., .1, .2, 0., .1], episode_index=[5, 5, 5, 6, 6],
                                 action=['unused'] * 5, **values)), path, row_group_size=2)
    result, = prepare.read_shard(path, [dict(episode_index=5, id='test')])
    np.testing.assert_array_equal(result[1]['timestamp'], [0., .1, .2])
    assert set(result[1]) == {*FIELDS, 'timestamp'}
    with pytest.raises(ValueError, match='Episode missing'):
        list(prepare.read_shard(path, [dict(episode_index=0, id='missing')]))


def test_portable_archive_roundtrip_and_window(tmp_path):
    n = 875
    q = np.zeros((n, 31), dtype=np.float32)
    q[:, 3] = 1
    r = np.zeros((n, 5, 4), dtype=np.float32)
    r[..., 0] = 1
    rows = dict(native_qpos=q, r=r, fp=np.zeros((n, 3), 'f4'), p=np.zeros((n, 5, 3), 'f4'))
    meta = dict(frames=n, dt=.01, time_origin_s=0., invalid_pose_runs=[], invalid_derivative_runs=[[0, 10]])
    path = tmp_path / 'a.pose'
    rec = write_episode(path, rows, meta, chunk_frames=64)
    reader = PoseArchive(path, expected_sha256=rec['sha256'])
    assert reader.verify()
    for k, v in rows.items():
        np.testing.assert_array_equal(reader.read_poses(63, 3)[k], v[63:66])
    manifest = tmp_path / 'train.json'
    manifest.write_text(json.dumps(dict(episodes=[dict(id='fixture', split='train', frames=n,
                                                        metadata=meta, object_path='a.pose')])))
    bank = ReferenceBank(manifest)
    assert len(bank.load(0, start=10)) == 427
    assert prepare.qualified(meta) == [(10, 75)]
    with pytest.raises(ValueError, match='SHA256'):
        PoseArchive(path, expected_sha256='0' * 64)
