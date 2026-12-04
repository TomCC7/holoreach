"""Build portable FK-aligned TRAIN/DEV archives from the pinned G1 WBT corpus."""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import tempfile
from urllib.request import urlopen

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from holoreach.config import ASSET_DIR, MODEL_SHA, _model_template, atomic_json, reference_controller_spec
from holoreach.pose_archive import PoseArchive, sha256, write_episode
from . import retarget as ik, g1_fk

ROOT = Path(__file__).parent
ASSETS = {
    'g1': 'c0ae739c640c3e2c00d1bdd8810b5d6e59601487bd1a3995859f9543269ee5c8',
    'planar': 'a8c3cd2aaecbf3211f6ac8ad646924b6fcfd751b1789cb754e185d16d6e90a67',
    'native': '991df4da812f7f7ceaa307384b386b254d85bffc7333546ec1f0aaea238f19a6',
}


def download(path, url, digest):
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=path.parent) as temp, urlopen(url, timeout=90) as response:
            import shutil
            shutil.copyfileobj(response, temp)
            temp.flush()
            if sha256(temp.name) != digest:
                raise ValueError(f'SHA-256 mismatch: {url}')
            # Publish only after checking the complete transfer.
            import os
            os.link(temp.name, path)
    if sha256(path) != digest:
        raise ValueError(f'SHA-256 mismatch: {path}')
    return path


def read_shard(path, episodes):
    import pyarrow as pa
    import pyarrow.parquet as pq

    columns = ['timestamp', 'episode_index', *ik.FIELDS]
    wanted = {e['episode_index']: e for e in episodes}
    chunks = defaultdict(list)
    with pq.ParquetFile(path, pre_buffer=False) as parquet:
        if not set(columns) <= set(parquet.schema_arrow.names):
            raise ValueError(f'Missing measured state columns in {path}')
        for batch in parquet.iter_batches(batch_size=8192, columns=columns, use_threads=False):
            index = batch.column('episode_index').to_numpy()
            for i in set(index.tolist()) & wanted.keys():
                data = batch.filter(pa.array(index == i))
                chunks[i].append({k: np.asarray(data.column(k).to_pylist()) for k in columns if k != 'episode_index'})
    for i, e in wanted.items():
        if not chunks[i]:
            raise ValueError(f'Episode missing from pinned shard: {e["id"]}')
        yield e, {k: np.concatenate([c[k] for c in chunks[i]]) for k in chunks[i][0]}


def content_id(arrays, source):
    # Preserve the historical catalog's exact clock-aware identity algorithm.
    def packet(value):
        return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()
    t = np.asarray(arrays['timestamp'], dtype='<f8').reshape(-1)
    h = hashlib.sha256(b'unitree-measured-f32-normalized-clock-f64-v1\0')
    h.update(packet(dict(fps=float(source['fps']), length=len(t), time_dtype='<f8')))
    h.update((t-t[0]).tobytes())
    for k in sorted(ik.FIELDS):
        value = np.asarray(arrays[k], dtype='<f4')
        h.update(packet(dict(name=k, shape=list(value.shape), dtype='<f4')))
        h.update(value.tobytes())
    return h.hexdigest()


def align(model, q):
    """Exact native plant kinematics at the stored float32 state."""
    upper = np.asarray(reference_controller_spec()['upper_ids'])
    if model.nq != 25 or tuple(upper) != tuple(range(6, 24)) or q.shape[1] != 31:
        raise ValueError('Unexpected FK-alignment joint layout')
    data = mujoco.MjData(model)
    sites = [model.site(s).id for s in ik.SITES]
    p, matrices = np.empty((len(q), 5, 3)), np.empty((len(q), 5, 3, 3))
    for i, pose in enumerate(q):
        data.qpos[:] = np.r_[pose[:7], pose[7+upper]]
        mujoco.mj_kinematics(model, data)
        p[i], matrices[i] = data.site_xpos[sites], data.site_xmat[sites].reshape(5, 3, 3)
    r = Rotation.from_matrix(matrices.reshape(-1, 3, 3)).as_quat(scalar_first=True).reshape(-1, 5, 4)
    r[1:] *= np.cumprod(np.where((r[1:]*r[:-1]).sum(-1) < 0, -1, 1), axis=0)[..., None]
    return p.astype('<f4'), r.astype('<f4')


def qualified(meta):
    intervals = [(10, meta['frames']-800)] if meta['frames'] > 810 else []
    for name in ('invalid_pose_runs', 'invalid_derivative_runs'):
        for a, b in meta[name]:
            a = max(0, a-800) if name == 'invalid_pose_runs' else a
            intervals = [(x, y) for u, v in intervals for x, y in
                         ((u, min(a, v)), (max(b, u), v)) if x < y]
    return intervals


def prepare(args):
    assets = {k: getattr(args, k) for k in ASSETS}
    for name, path in assets.items():
        if not path.is_file() or sha256(path) != ASSETS[name]:
            raise ValueError(f'Missing or incorrect --{name} asset: {path}; expected SHA-256 {ASSETS[name]}. See DATA.md.')
    calib = json.loads((ROOT/'retarget-calibration.json').read_text())
    planar, native, model = ik._model(args.planar), ik._model(args.native), _model_template()
    if [native.joint(j).name for j in range(7, native.njnt)] != [model.joint(j).name for j in range(1, model.njnt)]:
        raise ValueError('Retarget and alignment model upper joint order mismatch')
    doc = json.loads(args.inventory.read_text())
    groups = defaultdict(list)
    chosen = None if not args.episode else set(args.episode)
    for order, (source, shard, index, length, fps, eid, cid, component, split) in enumerate(doc['episodes']):
        if chosen is None or eid in chosen:
            groups[source, shard].append(dict(order=order, episode_index=index, length=length, fps=fps,
                                               id=eid, content_id=cid, component_id=component, split=split))
    if not groups or (chosen is not None and sum(map(len, groups.values())) != len(chosen)):
        raise ValueError('Unknown episode ID or empty inventory selection')
    args.output.mkdir(parents=True, exist_ok=True)
    if any((args.output/f'{s}.json').exists() for s in ('train', 'dev')):
        raise ValueError('Refusing to overwrite published manifests')
    rows = []
    for (source, shard), episodes in sorted(groups.items()):
        repo, rev, files = doc['sources'][source]
        rel, digest = files[shard]
        path = args.raw / repo / rev / rel
        if args.download:
            download(path, f'https://huggingface.co/datasets/{repo}/resolve/{rev}/{rel}', digest)
        elif not path.is_file() or sha256(path) != digest:
            raise ValueError(f'Missing or mismatched shard {path}; supply verified raw data or use --download')
        for ep, arrays in read_shard(path, episodes):
            measured, timeline, grid = ik._validate_source(arrays, ep)
            if content_id(arrays, ep) != ep['content_id']:
                raise ValueError(f'Measured content mismatch: {ep["id"]}')
            p, r, fp, _ = ik._mapped_targets(measured, timeline, grid, g1_fk, args.g1, calib['mapping'], planar)
            native_q, _ = ik._solve(p, r, fp, grid-grid[0], calib['mapping'], calib['ik'], planar, native)
            q, fp = native_q.astype('<f4'), fp.astype('<f4')
            p, r = align(model, q)
            quality = ik._quality(timeline, grid, measured['observation.state.state_base_pose'], float(ep['fps']))
            meta = dict(quality, frames=len(q), dt=.01, time_origin_s=0., model_sha=MODEL_SHA,
                        source_id=ep['id'], source_shard_sha256=digest, fk_aligned_sites=list(ik.SITES))
            obj = Path('episodes') / (ep['content_id']+'.pose')
            receipt = write_episode(args.output/obj, dict(p=p, r=r, fp=fp, native_qpos=q), meta)
            reader = PoseArchive(args.output/obj, expected_sha256=receipt['sha256'])
            if not reader.verify():
                raise ValueError(f'Archive canonical verification failed: {obj}')
            receipt['path'] = obj.as_posix()
            rows.append((ep['order'], {k: ep[k] for k in ('id', 'content_id', 'component_id', 'split')} |
                         dict(frames=len(q), dt=.01, metadata=meta, object_path=obj.as_posix(), receipt=receipt,
                              receipt_sha256=receipt['sha256'])))
            print(f'{ep["split"]} {ep["id"]}: {len(q)} FK-aligned frames', flush=True)
    ordered = [row for _, row in sorted(rows)]
    for split in ('train', 'dev'):
        selected = [r for r in ordered if r['split'] == split]
        if not selected:
            continue
        spans, offset, count = [], 0, 0
        for index, row in enumerate(selected):
            intervals = qualified(row['metadata']) if split == 'train' else []
            possible = max(0, row['frames']-800)
            row.update(index=index, start_id_offset=offset, possible_starts=possible, qualified_start_intervals=intervals)
            for lo, hi in intervals:
                spans.append(dict(base_id_begin=offset+lo, count=hi-lo, sampling_offset=count))
                count += hi-lo
            offset += possible
        atomic_json(args.output/f'{split}.json', dict(schema='unitree-full-sealed-pose-v1',
                    fk_aligned_v2=dict(model_sha=MODEL_SHA, inventory_sha256=sha256(args.inventory)),
                    count=offset, train_start_count=count, train_spans=spans, episodes=selected))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--inventory', type=Path, default=ROOT/'wbt-inventory.json')
    for name, filename in (('g1', 'g1.urdf'), ('planar', 'r1-planar-ik.xml'),
                           ('native', 'r1-reference-ik.xml')):
        p.add_argument('--'+name, type=Path, default=ASSET_DIR/filename,
                       help=f'Override the bundled assets/{filename}')
    p.add_argument('--raw', type=Path, required=True, help='Local cache root for repo/revision/data/... parquet shards')
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--download', action='store_true', help='Download missing revision-pinned Parquet shards (never videos)')
    p.add_argument('--episode', action='append', help='Select canonical episode ID(s) for a bounded smoke only')
    args = p.parse_args(argv)
    try:
        prepare(args)
    except (FileNotFoundError, ValueError) as exc:
        p.exit(2, f'{exc}\n')


if __name__ == '__main__':
    main()
