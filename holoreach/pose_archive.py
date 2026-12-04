"""Canonical float32 pose chunks and one bounded, explicit derivative reader."""
from collections import OrderedDict
import hashlib
import json
import os
from pathlib import Path
import struct
import zlib

import numpy as np
from scipy.spatial.transform import Rotation

SCHEMA = 'unitree-pose-xor-byte-column-time-zlib3-v2'
DERIVATIVE_CONTRACT = 'f32poses-f64backward-dt.01-worldURR-bodyNative-v1'
SHAPES = {'p': (5, 3), 'r': (5, 4), 'fp': (3,), 'native_qpos': (31,)}
MAGIC = b'UPOSv002'
END_MAGIC = b'UPOSIDX2'
_MAX_JSON = 16 * 1024 ** 2


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 ** 2), b''):
            h.update(block)
    return h.hexdigest()


def _json(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode('utf8')


def _pack(rows, start, count):
    return np.concatenate([np.asarray(rows[k][start:start + count], dtype='<f4').reshape(count, -1)
                           for k in SHAPES], axis=1)


def _validate_runs(metadata, frames):
    for name in ('invalid_pose_runs', 'invalid_derivative_runs'):
        previous = 0
        for run in metadata.get(name, []):
            if (not isinstance(run, list) or len(run) != 2 or
                    any(type(v) is not int for v in run) or
                    not previous <= run[0] < run[1] <= frames):
                raise ValueError('Invalid ordered half-open validity runs: ' + name)
            previous = run[1]


def _input_identity(rows, metadata, chunk_frames):
    if set(rows) != set(SHAPES) or not isinstance(metadata, dict):
        raise ValueError('Four authoritative pose fields and JSON metadata are required')
    if type(chunk_frames) is not int or not 1 <= chunk_frames <= 16384:
        raise ValueError('chunk_frames must be between 1 and 16384')
    n = len(rows['p'])
    if n < 1:
        raise ValueError('An episode needs at least one pose row')
    for key, shape in SHAPES.items():
        if np.shape(rows[key]) != (n, *shape):
            raise ValueError('Invalid pose shape: ' + key)
    metadata = json.loads(_json(metadata))
    _validate_runs(metadata, n)
    h = hashlib.sha256()
    for start in range(0, n, chunk_frames):
        packed = _pack(rows, start, min(chunk_frames, n - start))
        if not np.isfinite(packed).all():
            raise ValueError('Canonical pose rows must be finite float32')
        quats = np.concatenate((packed[:, 15:35].reshape(-1, 4), packed[:, 41:45]), axis=0)
        norms = np.linalg.norm(quats.astype(np.float64), axis=-1)
        if (np.abs(norms - 1.) > 1e-4).any():
            raise ValueError('Pose quaternions must already be unit WXYZ values')
        h.update(packed.tobytes())
    return n, metadata, h.hexdigest()


def write_episode(path, rows, metadata, chunk_frames=1024):
    """Publish one immutable episode; repeated identical calls verify and reuse.

    Metadata is part of identity, including caller-supplied source/config hashes.
    An incomplete owned .partial is retained and requires explicit inspection.
    """
    path = Path(path)
    n, metadata, canonical_sha = _input_identity(rows, metadata, chunk_frames)
    header = dict(schema=SCHEMA, derivative_contract=DERIVATIVE_CONTRACT, frames=n,
                  columns=69, dtype='<f4', dt=.01, chunk_frames=chunk_frames,
                  metadata=metadata, metadata_sha256=hashlib.sha256(_json(metadata)).hexdigest())
    if path.exists():
        existing = PoseArchive(path)
        if existing.header != header or existing.canonical_pose_sha256 != canonical_sha:
            raise ValueError('Existing archive identity differs; no overwrite: ' + str(path))
        existing.verify()
        return existing.receipt()
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + '.partial')
    if partial.exists():
        raise FileExistsError('Incomplete owned archive requires inspection: ' + str(partial))
    encoded_header = _json(header)
    if len(encoded_header) > _MAX_JSON:
        raise ValueError('Episode metadata exceeds bounded header limit')
    chunks = []
    with partial.open('xb') as stream:
        stream.write(MAGIC + struct.pack('<Q', len(encoded_header)) + encoded_header)
        for start in range(0, n, chunk_frames):
            count = min(chunk_frames, n - start)
            packed = _pack(rows, start, count)
            words = packed.view('<u4')
            delta = np.empty_like(words)
            delta[0] = words[0]
            delta[1:] = words[1:] ^ words[:-1]
            planes = delta.view(np.uint8).reshape(count, 69, 4).transpose(2, 1, 0).tobytes()
            compressed = zlib.compress(planes, level=3)
            chunks.append(dict(start=start, frames=count, offset=stream.tell(), bytes=len(compressed),
                               compressed_sha256=hashlib.sha256(compressed).hexdigest(),
                               decoded_sha256=hashlib.sha256(packed.tobytes()).hexdigest()))
            stream.write(compressed)
        index = _json(dict(chunks=chunks, canonical_pose_sha256=canonical_sha))
        if len(index) > _MAX_JSON:
            raise ValueError('Episode index exceeds bounded footer limit')
        stream.write(index)
        stream.write(hashlib.sha256(index).digest() + struct.pack('<Q', len(index)) + END_MAGIC)
        stream.flush()
        os.fsync(stream.fileno())
    PoseArchive(partial).verify()
    # The exclusive partial is this writer's ownership. Linking cannot overwrite.
    os.link(partial, path)
    partial.unlink()
    fd = os.open(path.parent, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)
    archive = PoseArchive(path)
    return archive.receipt()


class PoseArchive:
    def __init__(self, path, expected_sha256=None, cache_bytes=32 * 1024 ** 2):
        self.path = Path(path)
        if type(cache_bytes) is not int or cache_bytes < 0:
            raise ValueError('cache_bytes must be a nonnegative integer')
        self.cache_bytes = cache_bytes
        self.cached_bytes = 0
        self._cache = OrderedDict()
        size = self.path.stat().st_size
        if expected_sha256 is not None and sha256(self.path) != expected_sha256:
            raise ValueError('Archive file SHA256 mismatch')
        with self.path.open('rb') as stream:
            if stream.read(8) != MAGIC:
                raise ValueError('Wrong archive magic')
            raw_length = stream.read(8)
            if len(raw_length) != 8:
                raise ValueError('Truncated archive header')
            length = struct.unpack('<Q', raw_length)[0]
            if not 0 < length <= _MAX_JSON or length > size - 64:
                raise ValueError('Invalid archive header length')
            self.header = json.loads(stream.read(length))
            data_begin = stream.tell()
            stream.seek(-48, os.SEEK_END)
            index_sha, length_bytes, magic = stream.read(32), stream.read(8), stream.read(8)
            if magic != END_MAGIC:
                raise ValueError('Missing archive footer')
            index_size = struct.unpack('<Q', length_bytes)[0]
            index_begin = size - 48 - index_size
            if not 0 < index_size <= _MAX_JSON or index_begin < data_begin:
                raise ValueError('Invalid archive index size')
            stream.seek(index_begin)
            encoded_index = stream.read(index_size)
            if hashlib.sha256(encoded_index).digest() != index_sha:
                raise ValueError('Archive index SHA256 mismatch')
            index = json.loads(encoded_index)
        h = self.header
        if (h.get('schema') != SCHEMA or h.get('derivative_contract') != DERIVATIVE_CONTRACT or
                h.get('dtype') != '<f4' or h.get('columns') != 69 or h.get('dt') != .01 or
                type(h.get('frames')) is not int or h['frames'] < 1 or
                type(h.get('chunk_frames')) is not int or not 1 <= h['chunk_frames'] <= 16384):
            raise ValueError('Unsupported pose or derivative contract')
        self.frames = h['frames']
        self.metadata = h['metadata']
        if not isinstance(self.metadata, dict) or hashlib.sha256(_json(self.metadata)).hexdigest() != h['metadata_sha256']:
            raise ValueError('Archive metadata identity mismatch')
        _validate_runs(self.metadata, self.frames)
        self.chunks = index['chunks']
        self.canonical_pose_sha256 = index['canonical_pose_sha256']
        start, offset = 0, data_begin
        for chunk in self.chunks:
            expected_count = min(h['chunk_frames'], self.frames - start)
            if (chunk['start'] != start or chunk['frames'] != expected_count or expected_count <= 0 or
                    chunk['offset'] != offset or not 0 < chunk['bytes'] <= expected_count * 276 + 65536):
                raise ValueError('Missing, reordered or malformed archive chunk')
            start += chunk['frames']
            offset += chunk['bytes']
        if start != self.frames or offset != index_begin:
            raise ValueError('Archive chunks do not cover the episode exactly')

    def receipt(self):
        return dict(path=str(self.path.resolve()), bytes=self.path.stat().st_size,
                    sha256=sha256(self.path), frames=self.frames,
                    canonical_pose_sha256=self.canonical_pose_sha256,
                    metadata_sha256=self.header['metadata_sha256'], schema=SCHEMA,
                    derivative_contract=DERIVATIVE_CONTRACT, chunks=len(self.chunks))

    def _chunk(self, number):
        if number in self._cache:
            self._cache.move_to_end(number)
            return self._cache[number]
        chunk = self.chunks[number]
        with self.path.open('rb') as stream:
            stream.seek(chunk['offset'])
            compressed = stream.read(chunk['bytes'])
        if len(compressed) != chunk['bytes'] or hashlib.sha256(compressed).hexdigest() != chunk['compressed_sha256']:
            raise ValueError('Compressed pose chunk SHA256 mismatch')
        expected = chunk['frames'] * 276
        decoder = zlib.decompressobj()
        try:
            decoded = decoder.decompress(compressed, expected + 1)
        except zlib.error as error:
            raise ValueError('Invalid compressed pose chunk') from error
        if len(decoded) != expected or not decoder.eof or decoder.unused_data or decoder.unconsumed_tail:
            raise ValueError('Decoded pose chunk length mismatch')
        packed = np.frombuffer(decoded, dtype=np.uint8).reshape(4, 69, chunk['frames']).transpose(2, 1, 0).copy()
        words = packed.view('<u4').reshape(chunk['frames'], 69)
        np.bitwise_xor.accumulate(words, axis=0, out=words)
        poses = words.view('<f4')
        if hashlib.sha256(poses.tobytes()).hexdigest() != chunk['decoded_sha256']:
            raise ValueError('Decoded pose chunk SHA256 mismatch')
        poses.flags.writeable = False
        if poses.nbytes <= self.cache_bytes:
            while self.cached_bytes + poses.nbytes > self.cache_bytes:
                _, old = self._cache.popitem(last=False)
                self.cached_bytes -= old.nbytes
            self._cache[number] = poses
            self.cached_bytes += poses.nbytes
        return poses

    def verify(self):
        h = hashlib.sha256()
        for number in range(len(self.chunks)):
            h.update(self._chunk(number).tobytes())
        if h.hexdigest() != self.canonical_pose_sha256:
            raise ValueError('Canonical episode pose SHA256 mismatch')
        return True

    def read_poses(self, start, count):
        if (type(start) is not int or type(count) is not int or count < 1 or
                start < 0 or start + count > self.frames):
            raise ValueError('Pose read is outside the episode')
        packed = np.empty((count, 69), dtype=np.float32)
        cursor = start
        while cursor < start + count:
            number = cursor // self.header['chunk_frames']
            chunk = self.chunks[number]
            take = min(start + count - cursor, chunk['start'] + chunk['frames'] - cursor)
            packed[cursor - start:cursor - start + take] = self._chunk(number)[cursor - chunk['start']:cursor - chunk['start'] + take]
            cursor += take
        return dict(p=packed[:, :15].reshape(count, 5, 3).copy(),
                    r=packed[:, 15:35].reshape(count, 5, 4).copy(),
                    fp=packed[:, 35:38].copy(), native_qpos=packed[:, 38:].copy())

    def _valid(self, first, count, name):
        valid = np.ones(count, dtype=bool)
        for begin, end in self.metadata.get(name, []):
            lo, hi = max(first, begin), min(first + count, end)
            if lo < hi:
                valid[lo - first:hi - first] = False
        return valid

    def read_window(self, start, count=801):
        if type(start) is not int or type(count) is not int or count < 1 or start < 0 or start + count > self.frames:
            raise ValueError('Window is outside the episode')
        first = max(0, start - 1)
        end = min(self.frames, max(start + count, 2 if start == 0 else 0))
        poses = self.read_poses(first, end - first)
        n = end - first
        pose_valid = self._valid(first, n, 'invalid_pose_runs')
        edge_valid = self._valid(first, n, 'invalid_derivative_runs') & pose_valid
        edge_valid[0] = False
        edge_valid[1:] &= pose_valid[:-1]
        p, r, fp, q = (poses[k].astype(np.float64) for k in SHAPES)
        v, fp_v, omega, qvel = np.zeros_like(p), np.zeros_like(fp), np.zeros_like(p), np.zeros((n, 30), dtype=np.float64)
        if n > 1:
            v[1:] = np.diff(p, axis=0) / .01
            fp_v[1:] = np.diff(fp, axis=0) / .01
            rotations = Rotation.from_quat(r[..., [1, 2, 3, 0]].reshape(-1, 4)).as_matrix().reshape(n, 5, 3, 3)
            world_delta = rotations[1:, :3] @ rotations[:-1, :3].swapaxes(-1, -2)
            omega[1:, :3] = Rotation.from_matrix(world_delta.reshape(-1, 3, 3)).as_rotvec().reshape(n - 1, 3, 3) / .01
            root = Rotation.from_quat(q[:, [4, 5, 6, 3]]).as_matrix()
            body_delta = root[:-1].swapaxes(-1, -2) @ root[1:]
            qvel[1:, :3] = np.diff(q[:, :3], axis=0) / .01
            qvel[1:, 3:6] = Rotation.from_matrix(body_delta).as_rotvec() / .01
            qvel[1:, 6:] = np.diff(q[:, 7:], axis=0) / .01
        for derivative in (v, fp_v, omega, qvel):
            derivative[~edge_valid] = 0.
        if first == 0 and n > 1 and edge_valid[1] and self._valid(0, 1, 'invalid_derivative_runs')[0]:
            qvel[0] = qvel[1]
        offset = start - first
        take = slice(offset, offset + count)
        result = {key: value[take].copy() for key, value in poses.items()}
        result.update(v=v[take].astype(np.float32), fp_v=fp_v[take].astype(np.float32),
                      omega=omega[take].astype(np.float32), native_qvel=qvel[take].astype(np.float32),
                      time=np.arange(start, start + count, dtype=np.float64) * .01,
                      derivative_valid=edge_valid[take].copy(), pose_valid=pose_valid[take].copy())
        return result

    def read_reset(self, frame):
        result = self.read_window(frame, 1)
        valid = bool(result['derivative_valid'][0])
        if frame == 0:
            valid = (self.frames > 1 and self._valid(0, 2, 'invalid_pose_runs').all() and
                     self._valid(0, 2, 'invalid_derivative_runs').all())
        return result['native_qpos'][0].copy(), result['native_qvel'][0].copy(), bool(valid)
