# Data preparation

The repository contains the preparation code, robot assets and a pinned **metadata-only** inventory of the source recordings. Raw Parquet and generated pose archives are not bundled. The pretrained policy files are separate from the training data: get them from [Hugging Face](https://huggingface.co/playercc7/holoreach) using the [download and checksum commands](README.md#run-the-released-policy-on-cpu). See [NOTICE](NOTICE) for asset attribution and [README](README.md) for Python setup.

## 1. Bundled robot assets

All paths default to [`assets/`](assets/). Both IK XMLs use relative mesh paths; their compiled kinematic arrays are unchanged.

| Asset | SHA-256 / contract |
|---|---|
| `g1.urdf` | `c0ae739c640c3e2c00d1bdd8810b5d6e59601487bd1a3995859f9543269ee5c8`; Unitree G1 29-DoF named-joint FK; G1 meshes are not used |
| `r1-planar-ik.xml` | `a8c3cd2aaecbf3211f6ac8ad646924b6fcfd751b1789cb754e185d16d6e90a67`; planar base plus named upper-body IK joints |
| `r1-reference-ik.xml` | `991df4da812f7f7ceaa307384b386b254d85bffc7333546ec1f0aaea238f19a6`; 31 qpos/30 qvel reference layout, including six wheel/steering joints |
| `r1pro-holonomic.xml` | `650388ef5e711d473ac896a07ccffcba0fdbc34c7b9bb5561e75e037e5ed0796`; relocated 25 qpos/24 qvel simulation plant, six tracking sites, meshes pinned in [`native-meshes.json`](holoreach/native-meshes.json) |

The two IK scenes are compiled after removing rendering and contact geometry; the training/alignment scene is checked with all its meshes. Checkpoints and manifests carry the historical *unrelocated* model identity `193b27ed29b99b68947dbc6dab6e57ae4e8aef2d3badefaf03296eddcf67c939`, not the relocated XML file digest. Other robot models are not interchangeable with these assets.

## 2. Download, retarget and align

The raw source is the [Unitree G1 WBT collection](https://huggingface.co/collections/unitreerobotics/unifolm-wbt-dataset-69a8fddf623895884e663d0f), not a pre-retargeted bank. The inventory lists source repositories, fixed revisions, shard paths and their LFS SHA-256s. Manually cached files belong at `RAW/<org>/<repo>/<revision>/data/chunk-NNN/file-NNN.parquet`; `--download` fetches and hashes the same shard bytes. Only measured state, episode index and timestamps are decoded from parquet; no video files or action columns are read.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
CUDA_VISIBLE_DEVICES='' python -m data_prep.prepare \
  --raw local-inputs/raw --download --output local-inputs/fk-v2
```

For a bounded smoke, replace `--output local-inputs/fk-v2` with `--output local-inputs/fk-smoke` and append `--episode 98e1bfa31c6c21e0c013b055`. This canonical Make Bed episode stands alone and produces only `train.json`; it is not the training corpus. Full conversion has substantial download, disk and CPU requirements.

1. The source index starts from 12,641 recordings over 55 pinned snapshots. The supplied inventory preserves the frozen exact-content deduplication and overlap-component split, not a fresh random split: 10,324 canonical real TRAIN episodes (~109.9 nominal hours) and 1,240 DEV. Exact content fingerprints bind measured float32 body/root values, normalized clock and FPS. Historical overlap edges linked equal moving 16-frame body blocks, then components were assigned together with fixed DEV taking precedence. Duplicate aliases and the historical mixed bank's synthetic additions are unnecessary here; the original HoloReach reference loader excluded them from both real splits.
2. The converter removes initial XY and yaw, resamples on a 100 Hz clock without padding, applies the measured G1 hardware wrist order, uses G1 FK to map torso, wrist and elbow targets, and solves bounded, rate-limited R1 torso/arm IK at the prescribed planar base pose. Reset-like odometry discontinuities and timestamp gaps produce explicit validity intervals. This is kinematic retargeting, not dynamic feasibility certification.
3. FK alignment keeps the 31-wide float32 native pose and planar `[x,y,yaw]` bytes, recomputes five tracked site poses at those stored joint states on the training plant, and sign-aligns WXYZ quaternions over time. The bundled `UPOSv002` reader/writer verifies the saved payload and derives velocities from archived states; trainer interpolation yields 50 Hz windows. The sixth (footprint) target comes from the planar pose.
4. Training reads `fk-v2/train.json`; held-out trajectory evaluation reads `fk-v2/dev.json`. Archive paths are relative to the respective manifests. Keep `episodes/` beside them when relocating. Each manifest records archive and inventory digests; the release recipe rejects split overlap and missing archives. This rebuild is intended to reproduce the training inputs and recipe, not the historical manifest/header serialization or exact final weights.
