# HoloReach

**21-DoF whole-body mobile manipulation in simulation** on the Galaxea R1 Pro. A 50 Hz policy coordinates the planar base and 18 upper-body joints to track wrist targets. Full goals specify six sites; Partial goals specify only the wrists. The actor uses measured FK, six-site SO(3) residuals and a stopped-gradient completion latent in a 296-channel decoder with hidden widths 2048–1024–512–256.

[Evaluation protocol and per-case results](docs/evaluation.md)

**Simulation only.** The 10,000-update policy settled 28/28 extended cases with zero falls and a mean final wrist error of **6.91 mm** (Partial **3.88 mm**, Full **25.12 mm**). In a separate perturbation sweep, 95/112 runs settled, with no falls, terminations or nonfinite runs. These are not hardware results or deployment guarantees.

## Run the released policy on CPU

From the repository root on Linux with Python 3.13:

```sh
python3.13 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1

(
  set -e
  mkdir -p checkpoints
  curl -fL https://huggingface.co/playercc7/holoreach/resolve/main/holoreach-10k.pt -o checkpoints/holoreach-10k.pt
  curl -fL https://huggingface.co/playercc7/holoreach/resolve/main/holoreach-10k.onnx -o checkpoints/holoreach-10k.onnx
  sha256sum -c <<'SHA256'
4245e3153e9c7bd225320c86f2e4ac2a247ef818bf7ec577ad94ee750b53ff5d  checkpoints/holoreach-10k.pt
c9a3c6b4745867545cd4dbf16485eaa8bc12b44f48f5c075f807ef690a2c198f  checkpoints/holoreach-10k.onnx
SHA256
)
```

The [Hugging Face model repository](https://huggingface.co/playercc7/holoreach) hosts the compact PyTorch inference policy and its ONNX export, not optimizer state. Git does not track the local `checkpoints/` directory. The simulation model and meshes are bundled in [`assets/`](assets/); no dataset download is needed.

After both checksum checks pass, run:

```sh
CKPT=checkpoints/holoreach-10k.pt
python -m holoreach.eval_large_step "$CKPT" --extended --output outputs/extended.json
python -m holoreach.eval_stress "$CKPT" --output outputs/stress.json
python -m scripts.export_onnx --checkpoint "$CKPT" --onnx checkpoints/holoreach-10k.onnx \
  --check --report outputs/onnx-parity.json
python -m pytest -q data_prep holoreach/test_checkpoint_parity.py
```

`--check` leaves ONNX unchanged; to export instead, omit it and choose a new destination. `--checkpoint-sha256` can pin the input. Use only trusted checkpoints. The pytest command also runs without the downloaded files.

## Rebuild the training inputs and train

[`data_prep/`](data_prep/) rebuilds the TRAIN and DEV trajectory banks from revision-pinned WBT Parquet sources. The raw files and generated pose archives are **not** bundled. See [DATA.md](DATA.md) for asset checksums and a one-episode smoke test.

```sh
python -m data_prep.prepare --raw local-inputs/raw --download --output local-inputs/fk-v2
TRAIN=local-inputs/fk-v2/train.json
DEV=local-inputs/fk-v2/dev.json
python -m holoreach.launch --check --train-manifest "$TRAIN" --eval-manifest "$DEV" \
  --output outputs/training

# For CUDA training, install a CUDA-enabled PyTorch wheel for your driver first.
python -m pip install -r requirements-gpu.txt
CUDA_VISIBLE_DEVICES=0 python -m holoreach.launch \
  --train-manifest "$TRAIN" --eval-manifest "$DEV" --output outputs/training

# Held-out trajectory evaluation and full CPU test suite (requires the banks).
python -m holoreach.evaluate "$CKPT" --dev-manifest "$DEV" --output outputs/dev-eval
mkdir -p outputs
HOLOREACH_TRAIN_MANIFEST="$TRAIN" HOLOREACH_EVAL_MANIFEST="$DEV" \
  python -m pytest -q -ra holoreach/ data_prep/
HOLOREACH_TRAIN_MANIFEST="$TRAIN" HOLOREACH_EVAL_MANIFEST="$DEV" \
  python -m pytest -q -ra holoreach/tests.py
```

[`holoreach/`](holoreach/) contains the policy, training implementation and native evaluators. The [fixed recipe](holoreach/holoreach-recipe.json) uses 512 environments, batch 4096, world-model batch 2048, 2,000 world-model warmup updates, four real ticks per actor update and the omni-reversal curriculum. It writes metrics, milestone evaluations and compact/full checkpoints every 2,000 updates. Training output must be new or empty and under `outputs/` unless `HOLOREACH_OUTPUT_ROOT` is set. CUDA and optional integration tests skip without their dependencies.

[`scripts/`](scripts/) contains the ONNX exporter; [`docs/`](docs/) contains the evaluation protocol and machine-readable results. See [LICENSE](LICENSE) for the first-party code license and [NOTICE](NOTICE) for asset and dependency attribution.
