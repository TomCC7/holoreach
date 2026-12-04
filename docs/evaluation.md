# HoloReach evaluation

These are native MuJoCo 3.11.0 CPU **simulation** results from the archived 10,000-update HoloReach checkpoint. They are not results of a fresh retrain and do not establish hardware safety. The checkpoint and its ONNX export are hosted on [Hugging Face](https://huggingface.co/playercc7/holoreach), not in Git. See the [download and checksum commands](../README.md#run-the-released-policy-on-cpu). The PyTorch checkpoint SHA-256 is `4245e3153e9c7bd225320c86f2e4ac2a247ef818bf7ec577ad94ee750b53ff5d`.

## Extended benchmark

[Per-case JSON](evaluation-data/holoreach-10k-extended.json). The 50 Hz linked wrist-target jumps and reversals have an 8.52 s nominal horizon. Full visibility fixes the four non-wrist goals; Partial visibility supplies only the wrists. The error is the mean across cases of the two-wrist final position error (terminal frame if terminated). Settling requires both wrists within 50 mm and base speed at most 0.05 m/s for the remaining horizon, for at least 0.5 s.

| Visibility | Settled | Falls / terminations | Mean final wrist error |
|---|---:|---:|---:|
| Overall | 28/28 | 0 / 0 | 6.91 mm |
| Partial | 24/24 | 0 / 0 | 3.88 mm |
| Full | 4/4 | 0 / 0 | 25.12 mm |

Peak base tilt across the 28 cases: **2.34°**. The portable CPU scorer reproduced all archived per-case rows exactly on the archived checkpoint.

## Perturbation sweep

[Per-case JSON](evaluation-data/holoreach-10k-stress.json). Eight cases under 14 conditions: **95/112 settled**, zero falls, terminations or nonfinite runs; peak sampled tilt was **4.19°**. Fixed delay is a simulated command buffer, not measured round-trip latency. Payload is simulated mass/inertia at each wrist, not a hardware rating. Little response to floor-friction scaling does not establish slip robustness.

| Condition | Settled | Mean final wrist error |
|---|---:|---:|
| Nominal | 8/8 | 6.40 mm |
| 20 ms command delay | 8/8 | 6.40 mm |
| 40 ms command delay | 0/8 | 42.76 mm |
| 60 ms command delay | 0/8 | 82.95 mm |
| 1 kg per wrist | 8/8 | 6.41 mm |
| 2 kg per wrist | 7/8 | 90.60 mm |
| Combined: 20 ms, +2 N·m joint friction, 0.6× floor friction, 1 kg per wrist | 8/8 | 6.05 mm |

## ONNX parity

[CPU parity receipt](evaluation-data/holoreach-10k-onnx-parity.json). The opset-18 export checks ONNX graph validity and float32 dynamic-batch ABI: `state_history [N,10,60]`, `urr_goal [N,60]` → `raw_action [N,21]`, `command [N,21]`. Seeded same-input tests cover Full and Partial masks, near and far XY targets (0.05–5 m), and batches 1, 7 and 24. Largest PyTorch/ONNX Runtime CPU absolute difference: **1.31×10⁻⁶**, below the **10⁻⁵** tolerance. Same-input graph parity is not an independently ONNX-driven closed-loop benchmark.
