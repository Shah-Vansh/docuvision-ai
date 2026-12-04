# 0005 — ONNX Runtime CPU inference; training separated in `ml/`

Status: Accepted

## Context
Inference must run on a 4-core CPU. Training needs PyTorch, Ultralytics and Transformers
(several GB) on cloud GPUs. The production image should stay small.

## Decision
All production models are exported to ONNX and executed with ONNX Runtime (CPU execution
provider, thread counts capped). `ml/` has its own dependencies and produces an ONNX file plus
a model card (version, classes or character set, input size, dataset, metrics, SHA-256). The
backend loads models only through a registry that verifies the checksum.

## Alternatives
- **PyTorch in production:** simpler export path, but a much larger image and slower CPU
  inference.
- **OpenVINO:** strong on Intel CPUs; kept as a possible optimisation, benchmarked in Phase 9.
- **TensorRT:** requires a compatible NVIDIA GPU; documented as the future Jetson path only.

## Consequences
- Small, fast inference stack; INT8 quantization available.
- Every model needs a verified export step and a parity test (ONNX vs PyTorch outputs).
- Training code can change freely without affecting production.
