#!/usr/bin/env bash
# Verify that disabling PyTorch's bmm Triton override avoids G's missing-C-compiler failure.
set -euo pipefail
export CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=1
until [ -f "$W/.gpu_py_g" ]; do echo "waiting for GPU python"; sleep 60; done
PY=$(cat "$W/.gpu_py_g")
echo "compiler paths: gcc=$(command -v gcc || true) clang=$(command -v clang || true)"
"$PY" - <<'PY'
import torch

print("torch", torch.__version__)
print("native triton ops before", torch.backends.python_native.get_dsl_operations("triton"))
torch.backends.python_native.disable_operations("bmm")
print("disabled native bmm override")
a = torch.randn((16, 32, 1), device="cuda", requires_grad=True)
b = torch.randn((16, 1, 32), device="cuda", requires_grad=True)
torch.bmm(a, b).square().mean().backward()
torch.cuda.synchronize()
print("BMM_BACKWARD_OK", float(a.grad.abs().mean()), float(b.grad.abs().mean()))
PY
