#!/usr/bin/env python3
"""Verify that the GPU and each installed acceleration backend really execute.

Runs a small Conv1d+Linear model through each backend on cuda:0 and compares the
result with eager fp32 PyTorch. An import alone does not count as a pass.

  python scripts/verify_gpu_acceleration.py            # core + all accelerators
  python scripts/verify_gpu_acceleration.py --core     # torch/CUDA/cuDNN/SDPA/compile only
  python scripts/verify_gpu_acceleration.py --json

Exits non-zero if any check fails. Accelerator checks fail rather than skip when
their package is missing, because the x86 setup installs all of them; pass --core
for an env built with --no-accel.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import warnings
from typing import Callable, Dict, List, Tuple

# fp16/bf16 paths are compared with a loose bound; fp32 paths with a tight one.
FP16_TOL = 2e-2
FP32_TOL = 1e-3


def _model_and_input():
    import torch

    class Probe(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.conv = torch.nn.Conv1d(80, 256, 3, padding=1)
            self.proj = torch.nn.Linear(256, 256)

        def forward(self, x):
            return self.proj(torch.relu(self.conv(x)).transpose(1, 2))

    torch.manual_seed(0)
    model = Probe().cuda().eval()
    x = torch.randn(2, 80, 200, device="cuda")
    with torch.no_grad():
        ref = model(x)
    return Probe, model, x, ref


def _export_onnx(model, x) -> str:
    import torch

    path = os.path.join(tempfile.mkdtemp(prefix="autovoice-accel-"), "probe.onnx")
    torch.onnx.export(model, x, path, input_names=["x"], output_names=["y"], dynamo=False)
    return path


def _check(diff: float, tol: float, label: str) -> str:
    if not diff <= tol:
        raise AssertionError(f"{label}: max|diff| {diff:.2e} exceeds {tol:.0e}")
    return f"{label}, max|diff| {diff:.2e}"


def core_checks() -> List[Tuple[str, Callable[[], str]]]:
    import torch

    def cuda() -> str:
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is not available to torch")
        major, minor = torch.cuda.get_device_capability(0)
        arch = f"sm_{major}{minor}"
        if arch not in torch.cuda.get_arch_list():
            raise RuntimeError(f"torch {torch.__version__} has no {arch} kernels: {torch.cuda.get_arch_list()}")
        return f"torch {torch.__version__} CUDA {torch.version.cuda} on {torch.cuda.get_device_name(0)} ({arch})"

    def cudnn() -> str:
        _, model, x, ref = _model_and_input()
        if not torch.backends.cudnn.is_available():
            raise RuntimeError("cuDNN unavailable")
        return _check((model(x) - ref).abs().max().item(), FP32_TOL, f"cuDNN {torch.backends.cudnn.version()}")

    def autocast() -> str:
        _, model, x, ref = _model_and_input()
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            out = model(x)
        return _check((out.float() - ref).abs().max().item(), FP16_TOL * 5, "bf16 autocast")

    def sdpa() -> str:
        from torch.nn.attention import SDPBackend, sdpa_kernel

        q = torch.randn(2, 8, 256, 64, device="cuda", dtype=torch.float16)
        with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
            out = torch.nn.functional.scaled_dot_product_attention(q, q, q)
        ref = torch.nn.functional.scaled_dot_product_attention(q.float(), q.float(), q.float())
        return _check((out.float() - ref).abs().max().item(), FP16_TOL, "SDPA flash kernel")

    def compile_() -> str:
        import triton

        _, model, x, ref = _model_and_input()
        with torch.no_grad():
            out = torch.compile(model)(x)
        return _check((out - ref).abs().max().item(), FP32_TOL, f"torch.compile, triton {triton.__version__}")

    return [
        ("cuda", cuda),
        ("cudnn", cudnn),
        ("bf16_autocast", autocast),
        ("sdpa_flash", sdpa),
        ("torch_compile", compile_),
    ]


def accel_checks() -> List[Tuple[str, Callable[[], str]]]:
    import numpy as np
    import torch

    def tensorrt_engine() -> str:
        import tensorrt as trt

        _, model, x, ref = _model_and_input()
        path = _export_onnx(model, x)
        logger = trt.Logger(trt.Logger.ERROR)
        builder = trt.Builder(logger)
        network = builder.create_network(0)
        parser = trt.OnnxParser(network, logger)
        with open(path, "rb") as handle:
            if not parser.parse(handle.read()):
                raise RuntimeError(parser.get_error(0))
        config = builder.create_builder_config()
        config.set_flag(trt.BuilderFlag.FP16)
        engine = trt.Runtime(logger).deserialize_cuda_engine(builder.build_serialized_network(network, config))
        context = engine.create_execution_context()
        out = torch.empty_like(ref)
        context.set_tensor_address("x", x.data_ptr())
        context.set_tensor_address("y", out.data_ptr())
        context.execute_async_v3(torch.cuda.current_stream().cuda_stream)
        torch.cuda.synchronize()
        return _check((out - ref).abs().max().item(), FP16_TOL, f"TensorRT {trt.__version__} fp16 engine")

    def torch_tensorrt_() -> str:
        import torch_tensorrt

        probe_cls, model, x, ref = _model_and_input()
        half = probe_cls().cuda().eval()
        half.load_state_dict(model.state_dict())
        half = half.half()
        compiled = torch_tensorrt.compile(half, ir="dynamo", inputs=[x.half()], min_block_size=1)
        with torch.no_grad():
            out = compiled(x.half()).float()
        return _check((out - ref).abs().max().item(), FP16_TOL, f"torch-tensorrt {torch_tensorrt.__version__} fp16")

    def onnxruntime_gpu() -> str:
        import onnxruntime as ort

        _, model, x, ref = _model_and_input()
        path = _export_onnx(model, x)
        if hasattr(ort, "preload_dlls"):
            ort.preload_dlls()
        results = []
        for provider in ("CUDAExecutionProvider", "TensorrtExecutionProvider"):
            if provider not in ort.get_available_providers():
                raise RuntimeError(f"{provider} missing: {ort.get_available_providers()}")
            session = ort.InferenceSession(path, providers=[provider])
            if session.get_providers()[0] != provider:
                raise RuntimeError(f"{provider} fell back to {session.get_providers()}")
            out = session.run(None, {"x": x.cpu().numpy()})[0]
            diff = float(np.abs(out - ref.cpu().numpy()).max())
            results.append(_check(diff, FP16_TOL, provider))
        return f"onnxruntime {ort.__version__}: " + "; ".join(results)

    def bitsandbytes_() -> str:
        import bitsandbytes as bnb

        param = torch.nn.Parameter(torch.randn(4096, device="cuda"))
        before = param.detach().clone()
        optimizer = bnb.optim.Adam8bit([param], lr=1e-2)
        (param ** 2).sum().backward()
        optimizer.step()
        if torch.equal(before, param.detach()):
            raise RuntimeError("Adam8bit step did not update the parameter")
        return f"bitsandbytes {bnb.__version__} Adam8bit step on cuda"

    def accelerate_() -> str:
        import accelerate

        acc = accelerate.Accelerator(mixed_precision="bf16")
        if acc.device.type != "cuda":
            raise RuntimeError(f"accelerate picked {acc.device}")
        return f"accelerate {accelerate.__version__} on {acc.device}, mixed_precision={acc.mixed_precision}"

    return [
        ("tensorrt", tensorrt_engine),
        ("torch_tensorrt", torch_tensorrt_),
        ("onnxruntime_gpu", onnxruntime_gpu),
        ("bitsandbytes", bitsandbytes_),
        ("accelerate", accelerate_),
    ]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--core", action="store_true", help="only torch/CUDA/cuDNN/SDPA/compile")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()

    warnings.filterwarnings("ignore")
    checks = core_checks() + ([] if args.core else accel_checks())
    results: Dict[str, Dict[str, str]] = {}
    for name, fn in checks:
        try:
            results[name] = {"ok": True, "detail": fn()}
        except Exception as exc:  # report every backend, then fail overall
            results[name] = {"ok": False, "detail": f"{type(exc).__name__}: {exc}"[:400]}
        if name == "cuda" and not results[name]["ok"]:
            break

    if args.json:
        print(json.dumps(results, indent=2))
    else:
        for name, result in results.items():
            print(f"[{'OK' if result['ok'] else 'FAIL'}] {name:16s} {result['detail']}")
    return 0 if all(r["ok"] for r in results.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
