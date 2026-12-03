import copy
"""Export BTagResMLP to ONNX, verify numerical parity against PyTorch,
and benchmark inference latency across PyTorch CPU, PyTorch MPS, and ONNX Runtime.
"""

import json
from pathlib import Path
import time
import numpy as np
import onnx
import onnxruntime as ort
import torch
from torch import nn

from model import BTagResMLP


class BTagResMLPProb(nn.Module):
    """Wrap logit model with Sigmoid so ONNX outputs calibrated probabilities."""

    def __init__(self, core: BTagResMLP):
        super().__init__()
        self.core = core

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.core(x))


def benchmark_fn(fn, n_warmup: int = 10, n_runs: int = 80, sync_mps: bool = False) -> float:
    for _ in range(n_warmup):
        fn()
    if sync_mps:
        torch.mps.synchronize()
    t0 = time.perf_counter()
    for _ in range(n_runs):
        fn()
    if sync_mps:
        torch.mps.synchronize()
    return (time.perf_counter() - t0) / n_runs


def main():
    ckpt = torch.load("models/btag_resmlp.pt", map_location="cpu", weights_only=True)
    core = BTagResMLP(
        in_dim=ckpt["in_dim"],
        hidden_dim=ckpt["hidden_dim"],
        dropout=ckpt["dropout"],
    )
    core.load_state_dict(ckpt["state_dict"])
    core.eval()

    prob_model = BTagResMLPProb(core).eval()
    onnx_path = Path("models/btag_resmlp.onnx")
    dummy_in = torch.randn(1, ckpt["in_dim"], dtype=torch.float32)

    export_kwargs = dict(
        opset_version=17,
        input_names=["features"],
        output_names=["btag_prob"],
        dynamic_axes={"features": {0: "batch_size"}, "btag_prob": {0: "batch_size"}},
    )
    try:
        torch.onnx.export(prob_model, dummy_in, str(onnx_path), dynamo=False, **export_kwargs)
    except TypeError:
        torch.onnx.export(prob_model, dummy_in, str(onnx_path), **export_kwargs)

    onnx_model = onnx.load(str(onnx_path))
    onnx.checker.check_model(onnx_model)
    print(f"Exported and verified ONNX graph: {onnx_path} ({onnx_path.stat().st_size / 1e3:.1f} KB)")

    # Verify numerical parity between PyTorch and ONNX Runtime
    rng = np.random.default_rng(42)
    test_np = rng.standard_normal((256, ckpt["in_dim"]), dtype=np.float32)
    with torch.no_grad():
        pt_out = prob_model(torch.from_numpy(test_np)).numpy()

    sess_opts = ort.SessionOptions()
    sess_opts.intra_op_num_threads = 4
    ort_sess = ort.InferenceSession(str(onnx_path), sess_options=sess_opts, providers=["CPUExecutionProvider"])
    ort_out = ort_sess.run(["btag_prob"], {"features": test_np})[0]

    max_diff = float(np.max(np.abs(pt_out - ort_out)))
    print(f"Numerical parity (PyTorch vs ONNX Runtime): max_abs_diff = {max_diff:.2e}")
    assert max_diff < 1e-4, f"ONNX parity check failed: {max_diff}"

    # Latency & throughput benchmarks
    has_mps = torch.backends.mps.is_available()
    mps_model = BTagResMLPProb(copy.deepcopy(core)).to("mps").eval() if has_mps else None

    bench_rows = []
    print("\n=== Inference Latency Benchmark (lower is better) ===")
    print(f"{'Batch':>6} | {'PyTorch CPU (ms)':>16} | {'PyTorch MPS (ms)':>16} | {'ONNX CPU (ms)':>14} | {'ONNX (jets/s)':>14}")
    print("-" * 78)

    for bs in [1, 256, 4096]:
        x_np = rng.standard_normal((bs, ckpt["in_dim"]), dtype=np.float32)
        x_cpu = torch.from_numpy(x_np)

        with torch.no_grad():
            t_cpu = benchmark_fn(lambda: prob_model(x_cpu))
            if has_mps:
                x_mps = x_cpu.to("mps")
                t_mps = benchmark_fn(lambda: mps_model(x_mps), sync_mps=True)
            else:
                t_mps = float("nan")

        t_ort = benchmark_fn(lambda: ort_sess.run(["btag_prob"], {"features": x_np}))
        jets_per_sec = bs / t_ort

        bench_rows.append({
            "batch_size": bs,
            "pytorch_cpu_ms": round(t_cpu * 1e3, 4),
            "pytorch_mps_ms": round(t_mps * 1e3, 4) if has_mps else None,
            "onnx_cpu_ms": round(t_ort * 1e3, 4),
            "onnx_jets_per_sec": round(jets_per_sec, 1),
        })
        mps_str = f"{t_mps * 1e3:16.4f}" if has_mps else f"{'N/A':>16}"
        print(f"{bs:6d} | {t_cpu * 1e3:16.4f} | {mps_str} | {t_ort * 1e3:14.4f} | {jets_per_sec:14,.0f}")

    payload = {
        "onnx_file_kb": round(onnx_path.stat().st_size / 1e3, 2),
        "max_abs_diff": max_diff,
        "benchmarks": bench_rows,
    }
    Path("models/onnx_benchmark.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
