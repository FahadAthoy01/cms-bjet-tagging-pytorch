"""Unit tests for preprocessing, BTagResMLP forward/backward pass, and ONNX parity."""

import sys
from pathlib import Path
import numpy as np
import onnxruntime as ort
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from export_onnx import BTagResMLPProb
from model import BTagPreprocessor, BTagResMLP, FEATURE_COLS


def test_preprocessor_handles_nonfinite_and_roundtrips(tmp_path):
    rng = np.random.default_rng(0)
    x = rng.uniform(0.0, 100.0, size=(64, len(FEATURE_COLS))).astype(np.float32)
    x[0, 0] = np.nan
    x[1, 3] = np.inf

    prep = BTagPreprocessor().fit(x)
    out = prep.transform(x)
    assert out.shape == x.shape
    assert np.isfinite(out).all()

    stats_path = tmp_path / "scaler.json"
    prep.save(stats_path)
    loaded = BTagPreprocessor.load(stats_path)
    np.testing.assert_allclose(out, loaded.transform(x), atol=1e-6)


def test_resmlp_forward_and_onnx_parity(tmp_path):
    torch.manual_seed(42)
    core = BTagResMLP(in_dim=len(FEATURE_COLS), hidden_dim=32, dropout=0.0).eval()
    prob_model = BTagResMLPProb(core).eval()

    x = torch.randn(16, len(FEATURE_COLS), dtype=torch.float32)
    with torch.no_grad():
        pt_out = prob_model(x).numpy()

    assert pt_out.shape == (16,)
    assert np.all((pt_out >= 0.0) & (pt_out <= 1.0))

    onnx_path = tmp_path / "btag_test.onnx"
    export_kwargs = dict(
        opset_version=17,
        input_names=["features"],
        output_names=["btag_prob"],
        dynamic_axes={"features": {0: "batch_size"}, "btag_prob": {0: "batch_size"}},
    )
    try:
        torch.onnx.export(prob_model, x[:1], str(onnx_path), dynamo=False, **export_kwargs)
    except TypeError:
        torch.onnx.export(prob_model, x[:1], str(onnx_path), **export_kwargs)

    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    ort_out = sess.run(["btag_prob"], {"features": x.numpy()})[0]
    assert np.max(np.abs(pt_out - ort_out)) < 1e-5
