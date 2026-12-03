# Physics-Informed Heavy-Flavor ($b$-Jet) Tagging on CMS Open Data

An end-to-end HEP machine learning pipeline that streams **2016 CMS NanoAODv9** simulated $t\bar{t}$ events directly from CERN Open Data via `uproot` and `Awkward Array`, engineers displaced **Secondary Vertex (SV)** features via vectorized $\Delta R < 0.4$ matching, trains a **PyTorch Residual MLP (`BTagResMLP`)** on Apple Silicon MPS GPU, and benchmarks against a GBDT baseline, CMS production taggers (**DeepCSV** and **DeepJet**), and **ONNX Runtime** deployment.

## Dataset & Physics Feature Engineering
* **Source:** CERN Open Data Record `67801` (`/TTTo2L2Nu_TuneCP5_13TeV-powheg-pythia8/RunIISummer20UL16NanoAODv9-.../NANOAODSIM`)
* **Selection:** 80,000 events streamed over HTTPS via `uproot` $\rightarrow$ **295,185 jets** passing $p_T > 25\,\text{GeV}$, $|\eta| < 2.4$, and Tight Jet ID (`Jet_jetId >= 2`):
  * **$b$-jets (`hadronFlavour == 5`):** 123,672 (41.9%)
  * **$c$-jets (`hadronFlavour == 4`):** 5,922 (2.0%)
  * **Light jets (`hadronFlavour == 0`):** 165,591 (56.1%)
* **Secondary Vertex Matching Sanity Check:** Matching `SV_*` vertices within $\Delta R < 0.4$ of each jet axis (exploiting the $c\tau \approx 450\,\mu\text{m}$ $B$-hadron decay length) yields an SV match rate of **77.2% for $b$-jets** vs. **8.2% for light jets**.
* **Leak-Free Splitting:** Train/Validation/Test splits (**206,871 / 44,061 / 44,253 jets**) are partitioned strictly by `event_id` so jets from the same collision never cross split boundaries.

## Held-Out Test Set Benchmark (44,253 Jets)

| Model | ROC-AUC (All) | $1/\varepsilon_{\text{bkg}}$ @ 70% $\varepsilon_b$ | ROC-AUC (vs. Light) | $1/\varepsilon_{l}$ @ 70% $\varepsilon_b$ |
| :--- | :---: | :---: | :---: | :---: |
| **BTagResMLP (PyTorch MPS)** | **0.9536** | 59.0 | **0.9562** | 72.2 |
| **HistGBDT (Baseline)** | 0.9526 | 57.2 | 0.9553 | 71.0 |
| **CMS DeepCSV (Reference)** | 0.9196 | 45.0 | 0.9214 | 50.0 |
| **CMS DeepJet (Reference)** | 0.9372 | **82.9** | 0.9387 | **97.2** |

* **Physics Note on AUC vs. Tail Rejection:** `BTagResMLP` achieves higher inclusive AUC than `DeepJet` in $t\bar{t}$ because $b$-jets from $t \to Wb$ carry a harder $p_T$ spectrum than light jets, whereas CMS `DeepJet` is $p_T$-reweighted across multiple processes and ingests low-level per-track impact parameters for superior high-purity tail rejection. This behavior is explicitly audited in the $p_T$-sculpting diagnostic below.

## Physics Diagnostics

| Background Rejection vs. Signal Efficiency | Discriminator Separation by True Flavor |
| :---: | :---: |
| ![ROC Rejection](figures/roc_rejection.png) | ![Score Distributions](figures/score_distributions.png) |

| $p_T$-Sculpting & Efficiency Stability (70% WP) | MPS Training Convergence (19.4s Total) |
| :---: | :---: |
| ![pT Sculpting](figures/pt_sculpting.png) | ![Training Curve](figures/training_curve.png) |

## ONNX Export & Inference Latency Benchmark

Exported to `models/btag_resmlp.onnx` (**290.8 KB**, opset 17) with PyTorch vs. ONNX Runtime numerical parity of **`max_abs_diff = 3.58e-07`**.

| Batch Size | PyTorch CPU (ms) | PyTorch MPS (ms) | ONNX Runtime CPU (ms) | ONNX Throughput (jets/s) |
| :---: | :---: | :---: | :---: | :---: |
| **1** | 0.0458 | 0.2756 | **0.0139** | 71,829 |
| **256** | 0.5968 | 0.3314 | **0.2995** | 854,862 |
| **4096** | 4.0270 | **0.7619** | 4.0014 | 1,023,649 |

* At **batch = 1** (trigger-like single-jet inference), ONNX Runtime CPU outperforms PyTorch CPU by **3.3×** and avoids GPU kernel dispatch overhead.
* At **batch = 4096** (offline batched reconstruction), Apple Silicon MPS GPU is **5.3× faster** than CPU execution.

## Reproducibility

```bash
pip install -r requirements.txt
python3 src/data_ingest.py         # Stream CMS NanoAODv9 -> data/cms_ttbar_jets.parquet
python3 src/train.py               # Train BTagResMLP (MPS/CUDA/CPU) + HistGBDT baseline
python3 src/evaluate_and_plot.py   # Generate figures/*.png diagnostics
python3 src/export_onnx.py         # Export ONNX, verify parity, benchmark latency
pytest -v                          # Run unit tests
git add .gitignore requirements.txt README.md configs/ src/ tests/ figures/ .github/ models/*.json
git commit -m "Build physics-informed CMS b-jet tagging pipeline with PyTorch MPS and ONNX"
gh repo create cms-bjet-tagging-pytorch --public --description "Physics-informed CMS NanoAODv9 b-jet tagging with uproot, Awkward Array, PyTorch MPS, and ONNX" --source=. --remote=origin --push
python3 - << 'EOF'
from pathlib import Path

fence = "`" * 3
readme = f"""# Physics-Informed Heavy-Flavor ($b$-Jet) Tagging on CMS Open Data

An end-to-end HEP machine learning pipeline that streams **2016 CMS NanoAODv9** simulated $t\\bar{{t}}$ events directly from CERN Open Data via `uproot` and `Awkward Array`, engineers displaced **Secondary Vertex (SV)** features via vectorized $\\Delta R < 0.4$ matching, trains a **PyTorch Residual MLP (`BTagResMLP`)** on Apple Silicon MPS GPU, and benchmarks against a GBDT baseline, CMS production taggers (**DeepCSV** and **DeepJet**), and **ONNX Runtime** deployment.

## Dataset & Physics Feature Engineering
* **Source:** CERN Open Data Record `67801` (`/TTTo2L2Nu_TuneCP5_13TeV-powheg-pythia8/RunIISummer20UL16NanoAODv9-.../NANOAODSIM`)
* **Selection:** 80,000 events streamed over HTTPS via `uproot` -> **295,185 jets** passing $p_T > 25\\,\\text{{GeV}}$, $|\\eta| < 2.4$, and Tight Jet ID (`Jet_jetId >= 2`):
  * **$b$-jets (`hadronFlavour == 5`):** 123,672 (41.9%)
  * **$c$-jets (`hadronFlavour == 4`):** 5,922 (2.0%)
  * **Light jets (`hadronFlavour == 0`):** 165,591 (56.1%)
* **Secondary Vertex Matching Sanity Check:** Matching `SV_*` vertices within $\\Delta R < 0.4$ of each jet axis (exploiting the $c\\tau \\approx 450\\,\\mu\\text{{m}}$ $B$-hadron decay length) yields an SV match rate of **77.2% for $b$-jets** vs. **8.2% for light jets**.
* **Leak-Free Splitting:** Train/Validation/Test splits (**206,871 / 44,061 / 44,253 jets**) are partitioned strictly by `event_id` so jets from the same collision never cross split boundaries.

## Held-Out Test Set Benchmark (44,253 Jets)

| Model | ROC-AUC (All) | $1/\\varepsilon_{{\\text{{bkg}}}}$ @ 70% $\\varepsilon_b$ | ROC-AUC (vs. Light) | $1/\\varepsilon_{{l}}$ @ 70% $\\varepsilon_b$ |
| :--- | :---: | :---: | :---: | :---: |
| **BTagResMLP (PyTorch MPS)** | **0.9536** | 59.0 | **0.9562** | 72.2 |
| **HistGBDT (Baseline)** | 0.9526 | 57.2 | 0.9553 | 71.0 |
| **CMS DeepCSV (Reference)** | 0.9196 | 45.0 | 0.9214 | 50.0 |
| **CMS DeepJet (Reference)** | 0.9372 | **82.9** | 0.9387 | **97.2** |

* **Physics Note on AUC vs. Tail Rejection:** `BTagResMLP` achieves higher inclusive AUC than `DeepJet` in $t\\bar{{t}}$ because $b$-jets from $t \\to Wb$ carry a harder $p_T$ spectrum than light jets, whereas CMS `DeepJet` is $p_T$-reweighted across multiple processes and ingests low-level per-track impact parameters for superior high-purity tail rejection. This behavior is explicitly audited in the $p_T$-sculpting diagnostic below.

## Physics Diagnostics

| Background Rejection vs. Signal Efficiency | Discriminator Separation by True Flavor |
| :---: | :---: |
| ![ROC Rejection](figures/roc_rejection.png) | ![Score Distributions](figures/score_distributions.png) |

| $p_T$-Sculpting & Efficiency Stability (70% WP) | MPS Training Convergence (19.4s Total) |
| :---: | :---: |
| ![pT Sculpting](figures/pt_sculpting.png) | ![Training Curve](figures/training_curve.png) |

## ONNX Export & Inference Latency Benchmark

Exported to `models/btag_resmlp.onnx` (**290.8 KB**, opset 17) with PyTorch vs. ONNX Runtime numerical parity of **`max_abs_diff = 3.58e-07`**.

| Batch Size | PyTorch CPU (ms) | PyTorch MPS (ms) | ONNX Runtime CPU (ms) | ONNX Throughput (jets/s) |
| :---: | :---: | :---: | :---: | :---: |
| **1** | 0.0458 | 0.2756 | **0.0139** | 71,829 |
| **256** | 0.5968 | 0.3314 | **0.2995** | 854,862 |
| **4096** | 4.0270 | **0.7619** | 4.0014 | 1,023,649 |

* At **batch = 1** (trigger-like single-jet inference), ONNX Runtime CPU outperforms PyTorch CPU by **3.3x** and avoids GPU kernel dispatch overhead.
* At **batch = 4096** (offline batched reconstruction), Apple Silicon MPS GPU is **5.3x faster** than CPU execution.

## Reproducibility

{fence}bash
pip install -r requirements.txt
python3 src/data_ingest.py         # Stream CMS NanoAODv9 -> data/cms_ttbar_jets.parquet
python3 src/train.py               # Train BTagResMLP (MPS/CUDA/CPU) + HistGBDT baseline
python3 src/evaluate_and_plot.py   # Generate figures/*.png diagnostics
python3 src/export_onnx.py         # Export ONNX, verify parity, benchmark latency
pytest -v                          # Run unit tests
{fence}
"""

Path("README.md").write_text(readme, encoding="utf-8")
print("Wrote README.md cleanly.")
