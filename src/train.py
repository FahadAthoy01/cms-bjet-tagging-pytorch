"""Train PyTorch BTagResMLP (Apple Silicon MPS / CUDA / CPU) and HistGBDT baseline
using strict event-level splits, then benchmark against CMS DeepJet & DeepCSV.
"""

import json
from pathlib import Path
import time
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve
import torch
from torch import nn
import yaml

from model import BTagPreprocessor, BTagResMLP, FEATURE_COLS


def select_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def bkg_rejection_at_eff(y_true: np.ndarray, scores: np.ndarray, target_eff: float = 0.70) -> float:
    fpr, tpr, _ = roc_curve(y_true, scores)
    idx = int(np.argmin(np.abs(tpr - target_eff)))
    return float(1.0 / max(fpr[idx], 1e-6))


def evaluate_tagger(y_true: np.ndarray, hadron_flavour: np.ndarray, scores: np.ndarray) -> dict:
    clean_scores = np.nan_to_num(scores, nan=0.0, posinf=1.0, neginf=0.0)
    light_mask = (hadron_flavour == 5) | (hadron_flavour == 0)
    return {
        "roc_auc_all": float(roc_auc_score(y_true, clean_scores)),
        "ap_all": float(average_precision_score(y_true, clean_scores)),
        "rej_at_70_all": bkg_rejection_at_eff(y_true, clean_scores, 0.70),
        "roc_auc_vs_light": float(roc_auc_score(y_true[light_mask], clean_scores[light_mask])),
        "rej_at_70_vs_light": bkg_rejection_at_eff(y_true[light_mask], clean_scores[light_mask], 0.70),
    }


def main():
    with open("configs/pipeline.yaml", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    data_cfg = cfg["data"]
    tr_cfg = cfg["training"]
    seed = tr_cfg["seed"]
    np.random.seed(seed)
    torch.manual_seed(seed)

    df = pd.read_parquet(data_cfg["output_parquet"])
    print(f"Loaded {len(df):,} jets across {df['event_id'].nunique():,} unique events.")

    # Strict event-level split (no jet leakage across train/val/test)
    unique_events = df["event_id"].unique()
    rng = np.random.default_rng(seed)
    rng.shuffle(unique_events)

    n_ev = len(unique_events)
    n_train = int(tr_cfg["train_frac"] * n_ev)
    n_val = int(tr_cfg["val_frac"] * n_ev)

    train_ev = set(unique_events[:n_train])
    val_ev = set(unique_events[n_train : n_train + n_val])

    train_mask = df["event_id"].isin(train_ev).to_numpy()
    val_mask = df["event_id"].isin(val_ev).to_numpy()
    test_mask = ~(train_mask | val_mask)

    print(f"Event-level split -> Train: {train_mask.sum():,} | Val: {val_mask.sum():,} | Test: {test_mask.sum():,} jets")

    x_raw = df[FEATURE_COLS].to_numpy(dtype=np.float32)
    y_all = df["is_bjet"].to_numpy(dtype=np.float32)

    prep = BTagPreprocessor().fit(x_raw[train_mask])
    Path("models").mkdir(exist_ok=True)
    prep.save("models/scaler_stats.json")

    x_train = prep.transform(x_raw[train_mask])
    y_train = y_all[train_mask]
    x_val = prep.transform(x_raw[val_mask])
    y_val = y_all[val_mask]
    x_test = prep.transform(x_raw[test_mask])
    y_test = y_all[test_mask]

    # ------------------------------------------------------------------
    # 1. PyTorch Residual MLP on Apple M5 MPS GPU
    # ------------------------------------------------------------------
    device = select_device()
    print(f"\nTraining BTagResMLP on device: {device}")
    model = BTagResMLP(
        in_dim=len(FEATURE_COLS),
        hidden_dim=tr_cfg["hidden_dim"],
        dropout=tr_cfg["dropout"],
    ).to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=tr_cfg["lr"], weight_decay=tr_cfg["weight_decay"]
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=tr_cfg["epochs"])
    criterion = nn.BCEWithLogitsLoss()

    x_tr_t = torch.from_numpy(x_train).to(device)
    y_tr_t = torch.from_numpy(y_train).to(device)
    x_va_t = torch.from_numpy(x_val).to(device)
    x_te_t = torch.from_numpy(x_test).to(device)

    batch_size = tr_cfg["batch_size"]
    n_samples = len(x_train)
    best_val_auc = -1.0
    history = []
    t0 = time.time()

    for epoch in range(1, tr_cfg["epochs"] + 1):
        model.train()
        perm = torch.randperm(n_samples, device=device)
        epoch_loss = 0.0
        n_batches = 0

        for start in range(0, n_samples, batch_size):
            idx = perm[start : start + batch_size]
            optimizer.zero_grad(set_to_none=True)
            logits = model(x_tr_t[idx])
            loss = criterion(logits, y_tr_t[idx])
            loss.backward()
            optimizer.step()
            epoch_loss += float(loss.item())
            n_batches += 1

        scheduler.step()
        model.eval()
        with torch.no_grad():
            val_probs = torch.sigmoid(model(x_va_t)).cpu().numpy()
        val_auc = float(roc_auc_score(y_val, val_probs))
        avg_loss = epoch_loss / max(n_batches, 1)
        history.append({"epoch": epoch, "train_loss": avg_loss, "val_auc": val_auc})

        if val_auc > best_val_auc:
            best_val_auc = val_auc
            torch.save(
                {
                    "state_dict": model.state_dict(),
                    "in_dim": len(FEATURE_COLS),
                    "hidden_dim": tr_cfg["hidden_dim"],
                    "dropout": tr_cfg["dropout"],
                    "best_val_auc": best_val_auc,
                },
                "models/btag_resmlp.pt",
            )

        if epoch == 1 or epoch % 5 == 0 or epoch == tr_cfg["epochs"]:
            print(f"  Epoch {epoch:02d}/{tr_cfg['epochs']} | loss={avg_loss:.4f} | val_auc={val_auc:.4f}")

    mlp_time = time.time() - t0
    print(f"BTagResMLP finished in {mlp_time:.1f}s (best val AUC: {best_val_auc:.4f})")

    # Load best checkpoint for test inference
    ckpt = torch.load("models/btag_resmlp.pt", map_location=device, weights_only=True)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    with torch.no_grad():
        mlp_test_probs = torch.sigmoid(model(x_te_t)).cpu().numpy()

    # ------------------------------------------------------------------
    # 2. HistGradientBoostingClassifier Baseline
    # ------------------------------------------------------------------
    print("\nTraining HistGradientBoostingClassifier baseline...")
    t1 = time.time()
    gbdt = HistGradientBoostingClassifier(
        max_iter=200,
        max_depth=6,
        learning_rate=0.07,
        l2_regularization=1.0,
        random_state=seed,
    )
    gbdt.fit(x_train, y_train.astype(int))
    gbdt_test_probs = gbdt.predict_proba(x_test)[:, 1].astype(np.float32)
    gbdt_time = time.time() - t1
    print(f"HistGBDT finished in {gbdt_time:.1f}s")

    # ------------------------------------------------------------------
    # 3. Benchmark vs. CMS Production Taggers (DeepJet & DeepCSV)
    # ------------------------------------------------------------------
    test_df = df.loc[test_mask, ["event_id", "jet_pt", "jet_eta", "hadron_flavour", "is_bjet", "cms_deepflav_b", "cms_deepcsv_b"]].copy()
    test_df["pred_resmlp"] = mlp_test_probs
    test_df["pred_gbdt"] = gbdt_test_probs
    test_df.to_parquet("data/test_predictions.parquet", index=False)

    flav_test = test_df["hadron_flavour"].to_numpy()
    y_test_int = test_df["is_bjet"].to_numpy()

    results = {
        "BTagResMLP (PyTorch MPS)": evaluate_tagger(y_test_int, flav_test, mlp_test_probs),
        "HistGBDT (Baseline)": evaluate_tagger(y_test_int, flav_test, gbdt_test_probs),
        "CMS DeepCSV (Reference)": evaluate_tagger(y_test_int, flav_test, test_df["cms_deepcsv_b"].to_numpy()),
        "CMS DeepJet (Reference)": evaluate_tagger(y_test_int, flav_test, test_df["cms_deepflav_b"].to_numpy()),
    }

    summary = {
        "device": str(device),
        "n_train_jets": int(train_mask.sum()),
        "n_val_jets": int(val_mask.sum()),
        "n_test_jets": int(test_mask.sum()),
        "mlp_train_seconds": round(mlp_time, 2),
        "gbdt_train_seconds": round(gbdt_time, 2),
        "history": history,
        "metrics": results,
    }
    Path("models/metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\n=== Held-Out Test Set Benchmark ===")
    print(f"{'Model':<26} | {'AUC (all)':>9} | {'1/e_bkg@70%':>11} | {'AUC (vs l)':>10} | {'1/e_l@70%':>9}")
    print("-" * 78)
    for name, m in results.items():
        print(
            f"{name:<26} | {m['roc_auc_all']:9.4f} | {m['rej_at_70_all']:11.1f} "
            f"| {m['roc_auc_vs_light']:10.4f} | {m['rej_at_70_vs_light']:9.1f}"
        )


if __name__ == "__main__":
    main()
