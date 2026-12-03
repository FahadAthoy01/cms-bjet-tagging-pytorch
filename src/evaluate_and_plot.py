"""Generate publication-style physics diagnostics for the CMS b-jet tagger benchmark."""

import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_curve


plt.rcParams.update({
    "font.size": 11,
    "axes.titlesize": 12,
    "axes.labelsize": 11,
    "legend.fontsize": 9.5,
    "figure.dpi": 150,
})


def plot_roc_rejection(df: pd.DataFrame, out_path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.0), sharey=True)
    taggers = [
        ("pred_resmlp", "BTagResMLP (PyTorch MPS)", "#1f77b4", "-", 2.2),
        ("pred_gbdt", "HistGBDT (Baseline)", "#ff7f0e", "--", 1.8),
        ("cms_deepflav_b", "CMS DeepJet (Reference)", "#2ca02c", "-.", 2.0),
        ("cms_deepcsv_b", "CMS DeepCSV (Reference)", "#d62728", ":", 1.8),
    ]

    subsets = [
        ("All Backgrounds (c + light)", np.ones(len(df), dtype=bool)),
        ("Light-Flavor Jets Only (udsg)", (df["hadron_flavour"] == 5) | (df["hadron_flavour"] == 0)),
    ]

    for ax, (title, mask) in zip(axes, subsets):
        sub = df.loc[mask]
        y = sub["is_bjet"].to_numpy()
        for col, label, color, ls, lw in taggers:
            scores = np.nan_to_num(sub[col].to_numpy(), nan=0.0)
            fpr, tpr, _ = roc_curve(y, scores)
            valid = (tpr >= 0.30) & (fpr > 1e-5)
            rej = 1.0 / fpr[valid]
            idx70 = int(np.argmin(np.abs(tpr - 0.70)))
            rej70 = 1.0 / max(fpr[idx70], 1e-6)
            ax.plot(
                tpr[valid], rej, label=f"{label} (1/ε@70% = {rej70:.1f})",
                color=color, linestyle=ls, linewidth=lw,
            )
        ax.axvline(0.70, color="gray", linestyle="--", linewidth=1.0, alpha=0.7)
        ax.set_yscale("log")
        ax.set_xlim(0.30, 1.0)
        ax.set_ylim(1.0, 2e3)
        ax.set_xlabel(r"$b$-Jet Signal Efficiency ($\varepsilon_b$)")
        ax.set_title(title)
        ax.grid(True, which="both", alpha=0.25)
        ax.legend(loc="upper right", frameon=True)

    axes[0].set_ylabel(r"Background Rejection ($1 / \varepsilon_{\mathrm{bkg}}$)")
    fig.suptitle("CMS 2016 NanoAODv9 $t\\bar{t}$ Held-Out Benchmark (44,253 Jets)", fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_score_distributions(df: pd.DataFrame, out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    bins = np.linspace(0.0, 1.0, 51)
    flavors = [
        (5, r"True $b$-jets (hadronFlavour = 5)", "#1f77b4", True),
        (4, r"True $c$-jets (hadronFlavour = 4)", "#ff7f0e", False),
        (0, r"Light jets (hadronFlavour = 0)", "#d62728", False),
    ]
    for flav, label, color, filled in flavors:
        scores = df.loc[df["hadron_flavour"] == flav, "pred_resmlp"].to_numpy()
        if filled:
            ax.hist(scores, bins=bins, density=True, alpha=0.30, color=color, label=label)
        ax.hist(scores, bins=bins, density=True, histtype="step", linewidth=2.0, color=color,
                label=None if filled else label)

    ax.set_yscale("log")
    ax.set_xlabel("BTagResMLP Output Probability")
    ax.set_ylabel("Normalized Density")
    ax.set_title("BTagResMLP Discriminator Separation by True Jet Flavor")
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(loc="upper center", frameon=True)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_pt_sculpting(df: pd.DataFrame, out_path: Path) -> None:
    # Working-point thresholds for 70% inclusive b-tagging efficiency
    b_mask = df["is_bjet"] == 1
    thr_mlp = float(np.quantile(df.loc[b_mask, "pred_resmlp"], 0.30))
    thr_dj = float(np.quantile(df.loc[b_mask, "cms_deepflav_b"], 0.30))

    pt_edges = np.array([25, 40, 60, 85, 115, 150, 200, 300], dtype=float)
    centers = 0.5 * (pt_edges[:-1] + pt_edges[1:])

    def binned_rate(sub_df, col, thr):
        rates, errs = [], []
        for lo, hi in zip(pt_edges[:-1], pt_edges[1:]):
            m = (sub_df["jet_pt"] >= lo) & (sub_df["jet_pt"] < hi)
            n = int(m.sum())
            if n == 0:
                rates.append(np.nan)
                errs.append(0.0)
            else:
                p = float((sub_df.loc[m, col] >= thr).mean())
                rates.append(p)
                errs.append(np.sqrt(max(p * (1.0 - p), 0.0) / n))
        return np.array(rates), np.array(errs)

    b_df = df.loc[df["hadron_flavour"] == 5]
    l_df = df.loc[df["hadron_flavour"] == 0]

    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.6))

    for col, thr, label, color, marker in [
        ("pred_resmlp", thr_mlp, "BTagResMLP (70% WP)", "#1f77b4", "o"),
        ("cms_deepflav_b", thr_dj, "CMS DeepJet (70% WP)", "#2ca02c", "s"),
    ]:
        r_b, e_b = binned_rate(b_df, col, thr)
        r_l, e_l = binned_rate(l_df, col, thr)
        axes[0].errorbar(centers, r_b, yerr=e_b, fmt=f"-{marker}", color=color, capsize=3, label=label)
        axes[1].errorbar(centers, r_l * 100.0, yerr=e_l * 100.0, fmt=f"-{marker}", color=color, capsize=3, label=label)

    axes[0].axhline(0.70, color="gray", linestyle="--", linewidth=1.0, alpha=0.7)
    axes[0].set_xlabel(r"Jet $p_T$ [GeV]")
    axes[0].set_ylabel(r"$b$-Jet Efficiency ($\varepsilon_b$)")
    axes[0].set_title(r"$b$-Tagging Efficiency vs. Jet $p_T$")
    axes[0].set_ylim(0.45, 0.95)
    axes[0].grid(True, alpha=0.25)
    axes[0].legend(frameon=True)

    axes[1].set_xlabel(r"Jet $p_T$ [GeV]")
    axes[1].set_ylabel(r"Light-Jet Mistag Rate ($\varepsilon_l$) [%]")
    axes[1].set_title(r"Light-Jet Mistag Rate vs. Jet $p_T$ (Sculpting Check)")
    axes[1].grid(True, alpha=0.25)
    axes[1].legend(frameon=True)

    fig.suptitle(r"Kinematic Stability Diagnostics at 70% Inclusive $b$-Efficiency", fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_training_curve(metrics: dict, out_path: Path) -> None:
    hist = metrics["history"]
    epochs = [h["epoch"] for h in hist]
    loss = [h["train_loss"] for h in hist]
    val_auc = [h["val_auc"] for h in hist]

    fig, ax1 = plt.subplots(figsize=(7.5, 4.4))
    c1, c2 = "#1f77b4", "#2ca02c"
    l1 = ax1.plot(epochs, loss, "-o", color=c1, markersize=4, label="Train BCE Loss")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Training BCE Loss", color=c1)
    ax1.tick_params(axis="y", labelcolor=c1)
    ax1.grid(True, alpha=0.25)

    ax2 = ax1.twinx()
    l2 = ax2.plot(epochs, val_auc, "-s", color=c2, markersize=4, label="Validation ROC-AUC")
    ax2.set_ylabel("Validation ROC-AUC", color=c2)
    ax2.tick_params(axis="y", labelcolor=c2)

    lines = l1 + l2
    ax1.legend(lines, [l.get_label() for l in lines], loc="center right", frameon=True)
    ax1.set_title("BTagResMLP Training Convergence (Apple M5 MPS GPU)")
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def main():
    fig_dir = Path("figures")
    fig_dir.mkdir(exist_ok=True)
    df = pd.read_parquet("data/test_predictions.parquet")
    metrics = json.loads(Path("models/metrics.json").read_text(encoding="utf-8"))

    plot_roc_rejection(df, fig_dir / "roc_rejection.png")
    plot_score_distributions(df, fig_dir / "score_distributions.png")
    plot_pt_sculpting(df, fig_dir / "pt_sculpting.png")
    plot_training_curve(metrics, fig_dir / "training_curve.png")
    print("Saved 4 figures to figures/:")
    for p in sorted(fig_dir.glob("*.png")):
        print(f"  - {p} ({p.stat().st_size / 1e3:.1f} KB)")


if __name__ == "__main__":
    main()
