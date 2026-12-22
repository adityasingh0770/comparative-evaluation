"""Aggregates the per-run JSONs in Results/Jsons into a comparison table and charts.

Usage:  python compare_results.py
Writes: Results/summary.csv, Results/summary.md, Results/Plots/comparison_*.png
Only reads the committed result files, so no GPU is needed.
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parent
JSON_DIR = ROOT / "Results" / "Jsons"
PLOT_DIR = ROOT / "Results" / "Plots"
METHOD_ORDER = ["Full Fine-Tuning", "LoRA", "Prefix-Tuning"]
COLORS = {"Full Fine-Tuning": "#4c72b0", "LoRA": "#dd8452", "Prefix-Tuning": "#55a868"}


def short_method(name: str) -> str:
    return next(m for m in METHOD_ORDER if name.lower().startswith(m.lower().split()[0].lower()))


def load_results() -> pd.DataFrame:
    rows = []
    for path in sorted(JSON_DIR.glob("*.json")):
        d = json.loads(path.read_text(encoding="utf-8"))
        # Committed result files use "test_metric"; the current CommonGen notebook cells save "BLEU".
        score = d.get("test_metric", d.get("BLEU"))
        rows.append({
            "dataset": d["dataset"],
            "model": d["model"],
            "method": short_method(d["method"]),
            "method_detail": d["method"],
            "metric": "Accuracy" if d["dataset"] == "AG-News" else "BLEU-4",
            "score": score,
            "trainable_params": d["trainable_params"],
            "trainable_pct": 100 * d["trainable_pct"],
            "peak_memory_gb": d["peak_memory_gb"],
            "time_total_min": d["time_total_s"] / 60,
            "throughput_examples_s": d["throughput_examples_s"],
            "epochs_to_95pct": d.get("steps_to_95_pct"),
            "val_history": d.get("val_history", []),
        })
    df = pd.DataFrame(rows)
    df["method"] = pd.Categorical(df["method"], METHOD_ORDER, ordered=True)
    df = df.sort_values(["dataset", "method"]).reset_index(drop=True)

    # Relative to full fine-tuning on the same dataset.
    full = df[df["method"] == "Full Fine-Tuning"].set_index("dataset")
    df["score_retained_pct"] = 100 * df["score"] / df["dataset"].map(full["score"])
    df["memory_saved_pct"] = 100 * (1 - df["peak_memory_gb"] / df["dataset"].map(full["peak_memory_gb"]))
    df["time_saved_pct"] = 100 * (1 - df["time_total_min"] / df["dataset"].map(full["time_total_min"]))
    return df


def to_markdown(df: pd.DataFrame) -> str:
    lines = [
        "| Task | Method | Metric | Score | % of Full FT | Trainable params | Trainable % | Peak GPU mem (GB) | Train time (min) | Memory saved | Time saved |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in df.itertuples():
        task = f"{r.dataset} ({r.model})"
        lines.append(
            f"| {task} | {r.method_detail} | {r.metric} | {r.score:.4f} | {r.score_retained_pct:.1f}% | "
            f"{r.trainable_params:,} | {r.trainable_pct:.2f}% | {r.peak_memory_gb:.2f} | {r.time_total_min:.0f} | "
            f"{r.memory_saved_pct:.0f}% | {r.time_saved_pct:.0f}% |"
        )
    return "\n".join(lines) + "\n"


def plot(df: pd.DataFrame) -> None:
    PLOT_DIR.mkdir(parents=True, exist_ok=True)
    datasets = list(df["dataset"].unique())

    panels = [("score", "Test score"), ("peak_memory_gb", "Peak GPU memory (GB)"),
              ("time_total_min", "Training time (min)"), ("trainable_pct", "Trainable params (%, log)")]
    fig, axes = plt.subplots(len(datasets), len(panels), figsize=(16, 4 * len(datasets)))
    for i, ds in enumerate(datasets):
        sub = df[df["dataset"] == ds]
        for j, (col, label) in enumerate(panels):
            ax = axes[i][j]
            ax.bar(sub["method"].astype(str), sub[col], color=[COLORS[m] for m in sub["method"]])
            if col == "trainable_pct":
                ax.set_yscale("log")
            if col == "score":
                lo = sub[col].min()
                ax.set_ylim(lo * 0.9, sub[col].max() * 1.02)
                label = f"{sub['metric'].iloc[0]}"
            ax.set_title(f"{ds}: {label}", fontsize=10)
            ax.tick_params(axis="x", labelsize=8)
            ax.spines[["top", "right"]].set_visible(False)
            for k, v in enumerate(sub[col]):
                ax.text(k, v, f"{v:.3g}", ha="center", va="bottom", fontsize=8)
    fig.suptitle("Full Fine-Tuning vs LoRA vs Prefix-Tuning", fontsize=13)
    fig.tight_layout()
    fig.savefig(PLOT_DIR / "comparison_overview.png", dpi=150)
    plt.close(fig)

    fig, axes = plt.subplots(1, len(datasets), figsize=(6 * len(datasets), 4))
    for ax, ds in zip(axes, datasets):
        for r in df[df["dataset"] == ds].itertuples():
            ax.plot(range(1, len(r.val_history) + 1), r.val_history, marker="o", label=r.method, color=COLORS[r.method])
        ax.set_title(f"{ds}: validation curve")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Validation metric")
        ax.legend()
        ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(PLOT_DIR / "comparison_learning_curves.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4.5))
    for r in df.itertuples():
        ax.scatter(r.trainable_pct, r.score_retained_pct, s=120, color=COLORS[r.method],
                   marker="o" if r.dataset == "AG-News" else "s")
        ax.annotate(f"{r.method}\n{r.dataset}", (r.trainable_pct, r.score_retained_pct),
                    textcoords="offset points", xytext=(6, -4), fontsize=7)
    ax.set_xscale("log")
    ax.set_xlabel("Trainable parameters (% of model, log scale)")
    ax.set_ylabel("Score retained vs full fine-tuning (%)")
    ax.set_title("Efficiency / quality trade-off")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(PLOT_DIR / "comparison_tradeoff.png", dpi=150)
    plt.close(fig)


def main():
    df = load_results()
    out = df.drop(columns=["val_history"]).round(4)
    out.to_csv(ROOT / "Results" / "summary.csv", index=False)
    md = to_markdown(df)
    (ROOT / "Results" / "summary.md").write_text(md, encoding="utf-8")
    plot(df)
    print(md)


if __name__ == "__main__":
    main()
