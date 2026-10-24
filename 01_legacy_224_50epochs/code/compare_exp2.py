from pathlib import Path
import csv
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

root = Path("results_cifar100_exp2")
out = Path("comparison_cifar100_exp2")
out.mkdir(exist_ok=True)
configs = ["768", "1536", "3072", "6144", "deep1536"]
groups = {}
rows = []

# 先检查全部日志，避免遗漏训练结果
for config in configs:
    runs = []
    for seed in [1, 2, 3]:
        path = root / f"ffn_{config}_seed{seed}" / "history.csv"
        if not path.exists():
            raise SystemExit(f"Missing file: {path}")
        with path.open(encoding="utf-8-sig", newline="") as f:
            data = list(csv.DictReader(f))
        if not data:
            raise SystemExit(f"Empty file: {path}")
        run = {
            k: np.array([float(r[k]) for r in data])
            for k in ["epoch", "train_loss", "train_acc", "val_loss", "val_acc"]
        }
        if not all(np.isfinite(v).all() for v in run.values()):
            raise SystemExit(f"Invalid values: {path}")
        if not np.all(np.diff(run["epoch"]) > 0):
            raise SystemExit(f"Invalid epoch order: {path}")
        epochs = run["epoch"]
        if (
            epochs[0] != 1
            or epochs[-1] > 50
            or not np.array_equal(epochs, np.arange(1, len(epochs) + 1))
        ):
            raise SystemExit(f"Invalid epoch range: {path}")
        best = int(np.argmax(run["val_acc"]))
        rows.append({
            "config": f"ffn_{config}",
            "seed": seed,
            "epochs": len(data),
            "best_val_acc_pct": run["val_acc"][best],
            "best_epoch": run["epoch"][best],
            "final_val_acc_pct": run["val_acc"][-1],
            "final_train_acc_pct": run["train_acc"][-1],
            "final_val_loss": run["val_loss"][-1],
        })
        runs.append(run)
    groups[config] = runs

def save_csv(name, records):
    with (out / name).open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)

save_csv("seed_results.csv", rows)

summary = []
for config in configs:
    selected = [r for r in rows if r["config"] == f"ffn_{config}"]
    record = {"config": f"ffn_{config}", "n_seeds": len(selected)}
    for metric in ["epochs", "best_val_acc_pct", "final_val_acc_pct",
                   "final_train_acc_pct", "final_val_loss"]:
        values = np.array([r[metric] for r in selected])
        record[f"{metric}_mean"] = float(values.mean())
        record[f"{metric}_std"] = float(values.std(ddof=1))
    summary.append(record)

save_csv("summary.csv", summary)

plt.rcParams.update({"font.size": 11, "figure.dpi": 140})
colors = plt.get_cmap("tab10").colors

# 三个 seed 的均值曲线，阴影为样本标准差
for metric, label in [
    ("val_acc", "Validation accuracy (%)"),
    ("val_loss", "Validation loss"),
    ("train_acc", "Training accuracy (%)"),
    ("train_loss", "Training loss"),
]:
    fig, ax = plt.subplots(figsize=(9, 5))
    for i, config in enumerate(configs):
        runs = groups[config]
        max_epoch = max(len(run[metric]) for run in runs)
        x = np.arange(1, max_epoch + 1)
        values = np.full((len(runs), max_epoch), np.nan)
        for run_index, run in enumerate(runs):
            values[run_index, :len(run[metric])] = run[metric]
        counts = np.sum(np.isfinite(values), axis=0)
        mean = np.nanmean(values, axis=0)
        std = np.zeros(max_epoch)
        for epoch_index in range(max_epoch):
            epoch_values = values[:, epoch_index]
            epoch_values = epoch_values[np.isfinite(epoch_values)]
            if len(epoch_values) > 1:
                std[epoch_index] = epoch_values.std(ddof=1)
        ax.plot(x, mean, color=colors[i], label=f"FFN {config}")
        ax.fill_between(x, mean - std, mean + std,
                        where=counts > 1, color=colors[i], alpha=0.15)
    ax.set(xlabel="Epoch", ylabel=label,
           title="CIFAR-100 experiment 2: mean ± SD (3 seeds)")
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / f"{metric}_comparison.png", dpi=220)
    plt.close(fig)

# 每次训练的最佳验证准确率：先取各 seed 最佳值，再统计
fig, ax = plt.subplots(figsize=(9, 5))
means = [r["best_val_acc_pct_mean"] for r in summary]
stds = [r["best_val_acc_pct_std"] for r in summary]
x = np.arange(len(configs))
ax.bar(x, means, yerr=stds, capsize=5,
       color=colors[:len(configs)], alpha=0.75)
for i, config in enumerate(configs):
    values = [r["best_val_acc_pct"] for r in rows
              if r["config"] == f"ffn_{config}"]
    ax.scatter(i + np.linspace(-0.10, 0.10, len(values)),
               values, color="black", s=25, zorder=3)
    ax.text(i, means[i] + stds[i] + 0.4,
            f"{means[i]:.2f} ± {stds[i]:.2f}",
            ha="center", fontsize=10)
ax.set_xticks(x, configs)
ax.set(xlabel="FFN configuration",
       ylabel="Best validation accuracy (%)",
       title="CIFAR-100 experiment 2: mean ± SD (3 seeds)")
ax.set_ylim(0, min(100, max(m + s for m, s in zip(means, stds)) + 7))
ax.grid(axis="y", alpha=0.25)
fig.tight_layout()
fig.savefig(out / "best_val_acc_comparison.png", dpi=220)
plt.close(fig)

lines = [
    "CIFAR-100 experiment 2",
    "Accuracy unit: percent; SD: sample standard deviation over 3 seeds.",
    "Final validation metrics are measured at each run's stopping epoch.",
    "Best validation accuracy is NOT independent test accuracy.",
    "",
    f"{'Config':<16}{'Best val acc':<22}{'Final val acc':<22}{'Epochs':<18}",
]
for r in summary:
    lines.append(
        f"{r['config']:<16}"
        f"{r['best_val_acc_pct_mean']:.2f} +/- "
        f"{r['best_val_acc_pct_std']:.2f}     "
        f"{r['final_val_acc_pct_mean']:.2f} +/- "
        f"{r['final_val_acc_pct_std']:.2f}     "
        f"{r['epochs_mean']:.1f} +/- {r['epochs_std']:.1f}"
    )
text = "\n".join(lines)
(out / "summary.txt").write_text(text, encoding="utf-8")
print(text)
print(f"\nSaved to: {out.resolve()}")
