# -*- coding: utf-8 -*-

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# ============================================================
# 1. 路径配置
# ============================================================

# 当前项目根目录
ROOT = "."

# 最终结果保存目录
SAVE_DIR = "comparison_standard_noffn"
os.makedirs(SAVE_DIR, exist_ok=True)


# ============================================================
# 2. 正确的实验路径
# ============================================================

# ------------------------------------------------------------
# Standard
# 注意：
# 这里必须使用 results_cifar100_pretrained
# 因为这里的 FFN 保留了完整预训练权重
# ------------------------------------------------------------

STANDARD_RUNS = {
    1: {
        "history": "results_cifar100_pretrained/full_seed1/history.csv",
        "result": "results_cifar100_pretrained/full_seed1/result.txt",
    },
    2: {
        "history": "results_cifar100_pretrained/full_seed2/history.csv",
        "result": "results_cifar100_pretrained/full_seed2/result.txt",
    },
    3: {
        "history": "results_cifar100_pretrained/full_seed3/history.csv",
        "result": "results_cifar100_pretrained/full_seed3/result.txt",
    },
}


# ------------------------------------------------------------
# No-FFN
# ------------------------------------------------------------

NOFFN_RUNS = {
    1: {
        "history": "results_cifar100/no_ffn_seed1/history.csv",
        "result": "results_cifar100/no_ffn_seed1/result.txt",
    },
    2: {
        "history": "results_cifar100/no_ffn_seed2/history.csv",
        "result": "results_cifar100/no_ffn_seed2/result.txt",
    },
    3: {
        "history": "results_cifar100/no_ffn_seed3/history.csv",
        "result": "results_cifar100/no_ffn_seed3/result.txt",
    },
}


MODELS = {
    "Standard": STANDARD_RUNS,
    "No-FFN": NOFFN_RUNS,
}


# ============================================================
# 3. 读取 result.txt
# ============================================================

def read_result_txt(path):

    result = {}

    if not os.path.exists(path):
        return result

    with open(path, "r", encoding="utf-8") as f:

        for line in f:

            line = line.strip()

            if "=" in line:

                key, value = line.split("=", 1)

                result[key.strip()] = value.strip()

    return result


def to_float(value):

    try:
        return float(value)
    except:
        return np.nan


# ============================================================
# 4. 读取单次实验
# ============================================================

def load_run(model_name, seed, history_path, result_path):

    print(f"正在读取：{model_name} Seed {seed}")

    if not os.path.exists(history_path):

        raise FileNotFoundError(
            f"\n找不到文件：{history_path}\n"
            f"请检查路径是否正确。"
        )

    # 读取训练历史
    df = pd.read_csv(history_path)

    # 检查必要列
    required_columns = [
        "epoch",
        "train_loss",
        "train_acc",
        "val_loss",
        "val_acc"
    ]

    for col in required_columns:

        if col not in df.columns:

            raise ValueError(
                f"{history_path} 中没有找到列：{col}\n"
                f"当前列为：{list(df.columns)}"
            )

    # 按 epoch 排序
    df = df.sort_values("epoch").reset_index(drop=True)

    # 找到最佳验证集准确率
    best_index = df["val_acc"].idxmax()

    best_row = df.loc[best_index]

    # 最后一个 epoch
    final_row = df.iloc[-1]

    # 读取 result.txt
    result = read_result_txt(result_path)

    # 保存摘要
    summary = {

        "Model": model_name,

        "Seed": seed,

        "Best Epoch": int(best_row["epoch"]),

        "Best Val Acc (%)": float(best_row["val_acc"]),

        "Train Acc @ Best (%)":
            float(best_row["train_acc"]),

        "Val Loss @ Best":
            float(best_row["val_loss"]),

        "Final Train Loss":
            float(final_row["train_loss"]),

        "Final Train Acc (%)":
            float(final_row["train_acc"]),

        "Final Val Loss":
            float(final_row["val_loss"]),

        "Final Val Acc (%)":
            float(final_row["val_acc"]),

        "Test Acc (%)":
            to_float(result.get("test_acc", np.nan)),

        "Test Loss":
            to_float(result.get("test_loss", np.nan)),
    }

    # 增加模型和 Seed 信息
    df["Model"] = model_name
    df["Seed"] = seed

    return df, summary


# ============================================================
# 5. 读取全部 6 次实验
# ============================================================

all_history = []

all_summary = []


for model_name, runs in MODELS.items():

    for seed, paths in runs.items():

        history, summary = load_run(
            model_name,
            seed,
            paths["history"],
            paths["result"]
        )

        all_history.append(history)

        all_summary.append(summary)


history_all = pd.concat(
    all_history,
    ignore_index=True
)


summary_all = pd.DataFrame(
    all_summary
)


# ============================================================
# 6. 保存每个 Seed 的详细结果
# ============================================================

summary_all.to_csv(
    os.path.join(
        SAVE_DIR,
        "seed_level_results.csv"
    ),
    index=False,
    encoding="utf-8-sig"
)


# ============================================================
# 7. 计算均值和标准差
# ============================================================

numeric_columns = [

    "Best Epoch",

    "Best Val Acc (%)",

    "Train Acc @ Best (%)",

    "Val Loss @ Best",

    "Final Train Loss",

    "Final Train Acc (%)",

    "Final Val Loss",

    "Final Val Acc (%)",

    "Test Acc (%)",

    "Test Loss",
]


summary_numeric = (
    summary_all
    .groupby("Model")[numeric_columns]
    .agg(["mean", "std"])
)


# 展平列名
summary_numeric.columns = [

    f"{column}_{stat}"

    for column, stat
    in summary_numeric.columns
]


summary_numeric = summary_numeric.reset_index()


# 保存数字版
summary_numeric.to_csv(

    os.path.join(
        SAVE_DIR,
        "summary_numeric.csv"
    ),

    index=False,

    encoding="utf-8-sig"
)


# ============================================================
# 8. 生成“均值 ± 标准差”可读表
# ============================================================

def format_mean_std(mean, std, digits=2):

    if pd.isna(mean):

        return "-"

    if pd.isna(std):

        return f"{mean:.{digits}f}"

    return f"{mean:.{digits}f} ± {std:.{digits}f}"


readable_rows = []


for _, row in summary_numeric.iterrows():

    readable_rows.append({

        "Model":
            row["Model"],

        "Best Epoch":
            format_mean_std(
                row["Best Epoch_mean"],
                row["Best Epoch_std"],
                2
            ),

        "Best Val Acc (%)":
            format_mean_std(
                row["Best Val Acc (%)_mean"],
                row["Best Val Acc (%)_std"],
                2
            ),

        "Final Train Acc (%)":
            format_mean_std(
                row["Final Train Acc (%)_mean"],
                row["Final Train Acc (%)_std"],
                2
            ),

        "Final Val Acc (%)":
            format_mean_std(
                row["Final Val Acc (%)_mean"],
                row["Final Val Acc (%)_std"],
                2
            ),

        "Final Train Loss":
            format_mean_std(
                row["Final Train Loss_mean"],
                row["Final Train Loss_std"],
                4
            ),

        "Final Val Loss":
            format_mean_std(
                row["Final Val Loss_mean"],
                row["Final Val Loss_std"],
                4
            ),

        "Test Acc (%)":
            format_mean_std(
                row["Test Acc (%)_mean"],
                row["Test Acc (%)_std"],
                2
            ),

        "Test Loss":
            format_mean_std(
                row["Test Loss_mean"],
                row["Test Loss_std"],
                4
            ),
    })


summary_readable = pd.DataFrame(
    readable_rows
)


summary_readable.to_csv(

    os.path.join(
        SAVE_DIR,
        "summary_readable.csv"
    ),

    index=False,

    encoding="utf-8-sig"
)


# ============================================================
# 9. 计算每个 Epoch 的均值和标准差
# ============================================================

epoch_stats = (

    history_all
    .groupby(["Model", "epoch"])
    [
        [
            "train_loss",
            "train_acc",
            "val_loss",
            "val_acc"
        ]
    ]

    .agg(["mean", "std"])

    .reset_index()
)


# ============================================================
# 10. 绘制四张核心曲线
# ============================================================

metrics = [

    (
        "train_loss",
        "Train Loss",
        "Training Loss"
    ),

    (
        "val_loss",
        "Validation Loss",
        "Validation Loss"
    ),

    (
        "train_acc",
        "Train Accuracy (%)",
        "Training Accuracy"
    ),

    (
        "val_acc",
        "Validation Accuracy (%)",
        "Validation Accuracy"
    ),
]


for metric, ylabel, title in metrics:

    plt.figure(figsize=(8, 6))

    for model_name in ["Standard", "No-FFN"]:

        data = epoch_stats[
            epoch_stats["Model"] == model_name
        ]

        epochs = data["epoch"].to_numpy()

        mean = data[(metric, "mean")].to_numpy()

        std = data[(metric, "std")].fillna(0).to_numpy()

        # 均值曲线
        plt.plot(
            epochs,
            mean,
            linewidth=2,
            label=model_name
        )

        # 标准差区域
        plt.fill_between(
            epochs,
            mean - std,
            mean + std,
            alpha=0.20
        )

    plt.xlabel("Epoch")

    plt.ylabel(ylabel)

    plt.title(title)

    plt.grid(
        True,
        linestyle="--",
        alpha=0.4
    )

    plt.legend()

    plt.tight_layout()

    filename = metric + "_comparison"

    plt.savefig(
        os.path.join(
            SAVE_DIR,
            filename + ".png"
        ),
        dpi=300,
        bbox_inches="tight"
    )

    plt.savefig(
        os.path.join(
            SAVE_DIR,
            filename + ".pdf"
        ),
        bbox_inches="tight"
    )

    plt.close()


# ============================================================
# 11. 四张曲线放到一张图
# ============================================================

fig, axes = plt.subplots(
    2,
    2,
    figsize=(14, 10)
)


plot_settings = [

    ("train_loss", "Train Loss"),

    ("val_loss", "Validation Loss"),

    ("train_acc", "Train Accuracy (%)"),

    ("val_acc", "Validation Accuracy (%)"),
]


for ax, (metric, ylabel) in zip(
    axes.flatten(),
    plot_settings
):

    for model_name in ["Standard", "No-FFN"]:

        data = epoch_stats[
            epoch_stats["Model"] == model_name
        ]

        epochs = data["epoch"].to_numpy()

        mean = data[(metric, "mean")].to_numpy()

        std = data[(metric, "std")].fillna(0).to_numpy()

        ax.plot(
            epochs,
            mean,
            linewidth=2,
            label=model_name
        )

        ax.fill_between(
            epochs,
            mean - std,
            mean + std,
            alpha=0.20
        )

    ax.set_xlabel("Epoch")

    ax.set_ylabel(ylabel)

    ax.grid(
        True,
        linestyle="--",
        alpha=0.4
    )

    ax.legend()


plt.tight_layout()


plt.savefig(
    os.path.join(
        SAVE_DIR,
        "mean_training_curves.png"
    ),
    dpi=300,
    bbox_inches="tight"
)


plt.savefig(
    os.path.join(
        SAVE_DIR,
        "mean_training_curves.pdf"
    ),
    bbox_inches="tight"
)


plt.close()


# ============================================================
# 12. Best Val Accuracy 柱状图
# ============================================================

plt.figure(figsize=(8, 6))


models = summary_numeric["Model"].tolist()

means = summary_numeric[
    "Best Val Acc (%)_mean"
].to_numpy()

stds = summary_numeric[
    "Best Val Acc (%)_std"
].fillna(0).to_numpy()


x = np.arange(len(models))


plt.bar(
    x,
    means,
    yerr=stds,
    capsize=5
)


plt.xticks(
    x,
    models
)


plt.ylabel(
    "Best Validation Accuracy (%)"
)


plt.title(
    "Best Validation Accuracy Comparison"
)


plt.grid(
    axis="y",
    linestyle="--",
    alpha=0.4
)


for i, value in enumerate(means):

    plt.text(
        i,
        value + 0.3,
        f"{value:.2f}",
        ha="center"
    )


plt.tight_layout()


plt.savefig(
    os.path.join(
        SAVE_DIR,
        "accuracy_comparison.png"
    ),
    dpi=300,
    bbox_inches="tight"
)


plt.savefig(
    os.path.join(
        SAVE_DIR,
        "accuracy_comparison.pdf"
    ),
    bbox_inches="tight"
)


plt.close()


# ============================================================
# 13. Test Accuracy 柱状图
# ============================================================

test_means = summary_numeric[
    "Test Acc (%)_mean"
]

if not test_means.isna().all():

    plt.figure(figsize=(8, 6))

    test_stds = summary_numeric[
        "Test Acc (%)_std"
    ].fillna(0).to_numpy()

    test_values = test_means.to_numpy()

    plt.bar(
        x,
        test_values,
        yerr=test_stds,
        capsize=5
    )

    plt.xticks(
        x,
        models
    )

    plt.ylabel(
        "Test Accuracy (%)"
    )

    plt.title(
        "Test Accuracy Comparison"
    )

    plt.grid(
        axis="y",
        linestyle="--",
        alpha=0.4
    )

    for i, value in enumerate(test_values):

        if not np.isnan(value):

            plt.text(
                i,
                value + 0.3,
                f"{value:.2f}",
                ha="center"
            )

    plt.tight_layout()

    plt.savefig(
        os.path.join(
            SAVE_DIR,
            "test_accuracy_comparison.png"
        ),
        dpi=300,
        bbox_inches="tight"
    )

    plt.savefig(
        os.path.join(
            SAVE_DIR,
            "test_accuracy_comparison.pdf"
        ),
        bbox_inches="tight"
    )

    plt.close()


# ============================================================
# 14. 生成一个 Markdown/文本结果表
# ============================================================

with open(
    os.path.join(
        SAVE_DIR,
        "results_summary.txt"
    ),
    "w",
    encoding="utf-8"
) as f:

    f.write(
        "Standard vs No-FFN 实验结果\n"
    )

    f.write(
        "=" * 80 + "\n\n"
    )

    f.write(
        summary_readable.to_string(
            index=False
        )
    )

    f.write("\n")


# ============================================================
# 15. 打印最终结果
# ============================================================

print("\n")
print("=" * 80)
print("Standard vs No-FFN 最终实验结果")
print("=" * 80)

print("\n【每个 Seed】")
print(summary_all.to_string(index=False))

print("\n【均值 ± 标准差】")
print(summary_readable.to_string(index=False))

print("\n")
print("=" * 80)
print("结果已经保存到：")
print(SAVE_DIR)
print("=" * 80)

print("\n生成的文件：")

for file in sorted(os.listdir(SAVE_DIR)):

    print("  ", file)

print("\n实验结果生成完成！")