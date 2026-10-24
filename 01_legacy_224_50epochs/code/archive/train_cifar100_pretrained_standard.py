"""Train the frozen, pretrained ViT feature extractor with a CIFAR-100 head."""

import argparse
import json
from pathlib import Path

import train_ffn_cifar100 as original


def get_args():
    parser = argparse.ArgumentParser(
        description=(
            "Train a CIFAR-100 classifier on frozen, pretrained "
            "ViT-B/16 features."
        )
    )

    parser.add_argument(
        "--epochs",
        type=int,
        default=50,
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=64,
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=1,
    )

    parser.add_argument(
        "--split-seed",
        type=int,
        default=42,
    )

    parser.add_argument(
        "--head-lr",
        type=float,
        default=1e-3,
    )

    parser.add_argument(
        "--weight-decay",
        type=float,
        default=0.01,
    )

    parser.add_argument(
        "--workers",
        type=int,
        default=4,
    )

    parser.add_argument(
        "--val-size",
        type=int,
        default=5000,
    )

    parser.add_argument(
        "--data-dir",
        type=str,
        default="./data_cifar100",
    )

    parser.add_argument(
        "--out",
        type=str,
        default=(
            "results_cifar100_pretrained/"
            "full_seed1"
        ),
    )

    return parser.parse_args()


def main():
    args = get_args()

    if args.epochs <= 0:
        raise ValueError("--epochs 必须大于0")

    if args.batch_size <= 0:
        raise ValueError("--batch-size 必须大于0")

    if not 0 < args.val_size < 50000:
        raise ValueError("--val-size 必须在1到49999之间")

    output_dir = Path(args.out).expanduser().resolve()

    # 防止误覆盖已有实验。
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(
            f"\n输出目录非空，已停止以避免覆盖：\n"
            f"{output_dir}\n"
            f"请通过 --out 指定新的输出目录。"
        )

    output_dir.mkdir(parents=True, exist_ok=True)

    args.out = str(output_dir)

    # 复用原脚本的 full 模式。
    args.mode = "full"

    config = vars(args).copy()
    config.update({
        "experiment": "pretrained_standard",
        "pretrained_weights": "timm:vit_base_patch16_224",
        "ffn_initialization": "keep_pretrained",
        "classifier_initialization": "xavier_uniform",
        "image_size": 32,
        "patch_size": 4,
        "training_scope": "classifier_head_only",
        "source_script": str(
            Path(original.__file__).resolve()
        ),
        "note": (
            "Keep pretrained backbone frozen; train only the new classifier."
        ),
    })

    config_path = (
        output_dir / "config_pretrained_standard.json"
    )

    with config_path.open(
        "w", encoding="utf-8"
    ) as file:
        json.dump(
            config,
            file,
            ensure_ascii=False,
            indent=2,
        )

    print("\n========================================")
    print("CIFAR-100: Pretrained Standard")
    print("========================================")
    print("FFN: keep ImageNet pretrained weights")
    print("Classifier: Xavier-initialized, 100 classes")
    print("Only the newly initialized classifier head is trainable")
    print(f"Seed: {args.seed}")
    print(f"Split seed: {args.split_seed}")
    print(f"Epochs: {args.epochs}")
    print(f"Classifier-head LR: {args.head_lr}")
    print(f"Output: {output_dir}")
    print("========================================\n")

    # 原脚本会：
    # 1. 加载数据并划分训练/验证集
    # 2. 加载 ImageNet 预训练模型
    # 3. 保留 FFN，替换并 Xavier 初始化 100 类分类头
    # 4. 训练并按最佳验证准确率保存 best.pt
    # 5. 加载 best.pt，在测试集上评估
    # 6. 保存 history.csv 和 result.txt
    original.main(args)

    print("\n补跑完成。")
    print(f"配置文件：{config_path}")
    print(f"训练曲线数据：{output_dir / 'history.csv'}")
    print(f"最终结果：{output_dir / 'result.txt'}")
    print(f"最佳模型：{output_dir / 'best.pt'}")


if __name__ == "__main__":
    main()