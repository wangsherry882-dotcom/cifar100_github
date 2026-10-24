import os
import csv
import random
import argparse
import types

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms
from torchvision.models import vit_b_16, ViT_B_16_Weights


# ============================================================
# 1. 固定训练随机种子
# ============================================================

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    # 尽量保证实验可复现
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# ============================================================
# 2. No-FFN 所需要的新 forward
# ============================================================

def forward_no_ffn(self, input):
    """
    删除整个 FFN 子层。

    标准 EncoderBlock：

        x = input
        x = x + Attention(LN1(x))
        x = x + MLP(LN2(x))

    No-FFN：

        x = input
        x = x + Attention(LN1(x))
        return x

    即完全跳过：
        LN2 -> MLP -> 第二次残差连接
    """

    # -------- Attention 子层 --------
    x = self.ln_1(input)

    x, _ = self.self_attention(
        x,
        x,
        x,
        need_weights=False
    )

    x = self.dropout(x)

    # 第一条残差连接仍然保留
    x = x + input

    # -------- FFN 子层完全删除 --------
    return x


# ============================================================
# 3. 重新初始化标准 FFN
# ============================================================

def reinitialize_ffn(model):
    """
    完整 ViT 实验仍使用标准 FFN：

        768 -> 3072 -> 768

    但是不使用 FFN 的 ImageNet 预训练参数。

    所以：
    1. 整个 ViT 先加载预训练权重；
    2. 然后只把每个 Transformer Block 中
       MLP 的 Linear 层重新初始化。

    Attention、LayerNorm 等其它部分仍保留预训练参数。
    """

    for block in model.encoder.layers:

        for module in block.mlp.modules():

            if isinstance(module, nn.Linear):

                # TorchVision ViT 中 MLP Linear 层使用 Xavier 初始化
                nn.init.xavier_uniform_(module.weight)

                if module.bias is not None:
                    nn.init.normal_(
                        module.bias,
                        mean=0.0,
                        std=1e-6
                    )


# ============================================================
# 4. 根据实验类型修改 ViT
# ============================================================

def configure_experiment(model, mode):

    if mode == "full":

        print("Experiment mode: Full ViT")
        print("Structure: LN2 -> standard MLP -> residual")
        print("FFN structure: 768 -> 3072 -> 768")
        print("FFN pretrained parameters: NOT loaded")

        # 保留标准 FFN 结构，
        # 但重新初始化它的参数
        reinitialize_ffn(model)

    elif mode == "identity":

        print("Experiment mode: Identity-FFN")
        print("Structure: LN2 -> Identity -> residual")
        print("MLP module is removed.")

        for block in model.encoder.layers:

            # 原本：
            # y = block.mlp(block.ln_2(x))
            #
            # 修改后：
            # y = block.ln_2(x)

            block.mlp = nn.Identity()

    elif mode == "no_ffn":

        print("Experiment mode: No-FFN")
        print("Whole FFN sub-layer is removed.")
        print("LN2 + MLP + second residual branch are skipped.")

        for block in model.encoder.layers:

            # 删除不再使用的模块
            block.ln_2 = nn.Identity()
            block.mlp = nn.Identity()

            # 替换这个 block 的 forward
            block.forward = types.MethodType(
                forward_no_ffn,
                block
            )

    else:

        raise ValueError(
            f"Unknown experiment mode: {mode}"
        )

    return model


# ============================================================
# 5. 创建模型
# ============================================================

def build_model(mode, num_classes=10):

    print("\nLoading pretrained ViT-B/16...")

    weights = ViT_B_16_Weights.IMAGENET1K_V1

    # 先加载 ImageNet 预训练参数
    model = vit_b_16(
        weights=weights
    )

    # 根据实验模式修改 FFN
    model = configure_experiment(
        model,
        mode
    )

    # CIFAR-10 一共 10 个类别
    in_features = model.heads.head.in_features

    model.heads.head = nn.Linear(
        in_features,
        num_classes
    )

    return model


# ============================================================
# 6. CIFAR-10 数据
# ============================================================

def build_dataloaders(
    data_dir,
    batch_size,
    workers,
    val_size,
    split_seed
):

    # ImageNet 预训练模型使用的归一化参数
    mean = (0.485, 0.456, 0.406)
    std = (0.229, 0.224, 0.225)

    # -------------------------
    # 训练集数据增强
    # -------------------------

    train_transform = transforms.Compose([

        # CIFAR-10 原始大小为 32 × 32
        # ViT-B/16 输入改为 224 × 224
        transforms.Resize((224, 224)),

        transforms.RandomHorizontalFlip(),

        transforms.ToTensor(),

        transforms.Normalize(
            mean=mean,
            std=std
        )
    ])

    # -------------------------
    # 验证集 / 测试集
    # 不使用随机增强
    # -------------------------

    eval_transform = transforms.Compose([

        transforms.Resize((224, 224)),

        transforms.ToTensor(),

        transforms.Normalize(
            mean=mean,
            std=std
        )
    ])

    # 为了让训练集和验证集使用不同 transform，
    # 创建两个 CIFAR-10 dataset 对象。

    train_dataset_all = datasets.CIFAR10(
        root=data_dir,
        train=True,
        download=True,
        transform=train_transform
    )

    val_dataset_all = datasets.CIFAR10(
        root=data_dir,
        train=True,
        download=False,
        transform=eval_transform
    )

    test_dataset = datasets.CIFAR10(
        root=data_dir,
        train=False,
        download=True,
        transform=eval_transform
    )

    dataset_size = len(train_dataset_all)

    train_size = dataset_size - val_size

    # ========================================================
    # 关键修改：
    # 数据集划分固定，不随训练 seed 改变
    # ========================================================

    generator = torch.Generator()
    generator.manual_seed(split_seed)

    indices = torch.randperm(
        dataset_size,
        generator=generator
    ).tolist()

    train_indices = indices[:train_size]
    val_indices = indices[train_size:]

    train_dataset = Subset(
        train_dataset_all,
        train_indices
    )

    val_dataset = Subset(
        val_dataset_all,
        val_indices
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=workers,
        pin_memory=True
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=workers,
        pin_memory=True
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=workers,
        pin_memory=True
    )

    print("\nDataset:")
    print(f"Train: {len(train_dataset)}")
    print(f"Validation: {len(val_dataset)}")
    print(f"Test: {len(test_dataset)}")
    print(f"Train/Val split seed: {split_seed}")

    return train_loader, val_loader, test_loader


# ============================================================
# 7. 单轮训练
# ============================================================

def train_one_epoch(
    model,
    loader,
    criterion,
    optimizer,
    device
):

    model.train()

    total_loss = 0.0
    total_correct = 0
    total_samples = 0

    for images, labels in loader:

        images = images.to(
            device,
            non_blocking=True
        )

        labels = labels.to(
            device,
            non_blocking=True
        )

        # 清空上一轮梯度
        optimizer.zero_grad()

        # 前向传播
        outputs = model(images)

        # 计算损失
        loss = criterion(
            outputs,
            labels
        )

        # 反向传播
        loss.backward()

        # 更新参数
        optimizer.step()

        current_batch_size = labels.size(0)

        total_loss += (
            loss.item() * current_batch_size
        )

        predictions = outputs.argmax(
            dim=1
        )

        total_correct += (
            predictions == labels
        ).sum().item()

        total_samples += current_batch_size

    average_loss = (
        total_loss / total_samples
    )

    accuracy = (
        100.0
        * total_correct
        / total_samples
    )

    return average_loss, accuracy


# ============================================================
# 8. 验证 / 测试
# ============================================================

@torch.no_grad()
def evaluate(
    model,
    loader,
    criterion,
    device
):

    model.eval()

    total_loss = 0.0
    total_correct = 0
    total_samples = 0

    for images, labels in loader:

        images = images.to(
            device,
            non_blocking=True
        )

        labels = labels.to(
            device,
            non_blocking=True
        )

        outputs = model(images)

        loss = criterion(
            outputs,
            labels
        )

        current_batch_size = labels.size(0)

        total_loss += (
            loss.item() * current_batch_size
        )

        predictions = outputs.argmax(
            dim=1
        )

        total_correct += (
            predictions == labels
        ).sum().item()

        total_samples += current_batch_size

    average_loss = (
        total_loss / total_samples
    )

    accuracy = (
        100.0
        * total_correct
        / total_samples
    )

    return average_loss, accuracy


# ============================================================
# 9. 保存训练日志
# ============================================================

def save_history(
    history,
    output_dir
):

    csv_path = os.path.join(
        output_dir,
        "history.csv"
    )

    with open(
        csv_path,
        "w",
        newline="",
        encoding="utf-8"
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=[
                "epoch",
                "train_loss",
                "train_acc",
                "val_loss",
                "val_acc"
            ]
        )

        writer.writeheader()

        for row in history:
            writer.writerow(row)

    print(
        f"Training log saved to: {csv_path}"
    )


# ============================================================
# 10. 统计模型参数
# ============================================================

def count_parameters(model):

    total = sum(
        p.numel()
        for p in model.parameters()
    )

    trainable = sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )

    return total, trainable


# ============================================================
# 11. 创建优化器
# ============================================================

def build_optimizer(
    model,
    mode,
    backbone_lr,
    ffn_lr,
    weight_decay
):

    # ========================================================
    # Full ViT:
    # FFN 是随机初始化，因此使用更大的学习率
    # 其它预训练参数使用较小学习率
    # ========================================================

    if mode == "full":

        ffn_params = []
        backbone_params = []

        for name, param in model.named_parameters():

            if not param.requires_grad:
                continue

            if ".mlp." in name:
                ffn_params.append(param)
            else:
                backbone_params.append(param)

        print("\nOptimizer parameter groups:")
        print(f"Backbone LR: {backbone_lr}")
        print(f"FFN LR:      {ffn_lr}")

        print(
            f"Backbone parameter tensors: "
            f"{len(backbone_params)}"
        )

        print(
            f"FFN parameter tensors: "
            f"{len(ffn_params)}"
        )

        optimizer = torch.optim.AdamW(
            [
                {
                    "params": backbone_params,
                    "lr": backbone_lr
                },
                {
                    "params": ffn_params,
                    "lr": ffn_lr
                }
            ],
            weight_decay=weight_decay
        )

    # ========================================================
    # No-FFN / Identity-FFN:
    # 没有随机初始化的真正 FFN 参数
    # 因此统一使用 backbone_lr
    # ========================================================

    else:

        print("\nOptimizer:")
        print(
            f"All trainable parameters LR: "
            f"{backbone_lr}"
        )

        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=backbone_lr,
            weight_decay=weight_decay
        )

    return optimizer


# ============================================================
# 12. 主训练函数
# ============================================================

def main(args):

    # --------------------------------------------------------
    # 固定训练随机种子
    # --------------------------------------------------------

    set_seed(args.seed)

    print("\n==============================")
    print("Experiment Configuration")
    print("==============================")

    print(f"Mode:        {args.mode}")
    print(f"Epochs:      {args.epochs}")
    print(f"Train seed:  {args.seed}")
    print(f"Split seed:  {args.split_seed}")
    print(f"Batch size:  {args.batch_size}")
    print(f"Backbone LR: {args.backbone_lr}")
    print(f"FFN LR:      {args.ffn_lr}")

    # --------------------------------------------------------
    # 创建输出目录
    # --------------------------------------------------------

    os.makedirs(
        args.out,
        exist_ok=True
    )

    # --------------------------------------------------------
    # 选择 GPU
    # --------------------------------------------------------

    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    print(
        f"\nUsing device: {device}"
    )

    if torch.cuda.is_available():

        print(
            "GPU:",
            torch.cuda.get_device_name(0)
        )

    # --------------------------------------------------------
    # 数据
    # --------------------------------------------------------

    train_loader, val_loader, test_loader = (
        build_dataloaders(
            data_dir=args.data_dir,
            batch_size=args.batch_size,
            workers=args.workers,
            val_size=args.val_size,
            split_seed=args.split_seed
        )
    )

    # --------------------------------------------------------
    # 模型
    # --------------------------------------------------------

    model = build_model(
        mode=args.mode,
        num_classes=10
    )

    model = model.to(device)

    total_params, trainable_params = (
        count_parameters(model)
    )

    print(
        f"\nTotal parameters: "
        f"{total_params / 1e6:.2f} M"
    )

    print(
        f"Trainable parameters: "
        f"{trainable_params / 1e6:.2f} M"
    )

    # --------------------------------------------------------
    # 损失函数
    # --------------------------------------------------------

    criterion = nn.CrossEntropyLoss()

    # --------------------------------------------------------
    # 优化器
    # --------------------------------------------------------

    optimizer = build_optimizer(
        model=model,
        mode=args.mode,
        backbone_lr=args.backbone_lr,
        ffn_lr=args.ffn_lr,
        weight_decay=args.weight_decay
    )

    # --------------------------------------------------------
    # 学习率调度
    # --------------------------------------------------------

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=args.epochs
    )

    # --------------------------------------------------------
    # 正式训练
    # --------------------------------------------------------

    best_val_acc = 0.0

    history = []

    best_model_path = os.path.join(
        args.out,
        "best.pt"
    )

    for epoch in range(
        1,
        args.epochs + 1
    ):

        print(
            f"\nEpoch "
            f"[{epoch}/{args.epochs}]"
        )

        train_loss, train_acc = (
            train_one_epoch(
                model=model,
                loader=train_loader,
                criterion=criterion,
                optimizer=optimizer,
                device=device
            )
        )

        val_loss, val_acc = evaluate(
            model=model,
            loader=val_loader,
            criterion=criterion,
            device=device
        )

        # 查看当前学习率
        current_lrs = [
            group["lr"]
            for group in optimizer.param_groups
        ]

        print(
            f"Train Loss: {train_loss:.4f} | "
            f"Train Acc: {train_acc:.2f}%"
        )

        print(
            f"Val Loss:   {val_loss:.4f} | "
            f"Val Acc:   {val_acc:.2f}%"
        )

        print(
            "Current LR:",
            [
                f"{lr:.8f}"
                for lr in current_lrs
            ]
        )

        history.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "train_acc": train_acc,
            "val_loss": val_loss,
            "val_acc": val_acc
        })

        # ----------------------------------------------------
        # 按验证集准确率保存最佳模型
        # ----------------------------------------------------

        if val_acc > best_val_acc:

            best_val_acc = val_acc

            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict":
                        model.state_dict(),
                    "optimizer_state_dict":
                        optimizer.state_dict(),
                    "val_acc": val_acc,
                    "mode": args.mode,
                    "seed": args.seed,
                    "split_seed": args.split_seed,
                    "backbone_lr": args.backbone_lr,
                    "ffn_lr": args.ffn_lr
                },
                best_model_path
            )

            print(
                f"Best model saved: "
                f"{best_model_path}"
            )

        # 每轮最后更新学习率
        scheduler.step()

    # --------------------------------------------------------
    # 保存完整训练曲线数据
    # --------------------------------------------------------

    save_history(
        history,
        args.out
    )

    # --------------------------------------------------------
    # 加载最佳模型
    # --------------------------------------------------------

    print(
        "\nLoading best checkpoint..."
    )

    checkpoint = torch.load(
        best_model_path,
        map_location=device
    )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    # --------------------------------------------------------
    # 最终只在测试集测试一次
    # --------------------------------------------------------

    test_loss, test_acc = evaluate(
        model=model,
        loader=test_loader,
        criterion=criterion,
        device=device
    )

    print("\n==============================")
    print("Final Test Result")
    print("==============================")

    print(
        f"Mode: {args.mode}"
    )

    print(
        f"Seed: {args.seed}"
    )

    print(
        f"Best Validation Accuracy: "
        f"{best_val_acc:.2f}%"
    )

    print(
        f"Test Loss: "
        f"{test_loss:.4f}"
    )

    print(
        f"Test Accuracy: "
        f"{test_acc:.2f}%"
    )

    # --------------------------------------------------------
    # 保存最终结果
    # --------------------------------------------------------

    result_path = os.path.join(
        args.out,
        "result.txt"
    )

    with open(
        result_path,
        "w",
        encoding="utf-8"
    ) as f:

        f.write(
            f"mode={args.mode}\n"
        )

        f.write(
            f"epochs={args.epochs}\n"
        )

        f.write(
            f"seed={args.seed}\n"
        )

        f.write(
            f"split_seed={args.split_seed}\n"
        )

        f.write(
            f"backbone_lr="
            f"{args.backbone_lr}\n"
        )

        f.write(
            f"ffn_lr="
            f"{args.ffn_lr}\n"
        )

        f.write(
            f"best_val_acc="
            f"{best_val_acc:.4f}\n"
        )

        f.write(
            f"test_loss="
            f"{test_loss:.4f}\n"
        )

        f.write(
            f"test_acc="
            f"{test_acc:.4f}\n"
        )

        f.write(
            f"total_params="
            f"{total_params}\n"
        )

        f.write(
            f"trainable_params="
            f"{trainable_params}\n"
        )

    print(
        f"\nFinal result saved to: "
        f"{result_path}"
    )


# ============================================================
# 13. 命令行参数
# ============================================================

if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description=(
            "ViT-B/16 FFN ablation "
            "experiment on CIFAR-10"
        )
    )

    parser.add_argument(
        "--mode",
        type=str,
        required=True,
        choices=[
            "full",
            "no_ffn",
            "identity"
        ],
        help=(
            "full: complete standard FFN; "
            "no_ffn: remove whole FFN sub-layer; "
            "identity: remove MLP but keep LN and residual"
        )
    )

    parser.add_argument(
        "--epochs",
        type=int,
        default=50
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=64
    )

    parser.add_argument(
        "--backbone-lr",
        type=float,
        default=3e-5
    )

    parser.add_argument(
        "--ffn-lr",
        type=float,
        default=1e-4
    )

    parser.add_argument(
        "--weight-decay",
        type=float,
        default=0.01
    )

    parser.add_argument(
        "--workers",
        type=int,
        default=4
    )

    parser.add_argument(
        "--val-size",
        type=int,
        default=5000
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=1
    )

    parser.add_argument(
        "--split-seed",
        type=int,
        default=42
    )

    parser.add_argument(
        "--data-dir",
        type=str,
        default="./data"
    )

    parser.add_argument(
        "--out",
        type=str,
        required=True
    )

    args = parser.parse_args()

    main(args)