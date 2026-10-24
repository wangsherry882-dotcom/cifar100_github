# -*- coding: utf-8 -*-

"""CIFAR-100 FFN-structure experiment with a frozen pretrained ViT backbone.

The model uses 32x32 inputs with 4x4 patches. Only the Xavier-initialized
classifier and FFN are trained; Mixup/CutMix, stochastic depth, FFN dropout,
and validation-loss early stopping are enabled by default.
"""


import os
import csv
import time
import random
import argparse

import numpy as np

import torch
import torch.nn as nn

from torch.utils.data import (
    DataLoader,
    Subset
)

from torchvision import datasets, transforms

from timm import create_model
from timm.data import Mixup
from timm.loss import SoftTargetCrossEntropy


FFN_STRUCTURES = {
    "768": (768,),
    "1536": (1536,),
    "3072": (3072,),
    "6144": (6144,),
    "deep1536": (1536, 1536),
    "deep768_1536": (768, 768, 1536),
    "deep768x4": (768, 768, 768, 768),
}


# ============================================================
# 1. 固定随机种子
# ============================================================

def set_seed(seed):

    random.seed(seed)

    np.random.seed(seed)

    torch.manual_seed(seed)

    if torch.cuda.is_available():

        torch.cuda.manual_seed(seed)

        torch.cuda.manual_seed_all(seed)

    # 保证尽可能可复现
    torch.backends.cudnn.deterministic = True

    torch.backends.cudnn.benchmark = False


# ============================================================
# 2. 自定义 FFN
# ============================================================

class CustomFFN(nn.Module):
    """
    自定义 FFN。

    例如：

    hidden_dims=(768,)
        768 -> 768 -> 768

    hidden_dims=(1536,)
        768 -> 1536 -> 768

    hidden_dims=(3072,)
        768 -> 3072 -> 768

    hidden_dims=(6144,)
        768 -> 6144 -> 768

    hidden_dims=(1536, 1536)
        768 -> 1536 -> 1536 -> 768

    所有 Linear 层均重新初始化。
    """

    def __init__(
        self,
        hidden_dim=768,
        hidden_dims=(3072,),
        dropout=0.1
    ):

        super().__init__()

        layers = []

        input_dim = hidden_dim

        # ----------------------------------------------------
        # 构造隐藏层
        # ----------------------------------------------------

        for hidden_size in hidden_dims:

            layers.append(
                nn.Linear(
                    input_dim,
                    hidden_size
                )
            )

            layers.append(
                nn.GELU()
            )

            layers.append(
                nn.Dropout(dropout)
            )

            input_dim = hidden_size

        # ----------------------------------------------------
        # 最后一层映射回 768
        # ----------------------------------------------------

        layers.append(
            nn.Linear(
                input_dim,
                hidden_dim
            )
        )

        layers.append(
            nn.Dropout(dropout)
        )

        self.layers = nn.Sequential(*layers)

        # ----------------------------------------------------
        # FFN 随机初始化
        # ----------------------------------------------------

        self.reset_parameters()


    def reset_parameters(self):

        for module in self.modules():

            if isinstance(module, nn.Linear):

                # Xavier 初始化
                nn.init.xavier_uniform_(
                    module.weight
                )

                if module.bias is not None:

                    nn.init.normal_(
                        module.bias,
                        mean=0.0,
                        std=1e-6
                    )


    def forward(self, x):

        return self.layers(x)


# ============================================================
# 3. 修改 ViT 中的 FFN
# ============================================================

def modify_vit_ffn(
    model,
    mode
):

    """
    根据 mode 修改 ViT-B/16 中的 12 个 FFN。

    mode：

    768
        768 -> 768 -> 768

    1536
        768 -> 1536 -> 768

    3072
        768 -> 3072 -> 768

    6144
        768 -> 6144 -> 768

    deep1536
        768 -> 1536 -> 1536 -> 768
    """

    # --------------------------------------------------------
    # 不同模式对应的隐藏层
    # --------------------------------------------------------

    structure_dict = FFN_STRUCTURES


    if mode not in structure_dict:

        raise ValueError(
            f"Unknown FFN mode: {mode}"
        )


    hidden_dims = structure_dict[mode]


    # --------------------------------------------------------
    # 打印当前实验结构
    # --------------------------------------------------------

    structure_name = " -> ".join(map(str, (768, *hidden_dims, 768)))


    print()
    print("=" * 70)
    print("Experiment 2")
    print("FFN structure:", structure_name)
    print("FFN pretrained parameters: NOT loaded")
    print("FFN parameters: RANDOMLY INITIALIZED")
    print("=" * 70)


    # --------------------------------------------------------
    # ViT-B/16 一共有 12 个 Encoder Block
    # --------------------------------------------------------

    for block_idx, block in enumerate(
    model.blocks
    ):

        # 用新的 FFN 替换原来的 MLP
        block.mlp = CustomFFN(

            hidden_dim=768,

            hidden_dims=hidden_dims,

            dropout=0.1

        )

        print(
            f"Encoder {block_idx + 1:02d}: "
            f"{structure_name}"
        )


# ============================================================
# 4. 创建 ViT 模型
# ============================================================

def build_model(
    mode,
    num_classes=100
):

    print()
    print(
        "Loading ImageNet pretrained ViT-B/16..."
    )


    # --------------------------------------------------------
    # 加载 ImageNet 预训练模型
    # --------------------------------------------------------

    model = create_model(
        "vit_base_patch16_224",
        pretrained=True,
        img_size=32,
        patch_size=4,
        num_classes=num_classes,
        drop_path_rate=0.1,
    )

    nn.init.xavier_uniform_(model.head.weight)
    if model.head.bias is not None:
        nn.init.zeros_(model.head.bias)

    print(
        "ImageNet pretrained parameters loaded."
    )


    # --------------------------------------------------------
    # 替换 FFN
    #
    # 注意：
    #
    # 这里只替换 MLP / FFN。
    #
    # Attention
    # LayerNorm
    # Patch Embedding
    # Position Embedding
    #
    # 等其它 ViT 参数仍然使用预训练参数。
    # --------------------------------------------------------

    modify_vit_ffn(
        model,
        mode
    )


    # --------------------------------------------------------
    # CIFAR-100 分类头
    #
    # ImageNet 是 1000 类
    # CIFAR-100 是 100 类
    #
    # 因此必须重新建立分类头。
    # --------------------------------------------------------

    for parameter in model.parameters():
        parameter.requires_grad = False
    for block in model.blocks:
        for parameter in block.mlp.parameters():
            parameter.requires_grad = True
    for parameter in model.head.parameters():
        parameter.requires_grad = True

    print()
    print("Only the newly initialized FFNs and classifier head are trainable.")


    return model


# ============================================================
# 5. CIFAR-100 数据加载
# ============================================================

def build_dataloaders(
    data_dir,
    batch_size,
    workers,
    val_size,
    split_seed,
    seed
):

    # --------------------------------------------------------
    # ImageNet 预训练模型对应的归一化参数
    # --------------------------------------------------------

    mean = (
        0.485,
        0.456,
        0.406
    )

    std = (
        0.229,
        0.224,
        0.225
    )


    # --------------------------------------------------------
    # 训练数据增强
    # --------------------------------------------------------

    train_transform = transforms.Compose([

        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),

        transforms.ToTensor(),

        transforms.Normalize(
            mean,
            std
        )

    ])


    # --------------------------------------------------------
    # 验证 / 测试
    #
    # 不使用随机增强
    # --------------------------------------------------------

    eval_transform = transforms.Compose([

        transforms.ToTensor(),

        transforms.Normalize(
            mean,
            std
        )

    ])


    # --------------------------------------------------------
    # CIFAR-100 训练集
    # --------------------------------------------------------

    train_dataset_all = datasets.CIFAR100(

        root=data_dir,

        train=True,

        download=True,

        transform=train_transform

    )


    # --------------------------------------------------------
    # CIFAR-100 验证集
    #
    # 与训练集使用相同图片，
    # 但使用 eval_transform。
    # --------------------------------------------------------

    val_dataset_all = datasets.CIFAR100(

        root=data_dir,

        train=True,

        download=False,

        transform=eval_transform

    )


    # --------------------------------------------------------
    # CIFAR-100 测试集
    # --------------------------------------------------------

    test_dataset = datasets.CIFAR100(

        root=data_dir,

        train=False,

        download=True,

        transform=eval_transform

    )


    dataset_size = len(
        train_dataset_all
    )


    train_size = (
        dataset_size - val_size
    )


    # --------------------------------------------------------
    # 固定训练 / 验证划分
    #
    # split_seed = 42
    #
    # 所有实验使用完全相同的
    # train / validation 划分。
    # --------------------------------------------------------

    split_generator = torch.Generator()

    split_generator.manual_seed(
        split_seed
    )


    indices = torch.randperm(

        dataset_size,

        generator=split_generator

    ).tolist()


    train_indices = indices[
        :train_size
    ]

    val_indices = indices[
        train_size:
    ]


    train_dataset = Subset(

        train_dataset_all,

        train_indices

    )


    val_dataset = Subset(

        val_dataset_all,

        val_indices

    )


    # --------------------------------------------------------
    # DataLoader 随机数生成器
    #
    # seed 不同：
    # 训练 batch 顺序也不同。
    #
    # 但 train / val 数据划分不变。
    # --------------------------------------------------------

    loader_generator = torch.Generator()

    loader_generator.manual_seed(
        seed
    )


    # --------------------------------------------------------
    # DataLoader
    # --------------------------------------------------------

    train_loader = DataLoader(

        train_dataset,

        batch_size=batch_size,

        shuffle=True,

        num_workers=workers,

        pin_memory=torch.cuda.is_available(),

        generator=loader_generator

    )


    val_loader = DataLoader(

        val_dataset,

        batch_size=batch_size,

        shuffle=False,

        num_workers=workers,

        pin_memory=torch.cuda.is_available()

    )


    test_loader = DataLoader(

        test_dataset,

        batch_size=batch_size,

        shuffle=False,

        num_workers=workers,

        pin_memory=torch.cuda.is_available()

    )


    print()
    print("=" * 70)
    print("Dataset")
    print("=" * 70)

    print(
        "Train:",
        len(train_dataset)
    )

    print(
        "Validation:",
        len(val_dataset)
    )

    print(
        "Test:",
        len(test_dataset)
    )

    print("=" * 70)


    return (
        train_loader,
        val_loader,
        test_loader
    )


# ============================================================
# 6. 单轮训练
# ============================================================

def train_one_epoch(
    model,
    loader,
    criterion,
    optimizer,
    device,
    mixup_fn=None,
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


        # ----------------------------------------------------
        # 清空上一轮梯度
        # ----------------------------------------------------

        optimizer.zero_grad(
            set_to_none=True
        )


        if mixup_fn is not None:
            images, labels = mixup_fn(images, labels)

        outputs = model(
            images
        )


        # ----------------------------------------------------
        # 计算损失
        # ----------------------------------------------------

        loss = criterion(
            outputs,
            labels
        )


        # ----------------------------------------------------
        # 反向传播
        # ----------------------------------------------------

        loss.backward()


        # ----------------------------------------------------
        # 更新参数
        # ----------------------------------------------------

        optimizer.step()


        batch_size = labels.size(0)


        total_loss += (
            loss.item()
            * batch_size
        )


        predictions = outputs.argmax(dim=1)
        if labels.ndim == 2:
            total_correct += labels.gather(1, predictions.unsqueeze(1)).sum().item()
        else:
            total_correct += (predictions == labels).sum().item()


        total_samples += batch_size


    avg_loss = (
        total_loss
        / total_samples
    )


    accuracy = (
        100.0
        * total_correct
        / total_samples
    )


    return (
        avg_loss,
        accuracy
    )


# ============================================================
# 7. 验证 / 测试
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


        outputs = model(
            images
        )


        loss = criterion(
            outputs,
            labels
        )


        batch_size = labels.size(0)


        total_loss += (
            loss.item()
            * batch_size
        )


        predictions = outputs.argmax(
            dim=1
        )


        total_correct += (
            predictions == labels
        ).sum().item()


        total_samples += batch_size


    avg_loss = (
        total_loss
        / total_samples
    )


    accuracy = (
        100.0
        * total_correct
        / total_samples
    )


    return (
        avg_loss,
        accuracy
    )


# ============================================================
# 8. 统计参数量
# ============================================================

def count_parameters(model):

    total_params = sum(

        p.numel()

        for p in model.parameters()

    )


    trainable_params = sum(

        p.numel()

        for p in model.parameters()

        if p.requires_grad

    )


    return (
        total_params,
        trainable_params
    )


# ============================================================
# 9. 构造差异化学习率优化器
# ============================================================

def build_optimizer(
    model,
    head_lr,
    ffn_lr,
    weight_decay
):

    ffn_params = []
    head_params = []


    # --------------------------------------------------------
    # 根据参数名字区分：
    #
    # FFN：
    #     blocks.X.mlp....
    #
    # 其它：
    #     Attention
    #     LayerNorm
    #     Patch Embedding
    #     Position Embedding
    #     Classification Head
    # --------------------------------------------------------

    for name, parameter in model.named_parameters():

        if not parameter.requires_grad:

            continue


        if ".mlp." in name:
            ffn_params.append(
                parameter
            )
        elif name.startswith("head."):
            head_params.append(parameter)
        else:
            raise ValueError(
                f"Unexpected trainable parameter outside FFN/head: {name}"
            )


    print()
    print("=" * 70)
    print("Optimizer")
    print("=" * 70)

    print(
        "Classifier-head LR:",
        head_lr
    )

    print(
        "FFN LR:",
        ffn_lr
    )

    print(
        "Weight Decay:",
        weight_decay
    )

    print(
        "Number of FFN parameter tensors:",
        len(ffn_params)
    )

    print(
        "Number of classifier-head parameter tensors:",
        len(head_params)
    )

    print("=" * 70)


    # --------------------------------------------------------
    # AdamW
    # --------------------------------------------------------

    optimizer = torch.optim.AdamW(

        [

            {
                "params":
                ffn_params,

                "lr":
                ffn_lr

            },
            {
                "params": head_params,
                "lr": head_lr,
            }

        ],

        weight_decay=weight_decay

    )


    return optimizer


# ============================================================
# 10. 保存训练历史
# ============================================================

def save_history(
    history,
    output_dir
):

    path = os.path.join(

        output_dir,

        "history.csv"

    )


    with open(

        path,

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

            writer.writerow(
                row
            )


    print(
        "History saved:",
        path
    )


# ============================================================
# 11. 保存实验配置
# ============================================================

def save_result(
    output_dir,
    args,
    best_val_acc,
    best_epoch,
    test_loss,
    test_acc,
    total_params,
    trainable_params,
    training_time,
    peak_memory_mb
):

    path = os.path.join(

        output_dir,

        "result.txt"

    )


    structure_dict = {
        mode: "-".join(map(str, (768, *dims, 768)))
        for mode, dims in FFN_STRUCTURES.items()
    }


    with open(

        path,

        "w",

        encoding="utf-8"

    ) as f:

        f.write(
            f"mode={args.mode}\n"
        )

        f.write(
            f"structure="
            f"{structure_dict[args.mode]}\n"
        )

        f.write(
            "dataset=CIFAR100\n"
        )

        f.write(
            "model=ViT-B/16\n"
        )

        f.write(
            "pretrained_backbone=ImageNet\n"
        )

        f.write(
            "image_size=32\npatch_size=4\ntrainable_scope=ffn_and_classifier\n"
        )

        f.write(
            "ffn_pretrained=False\n"
        )

        f.write(
            "ffn_initialization=random\n"
        )

        f.write(
            f"max_epochs={args.epochs}\n"
        )

        f.write(
            f"epochs_run={args.epochs_run}\n"
        )

        f.write(
            f"batch_size={args.batch_size}\n"
        )

        f.write(
            f"seed={args.seed}\n"
        )

        f.write(
            f"split_seed={args.split_seed}\n"
        )

        f.write(
            f"head_lr={args.head_lr}\n"
        )

        f.write(
            f"ffn_lr={args.ffn_lr}\n"
        )

        f.write(
            f"drop_path_rate=0.1\nffn_dropout=0.1\n"
        )

        f.write(
            f"mixup_alpha={args.mixup_alpha}\n"
        )

        f.write(
            f"cutmix_alpha={args.cutmix_alpha}\n"
        )

        f.write(
            f"patience={args.patience}\n"
        )

        f.write(
            f"weight_decay={args.weight_decay}\n"
        )

        f.write(
            f"val_size={args.val_size}\n"
        )

        f.write(
            f"best_epoch={best_epoch}\n"
        )

        f.write(
            f"best_val_acc={best_val_acc}\n"
        )

        f.write(
            f"test_acc={test_acc}\n"
        )

        f.write(
            f"test_loss={test_loss}\n"
        )

        f.write(
            f"total_params={total_params}\n"
        )

        f.write(
            f"trainable_params={trainable_params}\n"
        )

        f.write(
            f"training_time_sec={training_time}\n"
        )

        f.write(
            f"peak_memory_mb={peak_memory_mb}\n"
        )


    print(
        "Result saved:",
        path
    )


# ============================================================
# 12. 主训练函数
# ============================================================

def main(args):

    # --------------------------------------------------------
    # 固定随机种子
    # --------------------------------------------------------

    if args.patience <= 0:
        raise ValueError("--patience must be greater than zero.")
    if args.min_delta < 0:
        raise ValueError("--min-delta cannot be negative.")
    if not 0.0 <= args.mixup_prob <= 1.0:
        raise ValueError("--mixup-prob must be between 0 and 1.")
    if not 0.0 <= args.mixup_switch_prob <= 1.0:
        raise ValueError("--mixup-switch-prob must be between 0 and 1.")
    if args.mixup_alpha < 0 or args.cutmix_alpha < 0:
        raise ValueError("Mixup and CutMix alpha values cannot be negative.")

    set_seed(
        args.seed
    )


    # --------------------------------------------------------
    # 创建输出目录
    # --------------------------------------------------------

    os.makedirs(

        args.out,

        exist_ok=True

    )


    # --------------------------------------------------------
    # 设置设备
    # --------------------------------------------------------

    device = torch.device(

        "cuda"

        if torch.cuda.is_available()

        else

        "cpu"

    )


    print()
    print("=" * 70)

    print(
        "Device:",
        device
    )


    if torch.cuda.is_available():

        print(
            "GPU:",
            torch.cuda.get_device_name(0)
        )

    print("=" * 70)


    # --------------------------------------------------------
    # 数据
    # --------------------------------------------------------

    (
        train_loader,
        val_loader,
        test_loader

    ) = build_dataloaders(

        data_dir=args.data_dir,

        batch_size=args.batch_size,

        workers=args.workers,

        val_size=args.val_size,

        split_seed=args.split_seed,

        seed=args.seed

    )


    # --------------------------------------------------------
    # 模型
    # --------------------------------------------------------

    model = build_model(

        mode=args.mode,

        num_classes=100

    )


    model.to(
        device
    )


    # --------------------------------------------------------
    # 参数量
    # --------------------------------------------------------

    (
        total_params,
        trainable_params

    ) = count_parameters(
        model
    )


    print()

    print(
        f"Total params: "
        f"{total_params / 1e6:.2f} M"
    )

    print(
        f"Trainable params: "
        f"{trainable_params / 1e6:.2f} M"
    )


    # --------------------------------------------------------
    # 损失函数
    # --------------------------------------------------------

    eval_criterion = nn.CrossEntropyLoss()
    mixup_fn = None
    if args.mixup_alpha > 0 or args.cutmix_alpha > 0:
        mixup_fn = Mixup(
            mixup_alpha=args.mixup_alpha,
            cutmix_alpha=args.cutmix_alpha,
            prob=args.mixup_prob,
            switch_prob=args.mixup_switch_prob,
            mode="batch",
            label_smoothing=0.0,
            num_classes=100,
        )
        train_criterion = SoftTargetCrossEntropy()
        print(
            "Training augmentation: Mixup/CutMix "
            f"(alpha={args.mixup_alpha}/{args.cutmix_alpha}, "
            f"probability={args.mixup_prob})"
        )
    else:
        train_criterion = eval_criterion
        print("Training augmentation: Mixup/CutMix disabled")


    # --------------------------------------------------------
    # 优化器
    #
    # Only the randomly initialized FFNs and classifier head are updated.
    # --------------------------------------------------------

    optimizer = build_optimizer(

        model,

        head_lr=args.head_lr,

        ffn_lr=args.ffn_lr,

        weight_decay=args.weight_decay

    )


    # --------------------------------------------------------
    # Cosine 学习率衰减
    # --------------------------------------------------------

    scheduler = (
        torch.optim.lr_scheduler.CosineAnnealingLR(

            optimizer,

            T_max=args.epochs

        )
    )


    # --------------------------------------------------------
    # 初始化记录
    # --------------------------------------------------------

    best_val_acc = -1.0
    best_val_loss = float("inf")
    epochs_without_val_loss_improvement = 0
    best_epoch = 0

    history = []


    best_path = os.path.join(

        args.out,

        "best.pt"

    )


    # --------------------------------------------------------
    # GPU 显存统计
    # --------------------------------------------------------

    if torch.cuda.is_available():

        torch.cuda.empty_cache()

        torch.cuda.reset_peak_memory_stats()


    # --------------------------------------------------------
    # 开始训练计时
    # --------------------------------------------------------

    if torch.cuda.is_available():

        torch.cuda.synchronize()


    start_time = time.perf_counter()


    # ========================================================
    # 训练
    # ========================================================

    for epoch in range(

        1,

        args.epochs + 1

    ):

        print()
        print(
            "=" * 70
        )

        print(
            f"Epoch "
            f"[{epoch}/{args.epochs}]"
        )

        print(
            "=" * 70
        )


        # ----------------------------------------------------
        # Train
        # ----------------------------------------------------

        train_loss, train_acc = train_one_epoch(

            model,

            train_loader,

            train_criterion,

            optimizer,

            device,

            mixup_fn,

        )


        # ----------------------------------------------------
        # Validation
        # ----------------------------------------------------

        val_loss, val_acc = evaluate(

            model,

            val_loader,

            eval_criterion,

            device

        )


        # ----------------------------------------------------
        # 更新学习率
        # ----------------------------------------------------

        scheduler.step()


        # ----------------------------------------------------
        # 打印
        # ----------------------------------------------------

        print(

            f"Train Loss: "
            f"{train_loss:.4f}    "

            f"Train Acc: "
            f"{train_acc:.2f}%"

        )


        print(

            f"Val Loss: "
            f"{val_loss:.4f}    "

            f"Val Acc: "
            f"{val_acc:.2f}%"

        )


        # ----------------------------------------------------
        # 当前学习率
        # ----------------------------------------------------

        current_ffn_lr = (
            optimizer.param_groups[0]["lr"]
        )

        current_head_lr = (
            optimizer.param_groups[1]["lr"]
        )


        print(

            f"FFN LR: "
            f"{current_ffn_lr:.8f}"

        )

        print(

            f"Classifier-head LR: "
            f"{current_head_lr:.8f}"

        )


        # ----------------------------------------------------
        # 保存 history
        # ----------------------------------------------------

        history.append({

            "epoch":
                epoch,

            "train_loss":
                train_loss,

            "train_acc":
                train_acc,

            "val_loss":
                val_loss,

            "val_acc":
                val_acc

        })


        # ----------------------------------------------------
        # 保存最佳模型
        # ----------------------------------------------------

        if val_acc > best_val_acc:

            best_val_acc = val_acc

            best_epoch = epoch


            torch.save(

                {

                    "model_state_dict":
                        model.state_dict(),

                    "mode":
                        args.mode,

                    "seed":
                        args.seed,

                    "best_val_acc":
                        best_val_acc,

                    "best_epoch":
                        best_epoch

                },

                best_path

            )


            print()
            print(
                "Best model saved."
            )

            print(
                f"Best Val Acc: "
                f"{best_val_acc:.2f}%"
            )

        if val_loss < best_val_loss - args.min_delta:
            best_val_loss = val_loss
            epochs_without_val_loss_improvement = 0
        else:
            epochs_without_val_loss_improvement += 1

        if epochs_without_val_loss_improvement >= args.patience:
            print(
                f"Early stopping: validation loss did not improve for "
                f"{args.patience} epochs."
            )
            break

    # --------------------------------------------------------
    # 训练结束
    # --------------------------------------------------------

    if torch.cuda.is_available():

        torch.cuda.synchronize()


    training_time = (
        time.perf_counter()
        - start_time
    )


    # --------------------------------------------------------
    # 保存 history
    # --------------------------------------------------------

    save_history(

        history,

        args.out

    )


    # --------------------------------------------------------
    # GPU 峰值显存
    # --------------------------------------------------------

    if torch.cuda.is_available():

        peak_memory_mb = (

            torch.cuda.max_memory_allocated()

            / (1024 ** 2)

        )

    else:

        peak_memory_mb = 0.0


    # ========================================================
    # 使用最佳模型进行测试
    # ========================================================

    print()
    print(
        "=" * 70
    )

    print(
        "Loading best model..."
    )

    print(
        "=" * 70
    )


    checkpoint = torch.load(

        best_path,

        map_location=device

    )


    model.load_state_dict(

        checkpoint[
            "model_state_dict"
        ]

    )


    # --------------------------------------------------------
    # Test
    # --------------------------------------------------------

    test_loss, test_acc = evaluate(

        model,

        test_loader,

        eval_criterion,

        device

    )


    # ========================================================
    # 最终结果
    # ========================================================

    print()
    print(
        "=" * 70
    )

    print(
        "FINAL RESULT"
    )

    print(
        "=" * 70
    )

    print(
        "Mode:",
        args.mode
    )

    print(
        "Seed:",
        args.seed
    )

    print(
        "Best Epoch:",
        best_epoch
    )

    print(
        f"Best Val Accuracy: "
        f"{best_val_acc:.2f}%"
    )

    print(
        f"Test Accuracy: "
        f"{test_acc:.2f}%"
    )

    print(
        f"Test Loss: "
        f"{test_loss:.4f}"
    )

    print(
        f"Training Time: "
        f"{training_time:.2f} s"
    )

    print(
        f"Peak GPU Memory: "
        f"{peak_memory_mb:.2f} MB"
    )

    print(
        f"Total Parameters: "
        f"{total_params / 1e6:.2f} M"
    )

    print(
        "=" * 70
    )


    # --------------------------------------------------------
    # 保存结果
    # --------------------------------------------------------

    args.epochs_run = len(history)
    save_result(

        output_dir=args.out,

        args=args,

        best_val_acc=best_val_acc,

        best_epoch=best_epoch,

        test_loss=test_loss,

        test_acc=test_acc,

        total_params=total_params,

        trainable_params=trainable_params,

        training_time=training_time,

        peak_memory_mb=peak_memory_mb

    )


# ============================================================
# 13. 命令行参数
# ============================================================

if __name__ == "__main__":

    parser = argparse.ArgumentParser(

        description=(
            "ViT-B/16 CIFAR-100 "
            "FFN Experiment 2"
        )

    )


    # --------------------------------------------------------
    # FFN 结构
    # --------------------------------------------------------

    parser.add_argument(

        "--mode",

        required=True,

        choices=list(FFN_STRUCTURES),

        help=(
            "FFN structure"
        )

    )


    # --------------------------------------------------------
    # 训练轮数
    # --------------------------------------------------------

    parser.add_argument(

        "--epochs",

        type=int,

        default=50,

        help=(
            "Number of epochs"
        )

    )


    # --------------------------------------------------------
    # Batch Size
    # --------------------------------------------------------

    parser.add_argument(

        "--batch-size",

        type=int,

        default=64

    )


    # --------------------------------------------------------
    # Seed
    # --------------------------------------------------------

    parser.add_argument(

        "--seed",

        type=int,

        default=1

    )


    # --------------------------------------------------------
    # 数据划分 Seed
    #
    # 固定为 42，
    # 保证所有实验使用相同的 train/val 划分。
    # --------------------------------------------------------

    parser.add_argument(

        "--split-seed",

        type=int,

        default=42

    )


    parser.add_argument(
        "--head-lr",
        type=float,
        default=1e-3,
        help="Learning rate for the randomly initialized classifier head.",
    )


    # --------------------------------------------------------
    # FFN 学习率
    #
    # 根据修改意见：
    # 随机初始化 FFN 使用更高学习率。
    # --------------------------------------------------------

    parser.add_argument(

        "--ffn-lr",

        type=float,

        default=1e-4

    )

    parser.add_argument(
        "--mixup-alpha",
        type=float,
        default=0.8,
        help="Set to 0 to disable Mixup.",
    )

    parser.add_argument(
        "--cutmix-alpha",
        type=float,
        default=1.0,
        help="Set to 0 to disable CutMix.",
    )

    parser.add_argument(
        "--mixup-prob",
        type=float,
        default=1.0,
    )

    parser.add_argument(
        "--mixup-switch-prob",
        type=float,
        default=0.5,
    )

    parser.add_argument(
        "--patience",
        type=int,
        default=8,
        help="Stop after this many epochs without validation-loss improvement.",
    )

    parser.add_argument(
        "--min-delta",
        type=float,
        default=0.0,
        help="Minimum validation-loss decrease counted as an improvement.",
    )


    # --------------------------------------------------------
    # Weight Decay
    # --------------------------------------------------------

    parser.add_argument(

        "--weight-decay",

        type=float,

        default=0.01

    )


    # --------------------------------------------------------
    # DataLoader Workers
    # --------------------------------------------------------

    parser.add_argument(

        "--workers",

        type=int,

        default=4

    )


    # --------------------------------------------------------
    # Validation Size
    # --------------------------------------------------------

    parser.add_argument(

        "--val-size",

        type=int,

        default=5000

    )


    # --------------------------------------------------------
    # CIFAR-100 数据路径
    # --------------------------------------------------------

    parser.add_argument(

        "--data-dir",

        type=str,

        default="./data_cifar100"

    )


    # --------------------------------------------------------
    # 输出路径
    # --------------------------------------------------------

    parser.add_argument(

        "--out",

        required=True

    )


    args = parser.parse_args()


    main(args)
