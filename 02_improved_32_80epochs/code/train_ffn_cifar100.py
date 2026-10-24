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

from timm import create_model



# ============================================================
# 1. 随机种子
# ============================================================


def set_seed(seed):

    random.seed(seed)

    np.random.seed(seed)

    torch.manual_seed(seed)

    torch.cuda.manual_seed_all(seed)


    torch.backends.cudnn.deterministic = True

    torch.backends.cudnn.benchmark = False




# ============================================================
# 2. No-FFN forward
# ============================================================


def forward_no_ffn(self, input):
    x = input + self.drop_path1(self.ls1(self.attn(self.norm1(input))))
    return x





# ============================================================
# 4. 实验模式
# ============================================================


def configure_experiment(
    model,
    mode
):


    if mode == "full":
        print("Full FFN with pretrained weights")



    elif mode == "identity":


        print(
            "Identity FFN"
        )


        for block in model.blocks:


            block.mlp = nn.Identity()




    elif mode == "no_ffn":


        print(
            "No FFN"
        )


        for block in model.blocks:
            block.mlp = nn.Identity()
            block.forward = types.MethodType(forward_no_ffn, block)


    else:

        raise ValueError(
            "Unknown mode"
        )



    return model





# ============================================================
# 5. 创建ViT模型
# ============================================================


def build_model(
    mode,
    num_classes=100
):


    print("\nLoading pretrained ViT-B/16 at 32x32 with 4x4 patches...")
    model = create_model(
        "vit_base_patch16_224",
        pretrained=True,
        img_size=32,
        patch_size=4,
        num_classes=num_classes,
    )



    model = configure_experiment(
        model,
        mode
    )



    for parameter in model.parameters():
        parameter.requires_grad = False
    nn.init.xavier_uniform_(model.head.weight)
    if model.head.bias is not None:
        nn.init.zeros_(model.head.bias)
    for parameter in model.head.parameters():
        parameter.requires_grad = True

    print("Frozen pretrained backbone; training the CIFAR-100 classifier only.")


    return model





# ============================================================
# 6. CIFAR-100数据加载
# ============================================================


def build_dataloaders(
    data_dir,
    batch_size,
    workers,
    val_size,
    split_seed
):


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



    train_transform = transforms.Compose([


        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),


        transforms.ToTensor(),


        transforms.Normalize(
            mean,
            std
        )

    ])




    eval_transform = transforms.Compose([


        transforms.ToTensor(),


        transforms.Normalize(
            mean,
            std
        )

    ])




    # =============================
    # CIFAR100
    # =============================


    train_dataset_all = datasets.CIFAR100(

        root=data_dir,

        train=True,

        download=True,

        transform=train_transform

    )



    val_dataset_all = datasets.CIFAR100(

        root=data_dir,

        train=True,

        download=False,

        transform=eval_transform

    )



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



    # 固定划分

    generator = torch.Generator()

    generator.manual_seed(
        split_seed
    )



    indices = torch.randperm(

        dataset_size,

        generator=generator

    ).tolist()



    train_indices = (
        indices[:train_size]
    )


    val_indices = (
        indices[train_size:]
    )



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

    print(
        "Train:",
        len(train_dataset)
    )

    print(
        "Val:",
        len(val_dataset)
    )

    print(
        "Test:",
        len(test_dataset)
    )



    return (
        train_loader,
        val_loader,
        test_loader
    )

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


        optimizer.zero_grad()



        outputs = model(images)



        loss = criterion(
            outputs,
            labels
        )



        loss.backward()



        optimizer.step()



        batch_size = labels.size(0)



        total_loss += (
            loss.item()
            *
            batch_size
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
        /
        total_samples
    )


    acc = (

        100.0
        *
        total_correct
        /
        total_samples

    )


    return avg_loss, acc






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



        batch_size = labels.size(0)



        total_loss += (
            loss.item()
            *
            batch_size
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
        /
        total_samples
    )


    acc = (

        100.0
        *
        total_correct
        /
        total_samples

    )


    return avg_loss, acc






# ============================================================
# 9. 保存训练历史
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

            writer.writerow(row)




    print(
        "History saved:",
        path
    )







# ============================================================
# 10. 参数统计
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
# 11. 构造分组优化器
# ============================================================


def build_optimizer(
    model,
    head_lr,
    weight_decay
):
    head_params = [p for p in model.head.parameters() if p.requires_grad]
    if not head_params:
        raise ValueError("The classifier head has no trainable parameters.")
    print(f"\nClassifier-head LR: {head_lr}")
    return torch.optim.AdamW(
        head_params,
        lr=head_lr,
        weight_decay=weight_decay,
    )








# ============================================================
# 12. 主训练流程
# ============================================================


def main(args):


    set_seed(
        args.seed
    )



    os.makedirs(
        args.out,
        exist_ok=True
    )



    device = torch.device(

        "cuda"

        if torch.cuda.is_available()

        else

        "cpu"

    )


    print(
        "\nDevice:",
        device
    )



    if torch.cuda.is_available():

        print(
            torch.cuda.get_device_name(0)
        )





    # -------------------------
    # 数据
    # -------------------------


    train_loader, val_loader, test_loader = build_dataloaders(

        args.data_dir,

        args.batch_size,

        args.workers,

        args.val_size,

        args.split_seed

    )





    # -------------------------
    # 模型
    # -------------------------


    model = build_model(

        args.mode,

        num_classes=100

    )



    model.to(device)



    total_params, trainable_params = count_parameters(model)



    print(

        f"Total params: "
        f"{total_params/1e6:.2f} M"

    )



    print(

        f"Trainable params: "
        f"{trainable_params/1e6:.2f} M"

    )






    criterion = nn.CrossEntropyLoss()





    optimizer = build_optimizer(

        model,

        args.head_lr,

        args.weight_decay

    )





    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(

        optimizer,

        T_max=args.epochs

    )





    best_val_acc = 0.0


    history = []



    best_path = os.path.join(

        args.out,

        "best.pt"

    )





    # ========================================================
    # train
    # ========================================================


    for epoch in range(

        1,

        args.epochs + 1

    ):


        print(

            f"\nEpoch [{epoch}/{args.epochs}]"

        )



        train_loss, train_acc = train_one_epoch(

            model,

            train_loader,

            criterion,

            optimizer,

            device

        )



        val_loss, val_acc = evaluate(

            model,

            val_loader,

            criterion,

            device

        )



        scheduler.step()



        print(

            f"Train Loss:{train_loss:.4f}"

            f"  Train Acc:{train_acc:.2f}%"

        )



        print(

            f"Val Loss:{val_loss:.4f}"

            f"  Val Acc:{val_acc:.2f}%"

        )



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





        if val_acc > best_val_acc:


            best_val_acc = val_acc



            torch.save(

                {

                    "model_state_dict":
                    model.state_dict(),

                    "mode":
                    args.mode,

                    "seed":
                    args.seed

                },

                best_path

            )


            print(
                "Best model saved"
            )





    save_history(

        history,

        args.out

    )






    # ========================================================
    # final test
    # ========================================================


    checkpoint = torch.load(

        best_path,

        map_location=device

    )



    model.load_state_dict(

        checkpoint["model_state_dict"]

    )



    test_loss, test_acc = evaluate(

        model,

        test_loader,

        criterion,

        device

    )



    print("\n===================")

    print("Final Test Result")

    print("===================")



    print(
        "Mode:",
        args.mode
    )


    print(
        "Seed:",
        args.seed
    )


    print(
        "Best Val Accuracy:",
        best_val_acc
    )


    print(
        "Test Accuracy:",
        test_acc
    )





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
            f"dataset=CIFAR100\n"
        )

        f.write(
            "image_size=32\npatch_size=4\ntrainable_scope=classifier_head\n"
        )


        f.write(
            f"epochs={args.epochs}\n"
        )


        f.write(
            f"seed={args.seed}\n"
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



    print(
        "Result saved:",
        result_path
    )









# ============================================================
# 13. 参数
# ============================================================


if __name__ == "__main__":


    parser = argparse.ArgumentParser()



    parser.add_argument(

        "--mode",

        required=True,

        choices=[

            "full",

            "no_ffn",

            "identity"

        ]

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
        "--head-lr",
        type=float,
        default=1e-3,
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

        "--data-dir",

        default="./data_cifar100"

    )



    parser.add_argument(

        "--out",

        required=True

    )



    args = parser.parse_args()



    main(args)