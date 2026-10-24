import os
import csv
import random
import argparse

import numpy as np
import torch
import torch.nn as nn

from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms
from torchvision.models import vit_b_16, ViT_B_16_Weights



# ============================================================
# 1. 固定随机种子
# ============================================================

def set_seed(seed):

    random.seed(seed)

    np.random.seed(seed)

    torch.manual_seed(seed)

    torch.cuda.manual_seed_all(seed)


    # 保证实验可复现

    torch.backends.cudnn.deterministic = True

    torch.backends.cudnn.benchmark = False



# ============================================================
# 2. FFN结构定义
# ============================================================


class CustomFFN(nn.Module):

    """
    自定义 ViT 中的 FFN


    支持：

    768-768-768

    768-1536-768

    768-3072-768

    768-6144-768

    768-1536-1536-768

    """


    def __init__(
        self,
        input_dim=768,
        hidden_dims=None,
        output_dim=768
    ):

        super().__init__()


        layers = []


        in_dim = input_dim


        for hidden_dim in hidden_dims:


            layers.append(
                nn.Linear(
                    in_dim,
                    hidden_dim
                )
            )


            layers.append(
                nn.GELU()
            )


            in_dim = hidden_dim



        layers.append(
            nn.Linear(
                in_dim,
                output_dim
            )
        )


        self.net = nn.Sequential(
            *layers
        )



    def forward(self,x):

        return self.net(x)



# ============================================================
# 3. FFN结构配置
# ============================================================


FFN_CONFIGS = {


    # 768-768-768

    "small":
        [768],



    # 768-1536-768

    "medium":
        [1536],



    # 768-3072-768

    "standard":
        [3072],



    # 768-6144-768

    "large":
        [6144],



    # 768-1536-1536-768

    "deep1536":
        [1536,1536]

}





# ============================================================
# 4. 替换ViT中的FFN
# ============================================================


def replace_ffn_structure(
    model,
    structure
):


    hidden_dims = FFN_CONFIGS[structure]



    for block in model.encoder.layers:


        # 替换原始 MLP

        block.mlp = CustomFFN(

            input_dim=768,

            hidden_dims=hidden_dims,

            output_dim=768

        )



        # -------------------------
        # 新FFN随机初始化
        # -------------------------


        for module in block.mlp.modules():


            if isinstance(
                module,
                nn.Linear
            ):


                nn.init.xavier_uniform_(
                    module.weight
                )


                if module.bias is not None:


                    nn.init.normal_(
                        module.bias,
                        mean=0.0,
                        std=1e-6
                    )



# ============================================================
# 5. 创建模型
# ============================================================


def build_model(
    structure,
    num_classes=10
):


    print("\nLoading pretrained ViT-B/16...")


    weights = (
        ViT_B_16_Weights.IMAGENET1K_V1
    )



    # 加载ImageNet预训练ViT

    model = vit_b_16(
        weights=weights
    )



    print(
        "Replace FFN structure:",
        structure
    )


    print(
        "Hidden dimension:",
        FFN_CONFIGS[structure]
    )



    # 替换全部Transformer Block中的MLP

    replace_ffn_structure(
        model,
        structure
    )



    # 修改分类头

    in_features = (
        model.heads.head.in_features
    )


    model.heads.head = nn.Linear(
        in_features,
        num_classes
    )



    return model




# ============================================================
# 6. CIFAR-10数据加载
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



    # -------------------------
    # 训练增强
    # -------------------------


    train_transform = transforms.Compose([


        transforms.Resize(
            (224,224)
        ),


        transforms.RandomHorizontalFlip(),


        transforms.ToTensor(),


        transforms.Normalize(
            mean,
            std
        )

    ])




    # -------------------------
    # 验证/测试
    # -------------------------


    eval_transform = transforms.Compose([


        transforms.Resize(
            (224,224)
        ),


        transforms.ToTensor(),


        transforms.Normalize(
            mean,
            std
        )

    ])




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



    dataset_size = len(
        train_dataset_all
    )


    train_size = (
        dataset_size - val_size
    )



    # 固定数据划分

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
        "Validation:",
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
# 9. 保存训练曲线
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
# 11. 分组优化器
# ============================================================


def build_optimizer(
    model,
    backbone_lr,
    ffn_lr,
    weight_decay
):


    ffn_params = []

    backbone_params = []



    for name, param in model.named_parameters():


        if not param.requires_grad:

            continue



        # Transformer中的MLP属于FFN

        if ".mlp." in name:


            ffn_params.append(
                param
            )


        else:


            backbone_params.append(
                param
            )




    print("\nOptimizer groups:")

    print(
        "Backbone lr:",
        backbone_lr
    )

    print(
        "FFN lr:",
        ffn_lr
    )



    optimizer = torch.optim.AdamW(

        [

            {
                "params":
                backbone_params,

                "lr":
                backbone_lr
            },


            {

                "params":
                ffn_params,

                "lr":
                ffn_lr
            }

        ],

        weight_decay=weight_decay

    )


    return optimizer





# ============================================================
# 12. 主函数
# ============================================================


def main(args):


    # -------------------------
    # seed
    # -------------------------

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

        data_dir=args.data_dir,

        batch_size=args.batch_size,

        workers=args.workers,

        val_size=args.val_size,

        split_seed=args.split_seed

    )




    # -------------------------
    # 模型
    # -------------------------


    model = build_model(

        structure=args.structure,

        num_classes=10

    )



    model.to(device)




    total_params, trainable_params = count_parameters(model)



    print(
        "Total params:",
        total_params / 1e6,
        "M"
    )





    # -------------------------
    # loss
    # -------------------------


    criterion = nn.CrossEntropyLoss()





    # -------------------------
    # optimizer
    # -------------------------


    optimizer = build_optimizer(

        model,

        args.backbone_lr,

        args.ffn_lr,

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





    # ====================================================
    # training
    # ====================================================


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





        history.append(

            {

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

            }

        )





        if val_acc > best_val_acc:


            best_val_acc = val_acc



            torch.save(

                {

                    "model_state_dict":
                    model.state_dict(),


                    "structure":
                    args.structure,


                    "seed":
                    args.seed

                },

                best_path

            )



            print(
                "Best model saved"
            )





    # 保存曲线

    save_history(

        history,

        args.out

    )





    # ====================================================
    # test
    # ====================================================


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



    print("\n================")

    print("Final Test")

    print("================")



    print(
        "Structure:",
        args.structure
    )


    print(
        "Seed:",
        args.seed
    )


    print(
        "Best Val:",
        best_val_acc
    )


    print(
        "Test Acc:",
        test_acc
    )





    # 保存结果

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
            f"structure={args.structure}\n"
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
            f"params={total_params}\n"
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

        "--structure",

        required=True,

        choices=[

            "small",

            "medium",

            "standard",

            "large",

            "deep1536"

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

        "--data-dir",

        default="./data"

    )



    parser.add_argument(

        "--out",

        required=True

    )



    args = parser.parse_args()



    main(args)