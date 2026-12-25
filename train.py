import time
import datetime
import argparse
from pathlib import Path
import torch
import torch.nn as nn
import random
import torchvision.transforms.functional as F
from torchvision.transforms import InterpolationMode

from src.module.par10 import Par10UNet

from train_utils import train_one_epoch, evaluate, create_lr_scheduler
from synapse_dataset import SynapseDataset
from train_utils.train_and_eval import SMALL_ORGAN_IDS

PROJECT = Path(__file__).resolve().parent
LOCAL_DATA = PROJECT / "data" / "Synapse"
DEFAULT_DATA = LOCAL_DATA if LOCAL_DATA.is_dir() else Path(r"D:\scy\test\data\Synapse")


class ScaleDecoupledWrapper(nn.Module):
    """
    方案 B：大小器官尺度解耦双分支包装器 (Scale-Decoupled Dual-Head Wrapper)
    共享 U-Net 最后一层分类卷积前的特征图，
    构建专门针对 [2:胆囊, 6:胰腺] 的高分辨率小器官细化分支，并在推理时自动融合。
    """
    def __init__(self, base_model: nn.Module, num_classes: int = 9, small_organ_ids=(2, 6)):
        super().__init__()
        self.base_model = base_model
        self.num_classes = num_classes
        self.small_organ_ids = list(small_organ_ids)
        self._decoupled_feat = None

        classifier = base_model.out_conv[0]
        feat_channels = classifier.in_channels
        classifier.register_forward_pre_hook(self._save_feat_hook)

        # 构建小器官专属细化头 (Small-Organ Refinement Head)：
        # 采用两层 3x3 卷积提取精细边缘特征，输出 3 通道 (0:非小器官, 1:胆囊, 2:胰腺)
        mid_c = max(feat_channels, 32)
        self.small_organ_head = nn.Sequential(
            nn.Conv2d(feat_channels, mid_c, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(mid_c),
            nn.GELU(),
            nn.Conv2d(mid_c, mid_c, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(mid_c),
            nn.GELU(),
            nn.Conv2d(mid_c, len(self.small_organ_ids) + 1, kernel_size=1)
        )

        # 可学习的双分支残差融合门控系数（初始为 0.5）
        self.fusion_alpha = nn.Parameter(torch.tensor(0.5))

    def _save_feat_hook(self, module, inputs):
        self._decoupled_feat = inputs[0]

    def forward(self, x: torch.Tensor):
        self._decoupled_feat = None
        base_out = self.base_model(x)
        main_logits = base_out['out'] if isinstance(base_out, dict) else base_out

        # 计算小器官专属分支输出
        feat = self._decoupled_feat
        self._decoupled_feat = None
        if feat is None:
            raise RuntimeError("小器官分支未取得分类前特征")
        small_logits = self.small_organ_head(feat)

        if small_logits.shape[-2:] != main_logits.shape[-2:]:
            small_logits = nn.functional.interpolate(
                small_logits, size=main_logits.shape[-2:], mode='bilinear', align_corners=False
            )

        # 自适应 Logits 融合：将小器官专家分支相对于背景通道(channel 0)的净响应增益叠加回主分支对应通道
        fused_logits = main_logits.clone()
        small_fg_delta = small_logits[:, 1:] - small_logits[:, 0:1]
        alpha = torch.clamp(self.fusion_alpha, 0.1, 2.0)

        for idx, organ_id in enumerate(self.small_organ_ids):
            if organ_id < self.num_classes:
                fused_logits[:, organ_id] = fused_logits[:, organ_id] + alpha * small_fg_delta[:, idx]

        return {'out': fused_logits, 'small_out': small_logits}


class SynapseTransform:
    """
    符合腹部 CT 解剖学先验的数据增强：
    严禁左右/上下翻转（防止左肾 Class 3 与右肾 Class 4 混淆、破坏器官相对方位）！
    """

    def __init__(self, train: bool):
        self.train = train

    def __call__(self, image, target):
        if self.train:
            # 1. 随机仿射变换：小角度旋转 (-15°~15°) + 多尺度缩放 (0.85~1.15) + 轻微平移
            if random.random() > 0.3:
                angle = random.uniform(-15.0, 15.0)
                scale = random.uniform(0.85, 1.15)
                _, h, w = image.shape
                max_dx = int(w * 0.08)
                max_dy = int(h * 0.08)
                translate = [random.randint(-max_dx, max_dx), random.randint(-max_dy, max_dy)]

                image = F.affine(
                    image, angle=angle, translate=translate, scale=scale, shear=0.0,
                    interpolation=InterpolationMode.BILINEAR, fill=0.0
                )
                target = F.affine(
                    target.unsqueeze(0), angle=angle, translate=translate, scale=scale, shear=0.0,
                    interpolation=InterpolationMode.NEAREST, fill=0
                ).squeeze(0)

            # 2. 随机 CT 软组织对比度与亮度微调
            if random.random() > 0.5:
                contrast_scale = random.uniform(0.9, 1.1)
                brightness_shift = random.uniform(-0.05, 0.05)
                image = torch.clamp(image * contrast_scale + brightness_shift, 0.0, 1.0)

        return image, target


def get_transform(train):
    return SynapseTransform(train)


def create_model(num_classes=9, encoder=True, skip=True, bottleneck=True):
    base = Par10UNet(num_classes=num_classes, encoder=encoder, skip=skip, bottleneck=bottleneck)
    if num_classes == 9:
        return ScaleDecoupledWrapper(base, num_classes, SMALL_ORGAN_IDS)
    return base


def load_checkpoint(path):
    if hasattr(torch.serialization, "safe_globals"):
        with torch.serialization.safe_globals([argparse.Namespace]):
            checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    else:
        # PyTorch 1.11 只加载可信的本地权重。
        checkpoint = torch.load(path, map_location="cpu")
    if "model" not in checkpoint:
        checkpoint = {"model": checkpoint}
    state = checkpoint["model"]
    if all(k.startswith("module.") for k in state):
        checkpoint["model"] = {k[7:]: v for k, v in state.items()}
    return checkpoint


def checkpoint_config(checkpoint):
    if "model_config" in checkpoint:
        return checkpoint["model_config"]
    state = checkpoint["model"]
    return {key: any(k.startswith("base_model." + prefix + ".") for k in state)
            for key, prefix in (("encoder", "encoder_gates"), ("skip", "wiener_skips"),
                                ("bottleneck", "freq_bottleneck"))}


def main(args):
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    args.amp = args.amp and device.type == "cuda"
    batch_size = args.batch_size
    num_classes = args.num_classes + 1
    if num_classes != 9:
        raise ValueError("Synapse 使用 8 个器官和 1 个背景类别")
    train_dataset = SynapseDataset(args.data_path, train=True, transforms=get_transform(True),
                                   original_split=args.original_split)
    val_dataset = SynapseDataset(args.data_path, train=False, transforms=get_transform(False))
    print(f"Synapse 训练 {len(train_dataset)} 张，验证 {len(val_dataset)} 张，设备 {device}，AMP {args.amp}")
    loader_args = dict(num_workers=args.workers, pin_memory=device.type == "cuda",
                       persistent_workers=args.workers > 0)
    train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=batch_size, shuffle=True,
                                               drop_last=True, **loader_args)
    val_loader = torch.utils.data.DataLoader(val_dataset, batch_size=1, **loader_args)
    if not len(train_loader):
        raise ValueError("训练切片数小于 batch size")
    config = dict(encoder=not args.disable_encoder, skip=not args.disable_skip,
                  bottleneck=not args.disable_bottleneck)
    model = create_model(num_classes=num_classes, **config)
    print(f"par10 模块 {config}，小器官 {model.small_organ_ids}")
    model.to(device)

    params_to_optimize = [p for p in model.parameters() if p.requires_grad]

    optimizer = torch.optim.AdamW(
        params_to_optimize,
        lr=args.lr, weight_decay=args.weight_decay
    )

    scaler = torch.cuda.amp.GradScaler() if args.amp else None

    lr_scheduler = create_lr_scheduler(optimizer, len(train_loader), args.epochs, warmup=True, warmup_epochs=10)

    best_dice = float("-inf")
    if args.resume:
        checkpoint = load_checkpoint(args.resume)
        if checkpoint_config(checkpoint) != config:
            raise ValueError("续训的模块开关必须与权重一致。旧 par10 权重可用 test.py 评估。")
        model.load_state_dict(checkpoint['model'])
        optimizer.load_state_dict(checkpoint['optimizer'])
        lr_scheduler.load_state_dict(checkpoint['lr_scheduler'])
        args.start_epoch = checkpoint['epoch'] + 1
        if args.amp and "scaler" in checkpoint:
            scaler.load_state_dict(checkpoint["scaler"])
        del checkpoint

    start_time = time.time()
    run = PROJECT / "save_weights" / "par0"
    if run.exists():
        run = run.with_name("par0_" + datetime.datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
    run.mkdir(parents=True)
    print(f"本次训练目录 {run}", flush=True)
    (run / "config.txt").write_text(f"{vars(args)}\n{config}\n", encoding="utf-8")
    best_num = None

    for epoch in range(args.start_epoch, args.epochs):
        stats = {}
        mean_loss, lr = train_one_epoch(model, optimizer, train_loader, device, epoch, num_classes,
                                        lr_scheduler=lr_scheduler, print_freq=args.print_freq, scaler=scaler,
                                        branch_stats=stats)
        stats["fusion_alpha"] = model.fusion_alpha.detach().clamp(0.1, 2.0).item()
        print("双分支 " + "  ".join(f"{k}={v:.6f}" for k, v in stats.items()))
        confmat, dice, acc = evaluate(model, val_loader, device=device, num_classes=num_classes)
        val_info = str(confmat)
        print(val_info)
        print(f"Real Global Foreground Dice: {dice:.4f} (Best so far: {max(best_dice, dice):.4f})")

        with (run / "epochs.txt").open("a", encoding="utf-8") as f:
            train_info = f"[epoch: {epoch}]\n" \
                         f"train_loss: {mean_loss:.4f}\n" \
                         f"lr: {lr:.6f}\n" \
                         f"real_foreground_dice: {dice:.4f}\n" \
                         f"acc: {acc:.4f}\n"
            f.write(train_info + "".join(f"{k}: {v:.6f}\n" for k, v in stats.items()) + val_info + "\n\n")

        if args.save_best is True:
            if best_dice < dice:
                best_dice = dice
            else:
                continue

        save_file = {"model": model.state_dict(), "model_config": config,
                     "optimizer": optimizer.state_dict(),
                     "lr_scheduler": lr_scheduler.state_dict(),
                     "epoch": epoch,
                     "args": args}
        if args.amp:
            save_file["scaler"] = scaler.state_dict()

        if args.save_best is True:
            torch.save(save_file, run / "par0.pth")
            best_num = epoch
        else:
            torch.save(save_file, run / f"model_{epoch}.pth")

    if best_num is not None:
        print(f"本次最佳 epoch {best_num}，Dice {best_dice:.4f}")
    total_time = time.time() - start_time
    total_time_str = str(datetime.timedelta(seconds=int(total_time)))
    print("training time {}".format(total_time_str))


def parse_args():
    parser = argparse.ArgumentParser(description="par10 Synapse training")

    parser.add_argument("--data-path", default=str(DEFAULT_DATA), help="Dataset root path")
    parser.add_argument("--num-classes", default=8, type=int)
    parser.add_argument("--device", default="cuda", help="training device")
    parser.add_argument("-b", "--batch-size", default=2, type=int)
    parser.add_argument("--epochs", default=110, type=int, metavar="N",
                        help="number of total epochs to train")

    parser.add_argument('--lr', default=1e-3, type=float, help='initial learning rate')
    parser.add_argument('--momentum', default=0.9, type=float, metavar='M',
                        help='momentum')
    parser.add_argument('--wd', '--weight-decay', default=1e-4, type=float,
                        metavar='W', help='weight decay (default: 1e-4)',
                        dest='weight_decay')
    parser.add_argument('--print-freq', default=20, type=int, help='print frequency')
    parser.add_argument('--resume', default='', help='resume from checkpoint')
    parser.add_argument('--start-epoch', default=0, type=int, metavar='N',
                        help='start epoch')
    parser.add_argument('--save-best', default=True, action=argparse.BooleanOptionalAction)
    parser.add_argument("--amp", default=True, action=argparse.BooleanOptionalAction)
    parser.add_argument("--workers", type=int, default=0, help="Windows 默认单进程读取，内存足够时可调为 2")
    parser.add_argument("--original-split", action="store_true", help="复现磁盘原始划分，可能有病例交叉")
    parser.add_argument("--disable-encoder", action="store_true", help="关闭四层局部/全局门控")
    parser.add_argument("--disable-skip", action="store_true", help="关闭四条跳连的 Wiener 去噪")
    parser.add_argument("--disable-bottleneck", action="store_true", help="关闭小波瓶颈")
    return parser.parse_args()


if __name__ == '__main__':
    main(parse_args())
