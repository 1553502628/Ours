r"""Synapse 3D Dice / IoU / HD / HD95。使用项目原有的 unet 环境运行。

python test.py
python test.py --weights save_weights/RUN/par0.pth --device cpu

默认读 D:\scy\test\data\Synapse\test_vol_h5 的所有 H5 文件，每个文件一个病例。
图像和标签形状均为 (Z,Y,X)。默认按体素计量。仅当所有病例间距相同且已知
时，才传入 --spacing Z Y X（毫米）。只加载来源可信的本地模型文件。

cases.csv 为逐病例逐器官明细，case_means.csv 为各病例的前景均值。
summary.csv 先对每个器官跨病例平均，再对八个器官等权平均，不含背景。
paper.csv 和 ours.tex 按论文表格顺序输出，另附含 mIoU 的 LaTeX 行。
"""
import argparse
import csv
import sys
from datetime import datetime
from pathlib import Path
from typing import NamedTuple

import h5py
import numpy as np
import torch
from scipy.ndimage import binary_erosion, find_objects
from scipy.spatial import cKDTree


PROJECT = Path(__file__).resolve().parent
if not (PROJECT / "train.py").is_file():
    PROJECT = Path.home() / "Desktop" / "project"
ORGANS = ("主动脉", "胆囊", "左肾", "右肾", "肝脏", "胰腺", "脾脏", "胃")
PAPER_NAMES = ("Aorta", "Gallbladder", "Kidney(L)", "Kidney(R)", "Liver",
               "Pancreas", "Spleen", "Stomach")


class OrganResult(NamedTuple):
    case: str
    label: int
    name: str
    hd: float
    hd95: float
    status: str
    dice: float
    iou: float
    tp: int
    fp: int
    fn: int


def load_model(path, device):
    # 复用项目中的主干与双分支融合逻辑，不执行训练。
    sys.path.insert(0, str(PROJECT))
    from train import create_model, load_checkpoint, checkpoint_config

    checkpoint = load_checkpoint(path)
    config = checkpoint_config(checkpoint)
    print(f"权重对应的 par10 模块 {config}")
    model = create_model(num_classes=9, **config)
    state = checkpoint["model"]
    model.load_state_dict(state, strict=True)
    epoch = checkpoint.get("epoch", "unknown")
    print(f"参数全部匹配，Epoch {epoch}，小器官分支 {model.small_organ_ids}")
    return model.to(device).eval(), epoch


@torch.inference_mode()
def predict(model, images, device, batch_size):
    """按训练时的验证流程直接使用 0~1 的 CT 切片，在原尺寸上重建体积。"""
    pred = np.empty(images.shape, dtype=np.uint8)
    for start in range(0, len(images), batch_size):
        sl = slice(start, start + batch_size)
        batch = np.asarray(images[sl], dtype=np.float32)
        if not np.isfinite(batch).all():
            raise ValueError("CT 图像含无效值")
        x = torch.from_numpy(batch[:, None]).to(device)
        logits = model(x)["out"]
        if logits.shape != (len(batch), 9, *batch.shape[1:]):
            raise ValueError(f"输出尺寸不匹配 {tuple(logits.shape)}")
        if not torch.isfinite(logits).all().item():
            raise ValueError("模型输出含 NaN 或 Inf")
        pred[sl] = logits.argmax(1).byte().cpu().numpy()
    return pred


def surface(volume, box, label, spacing):
    """在各器官包围盒内提取六邻域表面，再恢复到同一病例坐标系。"""
    if box is None:
        return np.empty((0, 3))
    mask = volume[box] == label
    border = mask & ~binary_erosion(mask, border_value=0)
    origin = np.array([s.start for s in box])
    return (np.argwhere(border) + origin) * spacing


def distances(a, b):
    """双向最近表面点距离。HD 取最大值，HD95 按 MedPy 取合并后的第 95 百分位。"""
    if not len(a) or not len(b):
        status = "both_empty" if not len(a) and not len(b) else (
            "missed" if not len(a) else "false_positive")
        return np.nan, np.nan, status
    ab = cKDTree(b).query(a, k=1)[0]
    ba = cKDTree(a).query(b, k=1)[0]
    d = np.concatenate((ab, ba))
    return float(d.max()), float(np.percentile(d, 95)), "ok"


def evaluate_case(path, model, device, batch_size, spacing):
    with h5py.File(path, "r") as h:
        images, labels = h["image"], h["label"]
        if images.ndim != 3 or images.shape != labels.shape or min(images.shape) == 0:
            raise ValueError(f"{path.name} 图像或标签尺寸异常 {images.shape}, {labels.shape}")
        gt = labels[:]
        if gt.min() < 0 or gt.max() > 8 or not np.array_equal(gt, gt.astype(np.uint8)):
            raise ValueError(f"{path.name} 标签应为 0 到 8 的整数")
        gt = gt.astype(np.uint8, copy=False)
        pred = predict(model, images, device, batch_size)
    return score_volume(path.name, pred, gt, spacing)


def score_volume(case, pred, gt, spacing):
    """以完整三维病例为单位统计混淆矩阵。行是真实类别，列是预测类别。"""
    matrix = np.zeros((9, 9), dtype=np.int64)
    for g, p in zip(gt, pred):
        matrix += np.bincount((g * 9 + p).ravel(), minlength=81).reshape(9, 9)
    boxes_p = find_objects(pred, max_label=8)
    boxes_g = find_objects(gt, max_label=8)
    rows = []
    for i, name in enumerate(ORGANS, 1):
        a = surface(pred, boxes_p[i-1], i, spacing)
        b = surface(gt, boxes_g[i-1], i, spacing)
        hd, hd95, status = distances(a, b)
        tp = int(matrix[i, i])
        fp = int(matrix[:, i].sum()) - tp
        fn = int(matrix[i].sum()) - tp
        # 单侧为空是误检或漏检，重叠得分为 0。双方都空时无可评估目标。
        union = tp + fp + fn
        dice = 200.0 * tp / (union + tp) if union else np.nan
        iou = 100.0 * tp / union if union else np.nan
        rows.append(OrganResult(case, i, name, hd, hd95, status, dice, iou, tp, fp, fn))
    return rows


def means(rows):
    # Dice 和 IoU 分别按病例计算后平均，不能从平均 Dice 直接换算 mIoU。
    values = []
    for field in ("dice", "iou", "hd", "hd95"):
        v = np.array([getattr(r, field) for r in rows], dtype=float)
        valid = v[np.isfinite(v)]
        values.append(float(valid.mean()) if valid.size else np.nan)
    return values


def save_csv(path, header, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(rows)


def paper_rows(output, unit, averages, overall):
    dice, iou, hd, hd95 = overall
    scores = [a[0] for a in averages]
    header = ["Models", "Mean Dice (%)", f"HD95 ({unit})", *PAPER_NAMES]
    save_csv(output / "paper.csv", header + ["mIoU (%)", f"HD ({unit})"],
             [["Ours", dice, hd95, *scores, iou, hd]])

    def latex(values):
        cells = [f"{x:.2f}" if np.isfinite(x) else "--" for x in values]
        return r"\textbf{Ours} & " + " & ".join(cells) + r" \\"

    original = latex([dice, hd95, *scores])
    extended = latex([dice, iou, hd95, *scores])
    content = [
        f"% Dice and IoU in percent. HD95 in {unit}.",
        "% Models | Mean Dice | HD95 | " + " | ".join(PAPER_NAMES),
        original,
        "% Alternative for a table with mIoU between Mean Dice and HD95:",
        "% " + extended,
    ]
    (output / "ours.tex").write_text("\n".join(content) + "\n", encoding="ascii")
    print("\n论文表格行（原表列顺序）\n" + original)
    print("\n增加 mIoU 列后（Dice、mIoU、HD95、八个器官 Dice）\n" + extended)


def report(rows, output, unit, epoch):
    summary = []
    averages = []
    print(f"\n器官        Dice (%)   IoU (%)   HD ({unit})  HD95 ({unit})   重叠/距离有效数")
    for i, name in enumerate(ORGANS, 1):
        part = [r for r in rows if r.label == i]
        statuses = [r.status for r in part]
        counts = [statuses.count(s) for s in ("ok", "missed", "false_positive", "both_empty")]
        overlap_count = len(part) - counts[3]
        dice, iou, hd, hd95 = means(part)
        averages.append((dice, iou, hd, hd95))
        summary.append((name, hd, hd95, *counts, unit, epoch, dice, iou, overlap_count))
        print(f"{name:{6-len(name)}}   {dice:9.4f} {iou:10.4f} {hd:11.4f} {hd95:12.4f}"
              f"       {overlap_count}/{counts[0]}")
    # 先按病例求每个器官的均值，再对 8 个器官等权平均。整类缺失时保留 NaN。
    overall = np.mean(averages, axis=0)
    dice, iou, hd, hd95 = overall
    totals = np.sum([r[3:7] for r in summary], axis=0)
    summary.append(("8器官宏平均", hd, hd95, *totals, unit, epoch, dice, iou, len(rows)-totals[3]))
    print(f"8 器官宏平均 Dice = {dice:.4f}%，mIoU = {iou:.4f}%，"
          f"HD = {hd:.4f}，HD95 = {hd95:.4f} ({unit})")
    if totals[0] < len(rows):
        print(f"注意：空掩码不计入距离均值。漏检 {totals[1]}，误检 {totals[2]}，双方为空 {totals[3]}。")
    save_csv(output / "summary.csv",
             ["器官", "HD", "HD95", "距离有效数", "漏检数", "误检数", "双方为空数", "距离单位",
              "epoch", "Dice (%)", "IoU (%)", "重叠有效数"], summary)
    paper_rows(output, unit, averages, overall)


def main():
    parser = argparse.ArgumentParser(description="Synapse 逐病例三维 Dice、IoU、HD、HD95 及论文表格")
    parser.add_argument("--weights", type=Path, help="指定训练生成的 par0.pth")
    parser.add_argument("--data", type=Path, default=Path(r"D:\scy\test\data\Synapse"),
                        help="Synapse 根目录或 test_vol_h5 目录")
    parser.add_argument("--output", type=Path, help="输出目录，默认每次在 hd_results 下新建目录")
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--batch-size", type=int, default=1, help="单次推理的切片数")
    parser.add_argument("--spacing", type=float, nargs=3, metavar=("Z", "Y", "X"),
                        help="所有病例共用的真实体素间距，按 Z Y X 顺序，单位毫米")
    args = parser.parse_args()
    folder = args.data / "test_vol_h5" if (args.data / "test_vol_h5").is_dir() else args.data
    files = sorted(p for p in folder.glob("*") if p.suffix.lower() in {".h5", ".hdf5"} and p.is_file())
    if not files:
        parser.error(f"未找到 H5 测试病例 {folder}")
    if args.weights is None:
        root = PROJECT / "save_weights"
        candidates = sorted(root.glob("par0*/par0.pth"))
        if not candidates:
            candidates = sorted(root.glob("par10*/best_model.pth"))
        if len(candidates) != 1:
            parser.error("请使用 --weights 指定要评估的权重文件，避免混用不同实验。")
        args.weights = candidates[0]
    if not args.weights.is_file():
        parser.error(f"未找到模型 {args.weights}")
    spacing = np.array(args.spacing or (1, 1, 1), dtype=float)
    if not np.isfinite(spacing).all() or np.any(spacing <= 0) or args.batch_size < 1:
        parser.error("间距和 batch-size 必须为正数")
    unit = "mm" if args.spacing else "voxel"
    output = args.output or PROJECT / "hd_results" / datetime.now().strftime("%Y%m%d_%H%M%S")
    output.mkdir(parents=True, exist_ok=True)
    print(f"模型 {args.weights}\n数据 {folder}\n设备 {args.device}，单位 {unit}，ZYX 间距 {spacing}")
    model, epoch = load_model(args.weights, args.device)
    rows = []
    case_means = []
    for j, path in enumerate(files, 1):
        part = evaluate_case(path, model, args.device, args.batch_size, spacing)
        rows.extend(part)
        dice, iou, hd, hd95 = means(part)
        case_means.append((path.name, dice, iou, hd, hd95, unit, epoch,
                           sum(r.status != "both_empty" for r in part),
                           sum(r.status == "ok" for r in part)))
        print(f"[{j}/{len(files)}] {path.name}  Dice={dice:.4f}%  mIoU={iou:.4f}%  "
              f"HD={hd:.4f}  HD95={hd95:.4f}", flush=True)
    save_csv(output / "cases.csv",
             ["病例", "标签", "器官", "HD", "HD95", "状态", "距离单位", "epoch",
              "Dice (%)", "IoU (%)", "TP", "FP", "FN"],
             [(*r[:6], unit, epoch, *r[6:]) for r in rows])
    save_csv(output / "case_means.csv",
             ["病例", "Mean Dice (%)", "mIoU (%)", "HD", "HD95", "距离单位", "epoch",
              "重叠有效器官数", "距离有效器官数"], case_means)
    report(rows, output, unit, epoch)
    print(f"结果保存在 {output.resolve()}")


if __name__ == "__main__":
    main()
