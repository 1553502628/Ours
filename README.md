# par10 双分支分割训练

## 在这台电脑上启动

解压到独立目录，双击 `start_train.cmd`。它会调用本机 `D:\conda\envs\unet\python.exe`。也可在 PyCharm 中选择该解释器，运行本目录的 `train.py`。无需改动桌面旧项目、复制原权重或移动数据。

默认优先读取项目下的 `data/Synapse`，否则使用 `D:\scy\test\data\Synapse`。训练与验证分别读取 `train_npz`、`val_npz` 中的单通道切片，输入数组为 image 和 label。独立病例测试读取 `test_vol_h5`，不参与训练选模。

首次训练默认新建 `save_weights/par0/`。若目录已存在，改用 `save_weights/par0_时间戳/`，避免覆盖旧实验。训练日志在 epochs.txt，参数在 config.txt，按验证集前景平均 Dice 保存 par0.pth。训练前请确认启动日志里的 encoder、skip、bottleneck 均为 True，小器官为 [2, 6]。

## 训练配置

- 保留原脚本的 AdamW、学习率 0.001、权重衰减 0.0001、10 轮预热、110 轮训练、混合精度和数据增强。为适配本机 8 GB 显存，默认 batch size 从 8 调到 2。若其他程序占用显存，可用 `python train.py -b 1`。
- 磁盘原划分中 case0039 同时在训练和验证目录。默认排除它在训练目录的 35 张切片，保留 1926 张训练切片和 250 张验证切片。只改变读取列表。用 `--original-split` 可复现磁盘原划分，但验证数据会存在病例交叉。
- 比较新旧结构时，应统一训练集划分、批量大小、训练轮数和评估脚本。旧权重只用于复测，默认训练从头开始。

## 双分支如何协同

主干输出 9 类。小器官头共享主分类卷积之前的全分辨率特征，输出其他、胆囊和胰腺三类。把小器官前景相对其背景的分数差乘以可学习的 fusion_alpha，再加回主分支的第 2 和第 6 通道。左右肾仍由主分支处理。

每支损失都按 0.5 × 加权 Focal CE + Focal Dice 计算。融合主损失与小器官独立损失按 1∶1 相加，一次反向传播更新主干、两个头和融合系数。保留原类别权重。验证和三维测试都使用融合后的 out。

日志中的 main_loss、small_loss 分别为两项损失。fusion_alpha 为实际使用的融合系数，初始值 0.5，限制在 0.1 到 2。updated 表示该轮成功执行优化器更新的批次比例。小器官输出缺失时，训练入口会报错。

## Test.md 对应的实现

核心代码位于 `src/module/par10.py`。

| 位置 | 实现 | 关闭参数 |
| --- | --- | --- |
| 4 层编码器 | 3×3 局部卷积与池化到 15×15 后的大核可分离卷积。局部权重依次初始化为 0.8、0.6、0.4、0.2，随后可学习 | --disable-encoder |
| 4 条跳跃连接 | 频谱低通分离，逐通道正值 k 调节高频 Wiener 降噪，空间掩码恢复边缘细节，通道门控融合。k 用噪声与信号功率比表示，低频增益固定为 1 | --disable-skip |
| 瓶颈 | 正交 Haar DWT 将 LL 交给二维 DCT 通道校准，LH、HL、HH 分方向做 4×4 独立窗口频域通道注意力，逆变换还原 | --disable-bottleneck |

## 常用命令

以下命令在已激活 unet 环境的项目目录执行。将 RUN 替换为实际训练生成的子目录名。

```powershell
python check_par10.py
python check_par10.py --real
python train.py
python train.py --disable-encoder --disable-skip --disable-bottleneck
python train.py --resume .\save_weights\RUN\par0.pth
python test.py --weights .\save_weights\RUN\par0.pth
```

第一条只做 CPU 自检。第二条额外使用指定的两张 case0005 切片进行一次临时参数更新，并用一张验证切片检查评估流程，不保存权重。第四条训练原结构的双分支基线。续训需使用与权重相同的模块开关，输出写入新目录。

三维测试请显式指定对应权重，结果写到独立的 hd_results 子目录。旧版双分支权重可通过 --weights 传入其完整路径。使用可信的本地模型文件。测试指标需要正式训练后重新计算，单步自检不能衡量性能。

## 本机自检记录

在原 unet 环境的 PyTorch 1.11.0 和 RTX 2070 上，以两张 512×512 的训练切片（case0005 第 055 和 065 张）做一次 AMP 联合更新。主损失 1.324142，小器官损失 1.059233，总损失 2.383375。融合系数从 0.5 更新至 0.500001。两支分类头、共享编码器、四层门控、四条跳跃连接的 k、DCT 和窗口注意力均通过参数更新检查。PyTorch 峰值分配约 3933 MiB。随后一张验证切片完成前向和指标流程。未保存此次随机初始化的模型。

CPU 自检覆盖两个损失对共享主干和小器官头的反向传播、类别映射、双分支融合、奇数尺寸、Haar 重建、常量输入保留和窗口隔离。训练脚本在 Windows 默认使用 0 个额外数据加载进程，内存充足时可指定 --workers 2。
