"""Quick integration checks. No checkpoint or dataset is modified."""
import argparse
import random
from pathlib import Path

import torch

from src.module.par10 import haar_dwt, haar_idwt, WienerSkip, WindowFrequencyChannelAttention
from train import DEFAULT_DATA, SynapseDataset, create_model, get_transform
from train_utils.train_and_eval import (build_small_organ_target, criterion, train_one_epoch,
                                       create_lr_scheduler, evaluate)


def nonzero(x):
    return x is not None and torch.isfinite(x).all().item() and x.abs().max().item() > 0


def check_cpu():
    for shape in [(2, 3, 15, 18), (1, 6, 16, 16)]:
        x = torch.randn(*shape)
        torch.testing.assert_close(haar_idwt(*haar_dwt(x), size=shape[-2:]), x)
    x = torch.ones(2, 4, 17, 21)
    torch.testing.assert_close(WienerSkip(4)(x), x, atol=1e-5, rtol=1e-5)
    wfca = WindowFrequencyChannelAttention(4)
    x = torch.randn(1, 4, 8, 8)
    y = x.clone()
    y[..., :4, :4] += 10
    before = wfca(x, x, x)
    after = wfca(y, x, x)
    torch.testing.assert_close(before[0][..., 4:, :], after[0][..., 4:, :])
    torch.testing.assert_close(before[0][..., :4, 4:], after[0][..., :4, 4:])
    torch.testing.assert_close(before[1], after[1])
    target = torch.tensor([0, 1, 2, 3, 4, 5, 6, 7, 8, 255])
    assert build_small_organ_target(target).tolist() == [0, 0, 1, 0, 0, 0, 2, 0, 0, 255]
    model = create_model().train()
    assert model.small_organ_ids == [2, 6]
    x = torch.randn(2, 1, 65, 79)
    target = torch.randint(0, 9, (2, 65, 79))
    raw = []
    handle = model.base_model.out_conv.register_forward_hook(lambda m, args, y: raw.append(y))
    out = model(x)
    handle.remove()
    main, small = out["out"], out["small_out"]
    assert main.shape == (2, 9, 65, 79) and small.shape == (2, 3, 65, 79)
    expected = raw[0].clone()
    expected[:, [2, 6]] += 0.5 * (small[:, 1:] - small[:, :1])
    torch.testing.assert_close(main, expected)
    loss, joint, expert = criterion(out, target, num_classes=9, ignore_index=255, return_parts=True)
    torch.testing.assert_close(loss, joint + expert)
    trunk = model.base_model.in_conv.double_conv[0].weight
    small_head = model.small_organ_head[-1].weight
    for term in (joint, expert):
        gradients = torch.autograd.grad(term, (trunk, small_head), retain_graph=True)
        assert all(nonzero(g) for g in gradients)
    loss.backward()
    bad = [name for name, p in model.named_parameters() if not nonzero(p.grad)]
    assert not bad, bad
    print(f"CPU PASS: main={joint.item():.6f} small={expert.item():.6f} total={loss.item():.6f}")
    print("Both losses reach the shared encoder and the small head. All gradients finite and nonzero.")


def check_real(root, device):
    data = SynapseDataset(root, True, get_transform(True))
    val = SynapseDataset(root, False, get_transform(False))
    indexes = [i for i, f in enumerate(data.files) if f.stem in ("case0005_slice055", "case0005_slice065")]
    if len(indexes) != 2:
        raise ValueError("需要原 Synapse 训练集中的 case0005_slice055 和 case0005_slice065")
    images, masks = next(iter(torch.utils.data.DataLoader(torch.utils.data.Subset(data, indexes), batch_size=2)))
    assert (masks == 2).any() and (masks == 6).any()
    model = create_model().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    scheduler = create_lr_scheduler(optimizer, 1, 110, warmup_epochs=10)
    scaler = torch.cuda.amp.GradScaler() if device == "cuda" else None
    tracked = [model.fusion_alpha, model.base_model.out_conv[0].weight,
               model.small_organ_head[-1].weight, model.base_model.in_conv.double_conv[0].weight,
               model.base_model.freq_bottleneck.dct.freq_logits,
               model.base_model.freq_bottleneck.wfca.direction_bias]
    tracked.extend(m.gate.weight for m in model.base_model.encoder_gates)
    tracked.extend(m.log_k for m in model.base_model.wiener_skips)
    initial = [p.detach().clone() for p in tracked]
    stats = {}
    print("Synapse", images.shape, device, "AMP", scaler is not None, flush=True)
    loss, _ = train_one_epoch(model, optimizer, [(images, masks)], device, 0, 9, scheduler,
                              scaler=scaler, branch_stats=stats)
    assert abs(loss - stats["main_loss"] - stats["small_loss"]) < 1e-5
    bad = [name for name, p in model.named_parameters() if not nonzero(p.grad)]
    assert not bad, bad
    for i, (p, old) in enumerate(zip(tracked, initial)):
        assert not torch.equal(p, old), f"Parameter group {i} did not update"
    print("Joint update PASS", stats, "alpha", model.fusion_alpha.item(), flush=True)
    sample, label = val[len(val) // 2]
    _, dice, acc = evaluate(model, [(sample[None], label[None])], device, 9)
    assert 0 <= dice <= 1 and 0 <= acc <= 1
    print("Validation path PASS. Single-batch scores are not performance estimates.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--real", action="store_true", help="用两张 Synapse 切片做一次更新，再验证一张")
    parser.add_argument("--data-path", type=Path, default=DEFAULT_DATA)
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.manual_seed(42)
    random.seed(42)
    check_cpu()
    if args.real:
        check_real(args.data_path, "cuda" if torch.cuda.is_available() else "cpu")
