"""Synapse par10: four gated encoder stages, four Wiener skips and a Haar bottleneck."""
import math

import torch
from torch import nn
import torch.nn.functional as F

from .unet import UNet


class LocalGlobalGate(nn.Module):
    """The 29-tap separable convolution sees the entire pooled 15x15 map at every site."""

    def __init__(self, channels, local_prior):
        super().__init__()
        c = channels
        self.local = nn.Conv2d(c, c, 3, padding=1, groups=c)
        self.global_context = nn.Sequential(
            nn.AdaptiveAvgPool2d(15),
            nn.Conv2d(c, c, (1, 29), padding=(0, 14), groups=c),
            nn.Conv2d(c, c, (29, 1), padding=(14, 0), groups=c),
        )
        self.gate = nn.Conv2d(c, 2 * c, 1, groups=c)
        # Paired logits per channel. The prior may adapt during training.
        nn.init.zeros_(self.gate.weight)
        with torch.no_grad():
            self.gate.bias[0::2].fill_(math.log(local_prior))
            self.gate.bias[1::2].fill_(math.log(1 - local_prior))

    def forward(self, x):
        b, c, h, w = x.shape
        weights = self.gate(x.mean((2, 3), keepdim=True)).view(b, c, 2, 1, 1)
        local_weight, global_weight = weights.softmax(2).to(x.dtype).unbind(2)
        local = self.local(x).tanh()
        context = F.interpolate(self.global_context(x), size=(h, w),
                                mode="bilinear", align_corners=False).tanh()
        return x * (1 + 0.5 * (local_weight * local + global_weight * context))


class WienerSkip(nn.Module):
    """Preserve low frequencies and learn how much high-frequency detail to restore."""

    def __init__(self, channels, cutoff=0.12):
        super().__init__()
        self.cutoff = cutoff  # cycles per pixel
        shape = (1, channels, 1, 1)
        self.log_k = nn.Parameter(torch.full(shape, math.log(0.25)))
        self.edge_mask = nn.Sequential(
            nn.Conv2d(2, 8, 3, padding=1), nn.SiLU(),
            nn.Conv2d(8, 1, 3, padding=1), nn.Sigmoid(),
        )
        self.mix = nn.Conv2d(2 * channels, channels, 1, groups=channels)
        nn.init.zeros_(self.mix.weight)
        nn.init.constant_(self.mix.bias, math.log(4.0))

    def split(self, x):
        # FP32 also supports non-power-of-two inputs under CUDA AMP.
        h, w = x.shape[-2:]
        with torch.cuda.amp.autocast(enabled=False):
            fy = torch.fft.fftfreq(h, device=x.device).view(h, 1)
            fx = torch.fft.rfftfreq(w, device=x.device)
            lp = torch.exp(-(fy.square() + fx.square()) / (2 * self.cutoff ** 2))
            spectrum = torch.fft.rfft2(x.float(), norm="ortho")
            detail = spectrum * (1 - lp)
            power = detail.abs().square()
            # k is a positive per-channel noise-to-signal ratio. The local
            # power scale keeps the gain invariant to overall feature amplitude.
            noise = self.log_k.float().clamp(-12, 12).exp() * power.mean((-2, -1), keepdim=True)
            gain = power / (power + noise + 1e-8)
            low = torch.fft.irfft2(spectrum * lp, s=(h, w), norm="ortho")
            clean = torch.fft.irfft2(detail * gain, s=(h, w), norm="ortho")
        return low.to(x.dtype), clean.to(x.dtype)

    def forward(self, x):
        low, clean = self.split(x)
        residual = x - low
        spatial = torch.cat((low.mean(1, True), residual.abs().mean(1, True)), dim=1)
        mask = self.edge_mask(spatial).to(x.dtype)
        detail = clean + mask * (residual - clean)
        stats = torch.stack((low.abs().mean((2, 3)), detail.abs().mean((2, 3))), dim=2)
        # Anchor the low-band gain at one so that a constant input is preserved.
        high_weight = self.mix(stats.flatten(1)[:, :, None, None]).sigmoid().to(x.dtype)
        return low + high_weight * detail


def haar_dwt(x):
    """Orthonormal 2D Haar, ordered LL, LH, HL, HH. Replicate a missing border."""
    h, w = x.shape[-2:]
    x = F.pad(x, (0, w % 2, 0, h % 2), mode="replicate")
    a, b = x[..., ::2, ::2], x[..., ::2, 1::2]
    c, d = x[..., 1::2, ::2], x[..., 1::2, 1::2]
    return ((a + b + c + d) * 0.5, (a - b + c - d) * 0.5,
            (a + b - c - d) * 0.5, (a - b - c + d) * 0.5)


def haar_idwt(ll, lh, hl, hh, size):
    a, b = ll + lh + hl + hh, ll - lh + hl - hh
    c, d = ll + lh - hl - hh, ll - lh - hl + hh
    packed = torch.stack((a, b, c, d), dim=2).flatten(1, 2)
    return F.pixel_shuffle(packed * 0.5, 2)[..., :size[0], :size[1]]


def channel_mlp(channels):
    hidden = max(8, channels // 8)
    return nn.Sequential(nn.Linear(channels, hidden), nn.SiLU(), nn.Linear(hidden, channels))


class DCTChannelAttention(nn.Module):
    """Spatial DCT-II projections per channel. No spatial mask on LL."""

    def __init__(self, channels):
        super().__init__()
        n = 8
        def basis(k):
            scale = math.sqrt((1 if k == 0 else 2) / n)
            return scale * torch.cos(math.pi * k * (torch.arange(n) + 0.5) / n)

        freq = [(0, 0), (0, 1), (1, 0), (1, 1), (2, 0), (0, 2), (1, 2), (2, 1)]
        self.register_buffer("basis", torch.stack([torch.outer(basis(u), basis(v)) for u, v in freq]))
        self.freq_logits = nn.Parameter(torch.zeros(channels, len(freq)))
        self.fc = channel_mlp(channels)

    def forward(self, x):
        with torch.cuda.amp.autocast(enabled=False):
            grid = F.adaptive_avg_pool2d(x.float(), (8, 8))
            coefficients = grid.flatten(2) @ self.basis.float().flatten(1).t()
            stats = (coefficients.abs() * self.freq_logits.float().softmax(-1)).sum(-1)
        gain = 2 * self.fc(stats).sigmoid()
        return x * gain[:, :, None, None].to(x.dtype)


class WindowFrequencyChannelAttention(nn.Module):
    """Compute separate Fourier channel gates for each direction and each window."""

    def __init__(self, channels, window=4):
        super().__init__()
        self.window = window
        self.fc = channel_mlp(channels)
        self.direction_bias = nn.Parameter(torch.zeros(1, 3, 1, 1, channels))

    def forward(self, lh, hl, hh):
        b, c, h, w = lh.shape
        s = self.window
        rows, cols = math.ceil(h / s), math.ceil(w / s)
        x = torch.stack((lh, hl, hh), dim=1)
        x = F.pad(x, (0, cols * s - w, 0, rows * s - h))
        windows = x.reshape(b, 3, c, rows, s, cols, s).permute(0, 1, 3, 5, 2, 4, 6)
        with torch.cuda.amp.autocast(enabled=False):
            spec = torch.fft.rfft2(windows.float().contiguous(), norm="ortho")
            stats = torch.log1p(spec.abs()).mean((-2, -1))
        weights = 2 * (self.fc(stats) + self.direction_bias).sigmoid()
        windows = windows * weights.to(x.dtype)[..., None, None]
        x = windows.permute(0, 1, 4, 2, 5, 3, 6).reshape(b, 3, c, rows * s, cols * s)
        return x[..., :h, :w].unbind(1)


class WaveletBottleneck(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.dct = DCTChannelAttention(channels)
        self.wfca = WindowFrequencyChannelAttention(channels)

    def forward(self, x):
        ll, lh, hl, hh = haar_dwt(x)
        high = self.wfca(lh, hl, hh)
        return haar_idwt(self.dct(ll), *high, size=x.shape[-2:])


class Par10UNet(UNet):
    """Keep the original backbone and state keys, including out_conv for the small head."""

    def __init__(self, num_classes=9, encoder=True, skip=True, bottleneck=True):
        super().__init__(in_channels=1, num_classes=num_classes)
        widths = (64, 128, 256, 512)
        priors = (0.8, 0.6, 0.4, 0.2)
        self.encoder_gates = nn.ModuleList(
            LocalGlobalGate(c, p) if encoder else nn.Identity() for c, p in zip(widths, priors)
        )
        self.wiener_skips = nn.ModuleList(WienerSkip(c) if skip else nn.Identity() for c in widths)
        self.freq_bottleneck = WaveletBottleneck(512) if bottleneck else nn.Identity()

    def forward(self, x):
        features = []
        stages = (self.in_conv, self.down1, self.down2, self.down3)
        for stage, gate in zip(stages, self.encoder_gates):
            x = gate(stage(x))
            features.append(x)
        x = self.freq_bottleneck(self.down4(x))
        for i, up in enumerate((self.up1, self.up2, self.up3, self.up4)):
            level = 3 - i
            x = up(x, self.wiener_skips[level](features[level]))
        return {"out": self.out_conv(x)}
