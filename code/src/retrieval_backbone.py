"""AtmosBench implementation of the AdaIR-derived retrieval architecture.

The state-dict names and initialization order are part of the released model
format. See code/THIRD_PARTY.md for architecture credit and the MIT notice.
"""
from collections import OrderedDict

import torch
from torch import nn
from torch.nn import functional as F


def _conv(inputs, outputs, size=1, *, groups=1):
    return nn.Conv2d(inputs, outputs, size, padding=size // 2, groups=groups, bias=False)


def _depthwise(channels):
    return _conv(channels, channels, 3, groups=channels)


class ChannelNorm(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.body = nn.LayerNorm(width)

    def forward(self, features):
        # Match the two separate reductions used to train the released weights.
        pixels = features.flatten(2).transpose(1, 2)
        centered = pixels - pixels.mean(dim=2, keepdim=True)
        variance = pixels.var(dim=2, correction=0, keepdim=True)
        scaled = centered / (variance + self.body.eps).sqrt()
        affine = scaled * self.body.weight + self.body.bias
        return affine.transpose(1, 2).reshape_as(features)


class ChannelAttention(nn.Module):
    """Mix channels within each head using normalized spatial profiles."""

    def __init__(self, width, heads, *, cross=False):
        super().__init__()
        self.temperature = nn.Parameter(torch.ones(heads, 1, 1))
        if cross:
            self.q = _conv(width, width)
            self.q_dwconv = _depthwise(width)
            self.kv = _conv(width, 2 * width)
            self.kv_dwconv = _depthwise(2 * width)
        else:
            self.qkv = _conv(width, 3 * width)
            self.qkv_dwconv = _depthwise(3 * width)
        self.project_out = _conv(width, width)

    def forward(self, features, context=None):
        if context is None:
            projections = self.qkv_dwconv(self.qkv(features)).chunk(3, 1)
        else:
            query = self.q_dwconv(self.q(features))
            projections = (query, *self.kv_dwconv(self.kv(context)).chunk(2, 1))
        batch, _, height, width = features.shape
        shape = (batch, self.temperature.size(0), -1, height * width)
        query, key, value = (p.reshape(shape) for p in projections)
        similarity = F.normalize(query, dim=3) @ F.normalize(key, dim=3).transpose(2, 3)
        weights = (similarity * self.temperature).softmax(dim=3)
        return self.project_out((weights @ value).reshape_as(features))


class RetrievalBlock(nn.Module):
    def __init__(self, width, heads):
        super().__init__()
        self.norm1 = ChannelNorm(width)
        self.attn = ChannelAttention(width, heads)
        self.norm2 = ChannelNorm(width)
        hidden = int(2.66 * width)
        self.ffn = nn.ModuleDict({
            "project_in": _conv(width, hidden * 2),
            "dwconv": _depthwise(hidden * 2),
            "project_out": _conv(hidden, width),
        })

    def forward(self, features):
        residual = features + self.attn(self.norm1(features))
        expanded = self.ffn.project_in(self.norm2(residual))
        gate, values = self.ffn.dwconv(expanded).chunk(2, 1)
        return residual + self.ffn.project_out(F.gelu(gate) * values)


class SpectralConditioning(nn.Module):
    """Fuse two frequency bands from the lidar input into a decoder stage."""

    def __init__(self, width):
        super().__init__()
        # The archived state includes the inactive conv and score_gen parameters.
        self.conv = _conv(3, width, 3)
        self.conv1 = _conv(3, width, 3)
        self.score_gen = nn.Conv2d(2, 2, 7, padding=3)
        self.para1 = nn.Parameter(torch.zeros(width, 1, 1))
        self.para2 = nn.Parameter(torch.ones(width, 1, 1))
        for role in ("l", "h", "agg"):
            self.add_module(f"channel_cross_{role}", ChannelAttention(width, 4, cross=True))
        spatial_gate = _conv(2, 1, 7)
        channel_gate = nn.Sequential(_conv(width, width // 16), nn.ReLU(), _conv(width // 16, width))
        self.frequency_refine = nn.ModuleDict({
            "SpatialGate": nn.ModuleDict({"spatial": spatial_gate}),
            "ChannelGate": nn.ModuleDict({"mlp": channel_gate}),
            "proj": nn.Conv2d(width, width, 1),
        })
        self.rate_conv = nn.Sequential(_conv(width, width // 8), nn.GELU(), _conv(width // 8, 2))

    def split_bands(self, signal):
        height, width = signal.shape[-2:]
        rate = self.rate_conv(F.adaptive_avg_pool2d(signal, 1)).sigmoid()
        # Half-open cutoffs and integer truncation also apply to narrow tiles.
        radius_y = (rate[:, :1] * (height // 128)).int()
        radius_x = (rate[:, 1:] * (width // 128)).int()
        rows = torch.arange(height, device=signal.device).view(-1, 1) - height // 2
        cols = torch.arange(width, device=signal.device) - width // 2
        low = (rows >= -radius_y) & (rows < radius_y) & (cols >= -radius_x) & (cols < radius_x)
        mask = torch.fft.ifftshift(low.float(), dim=(-2, -1))
        spectrum = torch.fft.fft2(signal, norm="forward")
        return (torch.fft.ifft2(spectrum * band, norm="forward").abs() for band in (1 - mask, mask))

    def forward(self, conditioning, features):
        signal = F.interpolate(conditioning, size=features.shape[-2:], mode="bilinear", align_corners=False)
        high, low = self.split_bands(self.conv1(signal))
        # The published parameter keys use "l" for the high-band query and vice versa.
        high = self.channel_cross_l(high, features)
        low = self.channel_cross_h(low, features)
        gates = self.frequency_refine
        summary = torch.cat([high.max(1, keepdim=True).values, high.mean(1, keepdim=True)], dim=1)
        spatial = gates.SpatialGate.spatial(summary).sigmoid()
        mlp = gates.ChannelGate.mlp
        channels = (mlp(F.adaptive_avg_pool2d(low, 1)) + mlp(F.adaptive_max_pool2d(low, 1))).sigmoid()
        fused = gates.proj(low * spatial + high * channels)
        update = self.channel_cross_agg(features, fused)
        return update * self.para1 + features * self.para2


def _stage(width, heads, depth):
    return nn.Sequential(*(RetrievalBlock(width, heads) for _ in range(depth)))


def _resize(width, *, down):
    projection = _conv(width, width // 2 if down else width * 2, 3)
    shuffle = nn.PixelUnshuffle(2) if down else nn.PixelShuffle(2)
    return nn.Sequential(OrderedDict(body=nn.Sequential(projection, shuffle)))


class RetrievalBackbone(nn.Module):
    """Map six or seven ATB conditioning channels to normalized log backscatter."""

    def __init__(self, in_channels):
        super().__init__()
        self.in_channels = in_channels
        net = self.backbone = nn.ModuleDict()
        net.patch_embed = nn.Sequential(OrderedDict(proj=_conv(in_channels, 48, 3)))
        for level, width in enumerate((384, 192, 96), 1):
            net[f"fre{level}"] = SpectralConditioning(width)

        for level, (width, heads, depth) in enumerate(((48, 1, 4), (96, 2, 6), (192, 4, 6)), 1):
            net[f"encoder_level{level}"] = _stage(width, heads, depth)
            net[f"down{level}_{level + 1}"] = _resize(width, down=True)
        net.latent = _stage(384, 8, 8)
        for level, width in ((3, 192), (2, 96)):
            net[f"up{level + 1}_{level}"] = _resize(2 * width, down=False)
            net[f"reduce_chan_level{level}"] = _conv(2 * width, width)
            net[f"decoder_level{level}"] = _stage(width, width // 48, 6)
        net.up2_1 = _resize(96, down=False)
        net.decoder_level1 = _stage(96, 1, 4)
        net.refinement = _stage(96, 1, 4)
        net.output = _conv(96, in_channels, 3)

        # The original runs initialized the lidar projections after the decoder.
        for block in (net.fre1, net.fre2, net.fre3):
            width = block.conv1.out_channels
            block.conv = _conv(in_channels, width, 3)
            block.conv1 = _conv(in_channels, width, 3)

    def forward(self, conditioning):
        if conditioning.ndim != 4 or conditioning.size(1) != self.in_channels:
            raise ValueError(f"Expected NCHW conditioning with {self.in_channels} channels")
        if any(size % 8 for size in conditioning.shape[-2:]):
            raise ValueError("Curtain dimensions must be multiples of eight")
        net = self.backbone
        features = net.patch_embed(conditioning)
        skips = []
        for level in (1, 2, 3):
            skip = net[f"encoder_level{level}"](features)
            skips.append(skip)
            features = net[f"down{level}_{level + 1}"](skip)
        features = net.latent(features)
        for level in (3, 2, 1):
            features = net[f"fre{4 - level}"](conditioning, features)
            up = net[f"up{level + 1}_{level}"](features)
            joined = torch.cat((up, skips.pop()), dim=1)
            if level > 1:
                joined = net[f"reduce_chan_level{level}"](joined)
            features = net[f"decoder_level{level}"](joined)
        residual = net.output(net.refinement(features))
        return {"mean_norm": (residual[:, :1] + conditioning[:, :1]).sigmoid()}
