import math
import torch
import torch.nn as nn


class SinusoidalPosEmb(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, t):
        device = t.device
        half_dim = self.dim // 2
        emb_scale = math.log(10000) / (half_dim - 1)  #构造不同频率的尺度间隔
        emb = torch.exp(torch.arange(half_dim, device=device) * -emb_scale)  #生成一组指数衰减的频率系数。
        emb = t.float()[:, None] * emb[None, :]
        emb = torch.cat([torch.sin(emb), torch.cos(emb)], dim=-1)
        return emb


class ResidualBlock(nn.Module):
    def __init__(self, in_ch, out_ch, time_dim):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1)

        self.norm1 = nn.GroupNorm(8, out_ch)
        self.norm2 = nn.GroupNorm(8, out_ch)

        self.time_mlp = nn.Linear(time_dim, out_ch)
        self.act = nn.SiLU()

        self.shortcut = nn.Conv2d(in_ch, out_ch, kernel_size=1) if in_ch != out_ch else nn.Identity()

    def forward(self, x, t_emb):
        h = self.conv1(x)
        h = self.norm1(h)
        h = self.act(h)

        time_term = self.time_mlp(t_emb).unsqueeze(-1).unsqueeze(-1)
        h = h + time_term

        h = self.conv2(h)
        h = self.norm2(h)
        h = self.act(h)

        return h + self.shortcut(x)


class SelfAttention2d(nn.Module):
    def __init__(self, channels, num_heads=4):
        super().__init__()
        assert channels % num_heads == 0, "channels must be divisible by num_heads"

        self.norm = nn.GroupNorm(8, channels)
        self.attn = nn.MultiheadAttention(
            embed_dim=channels,
            num_heads=num_heads,
            batch_first=True
        )

        self.ff_norm = nn.LayerNorm(channels)
        self.ff = nn.Sequential(
            nn.Linear(channels, channels * 4),
            nn.GELU(),
            nn.Linear(channels * 4, channels)
        )

    def forward(self, x):
        """
        x: [B, C, H, W]
        """
        b, c, h, w = x.shape
        residual = x

        x = self.norm(x)
        x = x.view(b, c, h * w).transpose(1, 2)   # [B, HW, C]

        attn_out, _ = self.attn(x, x, x, need_weights=False)
        x = x + attn_out

        x = x + self.ff(self.ff_norm(x))

        x = x.transpose(1, 2).view(b, c, h, w)    # [B, C, H, W]
        return x + residual


class DownBlock(nn.Module):
    def __init__(self, in_ch, out_ch, time_dim, use_attn=False, num_heads=4):
        super().__init__()
        self.res = ResidualBlock(in_ch, out_ch, time_dim)
        self.attn = SelfAttention2d(out_ch, num_heads=num_heads) if use_attn else nn.Identity()
        self.down = nn.Conv2d(out_ch, out_ch, kernel_size=4, stride=2, padding=1)

    def forward(self, x, t_emb):
        x = self.res(x, t_emb)
        x = self.attn(x)
        skip = x
        x = self.down(x)
        return x, skip


class UpBlock(nn.Module):
    def __init__(self, in_ch, skip_ch, out_ch, time_dim, use_attn=False, num_heads=4):
        super().__init__()
        self.up = nn.ConvTranspose2d(in_ch, out_ch, kernel_size=4, stride=2, padding=1)
        self.res = ResidualBlock(out_ch + skip_ch, out_ch, time_dim)
        self.attn = SelfAttention2d(out_ch, num_heads=num_heads) if use_attn else nn.Identity()

    def forward(self, x, skip, t_emb):
        x = self.up(x)
        x = torch.cat([x, skip], dim=1)
        x = self.res(x, t_emb)
        x = self.attn(x)
        return x


class SimpleUNet(nn.Module):
    def __init__(self, in_channels=3, base_channels=64, time_dim=256, num_heads=4):
        super().__init__()

        self.time_mlp = nn.Sequential(
            SinusoidalPosEmb(time_dim),
            nn.Linear(time_dim, time_dim),
            nn.SiLU(),
            nn.Linear(time_dim, time_dim),
        )

        self.init_conv = nn.Conv2d(in_channels, base_channels, kernel_size=3, padding=1)

        self.down1 = DownBlock(base_channels, base_channels, time_dim, use_attn=False, num_heads=num_heads)               # 32 -> 16
        self.down2 = DownBlock(base_channels, base_channels * 2, time_dim, use_attn=True, num_heads=num_heads)           # 16 -> 8 encoder下采样 空间分辨率越小，通道数需要越多

        self.mid1 = ResidualBlock(base_channels * 2, base_channels * 4, time_dim)
        self.mid_attn = SelfAttention2d(base_channels * 4, num_heads=num_heads)  #bottleneck 分辨率最低、最适合做全局建模
        self.mid2 = ResidualBlock(base_channels * 4, base_channels * 4, time_dim)

        self.up2 = UpBlock(base_channels * 4, base_channels * 2, base_channels * 2, time_dim, use_attn=True, num_heads=num_heads)
        self.up1 = UpBlock(base_channels * 2, base_channels, base_channels, time_dim, use_attn=False, num_heads=num_heads)

        self.out_norm = nn.GroupNorm(8, base_channels)
        self.out_act = nn.SiLU()
        self.out_conv = nn.Conv2d(base_channels, in_channels, kernel_size=3, padding=1)

    def forward(self, x, t):
        t_emb = self.time_mlp(t)

        x = self.init_conv(x)

        x, skip1 = self.down1(x, t_emb)  #跳跃连接
        x, skip2 = self.down2(x, t_emb)

        x = self.mid1(x, t_emb)
        x = self.mid_attn(x)
        x = self.mid2(x, t_emb)

        x = self.up2(x, skip2, t_emb)
        x = self.up1(x, skip1, t_emb)

        x = self.out_norm(x)
        x = self.out_act(x)
        x = self.out_conv(x)
        return x