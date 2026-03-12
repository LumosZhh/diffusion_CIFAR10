from dataclasses import dataclass
import torch


from dataclasses import dataclass
import torch


@dataclass
class Config:
    # data
    image_size: int = 32
    in_channels: int = 3
    num_classes: int = 10

    # train
    batch_size: int = 128
    epochs: int = 50
    lr: float = 2e-4
    num_workers: int = 4  #训练时数据加载的并行进程数

    # diffusion
    T: int = 1000
    beta_start: float = 1e-4
    beta_end: float = 2e-2
    # linear beta 改成 cosine beta
    experiment_name: str = "exp_linear_beta"
    beta_schedule: str = "linear"   # "linear" or "cosine"
    log_every: int = 100
   

    # objective / sampler
    objective: str = "eps"           # "eps", "x0", "v"
    sampler: str = "ddpm"            # "ddpm", "ddim"
    ddim_eta: float = 0.0            # DDIM 随机性强度，0.0 表示 deterministic
    clip_x0: bool = True             # 对 x0_pred 做 clamp，x0/v prediction 时更稳


    # EMA
    use_ema: bool = True
    ema_decay: float = 0.999


    # model
    base_channels: int = 64  #输入 RGB 图像，先提成 64 维特征图，表示 UNet 基础通道宽度是 6
    time_dim: int = 256  #神经网络不能直接很好地理解 t 这个离散整数，所以通常会先把它变成一个向量，也就是 time embedding。表示时间步 t 会被编码成 256 维向量，再注入网络
    attention: str = 'self-attention'

    # misc
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    save_dir: str = "./outputs"
    sample_every: int = 1
    save_every: int = 5