import os
import torch

from config import Config
from diffusion import Diffusion
from model import SimpleUNet
from utils import save_samples, ensure_dir

def main():
    cfg = Config()
    exp_dir = os.path.join(cfg.save_dir, 
                           f"{cfg.attention}_{cfg.beta_schedule}_{cfg.objective}_{cfg.sampler}"
    )
    ensure_dir(exp_dir)

    device = cfg.device

    model = SimpleUNet(
        in_channels=cfg.in_channels,
        base_channels=cfg.base_channels,
        time_dim=cfg.time_dim
    ).to(device)
    

    ckpt_path = os.path.join(exp_dir, "ckpt_epoch_50.pt")
    ckpt = torch.load(ckpt_path, map_location=device)
    # 采样时优先使用 EMA 权重
    if cfg.use_ema and "ema_model" in ckpt:
        model.load_state_dict(ckpt["ema_model"])
        print("Loaded EMA model weights for sampling.")
    else:
        model.load_state_dict(ckpt["model"])
        print("Loaded raw model weights for sampling.")

    model.eval()


    diffusion = Diffusion(
        T=cfg.T,
        beta_start=cfg.beta_start,
        beta_end=cfg.beta_end,
        beta_schedule=cfg.beta_schedule,
        objective=cfg.objective,
        sampler=cfg.sampler,
        ddim_eta=cfg.ddim_eta,
        clip_x0=cfg.clip_x0,
        device=device
    )


    samples = diffusion.sample(
        model=model,
        n=16,
        image_size=cfg.image_size,
        channels=cfg.in_channels
    )

    save_path = os.path.join(exp_dir, "generated.png")
    save_samples(samples, save_path, nrow=4)
    print(f"saved generated samples to: {save_path}")


if __name__ == "__main__":
    main()