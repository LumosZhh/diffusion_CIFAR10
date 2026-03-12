import os
import torch
import torch.nn.functional as F
from torch.optim import AdamW
from tqdm import tqdm

from config import Config
from dataset import get_cifar10_dataloader
from diffusion import Diffusion
from model import SimpleUNet
from utils import (
    ensure_dir,
    save_samples,
    save_checkpoint,
    save_config,
    append_log_csv,
    save_forward_diffusion_grid,
    save_schedule_plot,
    EMA
)


def train():
    cfg = Config()

    # 当前实验目录，例如 outputs/exp_cosine_beta
    exp_dir = os.path.join(cfg.save_dir, 
                           f"{cfg.attention}_{cfg.beta_schedule}_{cfg.objective}_{cfg.sampler}")
    ensure_dir(exp_dir)

    device = cfg.device
    print("device:", device)

    # 保存配置文件
    save_config(cfg, os.path.join(exp_dir, "config.txt"))

    # dataloader
    loader = get_cifar10_dataloader(
        batch_size=cfg.batch_size,
        num_workers=cfg.num_workers,
        image_size=cfg.image_size
    )

    # model
    model = SimpleUNet(
        in_channels=cfg.in_channels,
        base_channels=cfg.base_channels,
        time_dim=cfg.time_dim
    ).to(device)

    #EMA
    ema = EMA(model, decay=cfg.ema_decay) if cfg.use_ema else None

    # optimizer
    optimizer = AdamW(model.parameters(), lr=cfg.lr)

    # diffusion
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

    # 保存 schedule 曲线
    save_schedule_plot(diffusion, os.path.join(exp_dir, "schedule"))

    # 保存 forward diffusion 可视化
    first_batch, _ = next(iter(loader))
    first_batch = first_batch.to(device)

    save_forward_diffusion_grid(
        diffusion=diffusion,
        x0=first_batch,
        path=os.path.join(exp_dir, "forward_diffusion_vis.png"),
        timesteps=[0, 50, 100, 200, 400, 600, 800, 999]
    )

    global_step = 0

    for epoch in range(cfg.epochs):
        model.train()
        pbar = tqdm(loader, desc=f"Epoch {epoch+1}/{cfg.epochs}")
        epoch_loss = 0.0

        for x0, _ in pbar:
            x0 = x0.to(device)
            B = x0.shape[0]

            # 随机采样时间步
            t = diffusion.sample_timesteps(B)

            # 前向加噪
            xt, noise = diffusion.q_sample(x0, t)

            # 根据 objective 生成训练目标
            target = diffusion.get_training_target(x0, t, noise)

            # 模型输出
            pred = model(xt, t)


            # 通用 loss：无论 eps / x0 / v，都是 MSE(pred, target)
            loss = F.mse_loss(pred, target)


            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            # EMA 一定要放在 optimizer.step() 后面
            if cfg.use_ema:
                ema.update(model)


            epoch_loss += loss.item()
            global_step += 1

            pbar.set_postfix(loss=f"{loss.item():.4f}")

        avg_loss = epoch_loss / len(loader)
        print(f"Epoch {epoch+1}: avg_loss = {avg_loss:.6f}")

        # 记录训练日志
        append_log_csv(
            os.path.join(exp_dir, "train_log.csv"),
            {
                "epoch": epoch + 1,
                "avg_loss": avg_loss,
                "beta_schedule": cfg.beta_schedule,
                "objective": cfg.objective,
                "sampler": cfg.sampler,
                "ddim_eta": cfg.ddim_eta,
                "use_ema": cfg.use_ema,
                "lr": cfg.lr,
                "batch_size": cfg.batch_size,
                "base_channels": cfg.base_channels,
                "time_dim": cfg.time_dim,
            }
        )

        # 定期采样
        if (epoch + 1) % cfg.sample_every == 0:
            sample_model = ema.ema_model if cfg.use_ema else model
            samples = diffusion.sample(
                model=sample_model,
                n=16,
                image_size=cfg.image_size,
                channels=cfg.in_channels
            )
            save_path = os.path.join(exp_dir, f"samples_epoch_{epoch+1}.png")
            save_samples(samples, save_path, nrow=4)
            print(f"saved samples: {save_path}")

        # 定期保存 checkpoint
        if (epoch + 1) % cfg.save_every == 0:
            ckpt_path = os.path.join(exp_dir, f"ckpt_epoch_{epoch+1}.pt")
            if cfg.use_ema:
                save_checkpoint(model, ema.ema_model, optimizer, epoch + 1, ckpt_path)
            else:
                # 不用 EMA 时，ema_model 位置直接保存 model，保持接口一致
                save_checkpoint(model, model, optimizer, epoch + 1, ckpt_path)
            print(f"saved checkpoint: {ckpt_path}")


if __name__ == "__main__":
    train()