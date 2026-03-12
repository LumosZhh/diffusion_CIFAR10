import os
import csv
import torch
import copy
from torchvision.utils import save_image
import matplotlib.pyplot as plt

def ensure_dir(path):
    os.makedirs(path, exist_ok=True)


def denormalize_to_01(x):
    return (x.clamp(-1, 1) + 1.0) / 2.0


def save_samples(x, path, nrow=4):
    x = denormalize_to_01(x)
    save_image(x, path, nrow=nrow)

def save_checkpoint(model,  ema_model, optimizer, epoch, path):
    torch.save({
        "epoch": epoch,
        "model": model.state_dict(),
        "ema_model": ema_model.state_dict(),
        "optimizer": optimizer.state_dict(),
    }, path)
    

def save_config(cfg, path):
    with open(path, "w", encoding="utf-8") as f:
        for k, v in cfg.__dict__.items():
            f.write(f"{k}: {v}\n")

def append_log_csv(path, row_dict):
    file_exists = os.path.exists(path)
    with open(path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=row_dict.keys())
        if not file_exists:
            writer.writeheader()
        writer.writerow(row_dict)

def save_forward_diffusion_grid(diffusion, x0, path, timesteps):
    """
    x0: shape [1, C, H, W]
    timesteps: list[int]
    """
    images = []
    x0 = x0[:1]
    for t_value in timesteps:
        t = torch.tensor([t_value], device=x0.device, dtype=torch.long)
        xt, _ = diffusion.q_sample(x0, t)
        images.append((xt.clamp(-1, 1) + 1) / 2.0)

    grid = torch.cat(images, dim=0)
    save_image(grid, path, nrow=len(timesteps))


def save_schedule_plot(diffusion, path_prefix):
    betas = diffusion.betas.detach().cpu().numpy()
    alpha_bars = diffusion.alpha_bars.detach().cpu().numpy()

    plt.figure()
    plt.plot(betas)
    plt.xlabel("t")
    plt.ylabel("beta_t")
    plt.title("Beta Schedule")
    plt.tight_layout()
    plt.savefig(path_prefix + "_betas.png", dpi=150)
    plt.close()

    plt.figure()
    plt.plot(alpha_bars)
    plt.xlabel("t")
    plt.ylabel("alpha_bar_t")
    plt.title("Alpha Bar Curve")
    plt.tight_layout()
    plt.savefig(path_prefix + "_alpha_bars.png", dpi=150)
    plt.close()


class EMA:
    def __init__(self, model, decay=0.999):
        self.decay = decay
        self.ema_model = copy.deepcopy(model).eval()
        for p in self.ema_model.parameters():
            p.requires_grad = False

    @torch.no_grad()
    def update(self, model):
        ema_state = self.ema_model.state_dict()
        model_state = model.state_dict()

        for k, v in ema_state.items():
            if not v.dtype.is_floating_point:
                v.copy_(model_state[k])
            else:
                v.mul_(self.decay).add_(model_state[k], alpha=1 - self.decay)