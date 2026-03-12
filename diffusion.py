import math
import torch



def linear_beta_schedule(T, beta_start, beta_end, device):
    return torch.linspace(beta_start, beta_end, T, device=device)


def cosine_beta_schedule(T, s=0.008, device="cuda"):
    """
    Cosine schedule from Improved DDPM.
    Returns betas of shape (T,)
    """
    steps = T + 1
    x = torch.linspace(0, T, steps, device=device)
    alpha_bar = torch.cos(((x / T) + s) / (1 + s) * math.pi * 0.5) ** 2
    alpha_bar = alpha_bar / alpha_bar[0]

    betas = 1 - (alpha_bar[1:] / alpha_bar[:-1])
    betas = torch.clamp(betas, min=1e-8, max=0.999)
    return betas



class Diffusion:
    def __init__(self, T=1000, 
                 beta_start=1e-4, 
                 beta_end=2e-2, 
                 beta_schedule="linear",
                 objective="eps", 
                 sampler="ddpm",
                 ddim_eta=0.0,
                 clip_x0=True,
                 device="cuda"):
        self.T = T
        self.device = device
        self.objective = objective
        self.sampler = sampler
        self.ddim_eta = ddim_eta
        self.clip_x0 = clip_x0

        if beta_schedule == "linear":
            self.betas = linear_beta_schedule(T, beta_start, beta_end, device)  # 从 beta_start 到 beta_end，均匀生成一个长度为 T 的序列
        elif beta_schedule == "cosine":
            self.betas = cosine_beta_schedule(T, device=device)
        else:
            raise ValueError(f"Unknown beta_schedule: {beta_schedule}")

        self.alphas = 1.0 - self.betas
        self.alpha_bars = torch.cumprod(self.alphas, dim=0)

        self.sqrt_alpha_bars = torch.sqrt(self.alpha_bars)
        self.sqrt_one_minus_alpha_bars = torch.sqrt(1.0 - self.alpha_bars)

        self.sqrt_recip_alphas = torch.sqrt(1.0 / self.alphas)

        alpha_bars_prev = torch.cat([
            torch.tensor([1.0], device=device),
            self.alpha_bars[:-1]
        ], dim=0)  #构造 𝛼ˉ𝑡−1序列
        self.alpha_bars_prev = alpha_bars_prev

        self.posterior_variance = (
            self.betas * (1.0 - alpha_bars_prev) / (1.0 - self.alpha_bars)
        )  #反向每一步还要加多少随机性噪声

    def sample_timesteps(self, batch_size):
        return torch.randint(0, self.T, (batch_size,), device=self.device).long()

    def q_sample(self, x0, t, noise=None):
        """
        x_t = sqrt(alpha_bar_t) * x0 + sqrt(1-alpha_bar_t) * noise
        x0: (B,C,H,W)
        t:  (B,)
        """
        if noise is None:
            noise = torch.randn_like(x0)

        sqrt_alpha_bar_t = self.sqrt_alpha_bars[t].view(-1, 1, 1, 1)
        sqrt_one_minus_alpha_bar_t = self.sqrt_one_minus_alpha_bars[t].view(-1, 1, 1, 1)

        xt = sqrt_alpha_bar_t * x0 + sqrt_one_minus_alpha_bar_t * noise
        return xt, noise
    

    def get_training_target(self, x0, t, noise):
        """
        根据 objective 返回训练目标:
        - eps: 目标是 noise
        - x0 : 目标是 x0
        - v  : 目标是 v
        """
        sqrt_alpha_bar_t = self.sqrt_alpha_bars[t].view(-1, 1, 1, 1)
        sqrt_one_minus_alpha_bar_t = self.sqrt_one_minus_alpha_bars[t].view(-1, 1, 1, 1)

        if self.objective == "eps":
            return noise
        elif self.objective == "x0":
            return x0
        elif self.objective == "v":
            v = sqrt_alpha_bar_t * noise - sqrt_one_minus_alpha_bar_t * x0
            return v
        else:
            raise ValueError(f"Unknown objective: {self.objective}")

    def predict_x0_from_eps(self, xt, t, eps):
        sqrt_alpha_bar_t = self.sqrt_alpha_bars[t].view(-1, 1, 1, 1)
        sqrt_one_minus_alpha_bar_t = self.sqrt_one_minus_alpha_bars[t].view(-1, 1, 1, 1)

        x0 = (xt - sqrt_one_minus_alpha_bar_t * eps) / sqrt_alpha_bar_t
        return x0

    def predict_eps_from_x0(self, xt, t, x0):
        sqrt_alpha_bar_t = self.sqrt_alpha_bars[t].view(-1, 1, 1, 1)
        sqrt_one_minus_alpha_bar_t = self.sqrt_one_minus_alpha_bars[t].view(-1, 1, 1, 1)

        eps = (xt - sqrt_alpha_bar_t * x0) / sqrt_one_minus_alpha_bar_t
        return eps

    def predict_x0_from_v(self, xt, t, v):
        sqrt_alpha_bar_t = self.sqrt_alpha_bars[t].view(-1, 1, 1, 1)
        sqrt_one_minus_alpha_bar_t = self.sqrt_one_minus_alpha_bars[t].view(-1, 1, 1, 1)

        x0 = sqrt_alpha_bar_t * xt - sqrt_one_minus_alpha_bar_t * v
        return x0

    def predict_eps_from_v(self, xt, t, v):
        sqrt_alpha_bar_t = self.sqrt_alpha_bars[t].view(-1, 1, 1, 1)
        sqrt_one_minus_alpha_bar_t = self.sqrt_one_minus_alpha_bars[t].view(-1, 1, 1, 1)

        eps = sqrt_one_minus_alpha_bar_t * xt + sqrt_alpha_bar_t * v
        return eps

    def model_output_to_eps_x0(self, model_output, xt, t):
        """
        统一把模型输出转换成:
        - eps_pred
        - x0_pred

        这样后面的 DDPM / DDIM 采样都能共用。
        """
        if self.objective == "eps":
            eps_pred = model_output
            x0_pred = self.predict_x0_from_eps(xt, t, eps_pred)

        elif self.objective == "x0":
            x0_pred = model_output
            if self.clip_x0:
                x0_pred = torch.clamp(x0_pred, -1.0, 1.0)
            eps_pred = self.predict_eps_from_x0(xt, t, x0_pred)

        elif self.objective == "v":
            v_pred = model_output
            x0_pred = self.predict_x0_from_v(xt, t, v_pred)
            if self.clip_x0:
                x0_pred = torch.clamp(x0_pred, -1.0, 1.0)
            eps_pred = self.predict_eps_from_x0(xt, t, x0_pred)

        else:
            raise ValueError(f"Unknown objective: {self.objective}")

        if self.clip_x0 and self.objective == "eps":
            x0_pred = torch.clamp(x0_pred, -1.0, 1.0)

        return eps_pred, x0_pred

    @torch.no_grad()
    def p_sample_ddpm(self, model, xt, t):
        """
        DDPM one reverse step: x_t -> x_{t-1}
        """
        betas_t = self.betas[t].view(-1, 1, 1, 1)
        sqrt_one_minus_alpha_bar_t = self.sqrt_one_minus_alpha_bars[t].view(-1, 1, 1, 1)
        sqrt_recip_alpha_t = self.sqrt_recip_alphas[t].view(-1, 1, 1, 1)

        model_output = model(xt, t)
        eps_pred, _ = self.model_output_to_eps_x0(model_output, xt, t)

        mean = sqrt_recip_alpha_t * (
            xt - betas_t / sqrt_one_minus_alpha_bar_t * eps_pred
        )

        posterior_var_t = self.posterior_variance[t].view(-1, 1, 1, 1)

        noise = torch.randn_like(xt)
        nonzero_mask = (t != 0).float().view(-1, 1, 1, 1)  #当 𝑡=0 时，不能再加噪声

        x_prev = mean + nonzero_mask * torch.sqrt(posterior_var_t) * noise
        return x_prev

    @torch.no_grad()
    def p_sample_ddim(self, model, xt, t):
        """
        DDIM one reverse step: x_t -> x_{t-1}
        eta = 0 -> deterministic DDIM
        """
        model_output = model(xt, t)
        eps_pred, x0_pred = self.model_output_to_eps_x0(model_output, xt, t)

        alpha_bar_t = self.alpha_bars[t].view(-1, 1, 1, 1)
        alpha_bar_prev = self.alpha_bars_prev[t].view(-1, 1, 1, 1)

        sigma_t = self.ddim_eta * torch.sqrt(
            (1 - alpha_bar_prev) / (1 - alpha_bar_t) * (1 - alpha_bar_t / alpha_bar_prev)
        )

        noise = torch.randn_like(xt)

        # DDIM direction term
        dir_xt = torch.sqrt(torch.clamp(1 - alpha_bar_prev - sigma_t ** 2, min=0.0)) * eps_pred

        x_prev = torch.sqrt(alpha_bar_prev) * x0_pred + dir_xt

        nonzero_mask = (t != 0).float().view(-1, 1, 1, 1)
        x_prev = x_prev + nonzero_mask * sigma_t * noise
        return x_prev

    @torch.no_grad()
    def p_sample(self, model, xt, t):
        if self.sampler == "ddpm":
            return self.p_sample_ddpm(model, xt, t)
        elif self.sampler == "ddim":
            return self.p_sample_ddim(model, xt, t)
        else:
            raise ValueError(f"Unknown sampler: {self.sampler}")

    @torch.no_grad()
    def sample(self, model, n, image_size=32, channels=3):
        model.eval()
        x = torch.randn(n, channels, image_size, image_size, device=self.device)

        for time_step in reversed(range(self.T)):
            t = torch.full((n,), time_step, device=self.device, dtype=torch.long)
            x = self.p_sample(model, x, t)


        return x