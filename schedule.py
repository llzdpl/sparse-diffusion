from __future__ import annotations

from typing import Tuple

import torch


def make_beta_schedule(T: int, beta_start: float = 1e-4, beta_end: float = 0.02, schedule: str = "cosine") -> torch.Tensor:
	if schedule == "linear":
		betas = torch.linspace(beta_start, beta_end, T)
	elif schedule == "cosine":
		# from Nichol & Dhariwal 2021
		s = 0.008
		t = torch.arange(T + 1, dtype=torch.float64)
		f = torch.cos(((t / T) + s) / (1 + s) * torch.pi * 0.5) ** 2
		alphas_cumprod = (f / f[0]).clamp(min=1e-8)
		betas = 1 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
		betas = betas.to(torch.float32).clamp(1e-8, 0.999)
	else:
		raise ValueError(f"Unknown schedule: {schedule}")
	return betas


def q_sample(x0: torch.Tensor, t: torch.Tensor, alphas_cumprod: torch.Tensor, noise: torch.Tensor | None = None) -> Tuple[torch.Tensor, torch.Tensor]:
	"""
	Forward diffusion: x_t = sqrt(alpha_bar_t) x0 + sqrt(1 - alpha_bar_t) eps
	- x0: (N, C)
	- t: (N,) long timesteps
	- alphas_cumprod: (T,) precomputed
	"""
	if noise is None:
		noise = torch.randn_like(x0)
	alpha_bar_t = alphas_cumprod[t].unsqueeze(1)
	mean = alpha_bar_t.sqrt() * x0
	std = (1.0 - alpha_bar_t).sqrt()
	xt = mean + std * noise
	return xt, noise


def predict_start_from_eps(xt: torch.Tensor, t: torch.Tensor, eps: torch.Tensor, alphas_cumprod: torch.Tensor) -> torch.Tensor:
	alpha_bar_t = alphas_cumprod[t].unsqueeze(1)
	return (xt - (1.0 - alpha_bar_t).sqrt() * eps) / alpha_bar_t.sqrt()




