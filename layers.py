from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


class FiLM(nn.Module):
	"""
	Feature-wise Linear Modulation from a timestep embedding.
	"""
	def __init__(self, hidden_dim: int, cond_dim: int):
		super().__init__()
		self.net = nn.Sequential(
			nn.SiLU(),
			nn.Linear(cond_dim, 2 * hidden_dim),
		)

	def forward(self, x: torch.Tensor, t_emb: torch.Tensor) -> torch.Tensor:
		# x: (N, C), t_emb: (N, cond_dim)
		gamma_beta = self.net(t_emb)
		gamma, beta = gamma_beta.chunk(2, dim=-1)
		return x * (1 + gamma) + beta


class GraphConv(nn.Module):
	"""
	Simple graph convolution using sparse adjacency: H' = A_norm @ H @ W
	Optionally applies FiLM conditioning.
	"""
	def __init__(self, in_dim: int, out_dim: int, use_bias: bool = True, use_film: bool = False, cond_dim: int = 0):
		super().__init__()
		self.lin = nn.Linear(in_dim, out_dim, bias=use_bias)
		self.use_film = use_film
		self.film = FiLM(out_dim, cond_dim) if use_film else None
		self.norm = nn.LayerNorm(out_dim)

	def forward(
		self,
		adj: torch.Tensor,
		h: torch.Tensor,
		t_emb: Optional[torch.Tensor] = None,
	) -> torch.Tensor:
		# adj: (N,N) sparse, h: (N,Cin)
		h_lin = self.lin(h)
		# Normalize adjacency by degrees: D^{-1} A
		with torch.no_grad():
			d = torch.sparse.sum(adj, dim=1).to_dense().clamp(min=1.0)
			inv_d = 1.0 / d
			inv_d_col = inv_d[adj.indices()[0]]
			values = adj.values() * inv_d_col
			adj_norm = torch.sparse_coo_tensor(adj.indices(), values, adj.shape)

		h_agg = torch.sparse.mm(adj_norm, h_lin)
		h_out = self.norm(h_agg)
		if self.film is not None and t_emb is not None:
			h_out = self.film(h_out, t_emb)
		return F.silu(h_out)




