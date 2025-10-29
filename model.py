from __future__ import annotations

from typing import Tuple

import torch
import torch.nn as nn

from .layers import GraphConv


def timestep_embedding(t: torch.Tensor, dim: int) -> torch.Tensor:
    # sinusoidal embedding like transformer
    half = dim // 2
    device = t.device
    freqs = torch.exp(-torch.arange(half, device=device, dtype=torch.float32) * (torch.log(torch.tensor(10000.0)) / (half - 1)))
    arg = t.float().unsqueeze(1) * freqs.unsqueeze(0)
    emb = torch.cat([torch.sin(arg), torch.cos(arg)], dim=-1)
    if dim % 2 == 1:
        emb = torch.pad(emb, (0, 1))
    return emb


class SparseEpsModel(nn.Module):
	"""
	Epsilon-prediction network over sparse voxel graphs.
	Input: features (N, C_in), adjacency (N,N) sparse, timesteps (N,)
	"""
	def __init__(self, in_dim: int, hidden_dim: int, cond_dim: int, num_layers: int = 4):
		super().__init__()
		layers = []
		layers.append(GraphConv(in_dim, hidden_dim, use_film=True, cond_dim=cond_dim))
		for _ in range(num_layers - 2):
			layers.append(GraphConv(hidden_dim, hidden_dim, use_film=True, cond_dim=cond_dim))
		layers.append(GraphConv(hidden_dim, in_dim, use_film=False))
		self.net = nn.ModuleList(layers)
		self.cond_dim = cond_dim

	def forward(self, adj: torch.Tensor, feats: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
		# t embedding per node
		t_emb = timestep_embedding(t, self.cond_dim)
		h = feats
		for i, layer in enumerate(self.net):
			if isinstance(layer, GraphConv) and layer.film is not None:
				h = layer(adj, h, t_emb)
			else:
				h = layer(adj, h)
		return h




