from __future__ import annotations

import argparse
from typing import Tuple

import torch
import torch.nn as nn
import torch.optim as optim

from sparse_diffusion.graph import build_radius_graph
from sparse_diffusion.model import SparseEpsModel
from sparse_diffusion.schedule import make_beta_schedule, q_sample


def make_synthetic_sparse_batch(batch_size: int, points_per_sample: int, grid: Tuple[int, int, int], device: torch.device):
	# Random sparse voxels with coordinates and simple features
	B = batch_size
	X, Y, Z = grid
	coords_bxyz = []
	feats = []
	for b in range(B):
		xyz = torch.stack([
			torch.randint(0, X, (points_per_sample,)),
			torch.randint(0, Y, (points_per_sample,)),
			torch.randint(0, Z, (points_per_sample,)),
		], dim=1)
		bcol = torch.full((points_per_sample, 1), b, dtype=torch.long)
		coords = torch.cat([bcol, xyz.long()], dim=1)
		coords_bxyz.append(coords)
		# features are simple normalized coords
		feat = xyz.float() / torch.tensor([X, Y, Z], dtype=torch.float32)
		feats.append(feat)
	coords_bxyz = torch.cat(coords_bxyz, dim=0).to(device)
	feats = torch.cat(feats, dim=0).to(device)
	return coords_bxyz, feats


def main():
	parser = argparse.ArgumentParser()
	parser.add_argument("--device", default="cpu")
	parser.add_argument("--epochs", type=int, default=1)
	parser.add_argument("--num-steps", type=int, default=1000)
	parser.add_argument("--radius", type=int, default=1)
	parser.add_argument("--hidden", type=int, default=128)
	parser.add_argument("--cond-dim", type=int, default=128)
	parser.add_argument("--points", type=int, default=400)
	parser.add_argument("--batch-size", type=int, default=2)
	args = parser.parse_args()

	device = torch.device(args.device)
	grid = (64, 64, 64)
	coords, x0 = make_synthetic_sparse_batch(args.batch_size, args.points, grid, device)
	adj = build_radius_graph(coords, radius=args.radius, grid_size=grid)

	T = args.num_steps
	betas = make_beta_schedule(T, schedule="cosine").to(device)
	alphas = 1.0 - betas
	alphas_cumprod = torch.cumprod(alphas, dim=0)

	model = SparseEpsModel(in_dim=x0.shape[1], hidden_dim=args.hidden, cond_dim=args.cond_dim, num_layers=4).to(device)
	opt = optim.AdamW(model.parameters(), lr=1e-3)

	N = x0.shape[0]
	for epoch in range(args.epochs):
		model.train()
		# sample timesteps per node
		t = torch.randint(0, T, (N,), device=device, dtype=torch.long)
		xt, eps = q_sample(x0, t, alphas_cumprod)
		pred = model(adj, xt, t)
		loss = nn.functional.mse_loss(pred, eps)
		opt.zero_grad()
		loss.backward()
		opt.step()
		print(f"epoch {epoch} loss {loss.item():.6f}")

	print("Done.")


if __name__ == "__main__":
	main()




