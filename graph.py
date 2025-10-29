from __future__ import annotations

from typing import Tuple

import torch


def _hash_coords(coords: torch.Tensor, stride: int) -> torch.Tensor:
	"""
	Create a hash for 3D integer coordinates to speed up neighbor lookup.
	Assumes coords is (N, 3) with non-negative ints and max less than stride.
	"""
	device = coords.device
	stride_tensor = torch.tensor([stride * stride, stride, 1], device=device, dtype=coords.dtype)
	return (coords * stride_tensor).sum(dim=-1)


@torch.no_grad()
def build_radius_graph(
	coords_bxyz: torch.Tensor,
	radius: int,
	grid_size: Tuple[int, int, int],
)	-> torch.Tensor:
	"""
	Build a sparse adjacency matrix (N x N) for voxels within Chebyshev radius in a 3D grid.

	- coords_bxyz: (N, 4) long tensor [batch, x, y, z]
	- radius: neighborhood radius in grid units (Chebyshev distance)
	- grid_size: (X, Y, Z) for hashing bounds; should exceed max coord per axis

	Returns: A (N, N) sparse COO float tensor with symmetric edges and self-loops.
	Values are 1.0 for neighbors (including self). Caller can normalize.
	"""
	assert coords_bxyz.dtype in (torch.int32, torch.int64), "coords must be integral"
	N = coords_bxyz.shape[0]
	device = coords_bxyz.device
	batch = coords_bxyz[:, 0]
	xyz = coords_bxyz[:, 1:4]

	# Build hash map per batch for fast neighbor probing
	stride_x, stride_y, stride_z = grid_size
	stride = max(stride_x, stride_y, stride_z) + 1
	hash_vals = _hash_coords(xyz, stride)
	# Incorporate batch to avoid cross-batch neighbors
	bh = batch.to(hash_vals.dtype) * (stride**3)
	keys = bh + hash_vals

	# Map from key -> indices
	# Use unique to compress then inverse for buckets
	uniq_keys, inverse = torch.unique(keys, return_inverse=True, sorted=False)
	buckets = [[] for _ in range(int(uniq_keys.numel()))]
	for i in range(N):
		buckets[int(inverse[i].item())].append(i)

	# Precompute possible offsets in Chebyshev ball
	off = torch.stack(torch.meshgrid(
		torch.arange(-radius, radius + 1, device=device),
		torch.arange(-radius, radius + 1, device=device),
		torch.arange(-radius, radius + 1, device=device),
		indexing="ij",
	), dim=-1).reshape(-1, 3)

	# Only keep offsets within Chebyshev distance
	mask = (off.abs().max(dim=-1).values <= radius)
	off = off[mask]

	row_idx: list[int] = []
	col_idx: list[int] = []

	# Create dictionary key -> list of indices for quick lookup
	# Python dict used here for clarity; for large N consider torch-based hashing (e.g., gpu hashing)
	key_to_indices = {}
	for idx, k in enumerate(keys.tolist()):
		key_to_indices.setdefault(k, []).append(idx)

	# For each point, probe neighbors via offset hashing
	xyz_list = xyz.tolist()
	batch_list = batch.tolist()
	for i in range(N):
		b = batch_list[i]
		x, y, z = xyz_list[i]
		for dx, dy, dz in off.tolist():
			xn, yn, zn = x + dx, y + dy, z + dz
			if xn < 0 or yn < 0 or zn < 0:
				continue
			if xn > stride_x or yn > stride_y or zn > stride_z:
				continue
			key_n = int(b) * (stride**3) + int(xn * stride * stride + yn * stride + zn)
			for j in key_to_indices.get(key_n, []):
				row_idx.append(i)
				col_idx.append(j)

	indices = torch.tensor([row_idx, col_idx], device=device, dtype=torch.long)
	values = torch.ones(indices.shape[1], device=device, dtype=torch.float32)
	adj = torch.sparse_coo_tensor(indices, values, (N, N))
	adj = adj.coalesce()
	return adj




