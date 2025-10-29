## Sparse 3D Diffusion with PyTorch Sparse Tensors

This project demonstrates using PyTorch sparse tensors to build a 3D diffusion model over sparse voxel data by treating voxels as nodes in a graph and performing sparse message passing (graph convolutions) conditioned on diffusion timesteps.

### Features
- Sparse voxel graph construction using `torch.sparse_coo_tensor`
- Timestep conditioning via FiLM
- Simple graph-conv backbone suitable for epsilon prediction
- Beta schedules and DDPM sampling utilities
- Example training on synthetic sparse voxel clouds

### Install
```bash
python -m venv .venv
./.venv/Scripts/activate  # on Windows PowerShell
pip install -r requirements.txt
```

### Run example training
```bash
python train_sparse_diffusion.py --device cpu --num-steps 1000 --epochs 2
```

### Structure
- `sparse_diffusion/graph.py`: Build voxel neighbor graphs as sparse COO tensors
- `sparse_diffusion/layers.py`: GraphConv and FiLM conditioning
- `sparse_diffusion/model.py`: Diffusion epsilon-net for sparse graphs
- `sparse_diffusion/schedule.py`: Beta/alfa schedules, q-sampling helpers
- `train_sparse_diffusion.py`: Synthetic data, train loop, sampling

### Notes
- This example uses sparse adjacency (N×N) which scales with number of edges; keep neighborhoods small for efficiency.
- For production-scale sparse 3D convs, consider specialized libraries (e.g., MinkowskiEngine). Here we stay within vanilla PyTorch sparse ops.




