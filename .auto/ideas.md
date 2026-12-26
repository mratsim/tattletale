## Tile and compute

- Multi-warp block tile shared by a warp grid through layout algebra.
- Choose tile per problem regime using a general heuristic, not benchmark constants.
- `ldmatrix.x4` and `.x2` staged fragment loads replacing scalar smem loads.
- Padded or XOR-swizzled stage layouts for bank-conflict-free fragment loads.

## Pipeline and memory

- S=3 or S=4 pipeline depth when smem capacity allows.
- Register prefetch of next k-step fragment before the current MMA.
- Persistent grid and panel rasterization for gmem reuse on large tiles.
- Epilogue vectorized stores and general alpha/beta paths.
