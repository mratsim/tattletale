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

## Deferred from GEMM optimization loop

- Generalize the packed 32-bit epilogue store to warpM=32 tiles so 32x32 warp grids can use it.
- Move tiny/compact/medium/wide tier selection from the benchmark harness into ceramic heuristics.
- Specialize a single-kTile path in the tiny schedule to drop pipeline loop overhead on one-tile launches.
- Retest medium/wide prefetch only if register headroom appears beyond the 64-register two-CTA limit.

## Constraints observed

- Hold shared footprint constant while halving barriers: BK64 S4 to BK128 S2, BK128 S4 to BK256 S2.
- Do not grow medium/wide shared beyond 49KB per CTA: two CTAs need 102.4KB per SM.
- Skip the entry barrier for single-tile medium/wide CTAs. Narrow blocks keep it.
- Replaced static Int `==` with `===` in the copy fast path so t_pipeline_copy_geometry compiles.
