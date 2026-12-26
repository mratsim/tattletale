# Autoresearch: staged CUDA GEMM toward 80% of cuBLAS

## Objective

Optimize Ceramic staged shared-memory GEMM (`gemm_smem` and `matmul_smem`) on sm120.
Inputs are bf16 or f16, accumulate in fp32, and output bf16.
Preserve the high-level tile and layout-algebra authoring model.

Target at least 80% of cuBLAS throughput across MNK 256, 512, 1024, 2048, and 4096.
Do not add benchmark-specific shortcuts.

## Metrics

- **Primary**: `tflops_gmean`, geometric mean of kernel TFLOP/s over the sweep.
- **Secondary**: per-size `tflops_<N>`, `pct_cublas_<N>`, `min_pct_cublas`, and `gmean_pct_cublas`.
- **Correctness**: maximum abs error against fp32 host reference.

## How to Run

`./.auto/measure.sh` compiles `.auto/bench_gemm.nim` and emits `METRIC lines`.
`./.auto/checks.sh` runs the correctness check over regular and ragged shapes.
Both run from the worktree root. Set `CUDA_VISIBLE_DEVICES=1` if GPU 0 is busy.

## Files in Scope

| Area | Path | Role |
| --- | --- | --- |
| GEMM kernel | `workspace/ceramic/src/kernels/k_tile_gemm_smem.nim` | staged GEMM |
| Tile algebra | `workspace/ceramic/src/tile_algebra/` | MMA, load, store, tiling |
| Layout algebra | `workspace/ceramic/src/layout_algebra/` | layout transforms, strides |
| Pipeline | `workspace/ceramic/src/pipeline/` | copy and schedule |
| Copy and MMA atoms | `workspace/ceramic/src/hardware/` | cp.async, mma.sync |
| Tensor and builtins | `workspace/ceramic/src/tensors/`, `workspace/crucible/src/` | supporting primitives |
| Session files | `.auto/` | benchmark, check, prompt, ideas, log |
| Tests | `workspace/ceramic/tests/kernels/k_gemm/` | focused e2e tests |

## Off Limits

- `_references_*` trees are read-only. Never run git commands in them.
- Leave unrelated modules, documentation, and orchestration books untouched.
- Do not hardcode benchmark shapes, input patterns, or benchmark-only bypasses.
- Do not add elementwise tail loops to the pipeline layer.

## Constraints

- Keep the high-level tile and layout-algebra surface.
- Put block and warp partitioning, staged layouts, swizzles, and vectorization in reusable abstractions.
- Keep the kernel body free of hand-written per-thread index math.
- Keep `stages >= 2`, bf16 output, and no new deps.

## Verification

- Preserve correctness on contiguous, transposed, strided, and ragged shapes with tolerance around 2e-2 for bf16.
- Keep existing tests green and run the doc linter on touched files before commits.
- Benchmark serially on a clean GPU window and record any contention.

## What's Been Tried

| Attempt | Result |
| --- | --- |
| C17D01 baseline, single warp 32x32x16, S=2 | 4.49 / 18.32 / 62.01 / 48.41 / 66.16 TFLOP/s |
| cuBLAS bf16 reference | 6.84 / 54.30 / 190.43 / 326.41 / 422.15 TFLOP/s |
| Reference study | CUTLASS sm80 multistage, ThunderKittens consumer, TileLang, PyCuTe |

The baseline reaches roughly 66% of cuBLAS at 256 and 15 to 34% at larger sizes.
Its structural limits are one warp per block, a 32x32 tile with low arithmetic intensity,
scalar shared-memory loads, no register prefetch, and compact stage storage.

Reference designs combine larger multi-warp tiles, staged cp.async rings, swizzled layouts,
LDSM or vectorized fragment loads, register prefetch, and persistent rasterized scheduling.
