## Shared benchmark and correctness harness configuration for the staged GEMM.
import workspace/crucible
import workspace/ceramic/bench/gemm_gpu/bench_gemm_template
import workspace/ceramic/src/kernels/k_tile_gemm_smem

export int_tuples, layout_algebra, tensors, tile_algebra, ceramic_testutils

const
  ## Exported block tile config: 64x64 block, 2x4 warp grid, 64 K tile, 2 stages
  TileM* = 64
  TileN* = 64
  TileK* = 64
  BlockThreads* = 256

proc fillInputs*[TVa, TVb](aTV: TVa, bTV: TVb, M, N, K: int) =
  for m in 0 ..< M:
    for k in 0 ..< K:
      aTV[m, k] = to(float32(1 + (2 * m + 7 * k) mod 13), typeof(aTV[0, 0]))
  for n in 0 ..< N:
    for k in 0 ..< K:
      bTV[n, k] = to(float32(1 + (3 * k + 11 * n) mod 17), typeof(bTV[0, 0]))

proc smemGemmLoop*(mma: static BlockMma, D, A, B: distinct TensorView, iters: int) =
  for _ in 0 ..< iters:
    matmul_smem(mma, D, A, B)

template launchSmem*(engine, dDev, aDev, bDev, M, N, K, iters: untyped) =
  engine.launchDeviceFn smemGemmLoop(
      blockMma(float32, bfloat16, bfloat16, TileM, TileN, TileK, 2, 4, 2),
      dDev, aDev, bDev, iters) do:
    grid = (ceil_div(M, TileM), ceil_div(N, TileN))
    blk = (BlockThreads, 1)
