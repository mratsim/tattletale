## Shared benchmark and correctness harness configuration for the staged GEMM.
import workspace/crucible
import workspace/ceramic/bench/gemm_gpu/bench_gemm_template
import workspace/ceramic/src/kernels/k_tile_gemm_smem

export int_tuples, layout_algebra, tensors, tile_algebra, ceramic_testutils

const
  ## Tile sizes selected per output-grid regime.
  TinyTileM* = 32
  TinyTileN* = 16
  TinyTileK* = 256
  TinyWM* = 2
  TinyWN* = 2
  TinyThreads* = TinyWM * TinyWN * 32
  MediumTileM* = 64
  MediumTileN* = 64
  MediumTileK* = 64
  MediumWM* = 4
  MediumWN* = 2
  MediumThreads* = MediumWM * MediumWN * 32
  CompactTileM* = 64
  CompactTileN* = 32
  CompactTileK* = 128
  CompactWM* = 4
  CompactWN* = 2
  CompactThreads* = CompactWM * CompactWN * 32
  WideTileM* = 128
  WideTileN* = 64
  WideTileK* = 64
  WideWM* = 4
  WideWN* = 2
  WideThreads* = WideWM * WideWN * 32
  LargeTileM* = 256
  LargeTileN* = 128
  LargeTileK* = 64
  LargeWM* = 4
  LargeWN* = 2
  LargeThreads* = LargeWM * LargeWN * 32
  TargetSmCount* = 188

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

template launchOne(engine, mma, dDev, aDev, bDev, M, N, iters: untyped, threads: static int) =
  engine.launchDeviceFn smemGemmLoop(mma, dDev, aDev, bDev, iters) do:
    grid = (ceil_div(M, mma.BM), ceil_div(N, mma.BN))
    blk = (threads, 1)

template launchSmem*(engine, dDev, aDev, bDev, M, N, K, iters: untyped) =
  if selectBlockTileClass(M, N, TargetSmCount) == btcWide:
    let largeBlocks = ceil_div(M, LargeTileM) * ceil_div(N, LargeTileN)
    let largePasses = largeBlocks >= TargetSmCount and
      largeBlocks * 10 >= 9 * ((largeBlocks + TargetSmCount - 1) div TargetSmCount) * TargetSmCount
    if largePasses:
      launchOne(engine,
        blockMma(float32, bfloat16, bfloat16, LargeTileM, LargeTileN, LargeTileK, LargeWM, LargeWN, 2),
        dDev, aDev, bDev, M, N, iters, LargeThreads)
    elif ceil_div(M, WideTileM) * ceil_div(N, WideTileN) < TargetSmCount:
      launchOne(engine,
        blockMma(float32, bfloat16, bfloat16, MediumTileM, MediumTileN, MediumTileK, MediumWM, MediumWN, 2),
        dDev, aDev, bDev, M, N, iters, MediumThreads)
    else:
      launchOne(engine,
        blockMma(float32, bfloat16, bfloat16, WideTileM, WideTileN, WideTileK, WideWM, WideWN, 2),
        dDev, aDev, bDev, M, N, iters, WideThreads)
  elif ceil_div(M, 32) * ceil_div(N, 32) < TargetSmCount:
    launchOne(engine,
      blockMma(float32, bfloat16, bfloat16, TinyTileM, TinyTileN, TinyTileK, TinyWM, TinyWN, 2),
      dDev, aDev, bDev, M, N, iters, TinyThreads)
  else:
    launchOne(engine,
      blockMma(float32, bfloat16, bfloat16, CompactTileM, CompactTileN, CompactTileK, CompactWM, CompactWN, 2),
      dDev, aDev, bDev, M, N, iters, CompactThreads)
