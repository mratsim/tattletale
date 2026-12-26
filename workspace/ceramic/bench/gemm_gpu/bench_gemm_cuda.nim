# Run:
#   nim c -r -d:release --outdir:build/bench workspace/ceramic/bench/gemm_gpu/bench_gemm_cuda.nim
#
# Measures CUDA GEMM variants on the 32×32×16 tile:
#   - original `k_tile_gemm` f16/f32, baseline B layout
#   - original `k_tile_gemm` bf16/f32, k-contiguous B
#   - production `gemm_smem` stages = 2, bf16/bf16 (R-BF16-BENCH)
#   - production `gemm_smem` stages = 2, bf16/f32

import std/[os, strutils]
import workspace/crucible
import workspace/ceramic/bench/gemm_gpu/bench_gemm_template
import workspace/ceramic/src/kernels/k_tile_gemm_smem

const ProblemSizes = [256, 512, 1024, 2048, 4096]

proc fillBf16Inputs[TVa, TVb](aTV: TVa, bTV: TVb, M, N, K: int) =
  for m in 0 ..< M:
    for k in 0 ..< K:
      aTV[m, k] = to(float32(1 + (2 * m + 7 * k) mod 13), typeof(aTV[0, 0]))
  for n in 0 ..< N:
    for k in 0 ..< K:
      bTV[n, k] = to(float32(1 + (3 * k + 11 * n) mod 17), typeof(bTV[0, 0]))

proc smemGemmLoop(mma: static TiledMma, D, A, B: distinct TensorView, iters: int) =
  for _ in 0 ..< iters:
    matmul_smem(mma, D, A, B)

proc benchOriginalBf16F32(engine: CudaEngine, M, N, K, iters: int) =
  let one = 1
  var
    aHost = makeHostTensor(bfloat16, (M, K), (K, one))
    bHost = makeHostTensor(bfloat16, (N, K), (K, one))
    dHost = makeHostTensor(float32, (M, N), (N, one))
  fillBf16Inputs(aHost.view(), bHost.view(), M, N, K)
  block:
    let
      aDev = engine.bridge(aHost)
      bDev = engine.bridge(bHost)
      dDev = engine.bridge(dHost)
    engine.launchDeviceFn gemmLoop(tiledMma(float32, bfloat16, bfloat16, 32, 32, 16), dDev, aDev, bDev, 5) do:
      grid = (ceil_div(M, 32), ceil_div(N, 32))
      blk = (32, 1)
  let
    aDev = engine.bridge(aHost)
    bDev = engine.bridge(bHost)
    dDev = engine.bridge(dHost)
  benchGemm("Tattletale Ceramic gemm bf16/f32", M, N, K, iters):
    engine.launchDeviceFn gemmLoop(tiledMma(float32, bfloat16, bfloat16, 32, 32, 16), dDev, aDev, bDev, iters) do:
      grid = (ceil_div(M, 32), ceil_div(N, 32))
      blk = (32, 1)

proc benchSmemBf16Out(engine: CudaEngine, M, N, K, iters: int) =
  let one = 1
  var
    aHost = makeHostTensor(bfloat16, (M, K), (K, one))
    bHost = makeHostTensor(bfloat16, (N, K), (K, one))
    dHost = makeHostTensor(bfloat16, (M, N), (N, one))
  fillBf16Inputs(aHost.view(), bHost.view(), M, N, K)
  block:
    let
      aDev = engine.bridge(aHost)
      bDev = engine.bridge(bHost)
      dDev = engine.bridge(dHost)
    engine.launchDeviceFn smemGemmLoop(tiledMma(float32, bfloat16, bfloat16, 32, 32, 16), dDev, aDev, bDev, 5) do:
      grid = (ceil_div(M, 32), ceil_div(N, 32))
      blk = (32, 1)
  let
    aDev = engine.bridge(aHost)
    bDev = engine.bridge(bHost)
    dDev = engine.bridge(dHost)
  benchGemm("Tattletale Ceramic smem S2 bf16/bf16", M, N, K, iters):
    engine.launchDeviceFn smemGemmLoop(tiledMma(float32, bfloat16, bfloat16, 32, 32, 16), dDev, aDev, bDev, iters) do:
      grid = (ceil_div(M, 32), ceil_div(N, 32))
      blk = (32, 1)

proc benchSmemF32Out(engine: CudaEngine, M, N, K, iters: int) =
  let one = 1
  var
    aHost = makeHostTensor(bfloat16, (M, K), (K, one))
    bHost = makeHostTensor(bfloat16, (N, K), (K, one))
    dHost = makeHostTensor(float32, (M, N), (N, one))
  fillBf16Inputs(aHost.view(), bHost.view(), M, N, K)
  block:
    let
      aDev = engine.bridge(aHost)
      bDev = engine.bridge(bHost)
      dDev = engine.bridge(dHost)
    engine.launchDeviceFn smemGemmLoop(tiledMma(float32, bfloat16, bfloat16, 32, 32, 16), dDev, aDev, bDev, 5) do:
      grid = (ceil_div(M, 32), ceil_div(N, 32))
      blk = (32, 1)
  let
    aDev = engine.bridge(aHost)
    bDev = engine.bridge(bHost)
    dDev = engine.bridge(dHost)
  benchGemm("Tattletale Ceramic smem S2 bf16/f32", M, N, K, iters):
    engine.launchDeviceFn smemGemmLoop(tiledMma(float32, bfloat16, bfloat16, 32, 32, 16), dDev, aDev, bDev, iters) do:
      grid = (ceil_div(M, 32), ceil_div(N, 32))
      blk = (32, 1)

proc main() =
  var engine = newEngine(runCuda)
  var wanted: seq[int]
  for p in commandLineParams():
    wanted.add parseInt(p)
  separator()
  for mnk in ProblemSizes:
    if wanted.len == 0 or mnk in wanted:
      let iters = if mnk >= 4096: 20 elif mnk >= 2048: 100 else: 1000
      discard benchCeramic(engine, mnk, mnk, mnk, iters)
      benchOriginalBf16F32(engine, mnk, mnk, mnk, iters)
      benchSmemBf16Out(engine, mnk, mnk, mnk, iters)
      benchSmemF32Out(engine, mnk, mnk, mnk, iters)
      separator()
  separator()

when isMainModule:
  main()
