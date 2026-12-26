# Run:
#   nim c -r -d:release --outdir:build/bench workspace/ceramic/bench/gemm_gpu/bench_gemm_cuda.nim
#
# Measures the original `k_tile_gemm` kernel:
#   - f16 in / f32 out, baseline B layout (n-contiguous)
#   - bf16 in / f32 out, k-contiguous B (matches the staged GEMM fast path)
#   - bf16 in / f32 out, baseline B layout (n-contiguous)

import std/[os, strutils]
import workspace/crucible
import workspace/ceramic/bench/gemm_gpu/bench_gemm_template

const ProblemSizes = [256, 512, 1024, 2048, 4096]

proc verifyOriginal(engine: CudaEngine) =
  let (M, N, K) = (64, 64, 32)
  let one = 1
  block:  # f16/f32, baseline B layout
    var
      aHost = makeHostTensor(float16, (M, K), (K, one))
      bHost = makeHostTensor(float16, (N, K), (one, N))
      dHost = makeHostTensor(float32, (M, N), (N, one))
    fillGemmInputs(aHost.view(), bHost.view(), M, N, K)
    let
      aDev = engine.bridge(aHost)
      bDev = engine.bridge(bHost)
      dDev = engine.bridge(dHost)
    engine.launchDeviceFn gemmLoop(tiledMma(float32, float16, float16, 32, 32, 16), dDev, aDev, bDev, 1) do:
      grid = (ceil_div(M, 32), ceil_div(N, 32))
      blk = (32, 1)
    engine.copyToHostFromDevice(dHost.data.toOpenArray(0, M * N - 1), dDev.data)
    assertGemmHostRef(dHost, aHost, bHost, M, N, K, 1e-5, 1e-3, "original f16/f32")
  block:  # bf16/f32, k-contiguous B
    var
      aHost = makeHostTensor(bfloat16, (M, K), (K, one))
      bHost = makeHostTensor(bfloat16, (N, K), (K, one))
      dHost = makeHostTensor(float32, (M, N), (N, one))
    fillGemmInputs(aHost.view(), bHost.view(), M, N, K)
    let
      aDev = engine.bridge(aHost)
      bDev = engine.bridge(bHost)
      dDev = engine.bridge(dHost)
    engine.launchDeviceFn gemmLoop(tiledMma(float32, bfloat16, bfloat16, 32, 32, 16), dDev, aDev, bDev, 1) do:
      grid = (ceil_div(M, 32), ceil_div(N, 32))
      blk = (32, 1)
    engine.copyToHostFromDevice(dHost.data.toOpenArray(0, M * N - 1), dDev.data)
    assertGemmHostRef(dHost, aHost, bHost, M, N, K, 1e-5, 1e-3, "original bf16/f32")
  block:  # bf16/f32, baseline B layout
    var
      aHost = makeHostTensor(bfloat16, (M, K), (K, one))
      bHost = makeHostTensor(bfloat16, (N, K), (one, N))
      dHost = makeHostTensor(float32, (M, N), (N, one))
    fillGemmInputs(aHost.view(), bHost.view(), M, N, K)
    let
      aDev = engine.bridge(aHost)
      bDev = engine.bridge(bHost)
      dDev = engine.bridge(dHost)
    engine.launchDeviceFn gemmLoop(tiledMma(float32, bfloat16, bfloat16, 32, 32, 16), dDev, aDev, bDev, 1) do:
      grid = (ceil_div(M, 32), ceil_div(N, 32))
      blk = (32, 1)
    engine.copyToHostFromDevice(dHost.data.toOpenArray(0, M * N - 1), dDev.data)
    assertGemmHostRef(dHost, aHost, bHost, M, N, K, 1e-5, 1e-3, "original bf16/f32 B-ncontig")

proc main() =
  var engine = newEngine(runCuda)
  var wanted: seq[int]
  for p in commandLineParams():
    wanted.add parseInt(p)
  verifyOriginal(engine)
  separator()
  for mnk in ProblemSizes:
    if wanted.len == 0 or mnk in wanted:
      let iters = if mnk >= 4096: 20 elif mnk >= 2048: 100 else: 1000
      discard benchCeramic(engine, mnk, mnk, mnk, iters)
      separator()
  for mnk in ProblemSizes:
    if wanted.len == 0 or mnk in wanted:
      let iters = if mnk >= 4096: 20 elif mnk >= 2048: 100 else: 1000
      discard benchOriginalBf16F32(engine, mnk, mnk, mnk, iters)
      separator()
  for mnk in ProblemSizes:
    if wanted.len == 0 or mnk in wanted:
      let iters = if mnk >= 4096: 20 elif mnk >= 2048: 100 else: 1000
      discard benchOriginalBf16F32NContig(engine, mnk, mnk, mnk, iters)
      separator()
  separator()

when isMainModule:
  main()
