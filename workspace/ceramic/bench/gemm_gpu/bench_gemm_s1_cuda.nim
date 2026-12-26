# Run:
#   nim c -r -d:release --outdir:build/bench workspace/ceramic/bench/gemm_gpu/bench_gemm_s1_cuda.nim
#
# Measures the bench-only stages = 1 serial control from `bench_kernel_gemm_smem_s1.nim`:
#   - default: bf16 inputs, bf16 output, fp32 accumulation
#   - --f32out: bf16 inputs, f32 output (apples-to-apples with the original kernel)

import std/[os, strutils]
import workspace/crucible
import workspace/ceramic/bench/gemm_gpu/bench_gemm_template

const ProblemSizes = [256, 512, 1024, 2048, 4096]

proc verifyS1Bf16Out(engine: CudaEngine) =
  let (M, N, K) = (64, 64, 32)
  let one = 1
  var
    aHost = makeHostTensor(bfloat16, (M, K), (K, one))
    bHost = makeHostTensor(bfloat16, (N, K), (K, one))
    dHost = makeHostTensor(bfloat16, (M, N), (N, one))
  fillGemmInputs(aHost.view(), bHost.view(), M, N, K)
  let
    aDev = engine.bridge(aHost)
    bDev = engine.bridge(bHost)
    dDev = engine.bridge(dHost)
  engine.launchDeviceFn s1GemmLoop(tiledMma(float32, bfloat16, bfloat16, 32, 32, 16), dDev, aDev, bDev, 1) do:
    grid = (ceil_div(M, 32), ceil_div(N, 32))
    blk = (32, 1)
  engine.copyToHostFromDevice(dHost.data.toOpenArray(0, M * N - 1), dDev.data)
  assertGemmHostRef(dHost, aHost, bHost, M, N, K, 2e-2, 2e-2, "s1 bf16/bf16")

proc verifyS1F32Out(engine: CudaEngine) =
  let (M, N, K) = (64, 64, 32)
  let one = 1
  var
    aHost = makeHostTensor(bfloat16, (M, K), (K, one))
    bHost = makeHostTensor(bfloat16, (N, K), (K, one))
    dHost = makeHostTensor(float32, (M, N), (N, one))
  fillGemmInputs(aHost.view(), bHost.view(), M, N, K)
  let
    aDev = engine.bridge(aHost)
    bDev = engine.bridge(bHost)
    dDev = engine.bridge(dHost)
  engine.launchDeviceFn s1GemmLoop(tiledMma(float32, bfloat16, bfloat16, 32, 32, 16), dDev, aDev, bDev, 1) do:
    grid = (ceil_div(M, 32), ceil_div(N, 32))
    blk = (32, 1)
  engine.copyToHostFromDevice(dHost.data.toOpenArray(0, M * N - 1), dDev.data)
  assertGemmHostRef(dHost, aHost, bHost, M, N, K, 1e-5, 1e-3, "s1 bf16/f32")

proc main() =
  var engine = newEngine(runCuda)
  var wanted: seq[int]
  var f32Out = false
  for p in commandLineParams():
    if p == "--f32out":
      f32Out = true
    else:
      wanted.add parseInt(p)
  if f32Out:
    verifyS1F32Out(engine)
  else:
    verifyS1Bf16Out(engine)
  separator()
  for mnk in ProblemSizes:
    if wanted.len == 0 or mnk in wanted:
      let iters = if mnk >= 4096: 20 elif mnk >= 2048: 100 else: 1000
      if f32Out:
        discard benchS1F32Out(engine, mnk, mnk, mnk, iters)
      else:
        discard benchS1Bf16Out(engine, mnk, mnk, mnk, iters)
      separator()
  separator()

when isMainModule:
  main()
