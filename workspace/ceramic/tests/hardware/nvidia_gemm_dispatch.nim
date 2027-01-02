## GEMM public API dispatch on CUDA
##
## Test that public gemm and matmul route CUDA 16-bit operands and supported outputs to the staged
## path with dynamic TensorViews, including MN-major B and the 32x32x16 template schedule.
## Also covers synchronous staging fallback for layouts outside the 16-byte chunk contract.
##
## Run:
##   nim c -r --hints:off --warnings:off \
##     --outdir:build/tests/hardware --nimcache:nimcache/tests/hardware \
##     workspace/ceramic/tests/hardware/nvidia_gemm_dispatch.nim

import workspace/crucible
import workspace/ceramic/src/int_tuples
import workspace/ceramic/src/layout_algebra
import workspace/ceramic/src/tensors
import workspace/ceramic/src/tile_algebra
import workspace/ceramic/src/kernels/k_layout_fillwith_cpu
import workspace/ceramic/tests/ceramic_testutils
import workspace/ceramic/tests/kernels/k_gemm/kernel_gemm_template

proc fillOperand[T, L](ht: var HostTensor[T, L], seed: int) =
  let
    rows = toInt(ht.layout.shape[0])
    cols = toInt(ht.layout.shape[1])
  for r in 0 ..< rows:
    for c in 0 ..< cols:
      let v = float32(((r * 3 + c * 5 + seed) mod 7) - 3)
      ht[r, c] = to(v, T)

proc checkGemmPath[E: HwEngine, TOut, TC](
    engine: E,
    _: typedesc[TOut], _: typedesc[TC],
    label: string,
    M, N, K: int,
    aStrides, bStrides, dStrides: (int, int),
    alpha, beta: float32,
    rtol, abstol: float64,
    useMatmul: static bool) =
  let one = 1
  var
    aHost = makeHostTensor(float16, (M, K), aStrides)
    bHost = makeHostTensor(float16, (N, K), bStrides)
    cHost = makeHostTensor(TC, (M, N), (N, one))
    dHost = makeHostTensor(TOut, (M, N), dStrides)
    refHost = makeHostTensor(float32, (M, N), (N, 1))
  fillOperand(aHost, 1)
  fillOperand(bHost, 2)
  fillOperand(cHost, 3)
  var dView = dHost.view()
  fillWith_cpu(dView, to(-12345.0'f32, TOut))
  let
    aDev = engine.bridge(aHost)
    bDev = engine.bridge(bHost)
    cDev = engine.bridge(cHost)
    dDev = engine.bridge(dHost)
  when useMatmul:
    engine.launchDeviceFn matmul(tiledMma(float32, float16, float16, 32, 32, 16), dDev, aDev, bDev) do:
      grid = (ceil_div(M, 32), ceil_div(N, 32))
      blk = (32, 1)
  else:
    engine.launchDeviceFn gemm(tiledMma(float32, float16, float16, 32, 32, 16), dDev, alpha, aDev, bDev, beta, cDev) do:
      grid = (ceil_div(M, 32), ceil_div(N, 32))
      blk = (32, 1)
  engine.copyToHostFromDevice(dHost.data.toOpenArray(0, dHost.len - 1), dDev.data)
  when useMatmul:
    gemm_ref(refHost, 1.0'f32, aHost, bHost, 0.0'f32, cHost)
  else:
    gemm_ref(refHost, alpha, aHost, bHost, beta, cHost)
  let got = dHost.to(float32)
  assertAllClose(got.view(), refHost.view(), rtol = rtol, abstol = abstol, msg = label)

proc runTests() =
  var engine = newEngine(runCuda)
  # Public gemm, dynamic template views, MN-major B, fp32 destination and addend
  checkGemmPath(engine, float32, float32, "public gemm MN-major B",
    96, 64, 64, (64, 1), (1, 64), (64, 1), 1.5'f32, 0.5'f32, 1e-5, 1e-3, false)
  # Public matmul, dynamic template views, MN-major and K-contiguous B
  checkGemmPath(engine, float32, float32, "public matmul MN-major B",
    64, 64, 64, (64, 1), (1, 64), (64, 1), 1.0'f32, 0.0'f32, 1e-5, 1e-3, true)
  checkGemmPath(engine, float32, float32, "public matmul K-contiguous B",
    64, 64, 64, (64, 1), (64, 1), (64, 1), 1.0'f32, 0.0'f32, 1e-5, 1e-3, true)
  # bf16 addend routes through the staged path
  checkGemmPath(engine, float32, bfloat16, "public gemm bf16 addend",
    64, 64, 64, (64, 1), (1, 64), (64, 1), 1.0'f32, 0.5'f32, 1e-5, 1e-3, false)
  # bf16 destination routes through the packed epilogue
  checkGemmPath(engine, bfloat16, bfloat16, "public matmul bf16 output",
    64, 64, 64, (64, 1), (1, 64), (64, 1), 1.0'f32, 0.0'f32, 2e-2, 2e-2, true)
  # MN-major A and K-contiguous B stage synchronously and asynchronously
  checkGemmPath(engine, float32, float32, "public gemm MN-major A",
    64, 32, 64, (1, 64), (64, 1), (32, 1), 1.0'f32, 0.0'f32, 1e-5, 1e-3, false)
  # Ragged M/N/K with K and N outside the 16-byte chunk contract
  checkGemmPath(engine, float32, float32, "public gemm ragged sync stages",
    34, 20, 20, (20, 1), (1, 20), (20, 1), 1.0'f32, 0.0'f32, 1e-5, 1e-3, false)
  # Skipped B strides stage synchronously from the source layout
  checkGemmPath(engine, float32, float32, "public gemm skipped B strides",
    32, 24, 24, (24, 1), (2, 48), (24, 1), 1.0'f32, 0.0'f32, 1e-5, 1e-3, false)

when isMainModule:
  runTests()
