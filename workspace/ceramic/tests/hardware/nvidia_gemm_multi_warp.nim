## Multi-warp CTA production GEMM
##
## Test that production gemm and matmul with (2,1) and (2,2) warp grids match
## the fp32 host reference for bf16 and f16 operands, including ragged edges.
##
## Run:
##   nim c -r --hints:off --warnings:off \
##     --outdir:build/tests/hardware --nimcache:nimcache/tests/hardware \
##     workspace/ceramic/tests/hardware/nvidia_gemm_multi_warp.nim

import workspace/crucible
import workspace/ceramic/src/int_tuples
import workspace/ceramic/src/layout_algebra
import workspace/ceramic/src/tensors
import workspace/ceramic/src/tile_algebra
import workspace/ceramic/src/kernels/k_tile_gemm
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

proc checkMultiWarp[E: HwEngine, TIn](
    engine: E,
    _: typedesc[TIn],
    MT, NT, KT, Mw, Nw: static int,
    M, N, K: int,
    alpha, beta: float32,
    useMatmul: static bool,
    grid: (int, int)) =
  var
    aHost = makeHostTensor(TIn, (M, K), (K, 1))
    bHost = makeHostTensor(TIn, (N, K), (K, 1))
    cHost = makeHostTensor(float32, (M, N), (N, 1))
    dHost = makeHostTensor(float32, (M, N), (N, 1))
    refHost = makeHostTensor(float32, (M, N), (N, 1))
  fillOperand(aHost, 1)
  fillOperand(bHost, 2)
  fillOperand(cHost, 3)
  var dView = dHost.view()
  fillWith_cpu(dView, -12345.0'f32)
  let
    aDev = engine.bridge(aHost)
    bDev = engine.bridge(bHost)
    cDev = engine.bridge(cHost)
    dDev = engine.bridge(dHost)
  when useMatmul:
    engine.launchDeviceFn matmul(tiledMma(float32, TIn, TIn, MT, NT, KT, Mw, Nw),
        dDev, aDev, bDev) do:
      grid = grid
      blk = (32 * Mw * Nw, 1)
  else:
    engine.launchDeviceFn gemm(tiledMma(float32, TIn, TIn, MT, NT, KT, Mw, Nw),
        dDev, alpha, aDev, bDev, beta, cDev) do:
      grid = grid
      blk = (32 * Mw * Nw, 1)
  engine.copyToHostFromDevice(dHost.data.toOpenArray(0, dHost.len - 1), dDev.data)
  gemm_ref(refHost, alpha, aHost, bHost, beta, cHost)
  assertAllClose(dHost.view(), refHost.view(), rtol = 1e-5, abstol = 1e-3,
    msg = "multi-warp " & $TIn & " (" & $Mw & "," & $Nw & ") " &
          $M & "x" & $N & "x" & $K)

proc runTests() =
  var engine = newEngine(runCuda)
  # bf16, 2-warp CTA, one atom per warp, one CTA per block tile
  checkMultiWarp(engine, bfloat16, 16, 8, 16, 2, 1, 64, 24, 32, 1.0'f32, 0.0'f32, true, (2, 3))
  # bf16, 4-warp CTA, alpha scaling and beta accumulation, grid stride over 6 block tiles
  checkMultiWarp(engine, bfloat16, 16, 8, 16, 2, 2, 64, 48, 32, 0.5'f32, 1.5'f32, false, (1, 1))
  # f16, 4-warp CTA, ragged M, N and K with partial and empty warp tiles
  checkMultiWarp(engine, float16, 16, 8, 16, 2, 2, 50, 20, 24, 1.0'f32, 0.0'f32, true, (2, 2))
  # f16, 2-warp CTA, multi-atom per-warp tile, ragged M and K
  checkMultiWarp(engine, float16, 32, 16, 16, 2, 1, 70, 20, 24, 2.0'f32, 0.5'f32, false, (2, 2))

when isMainModule:
  runTests()
