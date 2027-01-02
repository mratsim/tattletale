## Staged shared-memory GEMM on CUDA
##
## Test that public gemm and matmul match the fp32 host reference for bf16 and f16 operands
## across F2-swizzled power-of-two stages and LayoutRight fallback shapes, for fp32, bf16 and f16 destinations.
## Output cases exercise the packed 16-bit store fast path on full interior tiles and guarded fallback
## stores on ragged, unaligned, non-contiguous, multi-warp, multi-atom, ring depth, grid stride, alpha/beta cases.
##
## Run:
##   nim c -r --hints:off --warnings:off \
##     --outdir:build/tests/hardware --nimcache:nimcache/tests/hardware \
##     workspace/ceramic/tests/hardware/nvidia_gemm_pipelined.nim

import workspace/crucible
import workspace/ceramic/src/int_tuples
import workspace/ceramic/src/layout_algebra
import workspace/ceramic/src/tensors
import workspace/ceramic/src/tile_algebra
import workspace/ceramic/src/kernels/k_tile_gemm
import workspace/ceramic/src/kernels/k_layout_fillwith_cpu
import workspace/ceramic/tests/ceramic_testutils
import workspace/ceramic/tests/kernels/k_gemm/kernel_gemm_template

const gemmPipelinedKernels = cuda:

  proc gemmPipelined1x1Bf16S2(
      d: ptr UncheckedArray[float32], a, b: ptr UncheckedArray[bfloat16], c: ptr UncheckedArray[float32],
      M, N, K: int32, alpha, beta: float32) {.global.} =
    const mma = tiledMma(float32, bfloat16, bfloat16, 16, 8, 16)
    let dV = make_view(addr d[0], make_layout((int(M), int(N)), (int(N), 1)))
    let cV = make_view(addr c[0], make_layout((int(M), int(N)), (int(N), 1)))
    let aV = make_view(addr a[0], make_layout((int(M), int(K)), (int(K), 1)))
    let bV = make_view(addr b[0], make_layout((int(N), int(K)), (int(K), 1)))
    gemm(mma, dV, alpha, aV, bV, beta, cV)

  proc gemmPipelined2x1Bf16S2(
      d: ptr UncheckedArray[float32], a, b: ptr UncheckedArray[bfloat16], c: ptr UncheckedArray[float32],
      M, N, K: int32, alpha, beta: float32) {.global.} =
    const mma = tiledMma(float32, bfloat16, bfloat16, 16, 8, 16, 2, 1, 1)
    let dV = make_view(addr d[0], make_layout((int(M), int(N)), (int(N), 1)))
    let cV = make_view(addr c[0], make_layout((int(M), int(N)), (int(N), 1)))
    let aV = make_view(addr a[0], make_layout((int(M), int(K)), (int(K), 1)))
    let bV = make_view(addr b[0], make_layout((int(N), int(K)), (int(K), 1)))
    gemm(mma, dV, alpha, aV, bV, beta, cV)

  proc matmulPipelined2x2Bf16S2(
      d: ptr UncheckedArray[float32], a, b: ptr UncheckedArray[bfloat16],
      M, N, K: int32) {.global.} =
    const mma = tiledMma(float32, bfloat16, bfloat16, 16, 8, 16, 2, 2, 1)
    let dV = make_view(addr d[0], make_layout((int(M), int(N)), (int(N), 1)))
    let aV = make_view(addr a[0], make_layout((int(M), int(K)), (int(K), 1)))
    let bV = make_view(addr b[0], make_layout((int(N), int(K)), (int(K), 1)))
    matmul(mma, dV, aV, bV)

  proc gemmPipelined2x1F16MultiAtomS2(
      d: ptr UncheckedArray[float32], a, b: ptr UncheckedArray[float16], c: ptr UncheckedArray[float32],
      M, N, K: int32, alpha, beta: float32) {.global.} =
    const mma = tiledMma(float32, float16, float16, 32, 16, 16, 2, 1, 1)
    let dV = make_view(addr d[0], make_layout((int(M), int(N)), (int(N), 1)))
    let cV = make_view(addr c[0], make_layout((int(M), int(N)), (int(N), 1)))
    let aV = make_view(addr a[0], make_layout((int(M), int(K)), (int(K), 1)))
    let bV = make_view(addr b[0], make_layout((int(N), int(K)), (int(K), 1)))
    gemm(mma, dV, alpha, aV, bV, beta, cV)

  proc gemmPipelined2x2F16S3(
      d: ptr UncheckedArray[float32], a, b: ptr UncheckedArray[float16], c: ptr UncheckedArray[float32],
      M, N, K: int32, alpha, beta: float32) {.global.} =
    const mma = tiledMma(float32, float16, float16, 16, 8, 16, 2, 2, 1, buffering = 3)
    let dV = make_view(addr d[0], make_layout((int(M), int(N)), (int(N), 1)))
    let cV = make_view(addr c[0], make_layout((int(M), int(N)), (int(N), 1)))
    let aV = make_view(addr a[0], make_layout((int(M), int(K)), (int(K), 1)))
    let bV = make_view(addr b[0], make_layout((int(N), int(K)), (int(K), 1)))
    gemm(mma, dV, alpha, aV, bV, beta, cV)

  proc gemmPipelined2x1Bf16S4(
      d: ptr UncheckedArray[float32], a, b: ptr UncheckedArray[bfloat16], c: ptr UncheckedArray[float32],
      M, N, K: int32, alpha, beta: float32) {.global.} =
    const mma = tiledMma(float32, bfloat16, bfloat16, 16, 8, 16, 2, 1, 1, buffering = 4)
    let dV = make_view(addr d[0], make_layout((int(M), int(N)), (int(N), 1)))
    let cV = make_view(addr c[0], make_layout((int(M), int(N)), (int(N), 1)))
    let aV = make_view(addr a[0], make_layout((int(M), int(K)), (int(K), 1)))
    let bV = make_view(addr b[0], make_layout((int(N), int(K)), (int(K), 1)))
    gemm(mma, dV, alpha, aV, bV, beta, cV)

  proc gemmPipelined2x1Bf16K32S3(
      d: ptr UncheckedArray[float32], a, b: ptr UncheckedArray[bfloat16], c: ptr UncheckedArray[float32],
      M, N, K: int32, alpha, beta: float32) {.global.} =
    const mma = tiledMma(float32, bfloat16, bfloat16, 16, 8, 32, 2, 1, 1, buffering = 3)
    let dV = make_view(addr d[0], make_layout((int(M), int(N)), (int(N), 1)))
    let cV = make_view(addr c[0], make_layout((int(M), int(N)), (int(N), 1)))
    let aV = make_view(addr a[0], make_layout((int(M), int(K)), (int(K), 1)))
    let bV = make_view(addr b[0], make_layout((int(N), int(K)), (int(K), 1)))
    gemm(mma, dV, alpha, aV, bV, beta, cV)

  proc gemmPipelined3x1Bf16StageFallbackA(
      d: ptr UncheckedArray[float32], a, b: ptr UncheckedArray[bfloat16], c: ptr UncheckedArray[float32],
      M, N, K: int32, alpha, beta: float32) {.global.} =
    const mma = tiledMma(float32, bfloat16, bfloat16, 16, 8, 16, 3, 1, 1)
    let dV = make_view(addr d[0], make_layout((int(M), int(N)), (int(N), 1)))
    let cV = make_view(addr c[0], make_layout((int(M), int(N)), (int(N), 1)))
    let aV = make_view(addr a[0], make_layout((int(M), int(K)), (int(K), 1)))
    let bV = make_view(addr b[0], make_layout((int(N), int(K)), (int(K), 1)))
    gemm(mma, dV, alpha, aV, bV, beta, cV)

  proc gemmPipelined1x3F16StageFallbackB(
      d: ptr UncheckedArray[float32], a, b: ptr UncheckedArray[float16], c: ptr UncheckedArray[float32],
      M, N, K: int32, alpha, beta: float32) {.global.} =
    const mma = tiledMma(float32, float16, float16, 16, 8, 16, 1, 3, 1)
    let dV = make_view(addr d[0], make_layout((int(M), int(N)), (int(N), 1)))
    let cV = make_view(addr c[0], make_layout((int(M), int(N)), (int(N), 1)))
    let aV = make_view(addr a[0], make_layout((int(M), int(K)), (int(K), 1)))
    let bV = make_view(addr b[0], make_layout((int(N), int(K)), (int(K), 1)))
    gemm(mma, dV, alpha, aV, bV, beta, cV)

  proc gemmPipelined1x1F16StageFallbackK(
      d: ptr UncheckedArray[float32], a, b: ptr UncheckedArray[float16], c: ptr UncheckedArray[float32],
      M, N, K: int32, alpha, beta: float32) {.global.} =
    const mma = tiledMma(float32, float16, float16, 16, 8, 48, 1, 1, 1)
    let dV = make_view(addr d[0], make_layout((int(M), int(N)), (int(N), 1)))
    let cV = make_view(addr c[0], make_layout((int(M), int(N)), (int(N), 1)))
    let aV = make_view(addr a[0], make_layout((int(M), int(K)), (int(K), 1)))
    let bV = make_view(addr b[0], make_layout((int(N), int(K)), (int(K), 1)))
    gemm(mma, dV, alpha, aV, bV, beta, cV)

  proc gemmPipelined2x1Bf16Out(
      d: ptr UncheckedArray[bfloat16], a, b: ptr UncheckedArray[bfloat16], c: ptr UncheckedArray[float32],
      M, N, K, dRowStride, dColStride: int32, alpha, beta: float32) {.global.} =
    const mma = tiledMma(float32, bfloat16, bfloat16, 16, 8, 16, 2, 1, 1)
    let dV = make_view(addr d[0], make_layout((int(M), int(N)), (int(dRowStride), int(dColStride))))
    let cV = make_view(addr c[0], make_layout((int(M), int(N)), (int(N), 1)))
    let aV = make_view(addr a[0], make_layout((int(M), int(K)), (int(K), 1)))
    let bV = make_view(addr b[0], make_layout((int(N), int(K)), (int(K), 1)))
    gemm(mma, dV, alpha, aV, bV, beta, cV)

  proc gemmPipelined2x2F16Out(
      d: ptr UncheckedArray[float16], a, b: ptr UncheckedArray[float16], c: ptr UncheckedArray[float32],
      M, N, K, dRowStride, dColStride: int32, alpha, beta: float32) {.global.} =
    const mma = tiledMma(float32, float16, float16, 16, 8, 16, 2, 2, 1)
    let dV = make_view(addr d[0], make_layout((int(M), int(N)), (int(dRowStride), int(dColStride))))
    let cV = make_view(addr c[0], make_layout((int(M), int(N)), (int(N), 1)))
    let aV = make_view(addr a[0], make_layout((int(M), int(K)), (int(K), 1)))
    let bV = make_view(addr b[0], make_layout((int(N), int(K)), (int(K), 1)))
    gemm(mma, dV, alpha, aV, bV, beta, cV)

  proc gemmPipelined2x1F16OutMultiAtom(
      d: ptr UncheckedArray[float16], a, b: ptr UncheckedArray[float16], c: ptr UncheckedArray[float32],
      M, N, K, dRowStride, dColStride: int32, alpha, beta: float32) {.global.} =
    const mma = tiledMma(float32, float16, float16, 32, 16, 16, 2, 1, 1)
    let dV = make_view(addr d[0], make_layout((int(M), int(N)), (int(dRowStride), int(dColStride))))
    let cV = make_view(addr c[0], make_layout((int(M), int(N)), (int(N), 1)))
    let aV = make_view(addr a[0], make_layout((int(M), int(K)), (int(K), 1)))
    let bV = make_view(addr b[0], make_layout((int(N), int(K)), (int(K), 1)))
    gemm(mma, dV, alpha, aV, bV, beta, cV)

  proc matmulPipelined2x2Bf16Out(
      d: ptr UncheckedArray[bfloat16], a, b: ptr UncheckedArray[bfloat16],
      M, N, K, dRowStride, dColStride: int32) {.global.} =
    const mma = tiledMma(float32, bfloat16, bfloat16, 16, 8, 16, 2, 2, 1)
    let dV = make_view(addr d[0], make_layout((int(M), int(N)), (int(dRowStride), int(dColStride))))
    let aV = make_view(addr a[0], make_layout((int(M), int(K)), (int(K), 1)))
    let bV = make_view(addr b[0], make_layout((int(N), int(K)), (int(K), 1)))
    matmul(mma, dV, aV, bV)

proc fillOperand[T, L](ht: var HostTensor[T, L], seed: int) =
  let
    rows = toInt(ht.layout.shape[0])
    cols = toInt(ht.layout.shape[1])
  for r in 0 ..< rows:
    for c in 0 ..< cols:
      let v = float32(((r * 3 + c * 5 + seed) mod 7) - 3)
      ht[r, c] = to(v, T)

proc checkGemmPipelined[E: HwEngine, TIn](
    engine: E,
    _: typedesc[TIn],
    kernel: string,
    Mw, Nw: static int,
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
  let blk = (32 * Mw * Nw, 1)
  if useMatmul:
    engine.launchKernel<<(grid: grid, blk: blk)>>(
      kernel, dDev.data, (aDev.data, bDev.data, int32(M), int32(N), int32(K)))
  else:
    engine.launchKernel<<(grid: grid, blk: blk)>>(
      kernel, dDev.data, (aDev.data, bDev.data, cDev.data,
        int32(M), int32(N), int32(K), alpha, beta))
  engine.copyToHostFromDevice(dHost.data.toOpenArray(0, dHost.len - 1), dDev.data)
  gemm_ref(refHost, alpha, aHost, bHost, beta, cHost)
  assertAllClose(dHost.view(), refHost.view(), rtol = 1e-5, abstol = 1e-3,
    msg = kernel & " " & $TIn & " " & $M & "x" & $N & "x" & $K)

proc checkGemmPipelinedOut[E: HwEngine, TIn, TOut](
    engine: E,
    _: typedesc[TIn],
    _: typedesc[TOut],
    kernel: string,
    Mw, Nw: static int,
    M, N, K: int,
    alpha, beta: float32,
    dStrides: (int, int),
    useMatmul: static bool,
    grid: (int, int),
    rtol, abstol: float64) =
  var
    aHost = makeHostTensor(TIn, (M, K), (K, 1))
    bHost = makeHostTensor(TIn, (N, K), (K, 1))
    cHost = makeHostTensor(float32, (M, N), (N, 1))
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
  let blk = (32 * Mw * Nw, 1)
  let (dr, dc) = dStrides
  if useMatmul:
    engine.launchKernel<<(grid: grid, blk: blk)>>(
      kernel, dDev.data, (aDev.data, bDev.data, int32(M), int32(N), int32(K),
        int32(dr), int32(dc)))
  else:
    engine.launchKernel<<(grid: grid, blk: blk)>>(
      kernel, dDev.data, (aDev.data, bDev.data, cDev.data,
        int32(M), int32(N), int32(K), int32(dr), int32(dc), alpha, beta))
  engine.copyToHostFromDevice(dHost.data.toOpenArray(0, dHost.len - 1), dDev.data)
  gemm_ref(refHost, alpha, aHost, bHost, beta, cHost)
  let got = dHost.to(float32)
  assertAllClose(got.view(), refHost.view(), rtol = rtol, abstol = abstol,
    msg = kernel & " " & $TOut & " " & $M & "x" & $N & "x" & $K &
          " strides " & $dStrides)

proc runTests() =
  var engine = newEngine(runCuda)
  engine.ingest(gemmPipelinedKernels)
  # single-warp default, ragged M/N/K, grid-stride over 12 block tiles
  checkGemmPipelined(engine, bfloat16, "gemmPipelined1x1Bf16S2", 1, 1, 50, 20, 24,
    1.0'f32, 0.0'f32, false, (1, 1))
  # 2-warp CTA, alpha and beta epilogue, grid-stride over 6 block tiles
  checkGemmPipelined(engine, bfloat16, "gemmPipelined2x1Bf16S2", 2, 1, 64, 24, 32,
    0.5'f32, 1.5'f32, false, (1, 1))
  # 4-warp CTA matmul, sentinel D must be overwritten and C ignored
  checkGemmPipelined(engine, bfloat16, "matmulPipelined2x2Bf16S2", 2, 2, 64, 48, 32,
    1.0'f32, 0.0'f32, true, (1, 1))
  # 2-warp CTA multi-atom per-warp tile, ragged M/N/K
  checkGemmPipelined(engine, float16, "gemmPipelined2x1F16MultiAtomS2", 2, 1, 70, 20, 24,
    2.0'f32, 0.5'f32, false, (2, 2))
  # 4-warp CTA triple-buffered ragged M/N/K with alpha and beta
  checkGemmPipelined(engine, float16, "gemmPipelined2x2F16S3", 2, 2, 50, 20, 24,
    0.5'f32, 1.5'f32, false, (2, 2))
  # 2-warp CTA quadruple-buffered grid-stride coverage
  checkGemmPipelined(engine, bfloat16, "gemmPipelined2x1Bf16S4", 2, 1, 64, 24, 32,
    1.0'f32, 0.0'f32, false, (1, 2))

  # F2-swizzled Kb=32 stage stride, triple buffering, ragged K across two k-tiles
  checkGemmPipelined(engine, bfloat16, "gemmPipelined2x1Bf16K32S3", 2, 1, 64, 24, 56,
    1.0'f32, 0.0'f32, false, (1, 1))
  # non-power-of-two block M uses LayoutRight A stages and F2 B stages
  checkGemmPipelined(engine, bfloat16, "gemmPipelined3x1Bf16StageFallbackA", 3, 1, 100, 20, 24,
    0.5'f32, 1.5'f32, false, (1, 1))
  # non-power-of-two block N uses F2 A stages and LayoutRight B stages
  checkGemmPipelined(engine, float16, "gemmPipelined1x3F16StageFallbackB", 1, 3, 50, 50, 24,
    0.5'f32, 1.5'f32, false, (2, 2))
  # non-power-of-two Kb uses LayoutRight stages for both operands
  checkGemmPipelined(engine, float16, "gemmPipelined1x1F16StageFallbackK", 1, 1, 50, 20, 72,
    2.0'f32, 0.5'f32, false, (1, 1))

  # 16-bit output, full interior warp tiles take the packed store fast path
  checkGemmPipelinedOut(engine, bfloat16, bfloat16, "gemmPipelined2x1Bf16Out", 2, 1,
    64, 24, 32, 0.5'f32, 1.5'f32, (24, 1), false, (1, 1), 2e-2, 2e-2)
  checkGemmPipelinedOut(engine, float16, float16, "gemmPipelined2x2F16Out", 2, 2,
    64, 48, 32, 0.5'f32, 1.5'f32, (48, 1), false, (1, 1), 1e-2, 1e-2)
  checkGemmPipelinedOut(engine, float16, float16, "gemmPipelined2x1F16OutMultiAtom", 2, 1,
    64, 32, 32, 1.0'f32, 0.0'f32, (32, 1), false, (1, 1), 1e-2, 1e-2)
  # ragged edges fall back to guarded stores on partial warp tiles
  checkGemmPipelinedOut(engine, bfloat16, bfloat16, "gemmPipelined2x1Bf16Out", 2, 1,
    50, 20, 24, 1.0'f32, 0.0'f32, (20, 1), false, (1, 1), 2e-2, 2e-2)
  checkGemmPipelinedOut(engine, float16, float16, "gemmPipelined2x2F16Out", 2, 2,
    50, 20, 24, 0.5'f32, 1.5'f32, (20, 1), false, (2, 2), 1e-2, 1e-2)
  checkGemmPipelinedOut(engine, float16, float16, "gemmPipelined2x1F16OutMultiAtom", 2, 1,
    70, 20, 24, 2.0'f32, 0.5'f32, (20, 1), false, (2, 2), 1e-2, 1e-2)
  # odd M stride leaves half the lanes unaligned and uses the store fallback
  checkGemmPipelinedOut(engine, bfloat16, bfloat16, "gemmPipelined2x1Bf16Out", 2, 1,
    64, 24, 32, 1.0'f32, 0.0'f32, (25, 1), false, (1, 1), 2e-2, 2e-2)
  checkGemmPipelinedOut(engine, float16, float16, "gemmPipelined2x2F16Out", 2, 2,
    64, 48, 32, 1.0'f32, 1.0'f32, (49, 1), false, (1, 1), 1e-2, 1e-2)
  # column-major destination strides take the store fallback
  checkGemmPipelinedOut(engine, bfloat16, bfloat16, "gemmPipelined2x1Bf16Out", 2, 1,
    64, 24, 32, 1.0'f32, 0.0'f32, (1, 64), false, (1, 1), 2e-2, 2e-2)
  # matmul 16-bit output, full interior and ragged
  checkGemmPipelinedOut(engine, bfloat16, bfloat16, "matmulPipelined2x2Bf16Out", 2, 2,
    64, 48, 32, 1.0'f32, 0.0'f32, (48, 1), true, (1, 1), 2e-2, 2e-2)
  checkGemmPipelinedOut(engine, bfloat16, bfloat16, "matmulPipelined2x2Bf16Out", 2, 2,
    50, 20, 24, 1.0'f32, 0.0'f32, (20, 1), true, (2, 2), 2e-2, 2e-2)

when isMainModule:
  runTests()
