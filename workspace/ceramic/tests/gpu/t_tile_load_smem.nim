## Tile.load over a smem-backed TensorView on CUDA
##
## Test that Tile.load over a smem-backed TensorView computes the tile GEMM on CUDA alongside device views and var TensorView fills.
##
## Run:
##   nim c -r --hints:off --warnings:off \
##     --outdir:build/tests --nimcache:nimcache/tests \
##     workspace/ceramic/tests/gpu/t_tile_load_smem.nim

import workspace/crucible
import workspace/ceramic/src/int_tuples
import workspace/ceramic/src/layout_algebra
import workspace/ceramic/src/tensors
import workspace/ceramic/src/tile_algebra
import workspace/ceramic/src/kernels/k_layout_gemm
import workspace/ceramic/src/kernels/k_layout_fillwith_gpu
import workspace/ceramic/src/hardware/h_mma_registry
import workspace/ceramic/tests/ceramic_testutils

proc firstValue[T, L](src: TensorView[T, L]): T =
  src.data[src.offset]

const smemTileKernel = cuda:
  proc smemTileGemmKernel(
      D: ptr UncheckedArray[float32],
      D2: ptr UncheckedArray[float32],
      A: ptr UncheckedArray[uint32],
      B: ptr UncheckedArray[uint32],
      probe: ptr UncheckedArray[float32]) {.global.} =
    const mma = TiledMma[float32, uint32, uint32, 32, 16, 16](
      atom: SM80_16x8x8_F32TF32TF32F32_TN)
    const tvmA = mma.getThreadValueMap(opA)
    const tvmB = mma.getThreadValueMap(opB)
    const tvmC = mma.getThreadValueMap(opC)
    const regA = mma.getMmaLayout(opA)
    const regB = mma.getMmaLayout(opB)
    const regC = mma.getMmaLayout(opC)
    let rows = int(mma.MT)
    let bRows = int(mma.NT)
    let cols = int(mma.KT)
    let nRows = int(mma.MT)
    let nCols = int(mma.NT)
    let pad = 48
    var stageA {.smem.}: array[2 * 32 * 48, uint32]
    var stageB {.smem.}: array[2 * 16 * 48, uint32]
    var fillScratch {.smem.}: array[4, uint32]
    var fillView = make_view(addr fillScratch[0], make_layout((4,), (1,)))
    let thrID = getLocalThreadID()
    for r in 0 ..< rows:
      for c in 0 ..< cols:
        stageA[r * pad + c] = A[r * cols + c]
    for r in 0 ..< bRows:
      for c in 0 ..< cols:
        stageB[r * pad + c] = B[r * cols + c]
    if thrID == 0:
      fillWith(fillView, 9'u32)
    threadgroup_barrier()
    let aStage = make_view(addr stageA[0],
      make_layout((2, rows, cols), (rows * pad, pad, 1)))
    let bStage = make_view(addr stageB[0],
      make_layout((2, bRows, cols), (bRows * pad, pad, 1)))
    let slot = 0
    let aSlice = aStage(slot, _, _)
    let bSlice = bStage(slot, _, _)
    let probeSlice = aStage(1, _, _)
    let id = probeSlice.getIdentityLayout()
    let divided = probeSlice.logical_divide(tvmA.layout)
    if thrID == 0:
      probe[0] = cast[float32](firstValue(aSlice))
      probe[1] = float32(id.shape[0])
      probe[2] = float32(id.shape[1])
      probe[3] = float32(divided.offset)
      probe[4] = float32(probeSlice.getOffset())
      probe[5] = float32(divided.size())
      probe[6] = float32(fillView[2])
    let dView = make_view(D, make_layout((nRows, nCols), (nCols, 1)))
    let dView2 = make_view(D2, make_layout((nRows, nCols), (nCols, 1)))
    var rA: tile(uint32, regA)
    var rB: tile(uint32, regB)
    var rD: tile(float32, regC)
    rD.fillWith(zero(float32))
    rA.load(aSlice, tvmA, thrID, (0, 0))
    rB.load(bSlice, tvmB, thrID, (0, 0))
    mma.atom.gemm_tile(rD, rA, rB, rD)
    store(dView, rD, tvmC, thrID, (0, 0))
    let aDevView = make_view(A, make_layout((rows, cols), (cols, 1)))
    let bDevView = make_view(B, make_layout((bRows, cols), (cols, 1)))
    rD.fillWith(zero(float32))
    rA.load(aDevView, tvmA, thrID, (0, 0))
    rB.load(bDevView, tvmB, thrID, (0, 0))
    mma.atom.gemm_tile(rD, rA, rB, rD)
    store(dView2, rD, tvmC, thrID, (0, 0))

func gemmRef(refOut: distinct HostTensor, A, B: distinct HostTensor) =
  let M = 32
  let N = 16
  let K = 16
  for m in 0 ..< M:
    for n in 0 ..< N:
      var acc = 0.0'f32
      for k in 0 ..< K:
        acc += A[m, k] * B[n, k]
      refOut[m, n] = acc

proc runTest() =
  var aHost = makeHostTensor(float32, (32, 16), (16, 1))
  var bHost = makeHostTensor(float32, (16, 16), (16, 1))
  # Small integers are tf32-exact in float32. The kernel stages their bit patterns as uint32.
  for i in 0 ..< aHost.len():
    aHost.data[i] = float32((i mod 7) - 3)
  for i in 0 ..< bHost.len():
    bHost.data[i] = float32((i mod 5) - 2)
  var aBits = makeHostTensor(uint32, (32, 16), (16, 1))
  var bBits = makeHostTensor(uint32, (16, 16), (16, 1))
  for i in 0 ..< aHost.len():
    aBits.data[i] = cast[uint32](aHost.data[i])
  for i in 0 ..< bHost.len():
    bBits.data[i] = cast[uint32](bHost.data[i])
  var dHost = makeHostTensor(float32, (32, 16), (16, 1))
  var dHost2 = makeHostTensor(float32, (32, 16), (16, 1))
  var refHost = makeHostTensor(float32, (32, 16), (16, 1))
  gemmRef(refHost, aHost, bHost)
  var engine = newEngine(runCuda)
  let aDev = engine.bridge(aBits)
  let bDev = engine.bridge(bBits)
  let dDev = engine.bridge(dHost)
  let dDev2 = engine.bridge(dHost2)
  let probeDev = engine.allocDevice(float32, 7)
  engine.ingest(smemTileKernel)
  engine.launchKernel<<(grid: (1, 1), blk: (32, 1))>>(
    "smemTileGemmKernel", dDev, (dDev2, aDev, bDev, probeDev))
  engine.copyToHostFromDevice(
    dHost.data.toOpenArray(0, dHost.len() - 1), dDev.data)
  engine.copyToHostFromDevice(
    dHost2.data.toOpenArray(0, dHost2.len() - 1), dDev2.data)
  var probe: array[7, float32]
  engine.copyToHostFromDevice(probe, probeDev)
  assertAllClose(dHost.view(), refHost.view(), rtol = 1e-3, abstol = 1e-3,
    msg = "smem Tile.load gemm vs host reference")
  assertAllClose(dHost2.view(), refHost.view(), rtol = 1e-3, abstol = 1e-3,
    msg = "device Tile.load gemm vs host reference")
  let expectedRows = 32.0'f32
  let expectedCols = 16.0'f32
  let expectedSliceOffset = 1.0'f32 * expectedRows * 48.0'f32
  let expectedDividedSize = expectedRows * expectedCols
  doAssert probe[0] == aHost[0, 0],
    "generic proc over smem view: got " & $probe[0]
  doAssert probe[1] == expectedRows,
    "getIdentityLayout row count on probe slice: got " & $probe[1]
  doAssert probe[2] == expectedCols,
    "getIdentityLayout col count on probe slice: got " & $probe[2]
  doAssert probe[3] == expectedSliceOffset,
    "logical_divide offset on probe slice: got " & $probe[3]
  doAssert probe[4] == expectedSliceOffset,
    "getOffset on probe slice: got " & $probe[4]
  doAssert probe[5] == expectedDividedSize,
    "logical_divide size on probe slice: got " & $probe[5]
  doAssert probe[6] == 9.0'f32,
    "fillWith over a var smem-backed view: got " & $probe[6]
  echo "[OK] Tile.load over smem-backed TensorView with mma.atom.gemm_tile"

when isMainModule:
  runTest()
