## Warp-local ldmatrix fragment loads
##
## Test that each warp of a (2, 2) CTA loads its own fragment from a shared
## block stage through warp-local lane and per-warp tile coordinates.
##
## Run:
##   nim c -r --hints:off --warnings:off \
##     --outdir:build/tests/hardware --nimcache:nimcache/tests/hardware \
##     workspace/ceramic/tests/hardware/nvidia_ldmatrix_warp.nim

import workspace/crucible
import workspace/ceramic/src/int_tuples
import workspace/ceramic/src/layout_algebra
import workspace/ceramic/src/tensors
import workspace/ceramic/src/tile_algebra

const warpLoadKernel = cuda:

  proc warpLocalLoad(outp: ptr UncheckedArray[float32], srcA, srcB: ptr UncheckedArray[float16], numThreads: int32) {.global.} =
    const mma = tiledMma(float32, float16, float16, 16, 8, 16, 2, 2, 1)
    const tvmA = mma.getThreadValueMap(opA)
    const tvmB = mma.getThreadValueMap(opB)
    var sA {.smem, align(16).}: tile(float16, make_layout((32, 16), LayoutRight))
    var sB {.smem, align(16).}: tile(float16, make_layout((16, 16), LayoutRight))
    var sBphys {.smem, align(16).}: tile(float16, make_layout((16, 16), LayoutRight))
    let thr = getLocalThreadID()
    let svA = make_view(addr srcA[0], make_layout((32, 16), LayoutRight))
    let svB = make_view(addr srcB[0], make_layout((16, 16), LayoutRight))
    loadAsync(sA(_, _), svA, (0, 0), thr, int(numThreads))
    loadAsync(sB(_, _), svB, (0, 0), thr, int(numThreads))
    loadAsync(sBphys(_, _), svB, (0, 0), thr, int(numThreads))
    loadAsyncCommit()
    loadAsyncWait(0)
    syncthreads()
    let lane = thr mod 32
    let (wr, wc) = mma.getWarpCoord(thr)
    var rA: tile(float16, mma.getMmaLayout(opA))
    var rB: tile(float16, mma.getMmaLayout(opB))
    var rBtrans: tile(float16, mma.getMmaLayout(opB))
    rA.load(sA(_, _), tvmA, lane, (wr, 0))
    rB.load(sB(_, _), tvmB, lane, (wc, 0))
    let bPhysView = sBphys(_, _).transpose(0, 1)
    rBtrans.load(bPhysView, tvmB, lane, (wc, 0))
    for i in 0 ..< 8:
      outp[thr * 8 + i] = toFp32(rA.data[i])
    const bBase = 128 * 8
    for i in 0 ..< 4:
      outp[bBase + thr * 4 + i] = toFp32(rB.data[i])
      outp[bBase + 128 * 4 + thr * 4 + i] = toFp32(rBtrans.data[i])

proc checkWarpFragments(got: array[2048, float32]) =
  for thr in 0 ..< 128:
    let warpId = thr div 32
    let lane = thr mod 32
    let wr = warpId mod 2
    let wc = warpId div 2
    let mLo = lane div 4
    let mHi = mLo + 8
    let kLo = 2 * (lane mod 4)
    let baseM = wr * 16
    doAssert got[thr * 8 + 0] == float32((baseM + mLo) * 16 + kLo)
    doAssert got[thr * 8 + 1] == float32((baseM + mLo) * 16 + kLo + 1)
    doAssert got[thr * 8 + 2] == float32((baseM + mHi) * 16 + kLo)
    doAssert got[thr * 8 + 3] == float32((baseM + mHi) * 16 + kLo + 1)
    doAssert got[thr * 8 + 4] == float32((baseM + mLo) * 16 + kLo + 8)
    doAssert got[thr * 8 + 5] == float32((baseM + mLo) * 16 + kLo + 9)
    doAssert got[thr * 8 + 6] == float32((baseM + mHi) * 16 + kLo + 8)
    doAssert got[thr * 8 + 7] == float32((baseM + mHi) * 16 + kLo + 9)
    let n = wc * 8 + lane div 4
    const bBase = 128 * 8
    doAssert got[bBase + thr * 4 + 0] == float32(n * 16 + kLo)
    doAssert got[bBase + thr * 4 + 1] == float32(n * 16 + kLo + 1)
    doAssert got[bBase + thr * 4 + 2] == float32(n * 16 + kLo + 8)
    doAssert got[bBase + thr * 4 + 3] == float32(n * 16 + kLo + 9)
    const tBase = 128 * 8 + 128 * 4
    doAssert got[tBase + thr * 4 + 0] == float32(kLo * 16 + n)
    doAssert got[tBase + thr * 4 + 1] == float32((kLo + 1) * 16 + n)
    doAssert got[tBase + thr * 4 + 2] == float32((kLo + 8) * 16 + n)
    doAssert got[tBase + thr * 4 + 3] == float32((kLo + 9) * 16 + n)

proc runTests() =
  var srcA: array[32 * 16, float16]
  for r in 0 ..< 32:
    for c in 0 ..< 16:
      srcA[r * 16 + c] = toFp16(float32(r * 16 + c))
  var srcB: array[16 * 16, float16]
  for r in 0 ..< 16:
    for c in 0 ..< 16:
      srcB[r * 16 + c] = toFp16(float32(r * 16 + c))
  var engine = newEngine(runCuda)
  engine.ingest(warpLoadKernel)
  let aDev = engine.allocDevice(float16, srcA.len)
  let bDev = engine.allocDevice(float16, srcB.len)
  engine.copyToDeviceFromHost(aDev, srcA)
  engine.copyToDeviceFromHost(bDev, srcB)
  let oDev = engine.allocDevice(float32, 2048)
  engine.launchKernel<<(grid: (1, 1), blk: (128, 1))>>("warpLocalLoad", oDev, (aDev, bDev, 128'i32))
  var got: array[2048, float32]
  engine.copyToHostFromDevice(got, oDev)
  checkWarpFragments(got)

when isMainModule:
  runTests()
