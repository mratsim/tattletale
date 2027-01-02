## Multi-warp CTA geometry
##
## Test that TiledMma block tiles scale by the warp grid and that warp
## coordinates use M-fastest order.
##
## Run:
##   nim c -r --hints:off --warnings:off \
##     --outdir:build/tests/hardware --nimcache:nimcache/tests/hardware \
##     workspace/ceramic/tests/hardware/nvidia_warp_geometry.nim

import workspace/crucible
import workspace/ceramic/src/tile_algebra

const geometryKernels = cuda:

  proc warpGeometry2x2(outp: ptr UncheckedArray[int32], m, n: int32) {.global.} =
    const mma = tiledMma(float32, bfloat16, bfloat16, 16, 8, 16, 2, 2, 1)
    static:
      doAssert mma.MT == 16 and mma.NT == 8 and mma.KT == 16
      doAssert mma.Mw == 2 and mma.Nw == 2 and mma.Kw == 1
      doAssert mma.Mb == 32 and mma.Nb == 16 and mma.Kb == 16
    let thr = getLocalThreadID()
    let (wr, wc) = mma.getWarpCoord(thr)
    let (wM, wN) = mma.getWarpTileCoord(int(m), int(n), thr)
    outp[thr * 4 + 0] = int32(wr)
    outp[thr * 4 + 1] = int32(wc)
    outp[thr * 4 + 2] = int32(wM)
    outp[thr * 4 + 3] = int32(wN)

  proc warpGeometry2x1(outp: ptr UncheckedArray[int32], m, n: int32) {.global.} =
    const mma = tiledMma(float32, bfloat16, bfloat16, 16, 8, 16, 2, 1, 1)
    static:
      doAssert mma.Mw == 2 and mma.Nw == 1
      doAssert mma.Mb == 32 and mma.Nb == 8 and mma.Kb == 16
    let thr = getLocalThreadID()
    let (wr, wc) = mma.getWarpCoord(thr)
    let (wM, wN) = mma.getWarpTileCoord(int(m), int(n), thr)
    outp[thr * 4 + 0] = int32(wr)
    outp[thr * 4 + 1] = int32(wc)
    outp[thr * 4 + 2] = int32(wM)
    outp[thr * 4 + 3] = int32(wN)

  proc warpGeometry1x1(outp: ptr UncheckedArray[int32], m, n: int32) {.global.} =
    const mma = tiledMma(float32, bfloat16, bfloat16, 16, 8, 16)
    static:
      doAssert mma.Mw == 1 and mma.Nw == 1 and mma.Kw == 1
      doAssert mma.Mb == 16 and mma.Nb == 8 and mma.Kb == 16
    let thr = getLocalThreadID()
    let (wr, wc) = mma.getWarpCoord(thr)
    let (wM, wN) = mma.getWarpTileCoord(int(m), int(n), thr)
    outp[thr * 4 + 0] = int32(wr)
    outp[thr * 4 + 1] = int32(wc)
    outp[thr * 4 + 2] = int32(wM)
    outp[thr * 4 + 3] = int32(wN)

proc checkGeometry(mw, nw, m, n: int, got: array[512, int32]) =
  for thr in 0 ..< mw * nw * 32:
    let warpId = thr div 32
    let wr = warpId mod mw
    let wc = warpId div mw
    doAssert got[thr * 4 + 0] == int32(wr),
      "warp row mismatch at thread " & $thr
    doAssert got[thr * 4 + 1] == int32(wc),
      "warp column mismatch at thread " & $thr
    doAssert got[thr * 4 + 2] == int32(m * mw + wr),
      "warp tile row mismatch at thread " & $thr
    doAssert got[thr * 4 + 3] == int32(n * nw + wc),
      "warp tile column mismatch at thread " & $thr

proc runTests() =
  var engine = newEngine(runCuda)
  engine.ingest(geometryKernels)
  var got: array[512, int32]
  let dev = engine.allocDevice(int32, 512)

  engine.launchKernel<<(grid: (1, 1), blk: (128, 1))>>("warpGeometry2x2", dev, (3'i32, 2'i32))
  engine.copyToHostFromDevice(got, dev)
  checkGeometry(2, 2, 3, 2, got)

  engine.launchKernel<<(grid: (1, 1), blk: (64, 1))>>("warpGeometry2x1", dev, (3'i32, 2'i32))
  engine.copyToHostFromDevice(got, dev)
  checkGeometry(2, 1, 3, 2, got)

  engine.launchKernel<<(grid: (1, 1), blk: (32, 1))>>("warpGeometry1x1", dev, (3'i32, 2'i32))
  engine.copyToHostFromDevice(got, dev)
  checkGeometry(1, 1, 3, 2, got)

when isMainModule:
  runTests()
