## SM75 ldmatrix shared to register tile load
##
## Test that tile load from shared storage returns exact ldmatrix fragments
## for plain and F2-swizzled bfloat16 layouts.
##
## Run:
##   nim c -r --hints:off --warnings:off \
##     --outdir:build/tests/hardware --nimcache:nimcache/tests/hardware \
##     workspace/ceramic/tests/hardware/nvidia_ldmatrix_load.nim

import workspace/crucible
import workspace/ceramic/src/int_tuples
import workspace/ceramic/src/layout_algebra
import workspace/ceramic/src/tensors
import workspace/ceramic/src/tile_algebra

const ldsmLoadKernels = cuda:

  proc plainALoad(outp: ptr UncheckedArray[float32]) {.global.} =
    const mma = tiledMma(float32, bfloat16, bfloat16, 16, 8, 16)
    const tvmA = mma.getThreadValueMap(opA)
    var s {.smem, align(16).}: tile(bfloat16, make_layout((16, 16), LayoutRight))
    let lane = getLocalThreadID()
    for i in countup(lane, 256 - 1, 32):
      s.data[i] = toBf16(float32(i))
    syncthreads()
    var rA: tile(bfloat16, mma.getMmaLayout(opA))
    rA.load(s(_, _), tvmA, lane, (0, 0))
    for i in 0 ..< 8:
      outp[lane * 8 + i] = toBf32(rA.data[i])

  proc plainBLoad(outp: ptr UncheckedArray[float32]) {.global.} =
    const mma = tiledMma(float32, bfloat16, bfloat16, 16, 8, 16)
    const tvmB = mma.getThreadValueMap(opB)
    var s {.smem, align(16).}: tile(bfloat16, make_layout((8, 16), LayoutRight))
    let lane = getLocalThreadID()
    for i in countup(lane, 128 - 1, 32):
      s.data[i] = toBf16(float32(i))
    syncthreads()
    var rB: tile(bfloat16, mma.getMmaLayout(opB))
    rB.load(s(_, _), tvmB, lane, (0, 0))
    for i in 0 ..< 4:
      outp[lane * 4 + i] = toBf32(rB.data[i])

  proc swizzledALoad(outp: ptr UncheckedArray[float32], src: ptr UncheckedArray[bfloat16], num_threads: int32) {.global.} =
    const mma = tiledMma(float32, bfloat16, bfloat16, 16, 8, 16)
    const tvmA = mma.getThreadValueMap(opA)
    var buf {.smem, align(16).}: array[256, bfloat16]
    let sw = make_view_smem(addr buf[0], make_layout((16, 16), (F2[24](), F2[1]())))
    let sv = make_view(addr src[0], make_layout((16, 16), LayoutRight))
    let lane = getLocalThreadID()
    loadAsync(sw, sv, (0, 0), lane, int(num_threads))
    loadAsyncCommit()
    loadAsyncWait(0)
    syncthreads()
    var rA: tile(bfloat16, mma.getMmaLayout(opA))
    rA.load(sw, tvmA, lane, (0, 0))
    for i in 0 ..< 8:
      outp[lane * 8 + i] = toBf32(rA.data[i])

  proc swizzledBLoad(outp: ptr UncheckedArray[float32], src: ptr UncheckedArray[bfloat16], num_threads: int32) {.global.} =
    const mma = tiledMma(float32, bfloat16, bfloat16, 16, 8, 16)
    const tvmB = mma.getThreadValueMap(opB)
    var buf {.smem, align(16).}: array[512, bfloat16]
    let sw = make_view_smem(addr buf[0], make_layout((8, 64), (F2[72](), F2[1]())))
    let sv = make_view(addr src[0], make_layout((8, 64), LayoutRight))
    let lane = getLocalThreadID()
    loadAsync(sw, sv, (0, 0), lane, int(num_threads))
    loadAsyncCommit()
    loadAsyncWait(0)
    syncthreads()
    var rB: tile(bfloat16, mma.getMmaLayout(opB))
    rB.load(sw, tvmB, lane, (0, 0))
    for i in 0 ..< 4:
      outp[lane * 4 + i] = toBf32(rB.data[i])

proc checkA(got: array[256, float32]) =
  for lane in 0 ..< 32:
    let mLo = lane div 4
    let mHi = mLo + 8
    let kLo = 2 * (lane mod 4)
    doAssert got[lane * 8 + 0] == float32(mLo * 16 + kLo)
    doAssert got[lane * 8 + 1] == float32(mLo * 16 + kLo + 1)
    doAssert got[lane * 8 + 2] == float32(mHi * 16 + kLo)
    doAssert got[lane * 8 + 3] == float32(mHi * 16 + kLo + 1)
    doAssert got[lane * 8 + 4] == float32(mLo * 16 + kLo + 8)
    doAssert got[lane * 8 + 5] == float32(mLo * 16 + kLo + 9)
    doAssert got[lane * 8 + 6] == float32(mHi * 16 + kLo + 8)
    doAssert got[lane * 8 + 7] == float32(mHi * 16 + kLo + 9)

proc checkB(got: array[128, float32], stride: int) =
  for lane in 0 ..< 32:
    let n = lane div 4
    let kLo = 2 * (lane mod 4)
    doAssert got[lane * 4 + 0] == float32(n * stride + kLo)
    doAssert got[lane * 4 + 1] == float32(n * stride + kLo + 1)
    doAssert got[lane * 4 + 2] == float32(n * stride + kLo + 8)
    doAssert got[lane * 4 + 3] == float32(n * stride + kLo + 9)

proc runTests() =
  var engine = newEngine(runCuda)
  engine.ingest(ldsmLoadKernels)
  let oDev = engine.allocDevice(float32, 256)

  var gotA: array[256, float32]
  engine.launchKernel<<(grid: (1, 1), blk: (32, 1))>>("plainALoad", oDev, ())
  engine.copyToHostFromDevice(gotA, oDev)
  checkA(gotA)

  var gotB: array[128, float32]
  engine.launchKernel<<(grid: (1, 1), blk: (32, 1))>>("plainBLoad", oDev, ())
  engine.copyToHostFromDevice(gotB, oDev)
  checkB(gotB, 16)

  var src256: array[256, bfloat16]
  for r in 0 ..< 16:
    for c in 0 ..< 16:
      src256[r * 16 + c] = toBf16(float32(r * 16 + c))
  let s256 = engine.allocDevice(bfloat16, 256)
  engine.copyToDeviceFromHost(s256, src256)
  engine.launchKernel<<(grid: (1, 1), blk: (32, 1))>>("swizzledALoad", oDev, (s256, 32'i32))
  engine.copyToHostFromDevice(gotA, oDev)
  checkA(gotA)

  var src512: array[512, bfloat16]
  for r in 0 ..< 8:
    for c in 0 ..< 64:
      src512[r * 64 + c] = toBf16(float32(r * 16 + c))
  let s512 = engine.allocDevice(bfloat16, 512)
  engine.copyToDeviceFromHost(s512, src512)
  engine.launchKernel<<(grid: (1, 1), blk: (32, 1))>>("swizzledBLoad", oDev, (s512, 32'i32))
  engine.copyToHostFromDevice(gotB, oDev)
  checkB(gotB, 16)

when isMainModule:
  runTests()
