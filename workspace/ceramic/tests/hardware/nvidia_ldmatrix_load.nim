## SM75 ldmatrix shared to register tile load
##
## Test that tile load from shared storage returns exact ldmatrix fragments
## for plain and F2-swizzled bfloat16 layouts, including row-major B(K,N) through
## a transposed shared view and the trans ldmatrix atoms.
## Test that a shared load outside ldmatrix support pads out-of-bounds reads with `padWith`.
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

  proc rowMajorBLoad(outp: ptr UncheckedArray[float32], src: ptr UncheckedArray[bfloat16], num_threads: int32) {.global.} =
    const mma = tiledMma(float32, bfloat16, bfloat16, 16, 8, 16)
    const tvmB = mma.getThreadValueMap(opB)
    var buf {.smem, align(16).}: array[128, bfloat16]
    let dst = make_view_smem(addr buf[0], make_layout((16, 8), LayoutRight))
    let sv = make_view(addr src[0], make_layout((16, 8), LayoutRight))
    let lane = getLocalThreadID()
    loadAsync(dst, sv, (0, 0), lane, int(num_threads))
    loadAsyncCommit()
    loadAsyncWait(0)
    syncthreads()
    var rB: tile(bfloat16, mma.getMmaLayout(opB))
    rB.load(dst.transpose(0, 1), tvmB, lane, (0, 0))
    for i in 0 ..< 4:
      outp[lane * 4 + i] = toBf32(rB.data[i])

  proc swizzledRowMajorBLoad(outp: ptr UncheckedArray[float32], src: ptr UncheckedArray[bfloat16], num_threads: int32) {.global.} =
    const mma = tiledMma(float32, bfloat16, bfloat16, 16, 8, 16)
    const tvmB = mma.getThreadValueMap(opB)
    var buf {.smem, align(16).}: array[1024, bfloat16]
    let dst = make_view_smem(addr buf[0], make_layout((16, 64), (F2[72](), F2[1]())))
    let sv = make_view(addr src[0], make_layout((16, 64), LayoutRight))
    let lane = getLocalThreadID()
    loadAsync(dst, sv, (0, 0), lane, int(num_threads))
    loadAsyncCommit()
    loadAsyncWait(0)
    syncthreads()
    var rB: tile(bfloat16, mma.getMmaLayout(opB))
    rB.load(dst.transpose(0, 1), tvmB, lane, (0, 0))
    for i in 0 ..< 4:
      outp[lane * 4 + i] = toBf32(rB.data[i])

  proc fallbackPadLoad(outp: ptr UncheckedArray[float32], rows, cols: int32) {.global.} =
    const mma = tiledMma(float32, bfloat16, bfloat16, 16, 8, 16)
    const tvmA = mma.getThreadValueMap(opA)
    const tvmUnsupported = toThreadValueMap(tvmA.layout, (12, 16))
    let lane = getLocalThreadID()
    var buf32 {.smem, align(16).}: array[512, float32]
    var buf16 {.smem, align(16).}: array[512, bfloat16]
    let s32 = make_view_smem(addr buf32[0], make_layout((int(rows), int(cols)), (int(cols), 1)))
    let s16 = make_view_smem(addr buf16[0], make_layout((int(rows), int(cols)), (int(cols), 1)))
    for i in countup(lane, 512 - 1, 32):
      buf32[i] = zero(float32)
      buf16[i] = zero(bfloat16)
    syncthreads()
    var r32: tile(float32, mma.getMmaLayout(opA))
    r32.load(s32, tvmA, lane, (0, 1), padWith = float32(-7.0))
    let r16 = tile(bfloat16, mma.getMmaLayout(opA)).load(
      s16, tvmUnsupported, lane, (0, 1), padWith = toBf16(float32(-7.0)))
    for i in 0 ..< 8:
      outp[lane * 8 + i] = r32.data[i]
      outp[256 + lane * 8 + i] = toBf32(r16.data[i])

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

proc checkRowMajorB(got: array[128, float32]) =
  for lane in 0 ..< 32:
    let n = lane div 4
    let kLo = 2 * (lane mod 4)
    doAssert got[lane * 4 + 0] == float32(kLo * 8 + n)
    doAssert got[lane * 4 + 1] == float32((kLo + 1) * 8 + n)
    doAssert got[lane * 4 + 2] == float32((kLo + 8) * 8 + n)
    doAssert got[lane * 4 + 3] == float32((kLo + 9) * 8 + n)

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

  var src128: array[128, bfloat16]
  for k in 0 ..< 16:
    for n in 0 ..< 8:
      src128[k * 8 + n] = toBf16(float32(k * 8 + n))
  let s128 = engine.allocDevice(bfloat16, 128)
  engine.copyToDeviceFromHost(s128, src128)
  engine.launchKernel<<(grid: (1, 1), blk: (32, 1))>>("rowMajorBLoad", oDev, (s128, 32'i32))
  engine.copyToHostFromDevice(gotB, oDev)
  checkRowMajorB(gotB)

  var src1024: array[1024, bfloat16]
  for k in 0 ..< 16:
    for n in 0 ..< 64:
      if n < 8:
        src1024[k * 64 + n] = toBf16(float32(k * 8 + n))
      else:
        src1024[k * 64 + n] = toBf16(float32(-1.0))
  let s1024 = engine.allocDevice(bfloat16, 1024)
  engine.copyToDeviceFromHost(s1024, src1024)
  for i in 0 ..< gotB.len:
    gotB[i] = -1'f32
  engine.copyToDeviceFromHost(oDev, gotB)
  engine.launchKernel<<(grid: (1, 1), blk: (32, 1))>>("swizzledRowMajorBLoad", oDev, (s1024, 32'i32))
  engine.copyToHostFromDevice(gotB, oDev)
  checkRowMajorB(gotB)

  let oPad = engine.allocDevice(float32, 512)
  var gotPad: array[512, float32]
  engine.launchKernel<<(grid: (1, 1), blk: (32, 1))>>("fallbackPadLoad", oPad, (32'i32, 16'i32))
  engine.copyToHostFromDevice(gotPad, oPad)
  for i in 0 ..< 512:
    doAssert gotPad[i] == float32(-7.0), "shared fallback load did not pad out-of-bounds reads"

when isMainModule:
  runTests()
