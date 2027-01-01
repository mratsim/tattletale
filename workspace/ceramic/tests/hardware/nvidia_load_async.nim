## Asynchronous loading verbs on CUDA
##
## Test that `loadAsync` copies scalar-integer and F2-swizzled chunks with exact placement and zero-fills out-of-bounds chunks.
## Test that one commit groups both operands and `loadAsyncWait` drains committed groups at static depth.
## Test that runtime thread counts, thread indices, shapes, offsets, and tile coordinates are honored with a barrier.
##
## Run:
##   nim c -r --hints:off --warnings:off \
##     --outdir:build/tests/hardware --nimcache:nimcache/tests/hardware \
##     workspace/ceramic/tests/hardware/nvidia_load_async.nim

import workspace/crucible
import workspace/ceramic/src/int_tuples
import workspace/ceramic/src/layout_algebra
import workspace/ceramic/src/tensors
import workspace/ceramic/src/tile_algebra

const inBoundsKernel = cuda:
  proc inBoundsKernel(outp, src: ptr UncheckedArray[float32], rows, cols, stride, num_threads: int32) {.global.} =
    var s {.smem, align(16).}: tile(float32, make_layout((8, 16), LayoutRight))
    let sv = make_view(addr src[0], make_layout((int(rows), int(cols)), (int(stride), 1)))
    loadAsync(s(_, _), sv, (0, 0), getLocalThreadID(), int(num_threads))
    loadAsyncCommit()
    loadAsyncWait(0)
    syncthreads()
    for i in 0 ..< 128:
      outp[i] = s.data[i]

const twoOperandKernel = cuda:
  proc twoOperandKernel(outA, outB, srcA, srcB: ptr UncheckedArray[float32], num_threads: int32) {.global.} =
    var sA {.smem, align(16).}: tile(float32, make_layout((8, 16), LayoutRight))
    var sB {.smem, align(16).}: tile(float32, make_layout((16, 8), LayoutRight))
    let svA = make_view(addr srcA[0], make_layout((8, 16), LayoutRight))
    let svB = make_view(addr srcB[0], make_layout((16, 8), LayoutRight))
    let thr = getLocalThreadID()
    loadAsync(sA(_, _), svA, (0, 0), thr, int(num_threads))
    loadAsync(sB(_, _), svB, (0, 0), thr, int(num_threads))
    loadAsyncCommit()
    loadAsyncWait(0)
    syncthreads()
    for i in 0 ..< 128:
      outA[i] = sA.data[i]
    for i in 0 ..< 128:
      outB[i] = sB.data[i]

const oobKernel = cuda:
  proc oobKernel(outp, src: ptr UncheckedArray[float32], rows, cols, stride, num_threads: int32) {.global.} =
    var s {.smem, align(16).}: tile(float32, make_layout((8, 16), LayoutRight))
    for i in 0 ..< 128:
      s.data[i] = 99.0'f32
    syncthreads()
    let sv = make_view(addr src[0], make_layout((int(rows), int(cols)), (int(stride), 1)))
    loadAsync(s(_, _), sv, (0, 0), getLocalThreadID(), int(num_threads))
    loadAsyncCommit()
    loadAsyncWait(0)
    syncthreads()
    for i in 0 ..< 128:
      outp[i] = s.data[i]

const runtimeOffsetKernel = cuda:
  proc runtimeOffsetKernel(
      outp, src: ptr UncheckedArray[float32],
      dstOffset, dstCols, dstStride, srcOffset, rows, cols, stride, num_threads, tileRow, tileCol: int32) {.global.} =
    var buf {.smem, align(16).}: array[256, float32]
    for i in 0 ..< 256:
      buf[i] = 99.0'f32
    syncthreads()
    let dstL = make_layout((8, int(dstCols)), (int(dstStride), 1))
    let dst = make_view_smem(addr buf[0], dstL, int(dstOffset))
    let sv = make_view(addr src[0],
      make_layout((int(rows), int(cols)), (int(stride), 1)),
      int(srcOffset))
    loadAsync(dst, sv, (int(tileRow), int(tileCol)), getLocalThreadID(), int(num_threads))
    loadAsyncCommit()
    loadAsyncWait(0)
    syncthreads()
    for i in 0 ..< 256:
      outp[i] = buf[i]

const paddedKernel = cuda:
  proc paddedKernel(outp, src: ptr UncheckedArray[float32], rows, cols, stride, num_threads: int32) {.global.} =
    var s {.smem, align(16).}: tile(float32, make_layout((8, 8), (12, 1)))
    for i in 0 ..< 92:
      s.data[i] = 99.0'f32
    syncthreads()
    let sv = make_view(addr src[0], make_layout((int(rows), int(cols)), (int(stride), 1)))
    loadAsync(s(_, _), sv, (0, 0), getLocalThreadID(), int(num_threads))
    loadAsyncCommit()
    loadAsyncWait(0)
    syncthreads()
    for i in 0 ..< 92:
      outp[i] = s.data[i]

const swizzledKernel = cuda:
  proc swizzledKernel(outp, src: ptr UncheckedArray[float32], rows, cols, stride, num_threads: int32) {.global.} =
    var buf {.smem, align(16).}: array[128, float32]
    for i in 0 ..< 128:
      buf[i] = 99.0'f32
    syncthreads()
    let dst = make_view_smem(addr buf[0], make_layout((8, 16), (F2[20](), F2[1]())))
    let sv = make_view(addr src[0], make_layout((int(rows), int(cols)), (int(stride), 1)))
    loadAsync(dst, sv, (0, 0), getLocalThreadID(), int(num_threads))
    loadAsyncCommit()
    loadAsyncWait(0)
    syncthreads()
    for i in 0 ..< 128:
      outp[i] = buf[i]

const twoGroupKernel = cuda:
  proc twoGroupKernel(outp, srcA, srcB: ptr UncheckedArray[float32], num_threads: int32) {.global.} =
    var sA {.smem, align(16).}: tile(float32, make_layout((8, 16), LayoutRight))
    var sB {.smem, align(16).}: tile(float32, make_layout((8, 16), LayoutRight))
    for i in 0 ..< 128:
      sA.data[i] = 99.0'f32
      sB.data[i] = 99.0'f32
    syncthreads()
    let svA = make_view(addr srcA[0], make_layout((8, 16), LayoutRight))
    let svB = make_view(addr srcB[0], make_layout((8, 16), LayoutRight))
    let thr = getLocalThreadID()
    loadAsync(sA(_, _), svA, (0, 0), thr, int(num_threads))
    loadAsyncCommit()
    loadAsync(sB(_, _), svB, (0, 0), thr, int(num_threads))
    loadAsyncCommit()
    loadAsyncWait(1)
    syncthreads()
    for i in 0 ..< 128:
      outp[i] = sA.data[i]
    loadAsyncWait(0)
    syncthreads()
    for i in 0 ..< 128:
      outp[128 + i] = sB.data[i]
      outp[256 + i] = sA.data[i]

static:
  doAssert crucibleCompileTarget == ctCuda, "refusal probes require the CUDA target"

type
  Bytes12 = object
    raw: array[12, uint8]
  Bytes20 = object
    raw: array[20, uint8]

template rejects(expr: untyped) =
  when compiles(expr):
    {.error: "loadAsync must refuse an invalid destination or source".}

proc runRefusalChecks() =
  var plainBuf: array[64, float32]
  let plainView = make_view(addr plainBuf[0], make_layout((4, 16), LayoutRight))
  var smemBuf: array[64, float32]
  let taggedView = make_view_smem(addr smemBuf[0], make_layout((4, 16), LayoutRight))
  rejects(loadAsync(plainView, plainView, (0, 0), 0, 32))
  rejects(loadAsync(taggedView, taggedView, (0, 0), 0, 32))
  let rank1Shared = make_view_smem(addr smemBuf[0], make_layout(16))
  rejects(loadAsync(rank1Shared, plainView, (0, 0), 0, 32))
  rejects(loadAsync(taggedView, make_view(addr plainBuf[0], make_layout(16)), (0, 0), 0, 32))
  let f2Layout = make_layout((4, 16), (F2[1](), F2[9]()))
  let f2Shared = make_view_smem(addr smemBuf[0], f2Layout)
  rejects(loadAsync(f2Shared, plainView, (0, 0), 0, 32))
  let f2BadLast = make_layout((8, 16), (F2[16](), F2[3]()))
  rejects(loadAsync(make_view_smem(addr smemBuf[0], f2BadLast), plainView, (0, 0), 0, 32))
  let f2HighBitLast = make_layout((8, 16), (F2[20](), F2[17]()))
  rejects(loadAsync(make_view_smem(addr smemBuf[0], f2HighBitLast), plainView, (0, 0), 0, 32))
  let f2NonInjective = make_layout((8, 16), (F2[4](), F2[1]()))
  rejects(loadAsync(make_view_smem(addr smemBuf[0], f2NonInjective), plainView, (0, 0), 0, 32))
  let f2HighRow = make_layout((8, 16), (F2[32](), F2[1]()))
  rejects(loadAsync(make_view_smem(addr smemBuf[0], f2HighRow), plainView, (0, 0), 0, 32))
  let f2BadRowGranule = make_layout((8, 16), (F2[18](), F2[1]()))
  rejects(loadAsync(make_view_smem(addr smemBuf[0], f2BadRowGranule), plainView, (0, 0), 0, 32))
  let f2NotPow2 = make_layout((6, 16), (F2[20](), F2[1]()))
  rejects(loadAsync(make_view_smem(addr smemBuf[0], f2NotPow2), plainView, (0, 0), 0, 32))
  let f2Source = make_view(addr plainBuf[0], make_layout((8, 16), (F2[20](), F2[1]())))
  rejects(loadAsync(taggedView, f2Source, (0, 0), 0, 32))
  let leftShared = make_view_smem(addr smemBuf[0], make_layout((4, 16), LayoutLeft))
  rejects(loadAsync(leftShared, plainView, (0, 0), 0, 32))
  var b12: array[64, Bytes12]
  let v12 = make_view(addr b12[0], make_layout((4, 16), LayoutRight))
  rejects(loadAsync(make_view_smem(addr b12[0], make_layout((4, 16), LayoutRight)), v12, (0, 0), 0, 32))
  var b20: array[64, Bytes20]
  let v20 = make_view(addr b20[0], make_layout((4, 16), LayoutRight))
  rejects(loadAsync(make_view_smem(addr b20[0], make_layout((4, 16), LayoutRight)), v20, (0, 0), 0, 32))
  let badShapeShared = make_view_smem(addr smemBuf[0], make_layout((4, 10), LayoutRight))
  rejects(loadAsync(badShapeShared, plainView, (0, 0), 0, 32))
  let badSrcCols = make_view(addr plainBuf[0], make_layout((4, 14), (16, 1)))
  rejects(loadAsync(taggedView, badSrcCols, (0, 0), 0, 32))
  var u8Buf: array[64, uint8]
  let u8View = make_view(addr u8Buf[0], make_layout((4, 16), LayoutRight))
  rejects(loadAsync(taggedView, u8View, (0, 0), 0, 32))
  let badStrideShared = make_view_smem(addr smemBuf[0], make_layout((4, 16), (17, 1)))
  rejects(loadAsync(badStrideShared, plainView, (0, 0), 0, 32))
  let overlapShared = make_view_smem(addr smemBuf[0], make_layout((2, 16), (4, 1)))
  rejects(loadAsync(overlapShared, plainView, (0, 0), 0, 32))
  let broadcastShared = make_view_smem(addr smemBuf[0], make_layout((8, 16), (0, 1)))
  rejects(loadAsync(broadcastShared, plainView, (0, 0), 0, 32))

proc runTests() =
  var engine = newEngine(runCuda)

  block:
    engine.ingest(inBoundsKernel)
    var srcBuf: array[128, float32]
    for i in 0 ..< 128:
      srcBuf[i] = float32(i)
    let sDev = engine.allocDevice(float32, 128)
    engine.copyToDeviceFromHost(sDev, srcBuf)
    let oDev = engine.allocDevice(float32, 128)
    var got: array[128, float32]
    engine.launchKernel<<(grid: (1, 1), blk: (64, 1))>>("inBoundsKernel", oDev, (sDev, 8'i32, 16'i32, 16'i32, 64'i32))
    engine.copyToHostFromDevice(got, oDev)
    for i in 0 ..< 128:
      doAssert got[i] == srcBuf[i],
        "in-bounds tile copy index " & $i & ": got " & $got[i] & " want " & $srcBuf[i]
    engine.launchKernel<<(grid: (1, 1), blk: (32, 1))>>("inBoundsKernel", oDev, (sDev, 8'i32, 16'i32, 16'i32, 32'i32))
    engine.copyToHostFromDevice(got, oDev)
    for i in 0 ..< 128:
      doAssert got[i] == srcBuf[i],
        "in-bounds tile copy with full thread count " & $i & ": got " & $got[i] & " want " & $srcBuf[i]

  block:
    engine.ingest(twoOperandKernel)
    var srcA: array[128, float32]
    var srcB: array[128, float32]
    for i in 0 ..< 128:
      srcA[i] = float32(i)
      srcB[i] = float32(1000 + i)
    let aDev = engine.allocDevice(float32, 128)
    engine.copyToDeviceFromHost(aDev, srcA)
    let bDev = engine.allocDevice(float32, 128)
    engine.copyToDeviceFromHost(bDev, srcB)
    let oADev = engine.allocDevice(float32, 128)
    let oBDev = engine.allocDevice(float32, 128)
    engine.launchKernel<<(grid: (1, 1), blk: (32, 1))>>("twoOperandKernel", oADev, (oBDev, aDev, bDev, 32'i32))
    var gotA: array[128, float32]
    var gotB: array[128, float32]
    engine.copyToHostFromDevice(gotA, oADev)
    engine.copyToHostFromDevice(gotB, oBDev)
    for i in 0 ..< 128:
      doAssert gotA[i] == srcA[i],
        "operand A index " & $i & ": got " & $gotA[i] & " want " & $srcA[i]
    for i in 0 ..< 128:
      doAssert gotB[i] == srcB[i],
        "operand B index " & $i & ": got " & $gotB[i] & " want " & $srcB[i]

  block:
    engine.ingest(oobKernel)
    var srcBuf: array[48, float32]
    for i in 0 ..< 48:
      srcBuf[i] = float32(i + 1)
    let sDev = engine.allocDevice(float32, 48)
    engine.copyToDeviceFromHost(sDev, srcBuf)
    let oDev = engine.allocDevice(float32, 128)
    var got: array[128, float32]
    engine.launchKernel<<(grid: (1, 1), blk: (32, 1))>>("oobKernel", oDev, (sDev, 6'i32, 8'i32, 8'i32, 32'i32))
    engine.copyToHostFromDevice(got, oDev)
    for r in 0 ..< 8:
      for c in 0 ..< 16:
        let expected = if r < 6 and c < 8: srcBuf[r * 8 + c] else: 0.0'f32
        doAssert got[r * 16 + c] == expected,
          "out-of-bounds index (" & $r & ", " & $c & "): got " & $got[r * 16 + c] & " want " & $expected

  block:
    engine.ingest(runtimeOffsetKernel)
    var srcBuf: array[816, float32]
    for i in 0 ..< 816:
      srcBuf[i] = float32(i)
    let sDev = engine.allocDevice(float32, 816)
    engine.copyToDeviceFromHost(sDev, srcBuf)
    let oDev = engine.allocDevice(float32, 256)
    var got: array[256, float32]
    engine.launchKernel<<(grid: (1, 1), blk: (16, 1))>>(
      "runtimeOffsetKernel", oDev,
      (sDev, 64'i32, 16'i32, 16'i32, 16'i32, 20'i32, 32'i32, 40'i32, 16'i32, 1'i32, 1'i32))
    engine.copyToHostFromDevice(got, oDev)
    for i in 0 ..< 64:
      doAssert got[i] == 99.0'f32,
        "shared prefix index " & $i & ": got " & $got[i] & " want 99"
    for r in 0 ..< 8:
      for c in 0 ..< 16:
        let expected = srcBuf[16 + (8 + r) * 40 + (16 + c)]
        doAssert got[64 + r * 16 + c] == expected,
          "runtime offset index (" & $r & ", " & $c & "): got " & $got[64 + r * 16 + c] & " want " & $expected
    for i in 192 ..< 256:
      doAssert got[i] == 99.0'f32,
        "shared suffix index " & $i & ": got " & $got[i] & " want 99"

  block:
    engine.ingest(paddedKernel)
    var srcBuf: array[96, float32]
    for i in 0 ..< 96:
      srcBuf[i] = float32(i)
    let sDev = engine.allocDevice(float32, 96)
    engine.copyToDeviceFromHost(sDev, srcBuf)
    let oDev = engine.allocDevice(float32, 92)
    var got: array[92, float32]
    engine.launchKernel<<(grid: (1, 1), blk: (32, 1))>>("paddedKernel", oDev, (sDev, 8'i32, 8'i32, 12'i32, 32'i32))
    engine.copyToHostFromDevice(got, oDev)
    for r in 0 ..< 8:
      for c in 0 ..< 8:
        doAssert got[r * 12 + c] == srcBuf[r * 12 + c],
          "padded data index (" & $r & ", " & $c & "): got " & $got[r * 12 + c] & " want " & $srcBuf[r * 12 + c]
    for r in 0 ..< 7:
      for c in 8 ..< 12:
        doAssert got[r * 12 + c] == 99.0'f32,
          "padded gap index (" & $r & ", " & $c & "): got " & $got[r * 12 + c] & " want 99"

  block:
    engine.ingest(swizzledKernel)
    var srcBuf: array[128, float32]
    for i in 0 ..< 128:
      srcBuf[i] = float32(i)
    let sDev = engine.allocDevice(float32, 128)
    engine.copyToDeviceFromHost(sDev, srcBuf)
    let oDev = engine.allocDevice(float32, 128)
    var got: array[128, float32]
    var expected: array[128, float32]
    for i in 0 ..< 128:
      expected[i] = 99.0'f32
    for r in 0 ..< 8:
      for c in 0 ..< 16:
        expected[(r shl 4) xor (r shl 2) xor c] = srcBuf[r * 16 + c]
    engine.launchKernel<<(grid: (1, 1), blk: (32, 1))>>(
      "swizzledKernel", oDev, (sDev, 8'i32, 16'i32, 16'i32, 32'i32))
    engine.copyToHostFromDevice(got, oDev)
    for i in 0 ..< 128:
      doAssert got[i] == expected[i],
        "swizzled in-bounds raw index " & $i & ": got " & $got[i] &
        " want " & $expected[i]
    var srcOob: array[48, float32]
    for i in 0 ..< 48:
      srcOob[i] = float32(i + 1)
    let sOob = engine.allocDevice(float32, 48)
    engine.copyToDeviceFromHost(sOob, srcOob)
    for i in 0 ..< 128:
      expected[i] = 0.0'f32
    for r in 0 ..< 8:
      for c in 0 ..< 16:
        if r < 6 and c < 8:
          expected[(r shl 4) xor (r shl 2) xor c] = srcOob[r * 8 + c]
    engine.launchKernel<<(grid: (1, 1), blk: (32, 1))>>(
      "swizzledKernel", oDev, (sOob, 6'i32, 8'i32, 8'i32, 32'i32))
    engine.copyToHostFromDevice(got, oDev)
    for i in 0 ..< 128:
      doAssert got[i] == expected[i],
        "swizzled out-of-bounds raw index " & $i & ": got " & $got[i] &
        " want " & $expected[i]

  block:
    engine.ingest(twoGroupKernel)
    var srcA: array[128, float32]
    var srcB: array[128, float32]
    for i in 0 ..< 128:
      srcA[i] = float32(i)
      srcB[i] = float32(1000 + i)
    let aDev = engine.allocDevice(float32, 128)
    engine.copyToDeviceFromHost(aDev, srcA)
    let bDev = engine.allocDevice(float32, 128)
    engine.copyToDeviceFromHost(bDev, srcB)
    let oDev = engine.allocDevice(float32, 384)
    var got: array[384, float32]
    engine.launchKernel<<(grid: (1, 1), blk: (16, 1))>>("twoGroupKernel", oDev, (aDev, bDev, 16'i32))
    engine.copyToHostFromDevice(got, oDev)
    for i in 0 ..< 128:
      doAssert got[i] == srcA[i],
        "group A after wait(1) index " & $i & ": got " & $got[i] & " want " & $srcA[i]
    for i in 0 ..< 128:
      doAssert got[128 + i] == srcB[i],
        "group B after wait(0) index " & $i & ": got " & $got[128 + i] & " want " & $srcB[i]
    for i in 0 ..< 128:
      doAssert got[256 + i] == srcA[i],
        "group A after wait(0) index " & $i & ": got " & $got[256 + i] & " want " & $srcA[i]

when isMainModule:
  runRefusalChecks()
  runTests()
