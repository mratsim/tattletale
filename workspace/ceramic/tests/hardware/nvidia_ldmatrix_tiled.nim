## Tiled ldmatrix shared-to-register loads
##
## Test that per-warp ldmatrix loads cover multi-atom A and B tiles.
## Test outer M/N and K repetitions and transposed shared views.
## Test F2-swizzled shared storage and per-warp tile coordinates with exact fragment values.
##
## Run:
##   nim c -r --hints:off --warnings:off \
##     --outdir:build/tests/hardware --nimcache:nimcache/tests/hardware \
##     workspace/ceramic/tests/hardware/nvidia_ldmatrix_tiled.nim

import workspace/crucible
import workspace/ceramic/src/int_tuples
import workspace/ceramic/src/layout_algebra
import workspace/ceramic/src/tensors
import workspace/ceramic/src/tile_algebra

const tiledLdmatrixKernels = cuda:

  proc multiAtomALoad(outp: ptr UncheckedArray[float32], src: ptr UncheckedArray[bfloat16], numThreads: int32) {.global.} =
    const mma = tiledMma(float32, bfloat16, bfloat16, 32, 16, 16)
    const tvmA = mma.getThreadValueMap(opA)
    var sA {.smem, align(16).}: tile(bfloat16, make_layout((32, 16), LayoutRight))
    let lane = getLocalThreadID()
    let svA = make_view(addr src[0], make_layout((32, 16), LayoutRight))
    loadAsync(sA(_, _), svA, (0, 0), lane, int(numThreads))
    loadAsyncCommit()
    loadAsyncWait(0)
    syncthreads()
    var rA: tile(bfloat16, mma.getMmaLayout(opA))
    rA.load(sA(_, _), tvmA, lane, (0, 0))
    for i in 0 ..< 16:
      outp[lane * 16 + i] = toBf32(rA.data[i])

  proc multiAtomBLoad(outp: ptr UncheckedArray[float32], src: ptr UncheckedArray[bfloat16], numThreads: int32) {.global.} =
    const mma = tiledMma(float32, bfloat16, bfloat16, 32, 16, 16)
    const tvmB = mma.getThreadValueMap(opB)
    var sB {.smem, align(16).}: tile(bfloat16, make_layout((16, 16), LayoutRight))
    let lane = getLocalThreadID()
    let svB = make_view(addr src[0], make_layout((16, 16), LayoutRight))
    loadAsync(sB(_, _), svB, (0, 0), lane, int(numThreads))
    loadAsyncCommit()
    loadAsyncWait(0)
    syncthreads()
    var rB: tile(bfloat16, mma.getMmaLayout(opB))
    rB.load(sB(_, _), tvmB, lane, (0, 0))
    for i in 0 ..< 8:
      outp[lane * 8 + i] = toBf32(rB.data[i])

  proc kRepLoads(outp: ptr UncheckedArray[float32], srcA, srcB: ptr UncheckedArray[float16], numThreads: int32) {.global.} =
    const mma = tiledMma(float32, float16, float16, 16, 8, 32)
    const tvmA = mma.getThreadValueMap(opA)
    const tvmB = mma.getThreadValueMap(opB)
    var sA {.smem, align(16).}: tile(float16, make_layout((16, 32), LayoutRight))
    var sB {.smem, align(16).}: tile(float16, make_layout((8, 32), LayoutRight))
    let lane = getLocalThreadID()
    let svA = make_view(addr srcA[0], make_layout((16, 32), LayoutRight))
    let svB = make_view(addr srcB[0], make_layout((8, 32), LayoutRight))
    loadAsync(sA(_, _), svA, (0, 0), lane, int(numThreads))
    loadAsync(sB(_, _), svB, (0, 0), lane, int(numThreads))
    loadAsyncCommit()
    loadAsyncWait(0)
    syncthreads()
    var rA: tile(float16, mma.getMmaLayout(opA))
    var rB: tile(float16, mma.getMmaLayout(opB))
    rA.load(sA(_, _), tvmA, lane, (0, 0))
    rB.load(sB(_, _), tvmB, lane, (0, 0))
    for i in 0 ..< 16:
      outp[lane * 16 + i] = toFp32(rA.data[i])
    const bBase = 512
    for i in 0 ..< 8:
      outp[bBase + lane * 8 + i] = toFp32(rB.data[i])

  proc outerRepLoads(outp: ptr UncheckedArray[float32], srcA, srcB: ptr UncheckedArray[float16], numThreads: int32) {.global.} =
    const mma = tiledMma(float32, float16, float16, 32, 16, 32)
    const tvmA = mma.getThreadValueMap(opA)
    const tvmB = mma.getThreadValueMap(opB)
    var sA {.smem, align(16).}: tile(float16, make_layout((32, 32), LayoutRight))
    var sB {.smem, align(16).}: tile(float16, make_layout((16, 32), LayoutRight))
    let lane = getLocalThreadID()
    let svA = make_view(addr srcA[0], make_layout((32, 32), LayoutRight))
    let svB = make_view(addr srcB[0], make_layout((16, 32), LayoutRight))
    loadAsync(sA(_, _), svA, (0, 0), lane, int(numThreads))
    loadAsync(sB(_, _), svB, (0, 0), lane, int(numThreads))
    loadAsyncCommit()
    loadAsyncWait(0)
    syncthreads()
    var rA: tile(float16, mma.getMmaLayout(opA))
    var rB: tile(float16, mma.getMmaLayout(opB))
    rA.load(sA(_, _), tvmA, lane, (0, 0))
    rB.load(sB(_, _), tvmB, lane, (0, 0))
    for i in 0 ..< 32:
      outp[lane * 32 + i] = toFp32(rA.data[i])
    const bBase = 1024
    for i in 0 ..< 16:
      outp[bBase + lane * 16 + i] = toFp32(rB.data[i])

  proc transposedALoad(outp: ptr UncheckedArray[float32], src: ptr UncheckedArray[bfloat16], numThreads: int32) {.global.} =
    const mma = tiledMma(float32, bfloat16, bfloat16, 32, 16, 16)
    const tvmA = mma.getThreadValueMap(opA)
    var sA {.smem, align(16).}: tile(bfloat16, make_layout((16, 32), LayoutRight))
    let lane = getLocalThreadID()
    let svA = make_view(addr src[0], make_layout((16, 32), LayoutRight))
    loadAsync(sA(_, _), svA, (0, 0), lane, int(numThreads))
    loadAsyncCommit()
    loadAsyncWait(0)
    syncthreads()
    var rA: tile(bfloat16, mma.getMmaLayout(opA))
    rA.load(sA(_, _).transpose(0, 1), tvmA, lane, (0, 0))
    for i in 0 ..< 16:
      outp[lane * 16 + i] = toBf32(rA.data[i])

  proc rowMajorBLoad(outp: ptr UncheckedArray[float32], src: ptr UncheckedArray[bfloat16], numThreads: int32) {.global.} =
    const mma = tiledMma(float32, bfloat16, bfloat16, 32, 16, 16)
    const tvmB = mma.getThreadValueMap(opB)
    var sB {.smem, align(16).}: tile(bfloat16, make_layout((16, 16), LayoutRight))
    let lane = getLocalThreadID()
    let svB = make_view(addr src[0], make_layout((16, 16), LayoutRight))
    loadAsync(sB(_, _), svB, (0, 0), lane, int(numThreads))
    loadAsyncCommit()
    loadAsyncWait(0)
    syncthreads()
    var rB: tile(bfloat16, mma.getMmaLayout(opB))
    rB.load(sB(_, _).transpose(0, 1), tvmB, lane, (0, 0))
    for i in 0 ..< 8:
      outp[lane * 8 + i] = toBf32(rB.data[i])

  proc swizzledALoad(outp: ptr UncheckedArray[float32], src: ptr UncheckedArray[bfloat16], numThreads: int32) {.global.} =
    const mma = tiledMma(float32, bfloat16, bfloat16, 32, 16, 16)
    const tvmA = mma.getThreadValueMap(opA)
    var buf {.smem, align(16).}: array[512, bfloat16]
    let sw = make_view_smem(addr buf[0], make_layout((32, 16), (F2[24](), F2[1]())))
    let sv = make_view(addr src[0], make_layout((32, 16), LayoutRight))
    let lane = getLocalThreadID()
    loadAsync(sw, sv, (0, 0), lane, int(numThreads))
    loadAsyncCommit()
    loadAsyncWait(0)
    syncthreads()
    var rA: tile(bfloat16, mma.getMmaLayout(opA))
    rA.load(sw, tvmA, lane, (0, 0))
    for i in 0 ..< 16:
      outp[lane * 16 + i] = toBf32(rA.data[i])

  proc swizzledBLoad(outp: ptr UncheckedArray[float32], src: ptr UncheckedArray[float16], numThreads: int32) {.global.} =
    const mma = tiledMma(float32, float16, float16, 16, 8, 32)
    const tvmB = mma.getThreadValueMap(opB)
    var buf {.smem, align(16).}: array[256, float16]
    let sw = make_view_smem(addr buf[0], make_layout((8, 32), (F2[40](), F2[1]())))
    let sv = make_view(addr src[0], make_layout((8, 32), LayoutRight))
    let lane = getLocalThreadID()
    loadAsync(sw, sv, (0, 0), lane, int(numThreads))
    loadAsyncCommit()
    loadAsyncWait(0)
    syncthreads()
    var rB: tile(float16, mma.getMmaLayout(opB))
    rB.load(sw, tvmB, lane, (0, 0))
    for i in 0 ..< 8:
      outp[lane * 8 + i] = toFp32(rB.data[i])

  proc warpMultiAtomLoad(outp: ptr UncheckedArray[float32], srcA, srcB: ptr UncheckedArray[float16], numThreads: int32) {.global.} =
    const mma = tiledMma(float32, float16, float16, 32, 16, 16, 2, 2, 1)
    const tvmA = mma.getThreadValueMap(opA)
    const tvmB = mma.getThreadValueMap(opB)
    var sA {.smem, align(16).}: tile(float16, make_layout((64, 16), LayoutRight))
    var sB {.smem, align(16).}: tile(float16, make_layout((32, 16), LayoutRight))
    let thr = getLocalThreadID()
    let svA = make_view(addr srcA[0], make_layout((64, 16), LayoutRight))
    let svB = make_view(addr srcB[0], make_layout((32, 16), LayoutRight))
    loadAsync(sA(_, _), svA, (0, 0), thr, int(numThreads))
    loadAsync(sB(_, _), svB, (0, 0), thr, int(numThreads))
    loadAsyncCommit()
    loadAsyncWait(0)
    syncthreads()
    let lane = thr mod 32
    let (wr, wc) = mma.getWarpCoord(thr)
    var rA: tile(float16, mma.getMmaLayout(opA))
    var rB: tile(float16, mma.getMmaLayout(opB))
    rA.load(sA(_, _), tvmA, lane, (wr, 0))
    rB.load(sB(_, _), tvmB, lane, (wc, 0))
    for i in 0 ..< 16:
      outp[thr * 24 + i] = toFp32(rA.data[i])
    const bOff = 16
    for i in 0 ..< 8:
      outp[thr * 24 + bOff + i] = toFp32(rB.data[i])

func encodeBf16(m, k: int): float32 =
  let idx = m * 16 + k
  if idx < 256:
    result = float32(idx)
  else:
    result = float32(idx - 512)

func resolveFragmentCoord(atomMBlocks, atomKBlocks, repOuter, repLast, srcAxis: int, transposed: bool, lane, slot: int): (int, int) =
  let matricesPerAtom = atomMBlocks * atomKBlocks
  let vpt = 2 * matricesPerAtom
  let half = slot mod 2
  let word = (slot mod vpt) div 2
  let repFlat = slot div vpt
  let r0 = repFlat mod repOuter
  let r1 = repFlat div repOuter
  let blockM = r0 * atomMBlocks + (word mod atomMBlocks)
  let blockK = r1 * atomKBlocks + (word div atomMBlocks)
  let laneRow = lane div 4
  let lanePair = 2 * (lane mod 4) + half
  let addrDigit = if transposed: lanePair else: laneRow
  let chunkDigit = if transposed: laneRow else: lanePair
  let m = blockM * 8 + (if srcAxis == 0: chunkDigit else: addrDigit)
  let k = blockK * 8 + (if srcAxis == 0: addrDigit else: chunkDigit)
  result = (m, k)

proc checkMultiAtomA(got: array[512, float32]) =
  for lane in 0 ..< 32:
    for slot in 0 ..< 16:
      let (m, k) = resolveFragmentCoord(2, 2, 2, 1, 1, false, lane, slot)
      doAssert got[lane * 16 + slot] == encodeBf16(m, k),
        "multi-atom A lane " & $lane & " slot " & $slot

proc checkMultiAtomB(got: array[256, float32]) =
  for lane in 0 ..< 32:
    for slot in 0 ..< 8:
      let (n, k) = resolveFragmentCoord(1, 2, 2, 1, 1, false, lane, slot)
      doAssert got[lane * 8 + slot] == float32(n * 16 + k),
        "multi-atom B lane " & $lane & " slot " & $slot

proc checkKRep(got: array[768, float32]) =
  for lane in 0 ..< 32:
    for slot in 0 ..< 16:
      let (m, k) = resolveFragmentCoord(2, 2, 1, 2, 1, false, lane, slot)
      doAssert got[lane * 16 + slot] == float32(m * 32 + k),
        "K-rep A lane " & $lane & " slot " & $slot
    for slot in 0 ..< 8:
      let (n, k) = resolveFragmentCoord(1, 2, 1, 2, 1, false, lane, slot)
      doAssert got[512 + lane * 8 + slot] == float32(n * 32 + k),
        "K-rep B lane " & $lane & " slot " & $slot

proc checkOuterRep(got: array[1536, float32]) =
  for lane in 0 ..< 32:
    for slot in 0 ..< 32:
      let (m, k) = resolveFragmentCoord(2, 2, 2, 2, 1, false, lane, slot)
      doAssert got[lane * 32 + slot] == float32(m * 32 + k),
        "outer-rep A lane " & $lane & " slot " & $slot
    for slot in 0 ..< 16:
      let (n, k) = resolveFragmentCoord(1, 2, 2, 2, 1, false, lane, slot)
      doAssert got[1024 + lane * 16 + slot] == float32(n * 32 + k),
        "outer-rep B lane " & $lane & " slot " & $slot

proc checkTransposedA(got: array[512, float32]) =
  for lane in 0 ..< 32:
    for slot in 0 ..< 16:
      let (m, k) = resolveFragmentCoord(2, 2, 2, 1, 0, true, lane, slot)
      doAssert got[lane * 16 + slot] == encodeBf16(m, k),
        "transposed A lane " & $lane & " slot " & $slot

proc checkRowMajorB(got: array[256, float32]) =
  for lane in 0 ..< 32:
    for slot in 0 ..< 8:
      let (n, k) = resolveFragmentCoord(1, 2, 2, 1, 0, true, lane, slot)
      doAssert got[lane * 8 + slot] == float32(k * 16 + n),
        "row-major B lane " & $lane & " slot " & $slot

proc checkSwizzledB(got: array[256, float32]) =
  for lane in 0 ..< 32:
    for slot in 0 ..< 8:
      let (n, k) = resolveFragmentCoord(1, 2, 1, 2, 1, false, lane, slot)
      doAssert got[lane * 8 + slot] == float32(n * 32 + k),
        "swizzled B lane " & $lane & " slot " & $slot

proc checkWarpMultiAtom(got: array[3072, float32]) =
  for thr in 0 ..< 128:
    let warpId = thr div 32
    let wr = warpId mod 2
    let wc = warpId div 2
    let lane = thr mod 32
    for slot in 0 ..< 16:
      let (m, k) = resolveFragmentCoord(2, 2, 2, 1, 1, false, lane, slot)
      let gM = wr * 32 + m
      doAssert got[thr * 24 + slot] == float32(gM * 16 + k),
        "warp A thread " & $thr & " slot " & $slot
    for slot in 0 ..< 8:
      let (n, k) = resolveFragmentCoord(1, 2, 2, 1, 1, false, lane, slot)
      let gN = wc * 16 + n
      doAssert got[thr * 24 + 16 + slot] == float32(gN * 16 + k),
        "warp B thread " & $thr & " slot " & $slot

proc runTests() =
  var engine = newEngine(runCuda)
  engine.ingest(tiledLdmatrixKernels)

  var srcA512: array[512, bfloat16]
  for m in 0 ..< 32:
    for k in 0 ..< 16:
      srcA512[m * 16 + k] = toBf16(encodeBf16(m, k))
  let aDev = engine.allocDevice(bfloat16, 512)
  engine.copyToDeviceFromHost(aDev, srcA512)
  let out512 = engine.allocDevice(float32, 512)
  var got512: array[512, float32]

  engine.launchKernel<<(grid: (1, 1), blk: (32, 1))>>("multiAtomALoad", out512, (aDev, 32'i32))
  engine.copyToHostFromDevice(got512, out512)
  checkMultiAtomA(got512)

  var srcB256: array[256, bfloat16]
  for n in 0 ..< 16:
    for k in 0 ..< 16:
      srcB256[n * 16 + k] = toBf16(float32(n * 16 + k))
  let bDev = engine.allocDevice(bfloat16, 256)
  engine.copyToDeviceFromHost(bDev, srcB256)
  let out256 = engine.allocDevice(float32, 256)
  var got256: array[256, float32]
  engine.launchKernel<<(grid: (1, 1), blk: (32, 1))>>("multiAtomBLoad", out256, (bDev, 32'i32))
  engine.copyToHostFromDevice(got256, out256)
  checkMultiAtomB(got256)

  var kRepA: array[512, float16]
  for m in 0 ..< 16:
    for k in 0 ..< 32:
      kRepA[m * 32 + k] = toFp16(float32(m * 32 + k))
  var kRepB: array[256, float16]
  for n in 0 ..< 8:
    for k in 0 ..< 32:
      kRepB[n * 32 + k] = toFp16(float32(n * 32 + k))
  let kRepADev = engine.allocDevice(float16, 512)
  let kRepBDev = engine.allocDevice(float16, 256)
  engine.copyToDeviceFromHost(kRepADev, kRepA)
  engine.copyToDeviceFromHost(kRepBDev, kRepB)
  let out768 = engine.allocDevice(float32, 768)
  var got768: array[768, float32]
  engine.launchKernel<<(grid: (1, 1), blk: (32, 1))>>("kRepLoads", out768, (kRepADev, kRepBDev, 32'i32))
  engine.copyToHostFromDevice(got768, out768)
  checkKRep(got768)

  var outerA: array[1024, float16]
  for m in 0 ..< 32:
    for k in 0 ..< 32:
      outerA[m * 32 + k] = toFp16(float32(m * 32 + k))
  var outerB: array[512, float16]
  for n in 0 ..< 16:
    for k in 0 ..< 32:
      outerB[n * 32 + k] = toFp16(float32(n * 32 + k))
  let outerADev = engine.allocDevice(float16, 1024)
  let outerBDev = engine.allocDevice(float16, 512)
  engine.copyToDeviceFromHost(outerADev, outerA)
  engine.copyToDeviceFromHost(outerBDev, outerB)
  let out1536 = engine.allocDevice(float32, 1536)
  var got1536: array[1536, float32]
  engine.launchKernel<<(grid: (1, 1), blk: (32, 1))>>("outerRepLoads", out1536, (outerADev, outerBDev, 32'i32))
  engine.copyToHostFromDevice(got1536, out1536)
  checkOuterRep(got1536)

  var transA: array[512, bfloat16]
  for k in 0 ..< 16:
    for m in 0 ..< 32:
      transA[k * 32 + m] = toBf16(encodeBf16(m, k))
  let transADev = engine.allocDevice(bfloat16, 512)
  engine.copyToDeviceFromHost(transADev, transA)
  engine.launchKernel<<(grid: (1, 1), blk: (32, 1))>>("transposedALoad", out512, (transADev, 32'i32))
  engine.copyToHostFromDevice(got512, out512)
  checkTransposedA(got512)

  var rowMajorB: array[256, bfloat16]
  for k in 0 ..< 16:
    for n in 0 ..< 16:
      rowMajorB[k * 16 + n] = toBf16(float32(k * 16 + n))
  let rowMajorBDev = engine.allocDevice(bfloat16, 256)
  engine.copyToDeviceFromHost(rowMajorBDev, rowMajorB)
  engine.launchKernel<<(grid: (1, 1), blk: (32, 1))>>("rowMajorBLoad", out256, (rowMajorBDev, 32'i32))
  engine.copyToHostFromDevice(got256, out256)
  checkRowMajorB(got256)

  engine.launchKernel<<(grid: (1, 1), blk: (32, 1))>>("swizzledALoad", out512, (aDev, 32'i32))
  engine.copyToHostFromDevice(got512, out512)
  checkMultiAtomA(got512)

  var swizzledB: array[256, float16]
  for n in 0 ..< 8:
    for k in 0 ..< 32:
      swizzledB[n * 32 + k] = toFp16(float32(n * 32 + k))
  let swizzledBDev = engine.allocDevice(float16, 256)
  engine.copyToDeviceFromHost(swizzledBDev, swizzledB)
  engine.launchKernel<<(grid: (1, 1), blk: (32, 1))>>("swizzledBLoad", out256, (swizzledBDev, 32'i32))
  engine.copyToHostFromDevice(got256, out256)
  checkSwizzledB(got256)

  var warpA: array[1024, float16]
  for m in 0 ..< 64:
    for k in 0 ..< 16:
      warpA[m * 16 + k] = toFp16(float32(m * 16 + k))
  var warpB: array[512, float16]
  for n in 0 ..< 32:
    for k in 0 ..< 16:
      warpB[n * 16 + k] = toFp16(float32(n * 16 + k))
  let warpADev = engine.allocDevice(float16, 1024)
  let warpBDev = engine.allocDevice(float16, 512)
  engine.copyToDeviceFromHost(warpADev, warpA)
  engine.copyToDeviceFromHost(warpBDev, warpB)
  let out3072 = engine.allocDevice(float32, 3072)
  var got3072: array[3072, float32]
  engine.launchKernel<<(grid: (1, 1), blk: (128, 1))>>("warpMultiAtomLoad", out3072, (warpADev, warpBDev, 128'i32))
  engine.copyToHostFromDevice(got3072, out3072)
  checkWarpMultiAtom(got3072)

when isMainModule:
  runTests()
