## Pipelined staged async loads on CUDA
##
## Test that `pipelined` rings async-loaded shared stages for stages 2, 3, and 4 with the expected slot rotation.
## Test that short and empty ranges run prologue and epilogue, skip work, and leave outputs untouched.
## Test that loop reads stage data after `loadAsyncWait` and barrier for scalar and F2-swizzled stage layouts.
##
## Run:
##   nim c -r --hints:off --warnings:off \
##     --outdir:build/tests/hardware --nimcache:nimcache/tests/hardware \
##     workspace/ceramic/tests/hardware/nvidia_pipeline.nim

import workspace/crucible
import workspace/ceramic/src/int_tuples
import workspace/ceramic/src/layout_algebra
import workspace/ceramic/src/tensors
import workspace/ceramic/src/tile_algebra/tile_loadasync
import workspace/ceramic/src/pipeline

const pipelineKernels = cuda:

  proc ring2(
      outp: ptr UncheckedArray[float32], slots: ptr UncheckedArray[int32],
      marks: ptr UncheckedArray[int32], src: ptr UncheckedArray[float32],
      lo, hi, kTiles, numThreads: int32) {.global.} =
    const S = 2
    const R = 4
    const C = 8
    const tileElems = R * C
    var buf {.smem, align(16).}: array[S * tileElems, float32]
    let loI = int(lo)
    let hiI = int(hi)
    let kt = int(kTiles)
    let thr = int(threadIdx.x)
    let nThreads = int(numThreads)
    let tileLayout = make_layout((4, 8), LayoutRight)
    let srcView = make_view(addr src[0], make_layout((4, kt * 8), (kt * 8, 1)))
    pipelined(slot, k in loI ..< hiI, stages = S):
      prologue:
        for i in countup(thr, S * tileElems - 1, nThreads):
          buf[i] = -999.0'f32
        if thr == 0:
          marks[0] = 1'i32
      fetch:
        let dst = make_view_smem(addr buf[0], tileLayout, slot * tileElems)
        loadAsync(dst, srcView, (0, k), thr, nThreads)
      loop:
        let st = make_view_smem(addr buf[0], tileLayout, slot * tileElems)
        for i in countup(thr, tileElems - 1, nThreads):
          let r = i div 8
          let c = i mod 8
          outp[k * tileElems + i] = st[r, c]
        if thr == 0:
          slots[k] = int32(slot)
      epilogue:
        if thr == 0:
          marks[1] = 1'i32

  proc ring3(
      outp: ptr UncheckedArray[float32], slots: ptr UncheckedArray[int32],
      marks: ptr UncheckedArray[int32], src: ptr UncheckedArray[float32],
      lo, hi, kTiles, numThreads: int32) {.global.} =
    const S = 3
    const R = 4
    const C = 8
    const tileElems = R * C
    var buf {.smem, align(16).}: array[S * tileElems, float32]
    let loI = int(lo)
    let hiI = int(hi)
    let kt = int(kTiles)
    let thr = int(threadIdx.x)
    let nThreads = int(numThreads)
    let tileLayout = make_layout((4, 8), LayoutRight)
    let srcView = make_view(addr src[0], make_layout((4, kt * 8), (kt * 8, 1)))
    pipelined(slot, k in loI ..< hiI, stages = S):
      prologue:
        for i in countup(thr, S * tileElems - 1, nThreads):
          buf[i] = -999.0'f32
        if thr == 0:
          marks[0] = 1'i32
      fetch:
        let dst = make_view_smem(addr buf[0], tileLayout, slot * tileElems)
        loadAsync(dst, srcView, (0, k), thr, nThreads)
      loop:
        let st = make_view_smem(addr buf[0], tileLayout, slot * tileElems)
        for i in countup(thr, tileElems - 1, nThreads):
          let r = i div 8
          let c = i mod 8
          outp[k * tileElems + i] = st[r, c]
        if thr == 0:
          slots[k] = int32(slot)
      epilogue:
        if thr == 0:
          marks[1] = 1'i32

  proc ring4(
      outp: ptr UncheckedArray[float32], slots: ptr UncheckedArray[int32],
      marks: ptr UncheckedArray[int32], src: ptr UncheckedArray[float32],
      lo, hi, kTiles, numThreads: int32) {.global.} =
    const S = 4
    const R = 4
    const C = 8
    const tileElems = R * C
    var buf {.smem, align(16).}: array[S * tileElems, float32]
    let loI = int(lo)
    let hiI = int(hi)
    let kt = int(kTiles)
    let thr = int(threadIdx.x)
    let nThreads = int(numThreads)
    let tileLayout = make_layout((4, 8), LayoutRight)
    let srcView = make_view(addr src[0], make_layout((4, kt * 8), (kt * 8, 1)))
    pipelined(slot, k in loI ..< hiI, stages = S):
      prologue:
        for i in countup(thr, S * tileElems - 1, nThreads):
          buf[i] = -999.0'f32
        if thr == 0:
          marks[0] = 1'i32
      fetch:
        let dst = make_view_smem(addr buf[0], tileLayout, slot * tileElems)
        loadAsync(dst, srcView, (0, k), thr, nThreads)
      loop:
        let st = make_view_smem(addr buf[0], tileLayout, slot * tileElems)
        for i in countup(thr, tileElems - 1, nThreads):
          let r = i div 8
          let c = i mod 8
          outp[k * tileElems + i] = st[r, c]
        if thr == 0:
          slots[k] = int32(slot)
      epilogue:
        if thr == 0:
          marks[1] = 1'i32

  proc ringSwizzled(
      outp: ptr UncheckedArray[float32], slots: ptr UncheckedArray[int32],
      marks: ptr UncheckedArray[int32], src: ptr UncheckedArray[float32],
      lo, hi, kTiles, numThreads: int32) {.global.} =
    const S = 3
    const R = 8
    const C = 16
    const tileElems = R * C
    var buf {.smem, align(16).}: array[S * tileElems, float32]
    let loI = int(lo)
    let hiI = int(hi)
    let kt = int(kTiles)
    let thr = int(threadIdx.x)
    let nThreads = int(numThreads)
    let tileLayout = make_layout((8, 16), (F2[20](), F2[1]()))
    let srcView = make_view(addr src[0], make_layout((8, kt * 16), (kt * 16, 1)))
    pipelined(slot, k in loI ..< hiI, stages = S):
      prologue:
        for i in countup(thr, S * tileElems - 1, nThreads):
          buf[i] = -999.0'f32
        if thr == 0:
          marks[0] = 1'i32
      fetch:
        let dst = make_view_smem(addr buf[0], tileLayout, slot * tileElems)
        loadAsync(dst, srcView, (0, k), thr, nThreads)
      loop:
        let st = make_view_smem(addr buf[0], tileLayout, slot * tileElems)
        for i in countup(thr, tileElems - 1, nThreads):
          let r = i div 16
          let c = i mod 16
          outp[k * tileElems + i] = st[r, c]
        if thr == 0:
          slots[k] = int32(slot)
      epilogue:
        if thr == 0:
          marks[1] = 1'i32

const
  SentinelValue = -999.0'f32

func sourceValue(k, r, c, tileCols: int): float32 =
  float32((k + 1) * 10000 + r * tileCols + c + 1)

proc fillSource(dst: var seq[float32], rows, cols, tileCols, tiles: int) =
  dst = newSeq[float32](rows * cols)
  for k in 0 ..< tiles:
    for r in 0 ..< rows:
      for c in 0 ..< tileCols:
        dst[r * cols + k * tileCols + c] = sourceValue(k, r, c, tileCols)

proc checkPlain(engine: CudaEngine, kernel: string, stages, lo, hi, threads: int) =
  const
    R = 4
    C = 8
    TileElems = R * C
    MaxK = 8
    SrcCols = MaxK * C
  let sDev = engine.allocDevice(float32, R * SrcCols)
  var src: seq[float32]
  fillSource(src, R, SrcCols, C, MaxK)
  engine.copyToDeviceFromHost(sDev, src)
  let oDev = engine.allocDevice(float32, MaxK * TileElems)
  var initOut = newSeq[float32](MaxK * TileElems)
  for i in 0 ..< initOut.len:
    initOut[i] = SentinelValue
  engine.copyToDeviceFromHost(oDev, initOut)
  let slotsDev = engine.allocDevice(int32, MaxK)
  var initSlots = newSeq[int32](MaxK)
  for i in 0 ..< MaxK:
    initSlots[i] = -1'i32
  engine.copyToDeviceFromHost(slotsDev, initSlots)
  let marksDev = engine.allocDevice(int32, 2)
  var initMarks = [0'i32, 0'i32]
  engine.copyToDeviceFromHost(marksDev, initMarks)
  engine.launchKernel<<(grid: (1, 1), blk: (threads, 1))>>(
    kernel, oDev,
    (slotsDev, marksDev, sDev, int32(lo), int32(hi), int32(MaxK), int32(threads)))
  var gotOut = newSeq[float32](MaxK * TileElems)
  var gotSlots = newSeq[int32](MaxK)
  var gotMarks: array[2, int32]
  engine.copyToHostFromDevice(gotOut, oDev)
  engine.copyToHostFromDevice(gotSlots, slotsDev)
  engine.copyToHostFromDevice(gotMarks, marksDev)
  doAssert gotMarks[0] == 1'i32, kernel & " prologue did not run"
  doAssert gotMarks[1] == 1'i32, kernel & " epilogue did not run"
  for k in 0 ..< MaxK:
    let base = k * TileElems
    if k >= lo and k < hi:
      let wantSlot = int32((k - lo) mod stages)
      doAssert gotSlots[k] == wantSlot,
        kernel & " slot for k " & $k & ": got " & $gotSlots[k] & " want " & $wantSlot
      for r in 0 ..< R:
        for c in 0 ..< C:
          let pos = base + r * C + c
          let want = sourceValue(k, r, c, C)
          doAssert gotOut[pos] == want,
            kernel & " data for k " & $k & " (" & $r & ", " & $c &
            "): got " & $gotOut[pos] & " want " & $want
    else:
      doAssert gotSlots[k] == -1'i32,
        kernel & " slot outside range k " & $k & ": got " & $gotSlots[k] & " want -1"
      for i in 0 ..< TileElems:
        doAssert gotOut[base + i] == SentinelValue,
          kernel & " output outside range k " & $k & " i " & $i &
          ": got " & $gotOut[base + i] & " want " & $SentinelValue

proc checkSwizzled(engine: CudaEngine, kernel: string, stages, lo, hi, threads: int) =
  const
    R = 8
    C = 16
    TileElems = R * C
    MaxK = 6
    SrcCols = MaxK * C
  let sDev = engine.allocDevice(float32, R * SrcCols)
  var src: seq[float32]
  fillSource(src, R, SrcCols, C, MaxK)
  engine.copyToDeviceFromHost(sDev, src)
  let oDev = engine.allocDevice(float32, MaxK * TileElems)
  var initOut = newSeq[float32](MaxK * TileElems)
  for i in 0 ..< initOut.len:
    initOut[i] = SentinelValue
  engine.copyToDeviceFromHost(oDev, initOut)
  let slotsDev = engine.allocDevice(int32, MaxK)
  var initSlots = newSeq[int32](MaxK)
  for i in 0 ..< MaxK:
    initSlots[i] = -1'i32
  engine.copyToDeviceFromHost(slotsDev, initSlots)
  let marksDev = engine.allocDevice(int32, 2)
  var initMarks = [0'i32, 0'i32]
  engine.copyToDeviceFromHost(marksDev, initMarks)
  engine.launchKernel<<(grid: (1, 1), blk: (threads, 1))>>(
    kernel, oDev,
    (slotsDev, marksDev, sDev, int32(lo), int32(hi), int32(MaxK), int32(threads)))
  var gotOut = newSeq[float32](MaxK * TileElems)
  var gotSlots = newSeq[int32](MaxK)
  var gotMarks: array[2, int32]
  engine.copyToHostFromDevice(gotOut, oDev)
  engine.copyToHostFromDevice(gotSlots, slotsDev)
  engine.copyToHostFromDevice(gotMarks, marksDev)
  doAssert gotMarks[0] == 1'i32, kernel & " prologue did not run"
  doAssert gotMarks[1] == 1'i32, kernel & " epilogue did not run"
  for k in 0 ..< MaxK:
    let base = k * TileElems
    if k >= lo and k < hi:
      let wantSlot = int32((k - lo) mod stages)
      doAssert gotSlots[k] == wantSlot,
        kernel & " slot for k " & $k & ": got " & $gotSlots[k] & " want " & $wantSlot
      for r in 0 ..< R:
        for c in 0 ..< C:
          let pos = base + r * C + c
          let want = sourceValue(k, r, c, C)
          doAssert gotOut[pos] == want,
            kernel & " data for k " & $k & " (" & $r & ", " & $c &
            "): got " & $gotOut[pos] & " want " & $want
    else:
      doAssert gotSlots[k] == -1'i32,
        kernel & " slot outside range k " & $k & ": got " & $gotSlots[k] & " want -1"
      for i in 0 ..< TileElems:
        doAssert gotOut[base + i] == SentinelValue,
          kernel & " output outside range k " & $k & " i " & $i &
          ": got " & $gotOut[base + i] & " want " & $SentinelValue

proc runTests() =
  var engine = newEngine(runCuda)
  engine.ingest(pipelineKernels)
  checkPlain(engine, "ring2", 2, 0, 5, 32)
  checkPlain(engine, "ring2", 2, 0, 1, 32)
  checkPlain(engine, "ring2", 2, 0, 3, 64)
  checkPlain(engine, "ring2", 2, 2, 2, 32)
  checkPlain(engine, "ring2", 2, 5, 1, 32)
  checkPlain(engine, "ring3", 3, 0, 6, 32)
  checkPlain(engine, "ring3", 3, 1, 3, 32)
  checkPlain(engine, "ring3", 3, 2, 3, 32)
  checkPlain(engine, "ring3", 3, 3, 3, 32)
  checkPlain(engine, "ring4", 4, 0, 7, 32)
  checkPlain(engine, "ring4", 4, 0, 3, 32)
  checkPlain(engine, "ring4", 4, 0, 2, 32)
  checkPlain(engine, "ring4", 4, 1, 6, 32)
  checkPlain(engine, "ring4", 4, 0, 0, 32)
  checkSwizzled(engine, "ringSwizzled", 3, 0, 5, 32)
  checkSwizzled(engine, "ringSwizzled", 3, 0, 5, 64)
  checkSwizzled(engine, "ringSwizzled", 3, 0, 2, 32)
  checkSwizzled(engine, "ringSwizzled", 3, 0, 0, 32)

when isMainModule:
  runTests()
