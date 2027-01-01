## SM75 ldmatrix atoms
##
## Test that each SM75 ldmatrix x1, x2, x4 normal and trans atom returns the expected per-lane register words.
##
## Run:
##   nim c -r --hints:off --warnings:off \
##     --outdir:build/tests/hardware --nimcache:nimcache/tests/hardware \
##     workspace/ceramic/tests/hardware/nvidia_ldmatrix.nim

import workspace/crucible
import workspace/ceramic/src/hardware/h_copy_registry
import workspace/ceramic/src/hardware/h_copy_properties
import workspace/ceramic/src/hardware/h_copy_dispatch

const ldsmKernels = cuda:

  proc sm75U32x1N(output: ptr UncheckedArray[uint32], stride: int32) {.global.} =
    var smem {.smem, align(16).}: array[512, uint16]
    let lane = threadIdx.x
    for c in 0 ..< 8:
      smem[lane * int(stride) + c] = uint16(lane * 32 + c)
    syncthreads()
    let r = ldmatrix(SM75_U32x1_LDSM_N, addr smem[(lane mod 8) * int(stride)])
    output[lane] = r[0]

  proc sm75U32x2N(output: ptr UncheckedArray[uint32], stride: int32) {.global.} =
    var smem {.smem, align(16).}: array[512, uint16]
    let lane = threadIdx.x
    for c in 0 ..< 8:
      smem[lane * int(stride) + c] = uint16(lane * 32 + c)
    syncthreads()
    let r = ldmatrix(SM75_U32x2_LDSM_N, addr smem[(lane mod 16) * int(stride)])
    output[lane * 2 + 0] = r[0]
    output[lane * 2 + 1] = r[1]

  proc sm75U32x4N(output: ptr UncheckedArray[uint32], stride: int32) {.global.} =
    var smem {.smem, align(16).}: array[512, uint16]
    let lane = threadIdx.x
    for c in 0 ..< 8:
      smem[lane * int(stride) + c] = uint16(lane * 32 + c)
    syncthreads()
    let r = ldmatrix(SM75_U32x4_LDSM_N, addr smem[lane * int(stride)])
    output[lane * 4 + 0] = r[0]
    output[lane * 4 + 1] = r[1]
    output[lane * 4 + 2] = r[2]
    output[lane * 4 + 3] = r[3]

  proc sm75U16x2T(output: ptr UncheckedArray[uint32], stride: int32) {.global.} =
    var smem {.smem, align(16).}: array[512, uint16]
    let lane = threadIdx.x
    for c in 0 ..< 8:
      smem[lane * int(stride) + c] = uint16(lane * 32 + c)
    syncthreads()
    let r = ldmatrix(SM75_U16x2_LDSM_T, addr smem[(lane mod 8) * int(stride)])
    output[lane] = r[0]

  proc sm75U16x4T(output: ptr UncheckedArray[uint32], stride: int32) {.global.} =
    var smem {.smem, align(16).}: array[512, uint16]
    let lane = threadIdx.x
    for c in 0 ..< 8:
      smem[lane * int(stride) + c] = uint16(lane * 32 + c)
    syncthreads()
    let r = ldmatrix(SM75_U16x4_LDSM_T, addr smem[(lane mod 16) * int(stride)])
    output[lane * 2 + 0] = r[0]
    output[lane * 2 + 1] = r[1]

  proc sm75U16x8T(output: ptr UncheckedArray[uint32], stride: int32) {.global.} =
    var smem {.smem, align(16).}: array[512, uint16]
    let lane = threadIdx.x
    for c in 0 ..< 8:
      smem[lane * int(stride) + c] = uint16(lane * 32 + c)
    syncthreads()
    let r = ldmatrix(SM75_U16x8_LDSM_T, addr smem[lane * int(stride)])
    output[lane * 4 + 0] = r[0]
    output[lane * 4 + 1] = r[1]
    output[lane * 4 + 2] = r[2]
    output[lane * 4 + 3] = r[3]

proc expectedWord(matrices: int, transposed: bool, lane, k: int): uint32 =
  let rOut = lane div 4
  let cPair = 2 * (lane mod 4)
  let loRow = if transposed: 8 * k + cPair else: 8 * k + rOut
  let loCol = if transposed: rOut else: cPair
  let hiRow = if transposed: 8 * k + cPair + 1 else: 8 * k + rOut
  let hiCol = if transposed: rOut else: cPair + 1
  let lo = uint32(loRow * 32 + loCol)
  let hi = uint32(hiRow * 32 + hiCol)
  lo or (hi shl 16)

proc checkAtom(engine: CudaEngine, oDev: DeviceMem[runCuda, uint32], kernel: string, matrices: int, transposed: bool) =
  var res: array[128, uint32]
  for stride in [8'i32, 16'i32]:
    engine.launchKernel<<(grid: (1, 1), blk: (32, 1))>>(kernel, oDev, (stride,))
    engine.copyToHostFromDevice(res, oDev)
    for lane in 0 ..< 32:
      for k in 0 ..< matrices:
        let i = lane * matrices + k
        let want = expectedWord(matrices, transposed, lane, k)
        doAssert res[i] == want,
          kernel & " stride " & $stride & " lane " & $lane &
          " word " & $k & ": got " & $res[i] & " want " & $want

proc runTest() =
  var engine = newEngine(runCuda)
  engine.ingest(ldsmKernels)
  let oDev = engine.allocDevice(uint32, 128)
  checkAtom(engine, oDev, "sm75U32x1N", 1, false)
  checkAtom(engine, oDev, "sm75U32x2N", 2, false)
  checkAtom(engine, oDev, "sm75U32x4N", 4, false)
  checkAtom(engine, oDev, "sm75U16x2T", 1, true)
  checkAtom(engine, oDev, "sm75U16x4T", 2, true)
  checkAtom(engine, oDev, "sm75U16x8T", 4, true)
when isMainModule:
  runTest()
