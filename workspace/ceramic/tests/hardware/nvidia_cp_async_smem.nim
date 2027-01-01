## SM80 cp.async shared destination copy
##
## Test that `copyIf(SM80_CP_ASYNC_CG_16B_ZFILL, ...)` copies a 16-byte chunk with a true predicate and zero-fills it with a false predicate.
## Test that `copyIf(SM80_CP_ASYNC_CG_16B, ...)` copies a 16-byte chunk with a true predicate.
## A false predicate leaves shared memory unchanged.
##
## Run:
##   nim c -r --hints:off --warnings:off \
##     --outdir:build/tests/hardware --nimcache:nimcache/tests/hardware \
##     workspace/ceramic/tests/hardware/nvidia_cp_async_smem.nim

import workspace/crucible
import workspace/ceramic/src/int_tuples
import workspace/ceramic/src/layout_algebra
import workspace/ceramic/src/tensors
import workspace/ceramic/src/hardware/h_copy_registry
import workspace/ceramic/src/hardware/h_copy_properties
import workspace/ceramic/src/hardware/h_copy_dispatch

const asyncKernel = cuda:
  proc cpAsyncShared(output: ptr UncheckedArray[uint8], src: ptr UncheckedArray[uint8], pred: int32) {.global.} =
    var smem {.smem, align(16).}: array[16, uint8]
    for i in 0 ..< 16:
      smem[i] = 0xAA'u8
    syncthreads()
    let dv = make_view(addr smem[0], make_layout(16))
    let sv = make_view(addr src[0], make_layout(16))
    copyIf(SM80_CP_ASYNC_CG_16B_ZFILL, dv, sv, pred != 0, 16)
    commit_group(SM80_CP_ASYNC_COMMIT)
    wait_group(SM80_CP_ASYNC_WAIT, 0)
    syncthreads()
    for i in 0 ..< 16:
      output[i] = smem[i]

  proc cpAsyncSharedNoZfill(output: ptr UncheckedArray[uint8], src: ptr UncheckedArray[uint8], pred: int32) {.global.} =
    var smem {.smem, align(16).}: array[16, uint8]
    for i in 0 ..< 16:
      smem[i] = 0xAA'u8
    syncthreads()
    let dv = make_view(addr smem[0], make_layout(16))
    let sv = make_view(addr src[0], make_layout(16))
    copyIf(SM80_CP_ASYNC_CG_16B, dv, sv, pred != 0, 16)
    commit_group(SM80_CP_ASYNC_COMMIT)
    wait_group(SM80_CP_ASYNC_WAIT, 0)
    syncthreads()
    for i in 0 ..< 16:
      output[i] = smem[i]

proc runTest() =
  var src: array[16, uint8]
  for i in 0 ..< 16:
    src[i] = uint8(i + 1)
  var engine = newEngine(runCuda)
  engine.ingest(asyncKernel)
  let sDev = engine.allocDevice(uint8, 16)
  engine.copyToDeviceFromHost(sDev, src)
  let oDev = engine.allocDevice(uint8, 16)
  var got: array[16, uint8]
  engine.launchKernel<<(1, 1)>>("cpAsyncShared", oDev, (sDev, 1'i32))
  engine.copyToHostFromDevice(got, oDev)
  for i in 0 ..< 16:
    doAssert got[i] == src[i],
      "predicate true byte " & $i & ": got " & $got[i] & " want " & $src[i]
  engine.launchKernel<<(1, 1)>>("cpAsyncShared", oDev, (sDev, 0'i32))
  engine.copyToHostFromDevice(got, oDev)
  for i in 0 ..< 16:
    doAssert got[i] == 0'u8,
      "predicate false byte " & $i & ": got " & $got[i] & " want 0"
  engine.launchKernel<<(1, 1)>>("cpAsyncSharedNoZfill", oDev, (sDev, 1'i32))
  engine.copyToHostFromDevice(got, oDev)
  for i in 0 ..< 16:
    doAssert got[i] == src[i],
      "no-zfill predicate true byte " & $i & ": got " & $got[i] & " want " & $src[i]
  engine.launchKernel<<(1, 1)>>("cpAsyncSharedNoZfill", oDev, (sDev, 0'i32))
  engine.copyToHostFromDevice(got, oDev)
  for i in 0 ..< 16:
    doAssert got[i] == 0xAA'u8,
      "no-zfill predicate false byte " & $i & ": got " & $got[i] & " want 170"

when isMainModule:
  runTest()
