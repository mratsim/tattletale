## CUDA: pointer cast, alias, assignment, and stored locals across spaces
##
## Test that a device function with pointer casts, aliases, and stored assignments reads global and shared backing correctly.
##
## Run:
##   nim c -r --hints:off --warnings:off \
##     --outdir:build/tests --nimcache:nimcache/tests \
##     workspace/crucible/tests/codegen/cuda/addr_space/t_cuda_addr_space_ptr_alias_store.nim

import workspace/crucible

proc readAlias(p: ptr UncheckedArray[uint32], outp: ptr UncheckedArray[uint32]) {.device.} =
  var alias: ptr UncheckedArray[uint32]
  alias = p
  var shifted: ptr UncheckedArray[uint32]
  shifted = cast[ptr UncheckedArray[uint32]](addr alias[1])
  let raw = cast[ptr uint32](alias)
  let restored = cast[ptr UncheckedArray[uint32]](raw)
  var value: uint32
  value = alias[0] + shifted[0] + restored[1]
  outp[0] = value
  outp[1] = alias[2]

const aliasKernel = cuda:
  proc kern(outp, inp: ptr UncheckedArray[uint32]) {.global.} =
    var scratch {.smem.}: array[4, uint32]
    let t = thread_position_in_threadgroup.x
    if t < 4:
      scratch[t] = inp[t] * 10'u32
    threadgroup_barrier()
    if t == 0:
      var globalOut: ptr UncheckedArray[uint32]
      globalOut = outp
      readAlias(inp, globalOut)
      var sharedView: ptr UncheckedArray[uint32]
      sharedView = cast[ptr UncheckedArray[uint32]](addr scratch[0])
      readAlias(sharedView, cast[ptr UncheckedArray[uint32]](addr outp[2]))

proc runTest() =
  var engine = newEngine(runCuda)
  engine.ingest(aliasKernel)
  var inp: array[4, uint32]
  for i in 0 ..< 4:
    inp[i] = uint32(i + 1)
  var outp: array[4, uint32]
  let outpDev = engine.allocDevice(uint32, outp.len)
  let inpDev = engine.allocDevice(uint32, inp.len)
  engine.copyToDeviceFromHost(inpDev, inp)
  engine.launchKernel<<(grid: (1, 1), blk: (4, 1))>>("kern", outpDev, (inpDev,))
  engine.copyToHostFromDevice(outp, outpDev)
  let expected: array[4, uint32] = [5'u32, 3'u32, 50'u32, 30'u32]
  for i in 0 ..< 4:
    doAssert outp[i] == expected[i],
      "alias output[" & $i & "]: got " & $outp[i] & " want " & $expected[i]

when isMainModule:
  runTest()
