## CUDA: transitive address-space specialization through a device call chain
##
## Test that one transitive device call chain reads global and shared pointer leaves correctly.
##
## Run:
##   nim c -r --hints:off --warnings:off \
##     --outdir:build/tests --nimcache:nimcache/tests \
##     workspace/crucible/tests/codegen/cuda/addr_space/t_cuda_addr_space_call_chain.nim

import workspace/crucible

proc cSum(p: ptr UncheckedArray[uint32], n: int32): uint32 {.device.} =
  var s: uint32 = 0
  for i in 0 ..< n:
    s += p[i]
  result = s

proc bUp(p: ptr UncheckedArray[uint32], n: int32): uint32 {.device.} =
  result = cSum(p, n) + 1'u32

proc aTwice(p: ptr UncheckedArray[uint32], n: int32): uint32 {.device.} =
  result = bUp(p, n) * 2'u32

const chainKernel = cuda:
  proc kern(outp, inp: ptr UncheckedArray[uint32]) {.global.} =
    var scratch {.smem.}: array[4, uint32]
    let t = thread_position_in_threadgroup.x
    if t < 4:
      scratch[t] = inp[t] + 10'u32
    threadgroup_barrier()
    if t == 0:
      outp[0] = aTwice(inp, 4)
      outp[1] = aTwice(cast[ptr UncheckedArray[uint32]](addr scratch[0]), 4)

proc runTest() =
  var engine = newEngine(runCuda)
  engine.ingest(chainKernel)
  var inp: array[4, uint32]
  for i in 0 ..< 4:
    inp[i] = uint32(i + 1)
  var outp: array[2, uint32]
  let outpDev = engine.allocDevice(uint32, outp.len)
  let inpDev = engine.allocDevice(uint32, inp.len)
  engine.copyToDeviceFromHost(inpDev, inp)
  engine.launchKernel<<(grid: (1, 1), blk: (4, 1))>>("kern", outpDev, (inpDev,))
  engine.copyToHostFromDevice(outp, outpDev)
  doAssert outp[0] == 22'u32, "global chain result: " & $outp[0]
  doAssert outp[1] == 102'u32, "shared chain result: " & $outp[1]

when isMainModule:
  runTest()
