## CUDA: addr-of vs pointer-cast typing across global and shared storage
##
## Test that a device function taking a pointer local keeps addr-of and pointer-cast semantics on global and shared backing.
##
## Run:
##   nim c -r --hints:off --warnings:off \
##     --outdir:build/tests --nimcache:nimcache/tests \
##     workspace/crucible/tests/codegen/cuda/functions/t_cuda_addr_space_addr_of_pointer.nim

import workspace/crucible

proc readTmpValue(p: ptr UncheckedArray[uint32]): uint32 {.device.} =
  var tmp = p
  let pp = addr tmp
  let raw = cast[ptr uint32](tmp)
  result = raw[] + pp[][0]

const tmpKernel = cuda:
  proc kern(outp, inp: ptr UncheckedArray[uint32]) {.global.} =
    var scratch {.smem.}: array[4, uint32]
    let t = thread_position_in_threadgroup.x
    if t < 4:
      scratch[t] = inp[t] + 10'u32
    threadgroup_barrier()
    if t == 0:
      outp[0] = readTmpValue(inp)
      outp[1] = readTmpValue(cast[ptr UncheckedArray[uint32]](addr scratch[0]))

proc runTest() =
  var engine = newEngine(runCuda)
  engine.ingest(tmpKernel)
  var inp: array[4, uint32]
  for i in 0 ..< 4:
    inp[i] = uint32(i + 1)
  var outp: array[2, uint32]
  let outpDev = engine.allocDevice(uint32, outp.len)
  let inpDev = engine.allocDevice(uint32, inp.len)
  engine.copyToDeviceFromHost(inpDev, inp)
  engine.launchKernel<<(grid: (1, 1), blk: (4, 1))>>("kern", outpDev, (inpDev,))
  engine.copyToHostFromDevice(outp, outpDev)
  doAssert outp[0] == 2'u32, "global tmp read: " & $outp[0]
  doAssert outp[1] == 22'u32, "shared tmp read: " & $outp[1]
  echo "[OK] CUDA: addr-of and pointer-cast keep global and shared formals"

when isMainModule:
  runTest()
