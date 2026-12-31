## CUDA: recursive pointer-returning device function specialized on a shared pointer
##
## Test that a recursive device function returning a shared pointer leaf compiles and reads through the returned pointer.
##
## Run:
##   nim c -r --hints:off --warnings:off \
##     --outdir:build/tests --nimcache:nimcache/tests \
##     workspace/crucible/tests/codegen/cuda/functions/t_cuda_addr_space_recursive_return.nim

import workspace/crucible

proc rec(p: ptr UncheckedArray[uint32], n: int32): ptr UncheckedArray[uint32] {.device.} =
  if n == 0:
    return p
  return rec(p, n - 1)

const recursiveReturnKernel = cuda:
  proc kern(outp: ptr UncheckedArray[uint32], inp: ptr UncheckedArray[uint32]) {.global.} =
    var scratch {.smem.}: array[4, uint32]
    let t = thread_position_in_threadgroup.x
    if t < 4:
      scratch[t] = inp[t] + 10'u32
    threadgroup_barrier()
    if t == 0:
      let shared = cast[ptr UncheckedArray[uint32]](addr scratch[0])
      outp[0] = rec(shared, 3)[0]
      outp[1] = rec(inp, 3)[0]

proc runTest() =
  var engine = newEngine(runCuda)
  engine.ingest(recursiveReturnKernel)
  var inp: array[4, uint32]
  for i in 0 ..< 4:
    inp[i] = uint32(i + 1)
  var outp: array[2, uint32]
  let outpDev = engine.allocDevice(uint32, outp.len)
  let inpDev = engine.allocDevice(uint32, inp.len)
  engine.copyToDeviceFromHost(inpDev, inp)
  engine.launchKernel<<(grid: (1, 1), blk: (4, 1))>>("kern", outpDev, (inpDev,))
  engine.copyToHostFromDevice(outp, outpDev)
  doAssert outp[0] == 11'u32, "shared recursive return: " & $outp[0]
  doAssert outp[1] == 1'u32, "global recursive return: " & $outp[1]
  echo "[OK] CUDA: recursive pointer-returning callee keeps the shared return space"

when isMainModule:
  runTest()
