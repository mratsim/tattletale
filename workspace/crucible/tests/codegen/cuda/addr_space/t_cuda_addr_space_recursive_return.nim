## CUDA: recursive pointer-returning device function specialized on a shared pointer
##
## Test that recursive device functions returning a shared pointer leaf read through the returned pointer in both return and result forms.
##
## Run:
##   nim c -r --hints:off --warnings:off \
##     --outdir:build/tests --nimcache:nimcache/tests \
##     workspace/crucible/tests/codegen/cuda/addr_space/t_cuda_addr_space_recursive_return.nim

import workspace/crucible

proc rec(p: ptr UncheckedArray[uint32], n: int32): ptr UncheckedArray[uint32] {.device.} =
  if n == 0:
    return p
  return rec(p, n - 1)

proc recResult(p: ptr UncheckedArray[uint32], n: int32): ptr UncheckedArray[uint32] {.device.} =
  if n == 0:
    return p
  result = recResult(p, n - 1)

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
      outp[2] = recResult(shared, 3)[0]
      outp[3] = recResult(inp, 3)[0]

proc runTest() =
  var engine = newEngine(runCuda)
  engine.ingest(recursiveReturnKernel)
  var inp: array[4, uint32]
  for i in 0 ..< 4:
    inp[i] = uint32(i + 1)
  var outp: array[4, uint32]
  let outpDev = engine.allocDevice(uint32, outp.len)
  let inpDev = engine.allocDevice(uint32, inp.len)
  engine.copyToDeviceFromHost(inpDev, inp)
  engine.launchKernel<<(grid: (1, 1), blk: (4, 1))>>("kern", outpDev, (inpDev,))
  engine.copyToHostFromDevice(outp, outpDev)
  doAssert outp[0] == 11'u32, "shared recursive return: " & $outp[0]
  doAssert outp[1] == 1'u32, "global recursive return: " & $outp[1]
  doAssert outp[2] == 11'u32, "shared recursive result: " & $outp[2]
  doAssert outp[3] == 1'u32, "global recursive result: " & $outp[3]
  echo "[OK] CUDA: recursive pointer-returning callee keeps the shared return space"

when isMainModule:
  runTest()
