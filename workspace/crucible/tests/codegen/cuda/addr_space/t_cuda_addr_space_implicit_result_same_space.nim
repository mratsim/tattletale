## CUDA: same-space implicit `result` assignments in a branch
##
## Test that a device function assigning one pointer space to `result` on both branches reads the chosen pointer through its clone.
##
## Run:
##   nim c -r --hints:off --warnings:off \
##     --outdir:build/tests --nimcache:nimcache/tests \
##     workspace/crucible/tests/codegen/cuda/addr_space/t_cuda_addr_space_implicit_result_same_space.nim

import workspace/crucible

proc chooseSame(a, b: ptr UncheckedArray[uint32], c: bool): ptr UncheckedArray[uint32] {.device.} =
  if c:
    result = a
  else:
    result = b

const sameSpaceKernel = cuda:
  proc kern(outp: ptr UncheckedArray[uint32], inp: ptr UncheckedArray[uint32], c: bool) {.global.} =
    var scratchA {.smem.}: array[4, uint32]
    var scratchB {.smem.}: array[4, uint32]
    let t = thread_position_in_threadgroup.x
    if t < 4:
      scratchA[t] = inp[t] + 10'u32
      scratchB[t] = inp[t] + 20'u32
    threadgroup_barrier()
    if t == 0:
      let a = cast[ptr UncheckedArray[uint32]](addr scratchA[0])
      let b = cast[ptr UncheckedArray[uint32]](addr scratchB[0])
      outp[0] = chooseSame(a, b, c)[0]
      outp[1] = chooseSame(a, b, not c)[0]

proc runTest() =
  var engine = newEngine(runCuda)
  engine.ingest(sameSpaceKernel)
  var inp: array[4, uint32]
  for i in 0 ..< 4:
    inp[i] = uint32(i + 1)
  var outp: array[2, uint32]
  let inpDev = engine.allocDevice(uint32, inp.len)
  let outpDev = engine.allocDevice(uint32, outp.len)
  engine.copyToDeviceFromHost(inpDev, inp)
  engine.launchKernel<<(grid: (1, 1), blk: (4, 1))>>("kern", outpDev, (inpDev, true))
  engine.copyToHostFromDevice(outp, outpDev)
  doAssert outp[0] == 11'u32, "shared branch result: " & $outp[0]
  doAssert outp[1] == 21'u32, "other shared branch result: " & $outp[1]
  echo "[OK] CUDA: same-space implicit result assignments keep the chosen shared pointer"

when isMainModule:
  runTest()
