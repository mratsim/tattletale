## CUDA: address-space specialization of pointer-returning device functions.
##
## Test that pointer-returning callees take two same-shaped mixed-space arguments and return the space of the returned argument.
##
## Run:
##   nim c -r --hints:off --warnings:off \
##     --outdir:build/tests --nimcache:nimcache/tests \
##     workspace/crucible/tests/codegen/cuda/addr_space/t_cuda_addr_space_mixed_return.nim

import workspace/crucible

proc pickFirst(a, b: ptr UncheckedArray[uint32]): ptr UncheckedArray[uint32] {.device.} =
  result = a

proc pickSecond(a, b: ptr UncheckedArray[uint32]): ptr UncheckedArray[uint32] {.device.} =
  result = b

proc castReturn(p: ptr uint32): ptr UncheckedArray[uint32] {.device.} =
  result = cast[ptr UncheckedArray[uint32]](p)

const mixedReturnKernel = cuda:
  proc kern(outp: ptr UncheckedArray[uint32], inp: ptr UncheckedArray[uint32]) {.global.} =
    var scratch {.smem.}: array[4, uint32]
    let t = thread_position_in_threadgroup.x
    if t < 4:
      scratch[t] = inp[t] + 10'u32
    threadgroup_barrier()
    if t == 0:
      let shared = cast[ptr UncheckedArray[uint32]](addr scratch[0])
      outp[0] = pickFirst(inp, shared)[0]
      outp[1] = pickFirst(shared, inp)[0]
      outp[2] = pickSecond(inp, shared)[0]
      outp[3] = pickSecond(shared, inp)[0]
      outp[4] = castReturn(cast[ptr uint32](addr scratch[0]))[0]
      outp[5] = castReturn(cast[ptr uint32](addr inp[0]))[0]

proc runTest() =
  var engine = newEngine(runCuda)
  engine.ingest(mixedReturnKernel)
  var inp: array[4, uint32]
  for i in 0 ..< 4:
    inp[i] = uint32(i + 1)
  var outp: array[6, uint32]
  let inpDev = engine.allocDevice(uint32, inp.len)
  let outpDev = engine.allocDevice(uint32, outp.len)
  engine.copyToDeviceFromHost(inpDev, inp)
  engine.launchKernel<<(grid: (1, 1), blk: (4, 1))>>("kern", outpDev, (inpDev,))
  engine.copyToHostFromDevice(outp, outpDev)
  let expected: array[6, uint32] = [1'u32, 11'u32, 11'u32, 1'u32, 11'u32, 1'u32]
  for i in 0 ..< 6:
    doAssert outp[i] == expected[i],
      "mixed return output[" & $i & "]: got " & $outp[i] & " want " & $expected[i]
  echo "[OK] CUDA: pointer-returning callees carry each argument's address space through the return"

when isMainModule:
  runTest()
