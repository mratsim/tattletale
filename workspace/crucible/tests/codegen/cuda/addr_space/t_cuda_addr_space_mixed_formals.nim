## CUDA: address-space specialization of mixed pointer formals
##
## Test that one device function with dst and src pointer formals serves global and shared combinations.
##
## Run:
##   nim c -r --hints:off --warnings:off \
##     --outdir:build/tests --nimcache:nimcache/tests \
##     workspace/crucible/tests/codegen/cuda/addr_space/t_cuda_addr_space_mixed_formals.nim

import workspace/crucible

const mixedFormalsKernel = cuda:
  proc copyPair(dst, src: ptr UncheckedArray[uint32], n: int32) {.device.} =
    for i in 0 ..< n:
      dst[i] = src[i] + 1'u32
  proc kern(outp, inp: ptr UncheckedArray[uint32]) {.global.} =
    var scratch {.smem.}: array[4, uint32]
    var scratch2 {.smem.}: array[4, uint32]
    copyPair(outp, inp, 4)
    copyPair(cast[ptr UncheckedArray[uint32]](addr scratch[0]), inp, 4)
    copyPair(cast[ptr UncheckedArray[uint32]](addr outp[4]),
      cast[ptr UncheckedArray[uint32]](addr scratch[0]), 4)
    copyPair(cast[ptr UncheckedArray[uint32]](addr scratch2[0]),
      cast[ptr UncheckedArray[uint32]](addr scratch[0]), 4)
    copyPair(cast[ptr UncheckedArray[uint32]](addr outp[8]),
      cast[ptr UncheckedArray[uint32]](addr scratch2[0]), 4)

proc runTest() =
  var engine = newEngine(runCuda)
  engine.ingest(mixedFormalsKernel)
  var inp: array[4, uint32]
  for i in 0 ..< 4:
    inp[i] = uint32(i + 1)
  var outp: array[12, uint32]
  let outpDev = engine.allocDevice(uint32, outp.len)
  let inpDev = engine.allocDevice(uint32, inp.len)
  engine.copyToDeviceFromHost(inpDev, inp)
  engine.launchKernel<<(grid: (1, 1), blk: (1, 1))>>("kern", outpDev, (inpDev,))
  engine.copyToHostFromDevice(outp, outpDev)
  let expected: array[12, uint32] = [
    2'u32, 3'u32, 4'u32, 5'u32,
    3'u32, 4'u32, 5'u32, 6'u32,
    4'u32, 5'u32, 6'u32, 7'u32]
  for i in 0 ..< 12:
    doAssert outp[i] == expected[i],
      "copyPair output[" & $i & "]: got " & $outp[i] & " want " & $expected[i]

when isMainModule:
  runTest()
