## CUDA: packed fp16/bf16 pair conversion builtins on device
##
## Test that `packFloat32x2ToFp16x2` and `packFloat32x2ToBf16x2` pack `lo` low and `hi` high through the CUDA pair intrinsics.
##
## Run:
##   nim c -r --hints:off --warnings:off --outdir=build/tests \
##     --nimcache:nimcache/tests \
##     workspace/crucible/tests/codegen/cuda/functions/t_cuda_packed_convert.nim

import workspace/crucible

const packedConvertCuda = cuda:
  proc packedConvertKernel(
      f16Out, bf16Out: ptr UncheckedArray[uint32],
      lo, hi: ptr UncheckedArray[float32]) {.global.} =
    let k = int(thread_position_in_grid.x)
    f16Out[k] = packFloat32x2ToFp16x2(lo[k], hi[k])
    bf16Out[k] = packFloat32x2ToBf16x2(lo[k], hi[k])

proc runTest() =
  var engine = newEngine(runCuda)
  engine.ingest(packedConvertCuda)
  let n = 4
  let loHost = [1.0'f32, 3.14159'f32, -2.5'f32, 0.0001'f32]
  let hiHost = [2.0'f32, -1.0'f32, 0.5'f32, 65504.0'f32]
  let loDev = engine.allocDevice(float32, n)
  let hiDev = engine.allocDevice(float32, n)
  let f16Dev = engine.allocDevice(uint32, n)
  let bf16Dev = engine.allocDevice(uint32, n)
  engine.copyToDeviceFromHost(loDev, loHost.toOpenArray(0, n - 1))
  engine.copyToDeviceFromHost(hiDev, hiHost.toOpenArray(0, n - 1))
  engine.launchKernel<<(1, n)>>("packedConvertKernel", f16Dev, (bf16Dev, loDev, hiDev))
  var f16Packed, bf16Packed: array[4, uint32]
  engine.copyToHostFromDevice(f16Packed.toOpenArray(0, n - 1), f16Dev)
  engine.copyToHostFromDevice(bf16Packed.toOpenArray(0, n - 1), bf16Dev)
  for k in 0 ..< n:
    let f16Ref = uint32(cast[uint16](toFp16(loHost[k]))) or
      (uint32(cast[uint16](toFp16(hiHost[k]))) shl 16)
    doAssert f16Packed[k] == f16Ref,
      "fp16 lane " & $k & ": got " & $f16Packed[k] & ", expected " & $f16Ref
    let bf16Ref = uint32(cast[uint16](toBf16(loHost[k]))) or
      (uint32(cast[uint16](toBf16(hiHost[k]))) shl 16)
    doAssert bf16Packed[k] == bf16Ref,
      "bf16 lane " & $k & ": got " & $bf16Packed[k] & ", expected " & $bf16Ref

runTest()
