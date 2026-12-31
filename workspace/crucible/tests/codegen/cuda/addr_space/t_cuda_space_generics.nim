## CUDA: per-address-space callee instantiation.
##
## Test that one device function with a pointer parameter serves global, shared, and local call sites.
##
## Run:
##   nim c -r --hints:off --warnings:off \
##     --outdir:build/tests --nimcache:nimcache/tests \
##     workspace/crucible/tests/codegen/cuda/addr_space/t_cuda_space_generics.nim

import workspace/crucible

proc readAt(p: ptr UncheckedArray[float32], i: int32): float32 {.device.} =
  p[i]

const spaceGenCu = cuda:
  proc kern(outp: ptr UncheckedArray[float32]) {.global.} =
    var scratch {.smem.}: array[8, float32]
    var priv: array[8, float32]
    let t = thread_position_in_threadgroup.x
    if t == 0:
      for i in 0 ..< 8:
        scratch[i] = outp[i] + 100.0'f32
        priv[i] = outp[i] + 200.0'f32
    threadgroup_barrier()
    if t == 0:
      outp[8] = readAt(outp, 3)
      outp[9] = readAt(cast[ptr UncheckedArray[float32]](addr scratch[0]), 5)
      outp[10] = readAt(cast[ptr UncheckedArray[float32]](addr priv[0]), 7)

proc runTest() =
  var engine = newEngine(runCuda)
  engine.ingest(spaceGenCu)
  let dev = engine.allocDevice(float32, 16)
  var host: array[16, float32]
  for i in 0 ..< 8:
    host[i] = 1000.0'f32 + float32(i)
  engine.copyToDeviceFromHost(dev, host.toOpenArray(0, 16 - 1))
  engine.launchKernel<<(grid: (1, 1), blk: (8, 1))>>("kern", dev, ())
  var got: array[16, float32]
  engine.copyToHostFromDevice(got.toOpenArray(0, 16 - 1), dev)
  let expected: array[16, float32] = [
    1000.0'f32, 1001.0'f32, 1002.0'f32, 1003.0'f32, 1004.0'f32, 1005.0'f32,
    1006.0'f32, 1007.0'f32,
    1003.0'f32,
    1105.0'f32,
    1207.0'f32,
    0.0'f32, 0.0'f32, 0.0'f32, 0.0'f32, 0.0'f32]
  for i in 0 ..< 16:
    doAssert got[i] == expected[i],
      "kern output: element " & $i & " got " & $got[i] &
      " want " & $expected[i]
  echo "[OK] CUDA: device fn instantiates per argument address space," &
    " all three call sites read their own storage"

when isMainModule:
  runTest()
