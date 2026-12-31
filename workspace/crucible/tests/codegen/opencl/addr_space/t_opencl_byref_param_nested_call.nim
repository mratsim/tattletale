## OpenCL: a lowered by-ref device parameter in nested expressions
##
## Test that a device function with a large by-ref struct calls a scalar helper with a struct field at global and local pointer call sites.
##
## Run:
##   nim c -r --hints:off --warnings:off \
##     --outdir:build/tests --nimcache:nimcache/tests \
##     workspace/crucible/tests/codegen/opencl/addr_space/t_opencl_byref_param_nested_call.nim

import workspace/crucible

type
  Wide = object
    data: array[8, uint32]
    extra: uint32

proc scalarHelper(x: uint32): uint32 {.device.} =
  result = x + 1'u32

proc mixWide(w: Wide, p: ptr UncheckedArray[uint32]): uint32 {.device.} =
  result = scalarHelper(w.extra) + w.data[0] + p[0]

const byrefNestedCallCl = opencl:
  proc kern(outp: ptr UncheckedArray[uint32], inp: ptr UncheckedArray[uint32]) {.global.} =
    var scratch {.smem.}: array[4, uint32]
    let t = thread_position_in_threadgroup.x
    if t < 4:
      scratch[t] = inp[t] + 10'u32
    threadgroup_barrier()
    if t == 0:
      let w = Wide(data: [1'u32, 2, 3, 4, 5, 6, 7, 8], extra: 100'u32)
      outp[0] = mixWide(w, inp)
      outp[1] = mixWide(w, cast[ptr UncheckedArray[uint32]](addr scratch[0]))

proc runTest() =
  var engine = newEngine(runOpenCL)
  engine.ingest(byrefNestedCallCl)
  var inp: array[4, uint32]
  for i in 0 ..< 4:
    inp[i] = uint32(i + 5)
  let inpDev = engine.allocDevice(uint32, inp.len)
  let outpDev = engine.allocDevice(uint32, 2)
  engine.copyToDeviceFromHost(inpDev, inp)
  engine.launchKernel<<(grid: (1, 1), blk: (4, 1))>>("kern", outpDev, (inpDev,))
  var outp: array[2, uint32]
  engine.copyToHostFromDevice(outp, outpDev)
  doAssert outp[0] == 107'u32,
    "global pointer call site: got " & $outp[0] & ", want (100 + 1) + 1 + 5 = 107"
  doAssert outp[1] == 117'u32,
    "local pointer call site: got " & $outp[1] & ", want (100 + 1) + 1 + 15 = 117"
  echo "[OK] OpenCL: nested field call through a lowered by-ref parameter reads back both call sites"

when isMainModule:
  runTest()
