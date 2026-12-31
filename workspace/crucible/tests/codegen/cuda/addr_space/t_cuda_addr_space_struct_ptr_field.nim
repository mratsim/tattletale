## CUDA: address-space specialization of a struct with a pointer field
##
## Test that one device function taking a struct with a pointer field reads global and shared backing across reassigned views.
##
## Run:
##   nim c -r --hints:off --warnings:off \
##     --outdir:build/tests --nimcache:nimcache/tests \
##     workspace/crucible/tests/codegen/cuda/addr_space/t_cuda_addr_space_struct_ptr_field.nim

import workspace/crucible

type
  View = object
    data: ptr UncheckedArray[uint32]
    n: int32

proc sumView(v: View): uint32 {.device.} =
  var s: uint32 = 0
  for i in 0 ..< v.n:
    s += v.data[i]
  result = s

const structPtrKernel = cuda:
  proc kern(outp: ptr UncheckedArray[uint32], inp: ptr UncheckedArray[uint32]) {.global.} =
    var scratch {.smem.}: array[4, uint32]
    let t = thread_position_in_threadgroup.x
    if t < 4:
      scratch[t] = inp[t] + 10'u32
    threadgroup_barrier()
    if t == 0:
      let gv = View(data: inp, n: 4)
      let sv = View(data: cast[ptr UncheckedArray[uint32]](addr scratch[0]), n: 4)
      outp[0] = sumView(gv)
      outp[1] = sumView(sv)
  proc reassignKernel(outp: ptr UncheckedArray[uint32], inp: ptr UncheckedArray[uint32]) {.global.} =
    var scratch {.smem.}: array[4, uint32]
    let t = thread_position_in_threadgroup.x
    if t < 4:
      scratch[t] = inp[t] + 10'u32
    threadgroup_barrier()
    if t == 0:
      var v: View
      v = View(data: inp, n: 4)
      outp[0] = sumView(v)
      v = View(data: cast[ptr UncheckedArray[uint32]](addr scratch[0]), n: 4)
      outp[1] = sumView(v)

proc runTest() =
  var engine = newEngine(runCuda)
  engine.ingest(structPtrKernel)
  var inp: array[4, uint32]
  for i in 0 ..< 4:
    inp[i] = uint32(i + 1)
  var outp: array[2, uint32]
  let outpDev = engine.allocDevice(uint32, outp.len)
  let inpDev = engine.allocDevice(uint32, inp.len)
  engine.copyToDeviceFromHost(inpDev, inp)
  engine.launchKernel<<(grid: (1, 1), blk: (4, 1))>>("kern", outpDev, (inpDev,))
  engine.copyToHostFromDevice(outp, outpDev)
  doAssert outp[0] == 10'u32, "global view sum: " & $outp[0]
  doAssert outp[1] == 50'u32, "shared view sum: " & $outp[1]
  let zero: array[2, uint32] = [0'u32, 0'u32]
  engine.copyToDeviceFromHost(outpDev, zero)
  engine.launchKernel<<(grid: (1, 1), blk: (4, 1))>>("reassignKernel", outpDev, (inpDev,))
  engine.copyToHostFromDevice(outp, outpDev)
  doAssert outp[0] == 10'u32, "global view before reassignment: " & $outp[0]
  doAssert outp[1] == 50'u32, "shared view after reassignment: " & $outp[1]

when isMainModule:
  runTest()
