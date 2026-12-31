## CUDA: first initialization of uninitialized pointer locals inside nested blocks
##
## Test that an uninitialized pointer local and a ternary branch temp retyped from shared pointers read the selected shared element.
##
## Run:
##   nim c -r --hints:off --warnings:off \
##     --outdir:build/tests --nimcache:nimcache/tests \
##     workspace/crucible/tests/codegen/cuda/addr_space/t_cuda_addr_space_nested_first_init.nim

import workspace/crucible

proc branchInit(p: ptr UncheckedArray[uint32], outp: ptr UncheckedArray[uint32], c: bool) {.device.} =
  var view: ptr UncheckedArray[uint32]
  if c:
    view = p
  else:
    view = p
  outp[0] = view[0]

proc branchVal(p: ptr UncheckedArray[uint32], outp: ptr UncheckedArray[uint32], c: bool) {.device.} =
  let v = if c:
    block:
      let x = p
      x
  else:
    p
  outp[1] = v[0]

const nestedFirstInitKernel = cuda:
  proc kern(outp: ptr UncheckedArray[uint32], inp: ptr UncheckedArray[uint32], c: bool) {.global.} =
    var scratch {.smem.}: array[4, uint32]
    let t = thread_position_in_threadgroup.x
    if t < 4:
      scratch[t] = inp[t] + 10'u32
    threadgroup_barrier()
    if t == 0:
      let shared = cast[ptr UncheckedArray[uint32]](addr scratch[0])
      branchInit(shared, outp, c)
      branchVal(shared, outp, c)

proc runTest() =
  var engine = newEngine(runCuda)
  engine.ingest(nestedFirstInitKernel)
  var inp: array[4, uint32]
  for i in 0 ..< 4:
    inp[i] = uint32(i + 1)
  var outp: array[2, uint32]
  let inpDev = engine.allocDevice(uint32, inp.len)
  let outpDev = engine.allocDevice(uint32, outp.len)
  engine.copyToDeviceFromHost(inpDev, inp)
  engine.launchKernel<<(grid: (1, 1), blk: (4, 1))>>("kern", outpDev, (inpDev, true))
  engine.copyToHostFromDevice(outp, outpDev)
  doAssert outp[0] == 11'u32, "branch first-init shared readback: " & $outp[0]
  doAssert outp[1] == 11'u32, "ternary branch temp shared readback: " & $outp[1]
  echo "[OK] CUDA: nested first initialization retypes uninitialized pointer locals"

when isMainModule:
  runTest()
