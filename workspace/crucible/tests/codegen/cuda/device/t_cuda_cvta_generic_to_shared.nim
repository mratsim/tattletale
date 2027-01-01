## CUDA: generic-to-shared pointer conversion builtin
##
## Test that `cvtaGenericToShared` converts adjacent shared elements to shared addresses differing by the element width.
##
## Run:
##   nim c -r --hints:off --warnings:off \
##     --outdir:build/tests --nimcache:nimcache/tests \
##     workspace/crucible/tests/codegen/cuda/device/t_cuda_cvta_generic_to_shared.nim

import workspace/crucible

const cvtaCu = cuda:
  proc cvtaKernel(output: ptr UncheckedArray[uint32]) {.global.} =
    var s {.smem, align(16).}: array[4, uint32]
    let base = cvtaGenericToShared(addr s[0])
    let next = cvtaGenericToShared(addr s[1])
    output[0] = next - base

proc runTest() =
  var engine = newEngine(runCuda)
  engine.ingest(cvtaCu)
  let outDev = engine.allocDevice(uint32, 1)
  engine.launchKernel<<(grid: (1, 1), blk: (1, 1))>>("cvtaKernel", outDev, ())
  var got: array[1, uint32]
  engine.copyToHostFromDevice(got.toOpenArray(0, 1 - 1), outDev)
  doAssert got[0] == 4'u32, "adjacent shared uint32 addresses differ by 4, got " & $got[0]

when isMainModule:
  runTest()
