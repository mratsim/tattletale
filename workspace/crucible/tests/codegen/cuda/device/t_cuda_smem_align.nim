## CUDA: aligned shared-memory local declarations
##
## Test that `{.smem, align(16).}` declares 16-byte-aligned shared storage in either pragma order.
##
## Run:
##   nim c -r --hints:off --warnings:off \
##     --outdir:build/tests --nimcache:nimcache/tests \
##     workspace/crucible/tests/codegen/cuda/device/t_cuda_smem_align.nim

import workspace/crucible

const SmemAlign = 16

const alignedSmemCu = cuda:
  proc alignedSmemKernel(output: ptr UncheckedArray[uint64]) {.global.} =
    var spacer {.smem.}: array[1, uint32]
    var first {.smem, align(16).}: array[4, uint32]
    var second {.align(16), smem.}: array[4, uint32]
    var third {.smem, align(SmemAlign).}: array[4, uint32]
    var wide {.smem, align(32).}: array[4, uint32]
    var initialized {.smem, align(16).}: array[4, uint32] = [1'u32, 2, 3, 4]
    spacer[0] = 7'u32
    if thread_position_in_threadgroup.x == 0:
      output[0] = cast[uint64](addr first[0]) mod 16'u64
      output[1] = cast[uint64](addr second[0]) mod 16'u64
      output[2] = cast[uint64](addr third[0]) mod 16'u64
      output[3] = cast[uint64](addr wide[0]) mod 32'u64
      output[4] = cast[uint64](addr initialized[0]) mod 16'u64
      output[5] = cast[uint64](initialized[3])
      output[6] = cast[uint64](spacer[0]) mod 4'u64

proc runTest() =
  var engine = newEngine(runCuda)
  engine.ingest(alignedSmemCu)
  let outDev = engine.allocDevice(uint64, 7)
  engine.launchKernel<<(grid: (1, 1), blk: (4, 1))>>("alignedSmemKernel", outDev, ())
  var got: array[7, uint64]
  engine.copyToHostFromDevice(got.toOpenArray(0, 7 - 1), outDev)
  doAssert got[0] == 0, "smem, align(16) local has address mod 16 " & $got[0]
  doAssert got[1] == 0, "align(16), smem local has address mod 16 " & $got[1]
  doAssert got[2] == 0, "constant alignment local has address mod 16 " & $got[2]
  doAssert got[3] == 0, "align(32) local has address mod 32 " & $got[3]
  doAssert got[4] == 0, "initialized align(16) local has address mod 16 " & $got[4]
  doAssert got[5] == 4, "initialized align(16) local stores element 3 as " & $got[5]
  doAssert got[6] == 3, "spacer local stores 7 mod 4 as " & $got[6]

when isMainModule:
  runTest()
