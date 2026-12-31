## CUDA: conflicting first-initialization spaces across branches refuse at compile time.
##
## Test that assigning shared and thread pointers to one uninitialized local
## in different branches dies in address-space instantiation, naming the conflict:
##
##   Error: conflicting address-space reassignment of 'view' in a nested block
##
## Run:
##   nim c --hints:off --warnings:off \
##     --outdir:build/tests --nimcache:nimcache/tests \
##     workspace/crucible/tests/codegen/cuda/addr_space/manual_cuda_addr_space_branch_conflict_refused.nim

import workspace/crucible

proc branchInitConflict(p: ptr UncheckedArray[uint32], outp: ptr UncheckedArray[uint32], c: bool) {.device.} =
  var priv: array[2, uint32]
  priv[0] = 7'u32
  var view: ptr UncheckedArray[uint32]
  if c:
    view = p
  else:
    view = cast[ptr UncheckedArray[uint32]](addr priv[0])
  outp[0] = view[0]

const branchInitConflictRefused = cuda:
  proc kern(outp: ptr UncheckedArray[uint32], inp: ptr UncheckedArray[uint32], c: bool) {.global.} =
    var scratch {.smem.}: array[4, uint32]
    scratch[0] = 9'u32
    branchInitConflict(cast[ptr UncheckedArray[uint32]](addr scratch[0]), outp, c)

proc runTest() =
  var engine = newEngine(runCuda)
  engine.ingest(branchInitConflictRefused)
  echo "UNREACHABLE — the conflicting first-initialization spaces must be refused at compile time"

when isMainModule:
  runTest()
