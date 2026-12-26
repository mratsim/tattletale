## Staged copy chunk geometry, alignment checks and host compile
##
## Test that staged copy maps 16-byte chunks, checks alignment, zero-fills out-of-bounds tiles and runs on host.
##
## Run:
##   nim c -r --outdir:build/tests workspace/ceramic/tests/pipeline/t_pipeline_copy_geometry.nim

import workspace/crucible
import workspace/ceramic/src/int_tuples
import workspace/ceramic/src/layout_algebra
import workspace/ceramic/src/tensors
import workspace/ceramic/src/tile_algebra
import workspace/ceramic/src/pipeline

proc testGeometry() =
  doAssert stagedChunkElems(2) == 8
  doAssert stagedChunkElems(4) == 4
  doAssert stagedElemChunkable(2) and stagedElemChunkable(4)
  doAssert not stagedElemChunkable(3)
  doAssert stagedChunksPerRow(16, 2) == 2
  doAssert stagedTotalChunks(32, 16, 2) == 64
  doAssert stageWordCount(bfloat16, 2, 32, 16) == 520
  doAssert stageWordCount(float32, 2, 32, 16) == 1032

  var offsets: seq[int]
  for c in 0 ..< 64:
    let rc = c div 2
    let kc = c mod 2
    offsets.add stagedChunkElemOffset(rc, kc, 16, 8)
  for i in 0 ..< 64:
    doAssert offsets[i] == i * 8

  doAssert stagedStrideAligned(16, 2)
  doAssert stagedStrideAligned(8, 2)
  doAssert stagedStrideAligned(8, 4)
  doAssert not stagedStrideAligned(1, 2)

  doAssert stagedAddressAligned(16'u64, 0, 2)
  doAssert not stagedAddressAligned(16'u64, 1, 2)
  doAssert stagedAddressAligned(0'u64, 8, 2)
  doAssert stagedAddressAligned(8'u64, 4, 2)
  doAssert not stagedAddressAligned(15'u64, 0, 2)

proc runCopy(A: TensorView[bfloat16, Layout[(int, int), (int, int)]], words: var array[520, uint32], crd: (int, int)) =
  let aStage = stageView(bfloat16, 2, 32, 16, addr words[0])
  aStage.copy(0, A, crd)

proc testCopyHost() =
  var A = make_tensor(bfloat16, (64, 64))
  for i in 0 ..< 64 * 64:
    A.data[i] = cast[bfloat16](uint16((i mod 60000) + 1))
  let M = 64
  let K = 64
  let aView = make_view(cast[ptr UncheckedArray[bfloat16]](addr A.data[0]),
                        make_layout((int(M), int(K)), (int(K), int(1))))

  var words: array[520, uint32]
  for i in 0 ..< 520:
    words[i] = 0xFFFFFFFF'u32
  runCopy(aView, words, (0, 0))
  let aStage = stageView(bfloat16, 2, 32, 16, addr words[0])
  let slot = aStage(0, _, _)
  for j in 0 ..< 8:
    doAssert cast[uint16](slot.data[slot.offset + j]) == cast[uint16](A.data[j]),
      "chunk 0 element " & $j & " mismatch"
  doAssert cast[uint16](slot.data[slot.offset + 16*16 + 0]) ==
    cast[uint16](A.data[16*64 + 0]), "chunk 32 row 16 mismatch"
  doAssert cast[uint16](slot.data[slot.offset + 8]) == 0xFFFF'u16,
    "chunk 1 belongs to another lane and stays untouched"

  for i in 0 ..< 520:
    words[i] = 0xFFFFFFFF'u32
  runCopy(aView, words, (10, 0))
  let offStage = stageView(bfloat16, 2, 32, 16, addr words[0])
  let offSlot = offStage(0, _, _)
  for j in 0 ..< 8:
    doAssert cast[uint16](offSlot.data[offSlot.offset + j]) == 0'u16,
      "out-of-bounds row zero-fill element " & $j

proc main() =
  testGeometry()
  testCopyHost()
  echo "[OK] t_pipeline_copy_geometry"

main()
