## Staged copy behavior over word-backed stage views
##
## Test that staged copy fills in-bounds chunks, zero-fills out-of-bounds lines and falls back elementwise.
##
## Run:
##   nim c -r --outdir:build/tests workspace/ceramic/tests/pipeline/t_pipeline_copy_geometry.nim

import workspace/crucible
import workspace/ceramic/src/int_tuples
import workspace/ceramic/src/layout_algebra
import workspace/ceramic/src/tensors
import workspace/ceramic/src/tile_algebra
import workspace/ceramic/src/pipeline

var storage: array[2048, uint64]

proc resetStorage() =
  for i in 0 ..< storage.len:
    storage[i] = 0x1111222233334444'u64

proc alignedAddr(): uint64 =
  (cast[uint64](addr storage[0]) + 15'u64) and not 15'u64

proc bf16Base(): ptr UncheckedArray[bfloat16] =
  cast[ptr UncheckedArray[bfloat16]](alignedAddr())

proc f32Base(): ptr UncheckedArray[float32] =
  cast[ptr UncheckedArray[float32]](alignedAddr())

proc pattern(i: int): uint16 =
  uint16((i mod 60000) + 1)

proc sentinelWords(n: int): seq[uint32] =
  result = newSeq[uint32](n)
  for i in 0 ..< n:
    result[i] = 0xFFFFFFFF'u32

proc testWordCounts() =
  doAssert stageWordCount(bfloat16, 2, 32, 16) == 520
  doAssert stageWordCount(float32, 2, 32, 16) == 1032

proc testFullChunkBf16() =
  resetStorage()
  let src = bf16Base()
  for i in 0 ..< 64 * 64:
    src[i] = cast[bfloat16](pattern(i))
  let view = make_view(src, make_layout((int(64), int(64)), (int(64), int(1))))
  var words = sentinelWords(stageWordCount(bfloat16, 2, 32, 16))
  let stage = stageView(bfloat16, 2, 32, 16, addr words[0])
  stage.copy(0, view, (0, 0))
  let slot0 = stage(0, _, _)
  for j in 0 ..< 8:
    doAssert cast[uint16](slot0.data[slot0.offset + j]) == pattern(j),
      "in-bounds chunk element " & $j
  for j in 0 ..< 8:
    doAssert cast[uint16](slot0.data[slot0.offset + 16 * 16 + j]) ==
      pattern(16 * 64 + j), "lane-strided chunk element " & $j
  doAssert cast[uint16](slot0.data[slot0.offset + 8]) == 0xFFFF'u16,
    "chunk owned by another lane stays untouched"

proc testFullChunkF32() =
  resetStorage()
  let src = f32Base()
  for i in 0 ..< 32 * 32:
    src[i] = float32(i + 1)
  let view = make_view(src, make_layout((int(32), int(32)), (int(32), int(1))))
  var words = sentinelWords(stageWordCount(float32, 2, 32, 16))
  let stage = stageView(float32, 2, 32, 16, addr words[0])
  stage.copy(0, view, (0, 0))
  let slot0 = stage(0, _, _)
  for line in [0, 8, 16, 24]:
    for j in 0 ..< 4:
      doAssert slot0.data[slot0.offset + line * 16 + j] == float32(line * 32 + j + 1),
        "f32 chunk line " & $line & " element " & $j

proc testOobZeroFill() =
  resetStorage()
  let src = bf16Base()
  for i in 0 ..< 2 * 128:
    src[i] = cast[bfloat16](pattern(i))
  let view = make_view(src, make_layout((int(2), int(128)), (int(128), int(1))))
  var words = sentinelWords(stageWordCount(bfloat16, 2, 4, 128))
  let stage = stageView(bfloat16, 2, 4, 128, addr words[0])
  stage.copy(0, view, (0, 0))
  let slot0 = stage(0, _, _)
  for j in 0 ..< 8:
    doAssert cast[uint16](slot0.data[slot0.offset + j]) == pattern(j),
      "in-bounds line element " & $j
  for j in 0 ..< 8:
    doAssert cast[uint16](slot0.data[slot0.offset + 2 * 128 + j]) == 0'u16,
      "out-of-bounds line zero-fill element " & $j

proc testKtail() =
  resetStorage()
  let src = bf16Base()
  for i in 0 ..< 32 * 4:
    src[i] = cast[bfloat16](pattern(i))
  let view = make_view(src, make_layout((int(32), int(4)), (int(4), int(1))))
  var words = sentinelWords(stageWordCount(bfloat16, 2, 32, 16))
  let stage = stageView(bfloat16, 2, 32, 16, addr words[0])
  stage.copy(0, view, (0, 0))
  let slot0 = stage(0, _, _)
  for j in 0 ..< 4:
    doAssert cast[uint16](slot0.data[slot0.offset + j]) == pattern(j),
      "k-tail in-bounds prefix " & $j
  for j in 4 ..< 8:
    doAssert cast[uint16](slot0.data[slot0.offset + j]) == 0'u16,
      "k-tail zero-fill " & $j
  for j in 0 ..< 4:
    doAssert cast[uint16](slot0.data[slot0.offset + 16 * 16 + j]) ==
      pattern(16 * 4 + j), "lane-strided k-tail prefix " & $j
  for j in 4 ..< 8:
    doAssert cast[uint16](slot0.data[slot0.offset + 16 * 16 + j]) == 0'u16,
      "lane-strided k-tail zero-fill " & $j

proc testStridedSource() =
  resetStorage()
  var src = make_tensor(bfloat16, (32, 16), (32, 2))
  for m in 0 ..< 32:
    for k in 0 ..< 16:
      src.data[m * 32 + k * 2] = cast[bfloat16](pattern(m * 16 + k))
  let view = src.view()
  var words = sentinelWords(stageWordCount(bfloat16, 2, 32, 16))
  let stage = stageView(bfloat16, 2, 32, 16, addr words[0])
  stage.copy(0, view, (0, 0))
  let slot0 = stage(0, _, _)
  for k in 0 ..< 8:
    doAssert cast[uint16](slot0.data[slot0.offset + k]) == pattern(k),
      "strided source element " & $k
    doAssert cast[uint16](slot0.data[slot0.offset + 16 * 16 + k]) ==
      pattern(16 * 16 + k), "strided lane-strided element " & $k

proc testOffset() =
  resetStorage()
  let src = bf16Base()
  let offset = 8
  for i in 0 ..< 64 * 64:
    src[offset + i] = cast[bfloat16](pattern(i))
  let view = make_view(src,
    make_layout((int(64), int(64)), (int(64), int(1))), offset)
  var words = sentinelWords(stageWordCount(bfloat16, 2, 32, 16))
  let stage = stageView(bfloat16, 2, 32, 16, addr words[0])
  stage.copy(0, view, (0, 0))
  let slot0 = stage(0, _, _)
  for j in 0 ..< 8:
    doAssert cast[uint16](slot0.data[slot0.offset + j]) == pattern(j),
      "offset chunk element " & $j
    doAssert cast[uint16](slot0.data[slot0.offset + 16 * 16 + j]) ==
      pattern(16 * 64 + j), "offset lane-strided element " & $j

proc testMisalignedSource() =
  resetStorage()
  let src = bf16Base()
  let offset = 1
  for i in 0 ..< 32 * 16:
    src[offset + i] = cast[bfloat16](pattern(i))
  let view = make_view(src,
    make_layout((int(32), int(16)), (int(16), int(1))), offset)
  var words = sentinelWords(stageWordCount(bfloat16, 2, 32, 16))
  let stage = stageView(bfloat16, 2, 32, 16, addr words[0])
  stage.copy(0, view, (0, 0))
  let slot0 = stage(0, _, _)
  for j in 0 ..< 8:
    doAssert cast[uint16](slot0.data[slot0.offset + j]) == pattern(j),
      "misaligned source element " & $j
    doAssert cast[uint16](slot0.data[slot0.offset + 16 * 16 + j]) ==
      pattern(16 * 16 + j), "misaligned lane-strided element " & $j

proc testSlotOne() =
  resetStorage()
  let src = bf16Base()
  for i in 0 ..< 64 * 64:
    src[i] = cast[bfloat16](pattern(i))
  let view = make_view(src, make_layout((int(64), int(64)), (int(64), int(1))))
  var words = sentinelWords(stageWordCount(bfloat16, 2, 32, 16))
  let stage = stageView(bfloat16, 2, 32, 16, addr words[0])
  stage.copy(1, view, (0, 0))
  let slot0 = stage(0, _, _)
  let slot1 = stage(1, _, _)
  doAssert cast[uint16](slot0.data[slot0.offset]) == 0xFFFF'u16,
    "slot 0 stays untouched"
  for j in 0 ..< 8:
    doAssert cast[uint16](slot1.data[slot1.offset + j]) == pattern(j),
      "slot 1 chunk element " & $j
    doAssert cast[uint16](slot1.data[slot1.offset + 16 * 16 + j]) ==
      pattern(16 * 64 + j), "slot 1 lane-strided element " & $j

proc testOwnedDestination() =
  resetStorage()
  let src = bf16Base()
  for i in 0 ..< 32 * 16:
    src[i] = cast[bfloat16](pattern(i))
  let view = make_view(src, make_layout((int(32), int(16)), (int(16), int(1))))
  var dst = make_tensor(bfloat16, make_layout((2, 2, 16), (32, 16, 1)))
  dst.copy(0, view, (0, 0))
  let slot = dst(0, _, _)
  for j in 0 ..< 8:
    doAssert cast[uint16](slot.data[slot.offset + j]) == pattern(j),
      "owned destination element " & $j

proc testRankThreeSource() =
  resetStorage()
  let src = bf16Base()
  for m in 0 ..< 32:
    for k in 0 ..< 16:
      src[m * 32 + k * 2] = cast[bfloat16](pattern(m * 16 + k))
  let view = make_view(src,
    make_layout((int(32), int(16), int(2)), (int(32), int(2), int(1))))
  var words = sentinelWords(stageWordCount(bfloat16, 2, 32, 16))
  let stage = stageView(bfloat16, 2, 32, 16, addr words[0])
  stage.copy(0, view, (0, 0))
  let slot0 = stage(0, _, _)
  for k in 0 ..< 8:
    doAssert cast[uint16](slot0.data[slot0.offset + k]) == pattern(k),
      "rank-3 source element " & $k
    doAssert cast[uint16](slot0.data[slot0.offset + 16 * 16 + k]) ==
      pattern(16 * 16 + k), "rank-3 lane-strided element " & $k

proc main() =
  testWordCounts()
  testFullChunkBf16()
  testFullChunkF32()
  testOobZeroFill()
  testKtail()
  testStridedSource()
  testOffset()
  testMisalignedSource()
  testSlotOne()
  testOwnedDestination()
  testRankThreeSource()
  echo "[OK] t_pipeline_copy_geometry"

main()
