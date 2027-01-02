## Shared-memory view alias and scope tag
##
## Test that `hasSmemTag` is true for shared storage, a `SharedTensorView` variable, `()` slices, and chained slices.
## Test that an ordinary `TensorView` is untagged.
## Test that a shared CUDA tile slice compiles and untagged `load`/`store` round-trips.
##
## Run:
##   nim c -r --hints:off --warnings:off \
##     --outdir:build/tests/t_smem_scope --nimcache:nimcache/tests/t_smem_scope \
##     workspace/ceramic/tests/tensor/t_smem_scope.nim

import workspace/crucible
import workspace/ceramic/src/layout_algebra
import workspace/ceramic/src/tensors
import workspace/ceramic/src/tile_algebra

const smemTileKernel = cuda:
  proc smemTileKernel(output: ptr UncheckedArray[uint32]) {.global.} =
    var s {.smem, align(16).}: tile(uint32, make_layout((8, 8), LayoutRight))
    let sub = s(_, _)
    let col = s(_, 0)
    output[0] = sub[0, 0] + col[0]

proc runTaggedStorage() =
  var s {.smem, align(16).}: tile(uint32, make_layout((8, 8), LayoutRight))
  static: doAssert hasSmemTag(s), "the shared storage symbol is tagged"
  let sliced = s(_, _)
  static: doAssert hasSmemTag(sliced), "a () slice of shared storage is tagged"
  static: doAssert hasSmemTag(s(_, _)), "a () slice expression of shared storage is tagged"
  let chained = s(_, _)(_, _)
  static: doAssert hasSmemTag(chained), "a chained () slice of shared storage is tagged"
  static: doAssert hasSmemTag(s(_, _)(_, _)), "a chained () slice expression is tagged"
  static: doAssert hasSmemTag(slice(s, _, _)), "the varargs slice of shared storage is tagged"
  let col = s(_, 0)
  static: doAssert hasSmemTag(col), "a partial () slice of shared storage is tagged"
  static: doAssert hasSmemTag(s(_, 0)), "a partial () slice expression is tagged"
  static: doAssert hasSmemTag(slice(s, _, 0)), "the varargs partial slice of shared storage is tagged"
  let chainedPartial = s(_, _)(_, 0)
  static: doAssert hasSmemTag(chainedPartial), "a chained partial () slice is tagged"
  let rangeSlice = s(1 ..< 3, _)
  static: doAssert hasSmemTag(rangeSlice), "a range () slice of shared storage is tagged"
  let transposed = s.transpose(1, 0)
  static: doAssert hasSmemTag(transposed), "a transpose of shared storage is tagged"
  static: doAssert hasSmemTag(s.transpose(1, 0)), "a transpose expression of shared storage is tagged"
  s[0, 0] = 7'u32
  doAssert sliced[0, 0] == 7'u32, "the tagged slice aliases the storage element"
  doAssert col[0] == 7'u32, "the tagged column slice aliases the storage element"
  doAssert transposed[0, 0] == 7'u32, "the tagged transpose aliases the storage element"

proc runTaggedAlias() =
  var buf: array[64, uint32]
  var sv = make_view_smem(addr buf[0], make_layout((8, 8), LayoutRight))
  static: doAssert hasSmemTag(sv), "a SharedTensorView variable is tagged"
  let sliced = sv(_, _)
  static: doAssert hasSmemTag(sliced), "a () slice of a SharedTensorView variable is tagged"
  static: doAssert hasSmemTag(sv(_, _)), "a () slice expression of a SharedTensorView is tagged"
  let col = sv(_, 0)
  static: doAssert hasSmemTag(col), "a partial () slice of a SharedTensorView is tagged"
  static: doAssert hasSmemTag(sv(_, 0)), "a partial () slice expression of a SharedTensorView is tagged"
  let transposed = sv.transpose(1, 0)
  static: doAssert hasSmemTag(transposed), "a transpose of a SharedTensorView variable is tagged"
  static: doAssert hasSmemTag(sv.transpose(1, 0)), "a transpose expression of a SharedTensorView is tagged"

proc runUntaggedViews() =
  var buf: array[64, uint32]
  let plain = make_view(addr buf[0], make_layout((8, 8), LayoutRight))
  static: doAssert not hasSmemTag(plain), "an ordinary TensorView is untagged"
  let sliced = plain(_, _)
  static: doAssert not hasSmemTag(sliced), "an ordinary view slice is untagged"
  static: doAssert not hasSmemTag(plain(_, _)), "an ordinary view slice expression is untagged"
  let transposed = plain.transpose(1, 0)
  static: doAssert not hasSmemTag(transposed), "an ordinary view transpose is untagged"
  static: doAssert not hasSmemTag(plain.transpose(1, 0)), "an ordinary view transpose expression is untagged"

proc runWhenFold() =
  var buf: array[64, uint32]
  let base = make_view(addr buf[0], make_layout((8, 8), LayoutRight))
  var sv = make_view_smem(addr buf[0], make_layout((8, 8), LayoutRight))
  when hasSmemTag(sv):
    discard
  else:
    {.error: "hasSmemTag did not fold true for a SharedTensorView".}
  when hasSmemTag(base):
    {.error: "hasSmemTag folded true for an ordinary TensorView".}
  else:
    discard

proc runLoadStoreUntagged() =
  var srcBuf: array[128, float32]
  var dstBuf: array[128, float32]
  for i in 0 ..< 128:
    srcBuf[i] = float32(i)
  let src = make_view(addr srcBuf[0], make_layout((128,)))
  let dst = make_view(addr dstBuf[0], make_layout((128,)))
  for thr in 0 ..< 32:
    var reg: tile(float32, make_layout((32, 4), LayoutRight))
    reg.load(src, thr, 0)
    dst.store(reg, thr, 0)
  for i in 0 ..< 128:
    doAssert dstBuf[i] == srcBuf[i], "load/store round-trip mismatch at " & $i

proc runTests() =
  runTaggedStorage()
  runTaggedAlias()
  runUntaggedViews()
  runWhenFold()
  runLoadStoreUntagged()

when isMainModule:
  runTests()
