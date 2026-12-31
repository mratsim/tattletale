## F2 swizzle stride scalar and layout evaluation
##
## Test that F2 arithmetic, f2_mul, crd2idx range/mixed strides, compose, slice, and tensor view access agree on F2 layouts.
##
## Run:
##   nim c -r --hints:off --warnings:off workspace/ceramic/tests/layout_algebra/t_f2_semimodule.nim
{.experimental: "callOperator".}

import workspace/ceramic/src/int_tuples
import workspace/ceramic/src/kernels/k_layout_copy_gpu
import workspace/ceramic/src/layout_algebra
import workspace/ceramic/src/tensors/tensor_datatypes
import workspace/ceramic/src/tensors/tensor_selectors

proc secStaticArithmetic() =
  doAssert F2[0b1010]() + F2[0b1100]() === F2[0b0110]()
  doAssert F2[5]() - F2[3]() === F2[6]()
  doAssert -F2[5]() === F2[5]()
  doAssert F2[3]() * F2[3]() === F2[0b101]()
  doAssert F2[5]() * 3 === F2[15]()
  doAssert 3 * F2[5]() === F2[15]()
  doAssert F2[0b1010]() * 2 === F2[20]()
  doAssert Int[3]() * F2[5]() === F2[15]()
  doAssert F2[5]() * Int[3]() === F2[15]()
  doAssert abs(F2[5]()) === F2[5]()
  doAssert unit(F2[9]()) === F2[1]()
  doAssert toInt(F2[15]()) == 15 and constVal(F2[15]()) == 15
  doAssert $F2[15]() == "F15"
  doAssert F2[1]() < F2[2]() and F2[2]() >= 2
  doAssert F2[8]() === 8 and 8 === F2[8]()

proc secRuntimeLowering() =
  let x = 3
  let y = 0b1010
  doAssert f2_mul(x, 5) == 15
  doAssert f2_mul(y, 2) == 20
  doAssert (f2_mul(1, 9) xor f2_mul(1, 1)) == 8

proc secCrd2idx() =
  let layout = make_layout((8, 8), (F2[1](), F2[9]()))
  doAssert toInt(crd2idx(layout, (Int[1](), Int[1]()))) == 8
  doAssert crd2idx(layout, (1, 1)) === F2[8]()
  doAssert toInt(crd2idx(layout, Int[1]())) == 1
  let row = 1
  let col = 1
  doAssert crd2idx(layout, (row, col)) == 8
  doAssert crd2idx(layout, row) == 1
  let row2 = 2
  doAssert crd2idx(layout, (row2, 1)) == 11
  doAssert toInt(crd2idx(layout, (Int[2](), Int[3]()))) == 25
  let col3 = 3
  doAssert crd2idx(layout, (row2, col3)) == 25

proc secOriginCrd2idx() =
  let layout = make_layout((8, 8), (F2[1](), F2[9]()))
  let origin = 1
  doAssert crd2idx(layout, (Int[1](), Int[1]()), origin) == 9
  doAssert typeof(crd2idx(layout, (Int[1](), Int[1]()), origin)) is int
  let plain = make_layout((8, 8), (1, 8))
  let plainOrigin = 10
  doAssert crd2idx(plain, (2, 3), plainOrigin) == 36
  doAssert toInt(crd2idx(plain, (2, 3), 10)) == 36

proc secHSliceRange() =
  let layout = make_layout((8, 8), (F2[1](), F2[9]()))
  let plain = make_layout((8, 8), (1, 8))
  doAssert toInt(crd2idx(layout, (1 ..< 4, 1))) == 8
  doAssert toInt(crd2idx(plain, (1 ..< 4, 1))) == 9
  let start = 2
  doAssert toInt(crd2idx(layout, (start ..< start + 3, 1))) == (2 xor 9)
  doAssert toInt(crd2idx(plain, (start ..< start + 3, 1))) == (2 + 8)

proc secMixedStrides() =
  let mixed = make_layout((8, 8), (F2[1](), 0))
  doAssert crd2idx(mixed, (Int[1](), Int[1]())) === F2[1]()
  let row = 1
  let col = 1
  doAssert crd2idx(mixed, (row, col)) == 1
  let idx = 9
  doAssert crd2idx(mixed, Int[9]()) === F2[1]()
  doAssert toInt(crd2idx(mixed, idx)) == 1
  let mixedRev = make_layout((8, 8), (0, F2[1]()))
  doAssert crd2idx(mixedRev, (Int[1](), Int[1]())) === F2[1]()
  doAssert crd2idx(mixedRev, (row, col)) == 1
  doAssert crd2idx(mixedRev, Int[9]()) === F2[1]()
  doAssert toInt(crd2idx(mixedRev, idx)) == 1
  template rejects(expr: untyped) =
    when compiles(expr):
      {.error: "nonzero mixed F2 stride must not compile".}
  rejects(crd2idx(make_layout((8, 8), (F2[1](), 1)), (Int[1](), Int[1]())))
  rejects(crd2idx(make_layout((8, 8), (1, F2[1]())), (Int[1](), Int[1]())))
  rejects(crd2idx(make_layout((8, 8), (F2[1](), 1)), 1))
  rejects(crd2idx(make_layout((8, 8), (1, F2[1]())), 1))
  rejects(crd2idx(make_layout((8, 8), (F2[1](), 1)), (Int[1](), Int[1]()), 0))

proc secTensorView() =
  var buf: array[64, int32]
  for i in 0 ..< buf.len:
    buf[i] = i.int32
  let tv = make_view(buf[0].addr, make_layout((8, 8), (F2[1](), F2[9]())))
  let col = 1
  let sub = tv(_, col)
  doAssert sub.offset == 9, "slice origin XORs the fixed column"
  doAssert sub[1] == 8, "sub[1] XORs the origin with row 1"
  doAssert sub[3] == 10, "sub[3] XORs the origin with row 3"
  doAssert tv[1, 1] == 8, "static F2 coordinates normalize through toInt"
  tv[1, 1] = 42
  doAssert tv[1, 1] == 42 and buf[8] == 42, "F2 view write uses the XOR origin"
  let s1 = tv(2 ..< 5, _)
  doAssert s1.offset == 2, "range slice origin"
  let s2 = s1(_, col)
  doAssert s2.offset == 11, "nested slice origin XORs"
  doAssert s2[1] == 10, "nested access XORs the origin"
  let nf = make_view(buf[0].addr, make_layout((8, 8), (1, 8)))
  doAssert nf[2, 3] == 26, "non-F2 access adds the offset"
  let nfsub = nf(2, _)
  doAssert nfsub.offset == 2, "non-F2 slice origin adds"
  doAssert nfsub[3] == 26, "non-F2 subview access adds"

proc secTensorViewCopy() =
  var src: array[8, int32]
  for i in 0 ..< src.len:
    src[i] = (100 + i).int32
  var dst: array[20, int32]
  let layout = make_layout((8, 8), (F2[1](), F2[9]()))
  let tv = make_view(dst[0].addr, layout)
  var dstSlice = tv(_, 1)
  let srcView = make_view(src[0].addr, make_layout(8, 1))
  copyFrom(dstSlice, srcView)
  doAssert dst[9] == 100'i32 and dst[8] == 101'i32 and dst[11] == 102'i32 and dst[10] == 103'i32
  doAssert dst[13] == 104'i32 and dst[12] == 105'i32 and dst[15] == 106'i32 and dst[14] == 107'i32
  doAssert dst[16] == 0'i32

  var srcBuf: array[64, int32]
  for i in 0 ..< srcBuf.len:
    srcBuf[i] = i.int32
  let srcTV = make_view(srcBuf[0].addr, layout)
  let srcSlice = srcTV(_, 1)
  var dstPlain: array[8, int32]
  var dstView = make_view(dstPlain[0].addr, make_layout(8, 1))
  copyFrom(dstView, srcSlice)
  for i in 0 ..< 8:
    doAssert dstPlain[i] == srcBuf[9 xor i]

  var pSrc: array[8, int32]
  for i in 0 ..< pSrc.len:
    pSrc[i] = (200 + i).int32
  var pDst: array[8, int32]
  var pDstView = make_view(pDst[0].addr, make_layout(8, 1))
  let pSrcView = make_view(pSrc[0].addr, make_layout(8, 1))
  copyFrom(pDstView, pSrcView)
  for i in 0 ..< 8:
    doAssert pDst[i] == pSrc[i]

proc secComposeAndSlice() =
  let layout = make_layout((8, 8), (F2[1](), F2[9]()))
  let pattern = make_layout((8, 2), (1, 16))
  let composed = compose(layout, pattern)
  for i in 0 ..< size(pattern):
    doAssert composed(i) == crd2idx(layout, crd2idx(pattern, i))
  let sub = slice(layout, (_, 1))
  let off = crd2idx(layout, (_, 1))
  doAssert toInt(off) == 9
  for i in 0 ..< size(sub):
    doAssert (toInt(sub(i)) xor toInt(off)) == toInt(layout(i, 1))

secStaticArithmetic()
secRuntimeLowering()
secCrd2idx()
secOriginCrd2idx()
secHSliceRange()
secMixedStrides()
secTensorView()
secTensorViewCopy()
secComposeAndSlice()
