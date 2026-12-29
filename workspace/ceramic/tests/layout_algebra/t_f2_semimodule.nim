## F2 swizzle stride scalar and layout evaluation
##
## Test that static F2 arithmetic, f2_mul lowering, crd2idx, compose, and slice agree on F2-strided layouts.
##
## Run:
##   nim c -r --hints:off --warnings:off workspace/ceramic/tests/layout_algebra/t_f2_semimodule.nim
{.experimental: "callOperator".}

import workspace/ceramic/src/int_tuples
import workspace/ceramic/src/layout_algebra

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
secComposeAndSlice()
