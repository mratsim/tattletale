# Tattletale
# Copyright (c) 2026 Mamy André-Ratsimbazafy
# Licensed and distributed under either of
#   * MIT license (license terms in the root directory or at http://opensource.org/licenses/MIT).
#   * Apache v2 license (license terms in the root directory or at http://www.apache.org/licenses/LICENSE-2.0).
# at your option. This file may not be copied, modified, or distributed except according to those terms.

## Integer-semimodule vocabulary.
##
## A stride element is any member of an integer-semimodule
## (associative `+`, scalar `·`, C26 Def 2.16):
## - plain `int` and `Int[N]` compile-time ints, the operator matrix
##   folds and decays them
## - coordinate-stride atoms, dispatched in `ism_coord_strides`
##
## A layout walk emits `+`/`*`/`div` over leaves and the overloads
## here dispatch the rest. NimNode emission leads the file,
## `getStaticInt` closes it.

import std/macros, std/typetraits
import workspace/math
import workspace/macroutils
export math.ceil_div, math.round_multiple_up, math.round_multiple_down, math.sign

# ═══════════════════════════════════════════════════════════════════════
#  NimNode emission, natural arithmetic over AST nodes
# ═══════════════════════════════════════════════════════════════════════
#
# Emitted idents stay unresolved and resolve against the overloads
# at the use site, a bound symbol locks the NimNode overload

func `*`*(a, b: NimNode): NimNode {.compileTime.} =
  nnkInfix.newTree(ident"*", a, b)

func `div`*(a, b: NimNode): NimNode {.compileTime.} =
  nnkInfix.newTree(ident"div", a, b)

func `+`*(a, b: NimNode): NimNode {.compileTime.} =
  nnkInfix.newTree(ident"+", a, b)

func `-`*(a, b: NimNode): NimNode {.compileTime.} =
  nnkInfix.newTree(ident"-", a, b)

func `mod`*(a, b: NimNode): NimNode {.compileTime.} =
  nnkInfix.newTree(ident"mod", a, b)

func abs*(a: NimNode): NimNode {.compileTime.} =
  ident"abs".newCall(a)

func min*(a, b: NimNode): NimNode {.compileTime.} =
  ident"min".newCall(a, b)

func max*(a, b: NimNode): NimNode {.compileTime.} =
  ident"max".newCall(a, b)

func ceil_div*(a, b: NimNode): NimNode {.compileTime.} =
  ident"ceil_div".newCall(a, b)

func round_multiple_up*(a, b: NimNode): NimNode {.compileTime.} =
  ident"round_multiple_up".newCall(a, b)

func sign*(a: NimNode): NimNode {.compileTime.} =
  ident"sign".newCall(a)


const DynamicSentinel* = low(int)
  ## Sentinel value used throughout the library to mark "unknown at compile time" (dynamic/runtime int).
  ## 0-stride instead can be confused with a broadcasted dimension.

# ═══════════════════════════════════════════════════════════════════════
#  Int[N]
# ═══════════════════════════════════════════════════════════════════════
#
# An Int phantom type propagates values across Ceramic without losing const-ness at function boundaries.
# Low-level primitives and overloads are templates: direct substitution, no generated-code indirection.
# A template input must appear once in the body or the input inlines twice, side-effects included.
# An input of 'echo "launch missiles"' prints per inlining.

type
  Int*[V: static int] = object
    ## Compile-time integer literal
    ## This allows constant-folding as plain 'int' lose constness across function boundaries

  IntOrIntTuple* = int | Int | tuple

template `$`*[V: static int](x: Int[V]): string = "_" & $V

func `==`*[V: static int](a: Int[V], b: int): bool {.error: "`==` is not defined for Int. If this comparison is intentional, please use `===`".}
func `==`*[V: static int](a: int, b: Int[V]): bool {.error: "`==` is not defined for Int. If this comparison is intentional, please use `===`".}
func `==`*[V, U: static int](a: Int[V], b: Int[U]): bool {.error: "`==` is not defined for Int. If this comparison is intentional, please use `===`".}

template constVal*[V: static int](_: Int[V]): int = V

template rank*(t: typedesc[IntOrIntTuple]): static int =
  when t is (int or Int):
    1
  else:
    tupleLen(t)

template rank*(t: IntOrIntTuple): static int =
  when t is (int or Int):
    1
  else:
    tupleLen(typeof(t))

# ═══════════════════════════════════════════════════════════════════════
#  Int[N] ordering, global overloads for tuple comparison
# ═══════════════════════════════════════════════════════════════════════

template genCmpOp(op: untyped): untyped =
  template op*[V, U: static int](a: Int[V], b: Int[U]): static bool = op(V, U)
  template op*[V: static int](a: Int[V], b: static int): static bool = op(V, b)
  template op*[V: static int](a: static int, b: Int[V]): static bool = op(a, V)
  template op*[V: static int](a: Int[V], b: int): bool = op(V, b)
  template op*[V: static int](a: int, b: Int[V]): bool = op(a, V)

genCmpOp(`<`)
genCmpOp(`<=`)
genCmpOp(`>`)
genCmpOp(`>=`)

# ═══════════════════════════════════════════════════════════════════════
#  `===`, deep element-wise comparison across Int[N] and int
# ═══════════════════════════════════════════════════════════════════════

template `===`*(a, b: int): bool = a == b
template `===`*(a, b: static int): bool = a == b
template `===`*[V, U: static int](a: Int[V], b: Int[U]): bool = V == U

template `===`*[V: static int](a: Int[V], b: int): bool = V == b
template `===`*[V: static int](a: int, b: Int[V]): bool = a == V
template `===`*[V: static int](a: Int[V], b: static int): bool = V == b
template `===`*[V: static int](a: static int, b: Int[V]): bool = a == V

func `===`*[T: tuple, U: tuple](a: T, b: U): bool {.inline.} =
  ## Deep element-wise tuple comparison.
  when tupleLen(T) != tupleLen(U):
    false
  else:
    staticFor i, 0, tupleLen(T):
      if not (a[i] === b[i]):
        return false
    true

template `===`*[T: tuple](a: T, b: int): bool =
  ## Compare a tuple against an int, valid for 1-element tuples only.
  when tupleLen(T) == 1:
    a[0] === b
  else:
    false

template `===`*[V: static int](a: Int[V], b: tuple): bool =
  ## An Int equals a 1-element tuple holding an equal element.
  when tupleLen(b) == 1:
    a === b[0]
  else:
    false

template `===`*[T: tuple, V: static int](a: T, b: Int[V]): bool =
  ## A tuple equals an Int only as a 1-element tuple.
  when tupleLen(T) == 1:
    a[0] === b
  else:
    false

template `===`*[U: tuple](a: int, b: U): bool =
  ## Compare an int against a tuple, valid for 1-element tuples only.
  when tupleLen(U) == 1:
    a === b[0]
  else:
    false

# ═══════════════════════════════════════════════════════════════════════
#  `!==`, negation of the deep element-wise comparison
# ═══════════════════════════════════════════════════════════════════════

template `!==`*(a, b: auto): bool = not (a === b)

# ═══════════════════════════════════════════════════════════════════════
#  Int[N] arithmetic
# ═══════════════════════════════════════════════════════════════════════

template sign*[V: static int](x: Int[V]): auto = Int[sign(V)]()

template abs*[V: static int](x: Int[V]): auto = Int[abs(V)]()

template genBinOp(op: untyped): untyped =
  template op*[V, U: static int](a: Int[V], b: Int[U]): auto = Int[op(V, U)]()
  template op*[V: static int](a: Int[V], b: static int): auto = Int[op(V, b)]()
  template op*[V: static int](a: static int, b: Int[V]): auto = Int[op(a, V)]()
  template op*[V: static int](a: Int[V], b: int): int = op(V, b)
  template op*[V: static int](a: int, b: Int[V]): int = op(a, V)

genBinOp(`+`)
genBinOp(`-`)
genBinOp(`*`)
genBinOp(`div`)
genBinOp(`mod`)

genBinOp(`max`)
genBinOp(`min`)
genBinOp(`ceil_div`)
genBinOp(`round_multiple_up`)
genBinOp(`round_multiple_down`)
genBinOp(`gcd`)

template `+=`*[V: static int](a: var int, b: Int[V]) = a += V

# Specialized overloads
template `*`*(a: Int[0], b: int): Int[0] = Int[0]()
template `*`*(a: int, b: Int[0]): Int[0] = Int[0]()

# ═══════════════════════════════════════════════════════════════════════
#  iteration bounds
# ═══════════════════════════════════════════════════════════════════════

template `..<`*[V: static int](start: int, bound: Int[V]): Slice[int] =
  Slice[int](a: start, b: pred(V))
template `..<`*[V: static int](start: Int[V], bound: int): Slice[int] =
  Slice[int](a: V, b: pred(bound))
template `..<`*[V, U: static int](start: Int[V], bound: Int[U]): Slice[int] =
  Slice[int](a: V, b: pred(U))

# ═══════════════════════════════════════════════════════════════════════
#  countup over mixed bounds
# ═══════════════════════════════════════════════════════════════════════

template countup*[V: static int](start: int, stopIncl: Int[V], step: int = 1): untyped =
  countup(start, V, step)

template countup*[V: static int](start: Int[V], stopIncl: int, step: int = 1): untyped =
  countup(V, stopIncl, step)

template countup*[V, U: static int](start: Int[V], stopIncl: Int[U], step: int = 1): untyped =
  countup(V, U, step)

# ═══════════════════════════════════════════════════════════════════════
#  Int[N] compile-time helpers for macros
# ═══════════════════════════════════════════════════════════════════════

func IntCT*(val: int): NimNode {.compileTime.} =
  ## Shorthand: Int[val]() AST node.
  newNimNode(nnkObjConstr).add(newNimNode(nnkBracketExpr).add(ident"Int", newLit(val)))

func intTy*(val: int): NimNode {.compileTime.} =
  ## Int[val] bracket for the compile-time value `val`
  IntCT(val)[0]


macro evalOnceAs*[V: static int](alias: untyped{nkIdent}, expression: Int[V]): untyped =
  ## Create an `alias` for `expression`
  ## - Returns: a template expanding to `expression`, evaluated once
  ##  ⚠  Every use inside a template body goes inside a `block:` scope.
  ##  ⚠  Standalone statements in a func body need no such scope.

  result = newStmtList()
  let evalOnceCT_staticInt = genSym(nskConst, "evalOnceCT_staticInt")

  # A `let` binding expression would fail with "cannot evaluate at compile-time"
  # So we rebuild a constant from the type.
  # As a side benefit, a C++ compiler dead-code eliminates the unused `let` expression.
  result.add newConstStmt(evalOnceCT_staticInt, IntCT(V))
  result.add newProc(
    name = genSym(nskTemplate, $alias),
    params = [untyped.getType()],
    body = evalOnceCT_staticInt,
    procType = nnkTemplateDef
  )


func cmp*(x, y: seq[int]): int =
  ## Lexicographic sequence order
  for i in 0 ..< min(x.len, y.len):
    if x[i] != y[i]:
      return system.cmp(x[i], y[i])
  system.cmp(x.len, y.len)

func divmod*(a, b: int): (int, int) {.compileTime.} =
  ## Quotient and remainder of `a` divided by `b`.
  (a div b, a mod b)

func isStaticInt*(t: NimNode): bool {.compileTime.} =
  (t.kind == nnkBracketExpr and $t[0] == "Int") or t.kind == nnkIntLit

func isStaticOne*(t: NimNode): bool {.compileTime.} =
  (t.kind == nnkBracketExpr and $t[0] == "Int" and t[1].intVal == 1) or
  (t.kind == nnkIntLit and t.intVal == 1)

func isIntTyHead*(n: NimNode): bool {.compileTime.} =
  n.kind == nnkSym and (n.sameType(bindSym"Int") or $n == "Int")

func isScalarTy*(t: NimNode): bool {.compileTime.} =
  t.kind == nnkIntLit or
    (t.kind == nnkBracketExpr and t[0].isIntTyHead()) or
    (t.kind == nnkCall and t[0].kind == nnkBracketExpr and t[0][0].isIntTyHead()) or
    (t.kind == nnkSym and t.sameType(bindSym"int"))

func getStaticInt*(t: NimNode): int {.compileTime.} =
  ## Static Int value of a node.
  ## - the result is DynamicSentinel when the node lacks a static Int:
  ##   not a literal, not an `Int[V]` type or construction
  ##
  ## TODO: duplicating Nim constant-folding via Int overload is unwanted.
  case t.kind
  of nnkIntLit, nnkUIntLit:
    int(t.intVal)
  of nnkStmtListExpr:
    # evalOnceAs caching, `const q = X; X`, the trailing value is static
    t[^1].getStaticInt()
  of nnkCall, nnkBracketExpr:
    # typeDesc[Int[V]] wrappers: the typed-delegate path produces these
    if t[0].eqIdent("typeDesc"):
      t[1].getStaticInt()
    elif t[0].eqIdent("Int"):
      t[1].getStaticInt()
    elif t[0].eqIdent("ceil_div") and t.len == 3:
      # A `ceil_div` call over two static operands folds to its value.
      # Nim applies the same folding to static ints during type resolution.
      let a = t[1].getStaticInt()
      let b = t[2].getStaticInt()
      if a == DynamicSentinel or b == DynamicSentinel or b == 0:
        DynamicSentinel
      else:
        math.ceil_div(a, b)
    elif t[0].eqIdent("round_multiple_up") and t.len == 3 and
        t[1].kind in {nnkIntLit, nnkUIntLit} and t[2].kind in {nnkIntLit, nnkUIntLit}:
      let a = t[1].intVal.int
      let b = t[2].intVal.int
      if b == 0:
        DynamicSentinel
      else:
        math.round_multiple_up(a, b)
    elif t[0].eqIdent("round_multiple_down") and t.len == 3 and
        t[1].kind in {nnkIntLit, nnkUIntLit} and t[2].kind in {nnkIntLit, nnkUIntLit}:
      let a = t[1].intVal.int
      let b = t[2].intVal.int
      if b == 0:
        DynamicSentinel
      else:
        math.round_multiple_down(a, b)
    else:
      DynamicSentinel
  of nnkInfix:
    # Algebra emission produces natural arithmetic such as `Int[a] div Int[b]`,
    # folded here one operator per step, before Nim semchecks the expression.
    let a = t[1].getStaticInt()
    let b = t[2].getStaticInt()
    if a == DynamicSentinel or b == DynamicSentinel:
      return DynamicSentinel
    case $t[0]
    of "+":
      a + b
    of "-":
      a - b
    of "*":
      a * b
    of "div":
      if b != 0:
        a div b
      else:
        DynamicSentinel
    of "mod":
      if b != 0:
        a mod b
      else:
        DynamicSentinel
    else:
      DynamicSentinel
  of nnkObjConstr:
    if t[0].kind == nnkBracketExpr and t[0][0].eqIdent("Int"):
      t[0].getStaticInt()
    else:
      DynamicSentinel
  of nnkSym:
    let ti = t.getTypeInst()
    if ti.kind != nnkSym:
      ti.getStaticInt()
    else:
      DynamicSentinel
  else:
    DynamicSentinel

# ═══════════════════════════════════════════════════════════════════════
#  F2[V] binary-field stride scalar
# ═══════════════════════════════════════════════════════════════════════
#
# F2[V] is the PyCuTe binary-field stride scalar over GF(2).
# Addition is XOR and multiplication is carry-less over V bits.
# A stride scalar lives at type level like Int[V], so layout stride
# tuples carry swizzle constants without runtime storage.
# Coordinate products lower to shifts and XOR.

type
  F2*[V: static int] = object
    ## Binary-field stride scalar with bit pattern V.
  F2Val* = object
    ## Runtime bit pattern produced by evaluating an F2-strided coordinate.
    val*: int

func clmul*(a, b: int): int {.compileTime.} =
  ## Carry-less product of two bit patterns over GF(2).
  result = 0
  var x = a
  var y = b
  while y != 0:
    if (y and 1) != 0:
      result = result xor x
    x = x shl 1
    y = y shr 1

func f2BitLen*(x: int): int {.compileTime.} =
  ## Number of significant bits of a nonnegative bit pattern.
  var v = x
  result = 0
  while v != 0:
    inc result
    v = v shr 1

func f2DivMod*(a, b: int): (int, int) {.compileTime.} =
  ## Polynomial long division of bit patterns, PyCuTe `divmod(F2(a), b)`.
  doAssert b != 0, "F2 divmod by zero"
  var q = 0
  var r = a
  let degB = f2BitLen(b) - 1
  while r != 0 and f2BitLen(r) - 1 >= degB:
    let shift = f2BitLen(r) - 1 - degB
    q = q xor (1 shl shift)
    r = r xor (b shl shift)
  (q, r)

template `$`*[V: static int](x: F2[V]): string = "F" & $V

template `===`*[V, U: static int](a: F2[V], b: F2[U]): bool = V == U
template `===`*[V: static int](a: F2[V], b: int): bool = V == b
template `===`*[V: static int](a: int, b: F2[V]): bool = a == V
template `===`*(a, b: F2Val): bool = a.val == b.val

template `+`*[V, U: static int](a: F2[V], b: F2[U]): auto = F2[(V xor U)]()
template `+`*[V: static int](a: F2[V], b: static int): auto =
  when b == 0:
    F2[V]()
  else:
    {.error: "F2 addition cannot mix a nonzero Z integer".}
template `+`*[V: static int](a: static int, b: F2[V]): auto =
  when a == 0:
    F2[V]()
  else:
    {.error: "F2 addition cannot mix a nonzero Z integer".}

template `-`*[V, U: static int](a: F2[V], b: F2[U]): auto = a + b
template `-`*[V: static int](a: F2[V]): auto = a

template `*`*[V, U: static int](a: F2[V], b: F2[U]): auto = F2[clmul(V, U)]()
template `*`*[V: static int](a: F2[V], b: static int): auto = F2[clmul(V, b)]()
template `*`*[V: static int](a: static int, b: F2[V]): auto = F2[clmul(a, V)]()
template `*`*[V, U: static int](a: F2[V], b: Int[U]): auto = F2[clmul(V, U)]()
template `*`*[V, U: static int](a: Int[V], b: F2[U]): auto = F2[clmul(V, U)]()
template `*`*[V: static int](a: F2[V], b: int): F2Val = F2Val(val: f2MulConst(b, V))
template `*`*[V: static int](a: int, b: F2[V]): F2Val = F2Val(val: f2MulConst(a, V))

template `+`*(a, b: F2Val): F2Val = F2Val(val: a.val xor b.val)
template `-`*(a: F2Val): F2Val = a
template `+`*[V: static int](a: F2[V], b: F2Val): F2Val = F2Val(val: V xor b.val)
template `+`*[V: static int](a: F2Val, b: F2[V]): F2Val = F2Val(val: a.val xor V)
template `+`*(a: F2Val, b: int): int = a.val xor b
template `+`*(a: int, b: F2Val): int = a xor b.val

template f2MulConst*(x: int, c: static int): int =
  ## Carry-less multiply an integer expression by a static bit pattern.
  block:
    let tmp = x
    var acc = 0
    staticFor bit, 0, 32:
      when ((c shr bit) and 1) != 0:
        acc = acc xor (tmp shl bit)
    acc

func isF2Ty*(leafTy: NimNode): bool {.compileTime.} =
  ## True when the type is an F2[V] stride leaf.
  if leafTy == nil:
    return false
  var t = leafTy
  if t.kind == nnkSym:
    t = t.getTypeInst
  if t.kind == nnkBracketExpr and t[0].kind == nnkSym and $t[0] == "typeDesc":
    t = t[1]
  t.kind == nnkBracketExpr and t[0].kind == nnkSym and $t[0] == "F2"

func getF2StaticInt*(leafTy: NimNode): int {.compileTime.} =
  ## Static bit pattern carried by an F2[V] type or constructor node.
  if not isF2Ty(leafTy):
    return DynamicSentinel
  var t = leafTy
  if t.kind == nnkSym:
    t = t.getTypeInst
  if t.kind in {nnkObjConstr, nnkCall} and t.len > 0 and t[0].kind == nnkBracketExpr:
    t = t[0]
  if t.kind == nnkBracketExpr and t[0].kind == nnkSym and $t[0] == "typeDesc":
    t = t[1]
  if t.kind == nnkBracketExpr and t.len == 2:
    t[1].getStaticInt()
  else:
    DynamicSentinel


template abs*[V: static int](x: F2[V]): auto = x
template toInt*(x: F2Val): int = x.val
template toInt*[V: static int](x: F2[V]): int = V
template constVal*[V: static int](_: F2[V]): int = V
