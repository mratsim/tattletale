# Tattletale
# Copyright (c) 2026 Mamy André-Ratsimbazafy
# Licensed and distributed under either of
#   * MIT license (license terms in the root directory or at http://opensource.org/licenses/MIT).
#   * Apache v2 license (license terms in the root directory or at http://www.apache.org/licenses/LICENSE-2.0).
# at your option. This file may not be copied, modified, or distributed except according to those terms.

import std/macros
import workspace/crucible
import workspace/ceramic/src/int_tuples/int_tuples_unsanctioned_helpers
import workspace/ceramic/src/layout_algebra
import workspace/macroutils
import workspace/ceramic/src/integer_semi_modules
import workspace/ceramic/src/tensors
import workspace/ceramic/src/hardware/h_mma_configgen
import ./tile_matmul
import ./tiles

# ############################################################
#
#                    Data movement
#
# ############################################################

# ═══════════════════════════════════════════════════════════════
#  Guarded access
# ═══════════════════════════════════════════════════════════════

template tileInBounds*(tiled, tileCrd, sel, domain): bool =
  ## Whether the tile selected by `sel` **fully** fits inside `domain`.
  let farCorner = tiled.crd2idx(sel) + tileCrd.crd2idx(tileCrd.size() - 1)
  farCorner.inBounds(domain.shape)

func paddedLoad*[T](src: TensorView, crd: int or tuple, padWith: T): T {.inline.} =
  ## Guarded read of `src` at `crd`: in bounds reads the element,
  ## out of bounds reads `padWith`.
  if crd.inBounds(src.shape):
    src[crd]
  else:
    padWith

func guardedStore[T](dst: TensorView, crd: int or tuple, val: T) {.inline.} =
  ## Guarded store into `dst` at `crd`: in bounds stores `val`,
  ## out of bounds drops the store.
  if crd.inBounds(dst.shape):
    dst[crd] = val

# ═══════════════════════════════════════════════════════════════
#  Tile load / store for tensor cores
# ═══════════════════════════════════════════════════════════════

proc load*[T, LD, LS, Sh, St, TSh](
    dst: var Tile[T, LD], src: TensorView[T, LS],
    tvm: static ThreadValueMap[Sh, St, TSh], threadIdx: int,
    tileID: (int, int), padWith: T = zero(T)) =
  ## Tile load, global memory -> register tile, through the operand's
  ## thread->value map `tvm`.
  ##
  ## Say `src` is a tensor and `tvm` maps (thread, value) slots of one
  ## atom to coordinates of an atom-shaped subtile of `src`, repeated
  ## over the tile `tileID` addresses, the calling thread's slots
  ## selected by `threadIdx`.
  ##
  ## The tile's element (m, k) has coordinate tileID*tileShape + (m, k).
  ##
  ## Args:
  ##   - dst: the register tile, sized by `tvm`'s register layout
  ##   - src: the global tensor
  ##   - padWith: the read past bounds
  let tiled = src.logical_divide(tvm.layout)
  let thrCrd = idx2crd(tvm.getThreadPartitioning(), threadIdx)
  let thrSel = (((thrCrd, _), _), tileID)
  let srcReg = tiled.slice(thrSel)
  let tiledCrd = src.getIdentityLayout().logical_divide(tvm.layout)
  let regCrd = tiledCrd.slice(thrSel)

  let tileSel = (((_, _), _), tileID)
  let tileCrd = tiledCrd.slice(tileSel)
  if tileInBounds(tiledCrd, tileCrd, tileSel, src):
    for i in 0 ..< srcReg.size():
      dst[i] = srcReg[i]
  else:
    let crdBase = tiledCrd.crd2idx(thrSel)
    for i in 0 ..< srcReg.size():
      dst[i] = src.paddedLoad(crdBase + regCrd.crd2idx(i), padWith)

proc store*[T, LD, LS, Sh, St, TSh](
    dst: TensorView[T, LD], src: Tile[T, LS],
    tvm: static ThreadValueMap[Sh, St, TSh], threadIdx: int,
    tileID: (int, int)) =
  ## Tile store, register tile -> global memory, through the operand's
  ## thread->value map `tvm`.
  ##
  ## Say `dst` is a tensor and `tvm` maps (thread, value) slots of one
  ## atom to coordinates of an atom-shaped subtile of `dst`, repeated
  ## over the tile `tileID` addresses, the calling thread's slots
  ## selected by `threadIdx`.
  ##
  ## The tile's element (m, n) has coordinate tileID*tileShape + (m, n).
  ##
  ## Args:
  ##   - dst: the global tensor stored into
  ##   - src: the register tile, sized by `tvm`'s register layout
  let tiled = dst.logical_divide(tvm.layout)
  let thrCrd = idx2crd(tvm.getThreadPartitioning(), threadIdx)
  let thrSel = (((thrCrd, _), _), tileID)
  let dstReg = tiled.slice(thrSel)
  let tiledCrd = dst.getIdentityLayout().logical_divide(tvm.layout)
  let regCrd = tiledCrd.slice(thrSel)

  let tileSel = (((_, _), _), tileID)
  let tileCrd = tiledCrd.slice(tileSel)
  if tileInBounds(tiledCrd, tileCrd, tileSel, dst):
    for i in 0 ..< dstReg.size():
      dstReg[i] = src[i]
  else:
    let crdBase = tiledCrd.crd2idx(thrSel)
    for i in 0 ..< dstReg.size():
      dst.guardedStore(crdBase + regCrd.crd2idx(i), src[i])

# ═══════════════════════════════════════════════════════════
#  Tile load / store for general case
# ═══════════════════════════════════════════════════════════

proc load*[T, L, LS](
    dst: var Tile[T, L], src: TensorView[T, LS],
    threadIdx: int, tileID: int, padWith: T = zero(T)) {.inline.} =
  ## Tile load over the element positions: the register tile's map
  ## divides the position list, each position reads the element through
  ## `src`'s own layout. Out-of-bounds positions read `padWith`.
  ##
  ## Args:
  ## - dst: the register tile, typed with the thread->element map
  ## - src: the global tensor
  ## - threadIdx: the thread index inside the threadgroup
  ## - tileID: the flat tile number over the tile grid
  let
    tiled = make_layout(src.size()).logical_divide(dst.getLayout())
    sel = ((threadIdx, _), tileID)
    box = tiled.slice(sel)
    offset = tiled.crd2idx(sel)
  if tileInBounds(tiled, box, sel, src):
    for e in 0 ..< box.size():
      dst.data[e] = src[offset + box.crd2idx(e)]
  else:
    for e in 0 ..< box.size():
      dst.data[e] = src.paddedLoad(offset + box.crd2idx(e), padWith)

proc store*[T, L, LD](
    dst: TensorView[T, LD], src: Tile[T, L],
    threadIdx: int, tileID: int) {.inline.} =
  ## Tile store over the element positions: out-of-bounds positions drop.
  ##
  ## Args:
  ## - dst: the global tensor stored into
  ## - src: the register tile, typed with the thread->element map
  ## - threadIdx: the thread index inside the threadgroup
  ## - tileID: the flat tile number over the tile grid
  let
    tiled = make_layout(dst.size()).logical_divide(src.getLayout())
    sel = ((threadIdx, _), tileID)
    box = tiled.slice(sel)
    offset = tiled.crd2idx(sel)
  if tileInBounds(tiled, box, sel, dst):
    for e in 0 ..< box.size():
      dst[offset + box.crd2idx(e)] = src.data[e]
  else:
    for e in 0 ..< box.size():
      dst.guardedStore(offset + box.crd2idx(e), src.data[e])

proc load*[T, LD, LS, Sh, St, TSh](
    _: typedesc[Tile[T, LD]], src: TensorView[T, LS],
    tvm: static ThreadValueMap[Sh, St, TSh], threadIdx: int,
    tileID: (int, int), padWith: T = zero(T)): Tile[T, LD] {.inline.} =
  load(result, src, tvm, threadIdx, tileID, padWith)

proc load*[T, L, LS](
    _: typedesc[Tile[T, L]], src: TensorView[T, LS],
    threadIdx: int, tileID: int, padWith: T = zero(T)): Tile[T, L] {.inline.} =
  load(result, src, threadIdx, tileID, padWith)

# ═══════════════════════════════════════════════════════════════
#  Vectorization width
# ═══════════════════════════════════════════════════════════════

func collectLeaves[Sh, St, N](shapes, strides: var array[N, int], idx: var int, s: Sh, d: St) =
  ## Appends the flat leaf modes as (shape, stride) int pairs, size-1
  ## modes dropped: their strides are junk and would break the sequence.
  when Sh is tuple:
    staticFor i, 0, Sh.rank():
      collectLeaves(shapes, strides, idx, s[i], d[i])
  else:
    if s.toInt() > 1:
      shapes[idx] = s.toInt()
      strides[idx] = d.toInt()
      idx += 1

proc maxCommonVector*[Sh, St](layout: Layout[Sh, St]): int =
  ## Vectorization width: the longest sequence of consecutive addresses among the layout's modes.
  const nLeaves: int = default(Sh).flatten().rank().toInt()  # toint-allow
  var shapes: array[nLeaves, int]
  var strides: array[nLeaves, int]
  var idx = 0
  collectLeaves(shapes, strides, idx, layout.shape, layout.stride)
  var used: array[nLeaves, bool]
  var seqLen = 1
  var expect = 1
  var alive = true
  for round in 0 ..< idx:
    var best = -1
    for i in 0 ..< idx:
      if (not used[i]) and (best == -1 or strides[i] < strides[best]):
        best = i
    used[best] = true
    let step = alive and (strides[best] == expect)
    seqLen = if step: seqLen * shapes[best] else: seqLen
    expect = if step: seqLen else: expect
    alive = step
  return seqLen


template elementFromBits(bits: uint16, dest: typedesc): untyped =
  when dest is float16:
    cast[float16](bits)
  elif dest is bfloat16:
    cast[bfloat16](bits)
  else:
    cast[dest](bits)

macro cvtPackRaw(instr: static string, a, b: typed): untyped =
  let rId = newIdentNode("cvtPack")
  let aId = newIdentNode("cvtA")
  let bId = newIdentNode("cvtB")
  var body = newStmtList()
  body.add newTree(nnkLetSection,
    newTree(nnkIdentDefs, aId, newEmptyNode(), a),
    newTree(nnkIdentDefs, bId, newEmptyNode(), b))
  body.add newTree(nnkVarSection,
    newTree(nnkIdentDefs, rId, newIdentNode("uint32"), newEmptyNode()))
  let asmStr = "\"" & instr & " %0, %1, %2;\" : \"=r\"(`cvtPack`) : \"f\"(`cvtA`), \"f\"(`cvtB`)"
  body.add newTree(nnkAsmStmt, newEmptyNode(), newLit(asmStr))
  body.add rId
  result = newTree(nnkBlockExpr, newEmptyNode(), body)

template pack16Pair*(DType: typedesc, lo, hi: float32): uint32 =
  ## Packs two float32 values into a 16-bit pair register, `lo` in the low half.
  when DType is bfloat16:
    cvtPackRaw("cvt.rn.bf16x2.f32", hi, lo)
  elif DType is float16:
    cvtPackRaw("cvt.rn.f16x2.f32", hi, lo)
  else:
    {.error: "pack16Pair: requires bfloat16 or float16 destination type".}

macro ldmatrixX4(ptrArg: typed): untyped =
  let addrId = newIdentNode("ldmAddr")
  let rIds = [newIdentNode("ldmR0"), newIdentNode("ldmR1"),
              newIdentNode("ldmR2"), newIdentNode("ldmR3")]
  let asmStr = "\"{ .reg .b64 cvtaTmp; .reg .b32 cvtaDst; cvta.to.shared.u64 cvtaTmp, %4; cvt.u32.u64 cvtaDst, cvtaTmp; ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0,%1,%2,%3}, [cvtaDst]; }\" : \"=r\"(`ldmR0`), \"=r\"(`ldmR1`), \"=r\"(`ldmR2`), \"=r\"(`ldmR3`) : \"l\"(`ldmAddr`) : \"memory\""
  var body = newStmtList()
  body.add newTree(nnkLetSection,
    newTree(nnkIdentDefs, addrId, newEmptyNode(), ptrArg))
  for rid in rIds:
    body.add newTree(nnkVarSection,
      newTree(nnkIdentDefs, rid, newIdentNode("uint32"), newEmptyNode()))
  body.add newTree(nnkAsmStmt, newEmptyNode(), newLit(asmStr))
  body.add newTree(nnkTupleConstr, rIds[0], rIds[1], rIds[2], rIds[3])
  result = newTree(nnkBlockExpr, newEmptyNode(), body)

macro ldmatrixX2(ptrArg: typed): untyped =
  let addrId = newIdentNode("ldmAddr")
  let rIds = [newIdentNode("ldmR0"), newIdentNode("ldmR1")]
  let asmStr = "\"{ .reg .b64 cvtaTmp; .reg .b32 cvtaDst; cvta.to.shared.u64 cvtaTmp, %2; cvt.u32.u64 cvtaDst, cvtaTmp; ldmatrix.sync.aligned.x2.m8n8.shared.b16 {%0,%1}, [cvtaDst]; }\" : \"=r\"(`ldmR0`), \"=r\"(`ldmR1`) : \"l\"(`ldmAddr`) : \"memory\""
  var body = newStmtList()
  body.add newTree(nnkLetSection,
    newTree(nnkIdentDefs, addrId, newEmptyNode(), ptrArg))
  for rid in rIds:
    body.add newTree(nnkVarSection,
      newTree(nnkIdentDefs, rid, newIdentNode("uint32"), newEmptyNode()))
  body.add newTree(nnkAsmStmt, newEmptyNode(), newLit(asmStr))
  body.add newTree(nnkTupleConstr, rIds[0], rIds[1])
  result = newTree(nnkBlockExpr, newEmptyNode(), body)

template ldsmLaneOffset(src: TensorView, row, col: int): int =
  when typeof(src.layout.stride[0]) is tuple:
    when typeof(src.layout.stride[0][0]) is F2:
      const
        rowGroup = constVal(src.layout.shape[0][0])
        rowStride = constVal(src.layout.shape[1])
        swRowInner = constVal(src.layout.stride[0][0])
        swRowOuter = constVal(src.layout.stride[0][1])
        swColStride = constVal(src.layout.stride[1])
        chunkElems = 16 div sizeof(src.T)
      when swColStride == 1 and swRowInner == (rowStride xor chunkElems) and swRowOuter == rowGroup * rowStride:
        (row * rowStride + col) xor ((row mod rowGroup) * chunkElems)
      else:
        crd2idx(src.layout, (row, col))
    else:
      crd2idx(src.layout, (row, col))
  else:
    crd2idx(src.layout, (row, col))

# ═══════════════════════════════════════════════════════════════════════
#  ldmatrix fragment load
# ═══════════════════════════════════════════════════════════════════════

template loadLdsm*[T, LD, LS](
    dst: var Tile[T, LD],
    src: TensorView[T, LS],
    mma: static BlockMma,
    op: static MmaOperand,
    threadIdx: int,
    tileID: (int, int)) =
  ## Load one warp's 16-bit MMA fragment from a staged tensor with `ldmatrix.x4`.
  ##
  ## Flow:
  ##   tileID → stage origin → block line → lane line address → ldmatrix → register tile
  ##
  ## Args:
  ##   - dst: register tile with the operand's warp fragment layout
  ##   - src: staged operand view, static shape `(lines, cols)`, K stride 1
  ##   - mma, op: schedule and operand role select the lane line map
  ##   - threadIdx, tileID: lane id in `[0, 32)`, `(warpLine, kStep)` tile selection
  ##
  ## Precondition:
  ##   - CUDA target with 16-bit `T` and an 8x8x16 atom
  ##   - warp size is a multiple of 16, block K is the atom K = 16
  ##   - the staged layout is K-contiguous with a 16-byte aligned line stride
  when crucibleCompileTarget == ctCuda and (T is float16 or T is bfloat16):
    const
      stepK = mma.atom.getK()
      warpRows = (when op == opA: mma.BM div mma.WM else: mma.BN div mma.WN)
    when stepK != 16:
      {.error: "loadLdsm: 16-bit warp fragments require atom K 16".}
    when op == opB and warpRows == 8:
      let
        t0 = threadIdx mod 8
        t1 = (threadIdx div 8) mod 2
        row = tileID[0] * warpRows + t0
        col = tileID[1] * stepK + 8 * t1
      let offset = ldsmLaneOffset(src, row, col)
      let rowPtr = addr src.data[src.offset + offset]
      let regs = ldmatrixX2(rowPtr)
      dst.data[0] = elementFromBits(uint16(regs[0] and 0xffff'u32), T)
      dst.data[1] = elementFromBits(uint16(regs[0] shr 16), T)
      dst.data[2] = elementFromBits(uint16(regs[1] and 0xffff'u32), T)
      dst.data[3] = elementFromBits(uint16(regs[1] shr 16), T)
    else:
      when warpRows mod 16 != 0:
        {.error: "loadLdsm: 16-bit warp fragments require warp rows a multiple of 16".}
      const blocks = warpRows div 16
      let
        t0 = threadIdx mod 8
        t1 = (threadIdx div 8) mod 2
        t2 = threadIdx div 16
      let
        laneRow = when op == opA: t0 + 8 * t1 else: t0 + 8 * t2
        laneCol = when op == opA: 8 * t2 else: 8 * t1
      for blk in 0 ..< blocks:
        let row = tileID[0] * warpRows + blk * 16 + laneRow
        let col = tileID[1] * stepK + laneCol
        let offset = ldsmLaneOffset(src, row, col)
        let rowPtr = addr src.data[src.offset + offset]
        let regs = ldmatrixX4(rowPtr)
        let base = blk * 8
        dst.data[base + 0] = elementFromBits(uint16(regs[0] and 0xffff'u32), T)
        dst.data[base + 1] = elementFromBits(uint16(regs[0] shr 16), T)
        dst.data[base + 2] = elementFromBits(uint16(regs[1] and 0xffff'u32), T)
        dst.data[base + 3] = elementFromBits(uint16(regs[1] shr 16), T)
        dst.data[base + 4] = elementFromBits(uint16(regs[2] and 0xffff'u32), T)
        dst.data[base + 5] = elementFromBits(uint16(regs[2] shr 16), T)
        dst.data[base + 6] = elementFromBits(uint16(regs[3] and 0xffff'u32), T)
        dst.data[base + 7] = elementFromBits(uint16(regs[3] shr 16), T)
  else:
    dst.load(src, mma.getThreadValueMap(op), threadIdx, tileID)
