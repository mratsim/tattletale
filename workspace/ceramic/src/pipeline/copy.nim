# Tattletale
# Copyright (c) 2026 Mamy André-Ratsimbazafy
# Licensed and distributed under either of
#   * MIT license (license terms in the root directory or at http://opensource.org/licenses/MIT).
#   * Apache v2 license (license terms in the root directory or at http://www.apache.org/licenses/LICENSE-2.0).
# at your option. This file may not be copied, modified, or distributed except according to those terms.

## Staged-tensor copy over 16-byte async chunks.
##
## - k-contiguous in-bounds chunks whose source address and slot start are
##   16-byte aligned issue one async copy
## - an out-of-bounds tile line zero-fills the chunk
## - k-tail chunks, k-strided views and misaligned addresses copy in-bounds
##   elements elementwise and zero-fill the tail

import std/[macros, strutils]
import workspace/crucible
import workspace/ceramic/src/int_tuples
import workspace/ceramic/src/layout_algebra
import workspace/ceramic/src/tensors
import workspace/ceramic/src/tile_algebra/tiles
import workspace/ceramic/src/hardware/h_copy_dispatch
import workspace/ceramic/src/hardware/h_copy_registry
import ./sections

# ═══════════════════════════════════════════════════════════════════════
#  Chunk geometry
# ═══════════════════════════════════════════════════════════════════════

template stageWordCount*(T: typedesc, S, TM, TK: static int): int =
  ## Words for a staged ring plus alignment slack
  S * TM * TK * sizeof(T) div 4 + 8

template stagedChunkElems*(elemBytes: int): int =
  ## Elements in one 16-byte copy chunk
  16 div elemBytes

template stagedElemChunkable*(elemBytes: int): bool =
  ## Whether 16-byte chunks split into whole elements of `elemBytes`
  elemBytes > 0 and 16 mod elemBytes == 0

template stagedChunksPerRow*(tileK, elemBytes: int): int =
  ## 16-byte chunks along one staged tile M-axis line
  tileK div stagedChunkElems(elemBytes)

template stagedTotalChunks*(tileRows, tileK, elemBytes: int): int =
  ## 16-byte chunks in one staged slot in M-major order
  tileRows * stagedChunksPerRow(tileK, elemBytes)

template stagedChunkElemOffset*(rowChunk, kChunk, rowStride, chunkElems: int): int =
  ## Flat element offset inside a slot of chunk `(rowChunk, kChunk)`
  rowChunk * rowStride + kChunk * chunkElems

template stagedStrideAligned*(strideElems, elemBytes: int): bool =
  ## Whether `strideElems` elements span a whole number of 16-byte chunks
  (strideElems * elemBytes) mod 16 == 0

template stagedAddressAligned*(baseAddr: uint64, flat: int, elemBytes: int): bool =
  ## Whether the element at `flat` from `baseAddr` starts a 16-byte chunk
  ((baseAddr + uint64(flat) * uint64(elemBytes)) and 15'u64) == 0'u64

# ═══════════════════════════════════════════════════════════════════════
#  Stage view over aligned word storage
# ═══════════════════════════════════════════════════════════════════════

template stageView*(T: typedesc, S, TM, TK: static int, words: ptr uint32 or ptr UncheckedArray[uint32]): untyped =
  ## Staged tensor view over word-backed `{.smem.}` storage.
  ##
  ## Args:
  ##   - T: element type of the staged tensor
  ##   - S, TM, TK: stage count, tile M-axis size and tile K size
  ##   - words: base address of a `{.smem.}` uint32 array holding at least
  ##     `stageWordCount(T, S, TM, TK)` words
  ##
  ## Aligns the array base to 16 bytes. Returns a `TensorView` whose offset
  ## is 0 and stride is `(TM * TK, TK, 1)`. Slot selection uses
  ## `aStage(slot, _, _)`.
  block:
    const layout = make_layout(
      (Int[S](), int(TM), int(TK)),
      (Int[TM * TK](), Int[TK](), Int[1]()))
    let alignedWords =
      cast[ptr UncheckedArray[uint32]]((cast[uint64](words) + 15'u64) and not 15'u64)
    TensorView[T, typeof(layout)](
      data: cast[ptr UncheckedArray[T]](alignedWords), offset: 0, layout: layout)

# ═══════════════════════════════════════════════════════════════════════
#  Static type inspection
# ═══════════════════════════════════════════════════════════════════════

type StagedTypeInfo = object
  elem: NimNode
  shape: seq[int]
  stride: seq[int]
  head: string

proc stagedTypeInfo(ty: NimNode, heads: openArray[string], what: string): StagedTypeInfo {.compileTime.} =
  var t = ty
  while t.kind in {nnkVarTy, nnkStaticTy, nnkRefTy}:
    t = t[0]
  if t.kind != nnkBracketExpr:
    error("copy: " & what & " needs a tile/TensorView type " & ty.repr)
  let head = $t[0]
  if head notin heads:
    error("copy: " & what & " needs one of " & $heads & " got " & head)
  if t.len != 3:
    error("copy: " & what & " needs a staged tile or TensorView type " & ty.repr)
  let layoutTy = t[2]
  if layoutTy.kind != nnkBracketExpr or layoutTy.len != 3:
    error("copy: " & what & " needs a Layout[...] type " & ty.repr)
  let shape = toSeqStaticInts(layoutTy[1])
  let stride = toSeqStaticInts(layoutTy[2])
  result = StagedTypeInfo(elem: t[1], shape: shape, stride: stride, head: head)
  if shape.len == 3 and shape[0] != DynamicSentinel and
      shape[1] == DynamicSentinel and shape[2] == DynamicSentinel and
      stride.len == 3 and stride[0] != DynamicSentinel and
      stride[1] != DynamicSentinel and stride[2] == 1 and stride[1] > 0 and
      stride[0] mod stride[1] == 0:
    result.shape[1] = stride[0] div stride[1]
    result.shape[2] = stride[1]

proc describeLayout(shape, stride: seq[int]): string {.compileTime.} =
  proc leafMsg(v: int): string =
    if v == DynamicSentinel:
      "dynamic"
    else:
      $v
  var sh, st: seq[string]
  for v in shape:
    sh.add leafMsg(v)
  for v in stride:
    st.add leafMsg(v)
  "(" & sh.join(", ") & "):(" & st.join(", ") & ")"

proc infix(op: string, a, b: NimNode): NimNode {.compileTime.} =
  nnkInfix.newTree(ident(op), a, b)

proc prefix(op: string, a: NimNode): NimNode {.compileTime.} =
  nnkPrefix.newTree(ident(op), a)

proc forLoop(v: NimNode, start, stopEx: NimNode, body: NimNode): NimNode {.compileTime.} =
  nnkForStmt.newTree(v, infix("..<", start, stopEx), body)

proc coordTuple(rowSym, kSym: NimNode, rank: int): NimNode {.compileTime.} =
  var coord = nnkTupleConstr.newTree()
  coord.add rowSym
  coord.add kSym
  for i in 2 ..< rank:
    coord.add newLit(0)
  coord

# ═══════════════════════════════════════════════════════════════════════
#  Stage-count validation at ring use
# ═══════════════════════════════════════════════════════════════════════

macro validateStageCount*(dst: typed, stages: static int): untyped =
  ## Compile-time check that the staged destination has `stages` slots.
  let info = stagedTypeInfo(dst.getTypeInst(), ["Tile", "TensorOwned", "TensorView"], "destination")
  if info.shape.len != 3 or DynamicSentinel in info.shape:
    failPipeline("staged destination " & dst.repr &
      " must have a static rank-3 layout (S, TM, TK), got " &
      describeLayout(info.shape, info.stride), dst)
  if info.shape[0] != stages:
    failPipeline("staged destination " & dst.repr & " has " & $info.shape[0] &
      " stages but the header declares stages = " & $stages &
      "; the ring stage mode must match the header", dst)
  result = newEmptyNode()

# ═══════════════════════════════════════════════════════════════════════
#  Staged copy
# ═══════════════════════════════════════════════════════════════════════

proc copyStaticError(dst, src: NimNode): string {.compileTime.} =
  let dstInfo = stagedTypeInfo(dst.getTypeInst(),
    ["Tile", "TensorOwned", "TensorView"], "destination")
  if dstInfo.shape.len != 3 or dstInfo.stride.len != 3 or
      DynamicSentinel in dstInfo.shape or DynamicSentinel in dstInfo.stride:
    return "copy: destination needs static rank-3 shape and strides"
  if dstInfo.shape[0] <= 0 or dstInfo.shape[1] <= 0 or dstInfo.shape[2] <= 0:
    return "copy: destination shape (S, TM, TK) needs positive extents"
  if dstInfo.stride[2] != 1:
    return "copy: destination K stride must be 1"
  if dstInfo.stride[0] <= 0 or dstInfo.stride[1] <= 0:
    return "copy: destination strides must be positive"
  let srcInfo = stagedTypeInfo(src.getTypeInst(), ["TensorView"], "source")
  if not dstInfo.elem.sameType(srcInfo.elem):
    return "copy: source and destination element types must match"
  if srcInfo.shape.len < 2 or srcInfo.shape.len != srcInfo.stride.len:
    return "copy: source view needs rank 2 or more"
  ""

macro copy*(dst: typed, slot: untyped, src: typed, tileCrd: untyped): untyped =
  ## Copies the `(TM, TK)` source tile at `tileCrd = (m, k)` into slot
  ## `slot` of a staged destination.
  ##
  ## Args:
  ##   - dst: staged tile or TensorView with static rank-3 layout
  ##     `(S, TM, TK)` and K stride 1, for example
  ##     `tile(T, make_layout((S, TM, TK), LayoutRight))`
  ##     or `stageView(T, S, TM, TK, addr words[0])`
  ##   - slot: destination stage slot
  ##   - src: source `TensorView[T, ...]` of rank 2 or more with fields
  ##     `src.shape[0]`, `src.shape[1]` and element offset `src.offset`
  ##   - tileCrd: tile coordinate pair `(m, k)` giving global origin
  ##     `(m * TM, k * TK)`
  ##
  ## Chunk map: lane `tid` copies chunks `c = tid + i * laneWidth` over
  ## `totalChunks` in M-major order with `chunksPerRow = TK div chunkElems`.
  ##
  ## Invariant:
  ##   - chunk `(rc, kc)` maps to element offset
  ##     `rc * rowStride + kc * chunkElems` inside the slot
  ##   - a fully in-bounds k-contiguous chunk with 16-byte aligned source
  ##     and slot addresses issues one async copy
  ##   - an out-of-bounds tile line zero-fills the chunk
  ##   - k-tail chunks, k-strided views and misaligned addresses copy
  ##     in-bounds elements elementwise and zero-fill the tail
  ##
  ##   tid chunk → bounds check → aligned fast copy or elementwise prefix
  let errMsg = copyStaticError(dst, src)
  if errMsg.len > 0:
    error(errMsg, dst)
  let dstInfo = stagedTypeInfo(dst.getTypeInst(),
    ["Tile", "TensorOwned", "TensorView"], "destination")
  let srcInfo = stagedTypeInfo(src.getTypeInst(), ["TensorView"], "source")
  let S = dstInfo.shape[0]
  let TM = dstInfo.shape[1]
  let TK = dstInfo.shape[2]
  let slotStride = dstInfo.stride[0]
  let rowStride = dstInfo.stride[1]
  let kStride = dstInfo.stride[2]

  let slotVal = genSym(nskLet, "slot")
  let crd = genSym(nskLet, "tileCrd")
  let mTile = genSym(nskLet, "mTile")
  let kTile = genSym(nskLet, "kTile")
  let dstSlot = genSym(nskLet, "dstSlot")
  let elemBytes = genSym(nskConst, "elemBytes")
  let chunkElems = genSym(nskConst, "chunkElems")
  let chunksPerRow = genSym(nskConst, "chunksPerRow")
  let totalChunks = genSym(nskConst, "totalChunks")
  let atom = genSym(nskConst, "atom")
  let rowOrigin = genSym(nskLet, "rowOrigin")
  let kOrigin = genSym(nskLet, "kOrigin")
  let dstAligned = genSym(nskLet, "dstAligned")
  let lay = genSym(nskLet, "srcLayout")
  let srcKStride = genSym(nskLet, "srcKStride")
  let rowBound = genSym(nskLet, "rowBound")
  let kBound = genSym(nskLet, "kBound")
  let tid = genSym(nskLet, "tid")
  let laneWidth = genSym(nskLet, "laneWidth")
  let c = genSym(nskForVar, "c")
  let kc = genSym(nskLet, "kc")
  let rc = genSym(nskLet, "rc")
  let elemOff = genSym(nskLet, "elemOff")
  let row = genSym(nskLet, "row")
  let kStart = genSym(nskLet, "kStart")
  let rowIn = genSym(nskLet, "rowIn")
  let kIn = genSym(nskLet, "kIn")
  let flat = genSym(nskLet, "flat")
  let dstChunk = genSym(nskLet, "dstChunk")
  let srcChunk = genSym(nskLet, "srcChunk")
  let jZero = genSym(nskForVar, "jZero")
  let jIn = genSym(nskForVar, "jIn")
  let jTail = genSym(nskForVar, "jTail")

  let elemType = dstInfo.elem.copyNimTree()
  let zeroSym = bindSym"zero"
  let toIntSym = bindSym"toInt"
  let crd2idxSym = bindSym"crd2idx"
  let mkView = bindSym"make_view"
  let getLayoutSym = bindSym"getLayout"
  let shapeSym = bindSym"shape"
  let getTid = bindSym"getLocalThreadID"
  let laneSym = bindSym"getLaneWidth"
  let getAtomSym = bindSym"getCopyAsyncAtom"
  let copyIfSym = bindSym"copyIf"
  let u32Sym = ident"uint32"
  let mkLayoutSym = bindSym"make_layout"
  let chunkElemsSym = bindSym"stagedChunkElems"
  let chunkableSym = bindSym"stagedElemChunkable"
  let chunksPerRowSym = bindSym"stagedChunksPerRow"
  let totalChunksSym = bindSym"stagedTotalChunks"
  let chunkOffsetSym = bindSym"stagedChunkElemOffset"
  let strideAlignedSym = bindSym"stagedStrideAligned"
  let addressAlignedSym = bindSym"stagedAddressAligned"

  proc zeroElem(): NimNode {.compileTime.} =
    zeroSym.newCall(quote do: typeof(`dstSlot`.data[0]))

  proc dstAt(offSym, idxSym: NimNode): NimNode {.compileTime.} = nnkBracketExpr.newTree(nnkDotExpr.newTree(dstSlot, ident"data"), infix("+", infix("+", nnkDotExpr.newTree(dstSlot, ident"offset"), offSym), idxSym))

  proc srcCoord(rowSym, kSym: NimNode): NimNode {.compileTime.} =
    crd2idxSym.newCall(lay, coordTuple(rowSym, kSym, srcInfo.shape.len))

  proc viewOverWords(ptrExpr: NimNode): NimNode {.compileTime.} =
    let castExpr = quote do: cast[ptr UncheckedArray[uint32]](`ptrExpr`)
    let layout = mkLayoutSym.newCall(nnkTupleConstr.newTree(newLit(4)))
    mkView.newCall(castExpr, layout)

  proc copyIfCall(dstView, srcView: NimNode, pred: bool): NimNode {.compileTime.} =
    copyIfSym.newCall(atom, dstView, srcView, newLit(pred), newLit(4))

  let dstCallee = if dst.kind in {nnkSym, nnkIdent}: ident($dst) else: dst.copyNimTree()
  let dstSlotExpr = dstCallee.newCall(slotVal, ident"_", ident"_")
  let dstBaseElem = nnkAddr.newTree(
    nnkBracketExpr.newTree(
      nnkDotExpr.newTree(dstSlot, ident"data"),
      nnkDotExpr.newTree(dstSlot, ident"offset")))
  let dstAddrExpr = nnkAddr.newTree(
    nnkBracketExpr.newTree(
      nnkDotExpr.newTree(dstSlot, ident"data"),
      infix("+", nnkDotExpr.newTree(dstSlot, ident"offset"), elemOff)))

  let tkLit = newLit(TK)
  let rowStrideLit = newLit(rowStride)
  let slotStrideLit = newLit(slotStride)
  let checkElemBytes = genSym(nskConst, "checkElemBytes")
  let checkChunkElems = genSym(nskConst, "checkChunkElems")
  let staticBody = newStmtList()
  staticBody.add newConstStmt(checkElemBytes,
    quote do: sizeof(typeof(`dstSlot`.data[0])))
  staticBody.add newConstStmt(checkChunkElems, chunkElemsSym.newCall(checkElemBytes))
  staticBody.add ident"doAssert".newCall(chunkableSym.newCall(checkElemBytes),
    newLit("copy: element size does not divide a 16-byte chunk"))
  staticBody.add ident"doAssert".newCall(infix("==", infix("mod", tkLit, checkChunkElems), newLit(0)),
    newLit("copy: staged tile K is not a multiple of the 16-byte chunk"))
  staticBody.add ident"doAssert".newCall(strideAlignedSym.newCall(rowStrideLit, checkElemBytes),
    newLit("copy: staged row stride is not 16-byte aligned"))
  staticBody.add ident"doAssert".newCall(strideAlignedSym.newCall(slotStrideLit, checkElemBytes),
    newLit("copy: staged slot stride is not 16-byte aligned"))
  let staticCheck = nnkStaticStmt.newTree(staticBody)

  let elemBytesExpr = quote do: sizeof(typeof(`dstSlot`.data[0]))
  let chunkElemsExpr = chunkElemsSym.newCall(elemBytes)
  let chunksPerRowExpr = chunksPerRowSym.newCall(newLit(TK), elemBytes)
  let totalChunksExpr = totalChunksSym.newCall(newLit(TM), newLit(TK), elemBytes)
  let atomExpr = getAtomSym.newCall(ident"uint32")
  let rowOriginExpr = infix("*", mTile, newLit(TM))
  let kOriginExpr = infix("*", kTile, newLit(TK))
  let dstAlignedExpr = quote do: (cast[uint64](`dstBaseElem`) and 15'u64) == 0'u64
  let layExpr = getLayoutSym.newCall(src)
  let kStrideExpr = toIntSym.newCall(nnkBracketExpr.newTree(nnkDotExpr.newTree(lay, ident"stride"), newLit(1)))
  let rowBoundExpr = toIntSym.newCall(nnkBracketExpr.newTree(shapeSym.newCall(src), newLit(0)))
  let kBoundExpr = toIntSym.newCall(nnkBracketExpr.newTree(shapeSym.newCall(src), newLit(1)))
  let tidExpr = getTid.newCall()
  let laneExpr = if crucibleCompileTarget in {ctNone, ctCpu}: newLit(32) else: laneSym.newCall()

  let loopBody = newStmtList()
  loopBody.add newLetStmt(kc, infix("mod", c, chunksPerRow))
  loopBody.add newLetStmt(rc, infix("div", c, chunksPerRow))
  loopBody.add newLetStmt(elemOff,
    chunkOffsetSym.newCall(rc, kc, newLit(rowStride), chunkElems))
  loopBody.add newLetStmt(row, infix("+", rowOrigin, rc))
  loopBody.add newLetStmt(kStart, infix("+", kOrigin, infix("*", kc, chunkElems)))
  loopBody.add newLetStmt(rowIn, infix("<", row, rowBound))
  loopBody.add newLetStmt(kIn,
    builtinCall("max", builtinCall("min", infix("-", kBound, kStart), chunkElems), newLit(0)))
  let flatExpr = srcCoord(row, kStart)
  loopBody.add newLetStmt(flat, flatExpr)
  loopBody.add newLetStmt(dstChunk, viewOverWords(dstAddrExpr))

  let zeroLoop = forLoop(jZero, newLit(0), chunkElems,
    newStmtList(newAssignment(dstAt(elemOff, jZero), zeroElem())))
  let oobIf = nnkIfStmt.newTree(
    nnkElifBranch.newTree(dstAligned, copyIfCall(dstChunk, dstChunk, false)),
    nnkElse.newTree(zeroLoop))

  let srcAddrExpr = nnkAddr.newTree(
    nnkBracketExpr.newTree(
      nnkDotExpr.newTree(src, ident"data"),
      infix("+", nnkDotExpr.newTree(src, ident"offset"), flat)))
  let srcChunkExpr = viewOverWords(srcAddrExpr)
  let srcBaseElem = nnkAddr.newTree(
    nnkBracketExpr.newTree(
      nnkDotExpr.newTree(src, ident"data"),
      nnkDotExpr.newTree(src, ident"offset")))
  let alignExpr = addressAlignedSym.newCall(quote do: cast[uint64](`srcBaseElem`), flat, elemBytes)
  let fastCond = infix("and",
    infix("and",
      infix("and",
        infix("==", kIn, chunkElems),
        infix("==", srcKStride, newLit(1))),
      infix("==", infix("mod", flat, chunkElems), newLit(0))),
    infix("and", alignExpr, dstAligned))
  let fastBranch = newStmtList(
    newLetStmt(srcChunk, srcChunkExpr),
    copyIfCall(dstChunk, srcChunk, true))

  let elemBranch = newStmtList()
  let elemCoordExpr = srcCoord(row, infix("+", kStart, jIn))
  let srcElemExpr = nnkBracketExpr.newTree(
    nnkDotExpr.newTree(src, ident"data"),
    infix("+", nnkDotExpr.newTree(src, ident"offset"), elemCoordExpr))
  elemBranch.add forLoop(jIn, newLit(0), kIn,
    newStmtList(newAssignment(dstAt(elemOff, jIn), srcElemExpr)))
  elemBranch.add forLoop(jTail, kIn, chunkElems,
    newStmtList(newAssignment(dstAt(elemOff, jTail), zeroElem())))

  let mainIf = nnkIfStmt.newTree(
    nnkElifBranch.newTree(prefix("not", rowIn), oobIf),
    nnkElifBranch.newTree(fastCond, fastBranch),
    nnkElse.newTree(elemBranch))
  loopBody.add mainIf

  let iterExpr = ident"countup".newCall(tid, infix("-", totalChunks, newLit(1)), laneWidth)
  let cLoop = nnkForStmt.newTree(c, iterExpr, loopBody)

  result = newStmtList()
  result.add newLetStmt(slotVal, slot)
  result.add newLetStmt(crd, tileCrd)
  result.add newLetStmt(mTile, nnkBracketExpr.newTree(crd, newLit(0)))
  result.add newLetStmt(kTile, nnkBracketExpr.newTree(crd, newLit(1)))
  result.add newLetStmt(dstSlot, dstSlotExpr)
  result.add staticCheck
  result.add newConstStmt(elemBytes, elemBytesExpr)
  result.add newConstStmt(chunkElems, chunkElemsExpr)
  result.add newConstStmt(chunksPerRow, chunksPerRowExpr)
  result.add newConstStmt(totalChunks, totalChunksExpr)
  result.add newConstStmt(atom, atomExpr)
  result.add newLetStmt(rowOrigin, rowOriginExpr)
  result.add newLetStmt(kOrigin, kOriginExpr)
  result.add newLetStmt(dstAligned, dstAlignedExpr)
  result.add newLetStmt(lay, layExpr)
  result.add newLetStmt(srcKStride, kStrideExpr)
  result.add newLetStmt(rowBound, rowBoundExpr)
  result.add newLetStmt(kBound, kBoundExpr)
  result.add newLetStmt(tid, tidExpr)
  result.add newLetStmt(laneWidth, laneExpr)
  result.add cLoop
