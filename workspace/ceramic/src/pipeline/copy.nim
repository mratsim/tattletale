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
##
##   tileCrd → dst(slot) → chunk loop → copyFromIfAsync

import std/[macros, strutils]
import workspace/crucible
import workspace/macroutils
import workspace/ceramic/src/int_tuples
import workspace/ceramic/src/layout_algebra
import workspace/ceramic/src/layout_algebra/layouts
import workspace/ceramic/src/tensors
import workspace/ceramic/src/tile_algebra/tiles
import workspace/ceramic/src/kernels/k_layout_copy_gpu
import ./sections

template stageWordCount*(T: typedesc, S, TM, TK: static int, pad: static int = 0): int =
  ## Words for a staged ring plus alignment slack
  S * TM * (TK + pad) * sizeof(T) div 4 + 8

template stageView*(T: typedesc, S, TM, TK: static int, words: ptr uint32 or ptr UncheckedArray[uint32], pad: static int = 0, swizzle: static bool = false): untyped =
  ## Staged tensor view over word-backed `{.smem.}` storage.
  ##
  ## Args:
  ##   - T: element type of the staged tensor
  ##   - S, TM, TK: stage count, tile M-axis size and tile K size
  ##   - words: base address of a `{.smem.}` uint32 array holding at least
  ##     `stageWordCount(T, S, TM, TK, pad)` words
  ##   - pad: elements of stage-line padding, keeping every line start
  ##     on the 16-byte copy and register-load alignment
  ##   - swizzle: XOR bank swizzle over a compact power-of-two tile, using
  ##     F2 strides and ignoring `pad`
  ##
  ## Aligns the array base to 16 bytes. Returns a `TensorView` whose offset
  ## is 0 and shape is `(S, TM, TK)` with stride `(TM * (TK + pad), TK + pad, 1)`.
  ## `swizzle` sets the per-slot stride to the F2 swizzle layout over a compact tile.
  ## Slot selection uses `aStage(slot, _, _)`.
  block:
    when swizzle:
      const
        rowGroup = 8
        chunkElems = 16 div sizeof(T)
        rowInnerStride = TK xor chunkElems
        rowOuterStride = rowGroup * TK
        stageElems = TM * TK
        layout = make_layout(
          (Int[S](), (Int[rowGroup](), Int[TM div rowGroup]()), Int[TK]()),
          (F2[stageElems](),
           (F2[rowInnerStride](), F2[rowOuterStride]()),
           F2[1]()))
      static:
        doAssert sizeof(T) == 2, "stageView: swizzle supports 16-bit elements"
        doAssert TM >= rowGroup and TM mod rowGroup == 0,
          "stageView: swizzle tile M must be a multiple of the row group"
        doAssert TK >= 64 and (TK and (TK - 1)) == 0,
          "stageView: swizzle tile K must be a power of two of at least 64"
        doAssert (TM and (TM - 1)) == 0,
          "stageView: swizzle tile M must be a power of two"
        doAssert (TK * sizeof(T)) mod 16 == 0,
          "stageView: swizzle row stride must keep 16-byte copy alignment"
        doAssert (stageElems * sizeof(T)) mod 16 == 0,
          "stageView: swizzle slot stride must keep 16-byte copy alignment"
    else:
      const
        rowStride = TK + pad
        layout = make_layout(
          (Int[S](), Int[TM](), Int[TK]()),
          (Int[TM * rowStride](), Int[rowStride](), Int[1]()))
      static:
        doAssert rowStride > 0, "stageView: padded row stride must be positive"
        doAssert (rowStride * sizeof(T)) mod 16 == 0,
          "stageView: padded row stride must keep 16-byte copy alignment"
        doAssert (TM * rowStride * sizeof(T)) mod 16 == 0,
          "stageView: slot stride must keep 16-byte copy alignment"
    let alignedWords =
      cast[ptr UncheckedArray[uint32]]((cast[uint64](words) + 15'u64) and not 15'u64)
    TensorView[T, typeof(layout)](
      data: cast[ptr UncheckedArray[T]](alignedWords), offset: 0, layout: layout)

type StagedGeometry = object
  tileM, tileK, slotStride, rowStride, srcRank: int
  swizzled: bool
  rowGroup, swRowInner, swRowOuter, swColStride: int

type DestinationGeometry = object
  elem: NimNode
  tileM, tileK, slotStride, rowStride: int
  swizzled: bool
  rowGroup, swRowInner, swRowOuter, swColStride: int

proc stageLayoutTypes(ty: NimNode, heads: openArray[string], what: string):
    tuple[elem, layoutTy: NimNode] {.compileTime.} =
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
  result = (t[1], layoutTy)

proc stagedTypeInfo(ty: NimNode, heads: openArray[string], what: string):
    tuple[elem: NimNode, shape, stride: seq[int]] {.compileTime.} =
  let (elem, layoutTy) = stageLayoutTypes(ty, heads, what)
  result.elem = elem
  result.shape = toSeqStaticInts(layoutTy[1])
  result.stride = toSeqStaticInts(layoutTy[2])

proc decodeStageView(shape, stride: var seq[int]) =
  if shape.len == 3 and shape[0] != DynamicSentinel and shape[1] == DynamicSentinel and
      shape[2] == DynamicSentinel and stride.len == 3 and stride[0] != DynamicSentinel and
      stride[1] != DynamicSentinel and stride[2] == 1 and stride[1] > 0 and
      stride[0] mod stride[1] == 0:
    shape[1] = stride[0] div stride[1]
    shape[2] = stride[1]

proc describeLayout(shape, stride: seq[int]): string {.compileTime.} =
  proc leaf(v: int): string =
    if v == DynamicSentinel:
      "dynamic"
    else:
      $v
  var sh, st: seq[string]
  for v in shape:
    sh.add leaf(v)
  for v in stride:
    st.add leaf(v)
  "(" & sh.join(", ") & "):(" & st.join(", ") & ")"

proc swizzledDestination(dst: NimNode, elem: NimNode, shape, strideVals: seq[int], leafCount: int): DestinationGeometry {.compileTime.} =
  if shape.len != 4 or leafCount != 4 or
      DynamicSentinel in shape or DynamicSentinel in strideVals:
    error("copy: swizzled destination needs static layout extents", dst)
  let
    stages = shape[0]
    rowGroup = shape[1]
    rowCount = shape[2]
    tileK = shape[3]
    tileM = rowGroup * rowCount
    slotStride = strideVals[0]
  if stages <= 0 or rowGroup <= 0 or rowCount <= 0 or tileK <= 0:
    error("copy: swizzled destination shape needs positive extents", dst)
  if slotStride != tileM * tileK or (slotStride and (slotStride - 1)) != 0:
    error("copy: swizzled destination slot stride must equal a power-of-two tile size", dst)
  if strideVals[3] != 1:
    error("copy: swizzled destination K stride must be F2[1]", dst)
  DestinationGeometry(
    elem: elem, tileM: tileM, tileK: tileK,
    slotStride: slotStride, rowStride: tileK,
    swizzled: true, rowGroup: rowGroup,
    swRowInner: strideVals[1], swRowOuter: strideVals[2], swColStride: strideVals[3])

proc linearDestination(dst: NimNode, elem: NimNode, shape, strideVals: seq[int]): DestinationGeometry {.compileTime.} =
  var shape = shape
  var stride = strideVals
  decodeStageView(shape, stride)
  if shape.len != 3 or stride.len != 3 or
      DynamicSentinel in shape or DynamicSentinel in stride:
    error("copy: destination needs static rank-3 shape and strides", dst)
  if shape[0] <= 0 or shape[1] <= 0 or shape[2] <= 0:
    error("copy: destination shape needs positive extents", dst)
  if stride[2] != 1:
    error("copy: destination K stride must be 1", dst)
  if stride[0] <= 0 or stride[1] <= 0:
    error("copy: destination strides must be positive", dst)
  DestinationGeometry(
    elem: elem, tileM: shape[1], tileK: shape[2],
    slotStride: stride[0], rowStride: stride[1], swizzled: false)

proc destinationGeometry(dst: NimNode): DestinationGeometry {.compileTime.} =
  let (dstElem, layoutTy) = stageLayoutTypes(dst.getTypeInst(),
    ["Tile", "TensorOwned", "TensorView"], "destination")
  let shapeTy = layoutTy[1]
  let strideTy = layoutTy[2]
  var shape = toSeqStaticInts(shapeTy)
  var strideVals: seq[int] = @[]
  var allF2 = true
  var anyF2 = false
  var leafCount = 0
  for ev in strideTy.tupleStream():
    if ev.kind == kLeaf:
      inc leafCount
      if ev.leafTy.isF2Ty():
        anyF2 = true
        strideVals.add ev.leafTy.getF2StaticInt()
      else:
        allF2 = false
        strideVals.add ev.leafTy.getStaticInt()
  if anyF2:
    if not allF2:
      error("copy: destination cannot mix F2 and integer strides", dst)
    result = swizzledDestination(dst, dstElem, shape, strideVals, leafCount)
  else:
    result = linearDestination(dst, dstElem, shape, strideVals)

proc stagedGeometry(dst, src: NimNode): StagedGeometry {.compileTime.} =
  let dstGeom = destinationGeometry(dst)
  let (srcElem, srcShape, srcStride) = stagedTypeInfo(src.getTypeInst(),
    ["TensorView"], "source")
  if not dstGeom.elem.sameType(srcElem):
    error("copy: source and destination element types must match", dst)
  if srcShape.len < 2 or srcShape.len != srcStride.len:
    error("copy: source view needs rank 2 or more", dst)
  result = StagedGeometry(
    tileM: dstGeom.tileM, tileK: dstGeom.tileK,
    slotStride: dstGeom.slotStride, rowStride: dstGeom.rowStride,
    srcRank: srcShape.len, swizzled: dstGeom.swizzled,
    rowGroup: dstGeom.rowGroup, swRowInner: dstGeom.swRowInner,
    swRowOuter: dstGeom.swRowOuter, swColStride: dstGeom.swColStride)

macro validateStageCount(dst: typed, stages: static int): untyped =
  let (_, shapeRaw, strideRaw) = stagedTypeInfo(dst.getTypeInst(),
    ["Tile", "TensorOwned", "TensorView"], "destination")
  var shape = shapeRaw
  var stride = strideRaw
  decodeStageView(shape, stride)
  if shape.len notin {3, 4} or DynamicSentinel in shape:
    failPipeline("staged destination " & dst.repr &
      " must have a static rank-3 layout (S, TM, TK), got " &
      describeLayout(shape, stride), dst)
  if shape[0] != stages:
    failPipeline("staged destination " & dst.repr & " has " & $shape[0] &
      " stages but the header declares stages = " & $stages &
      "; the ring stage mode must match the header", dst)
  result = newEmptyNode()

proc stagedCopyImpl[T, LD, LS](
    dstSlot: TensorView[T, LD], src: TensorView[T, LS], crd: (int, int),
    tileM, tileK, rowStride, slotStride, srcRank: static int,
    swizzled: static bool, rowGroup, swRowInner, swRowOuter, swColStride,
    threadsHint: static int) =
  const
    elemBytes = sizeof(T)
    chunkElems = 16 div elemBytes
    chunksPerRow = tileK div chunkElems
    totalChunks = tileM * chunksPerRow
  static:
    doAssert elemBytes > 0 and 16 mod elemBytes == 0,
      "copy: element size does not divide a 16-byte chunk"
    doAssert tileK mod chunkElems == 0,
      "copy: staged tile K is not a multiple of the 16-byte chunk"
    doAssert (rowStride * elemBytes) mod 16 == 0,
      "copy: staged row stride is not 16-byte aligned"
    doAssert (slotStride * elemBytes) mod 16 == 0,
      "copy: staged slot stride is not 16-byte aligned"
    when swizzled:
      doAssert rowGroup > 0 and tileM mod rowGroup == 0,
        "copy: swizzled row group must divide the staged tile M"
      doAssert (rowStride and (rowStride - 1)) == 0,
        "copy: swizzled row stride must be a power of two"
  let
    tid = getLocalThreadID()
    copyThreads = when threadsHint > 0:
        threadsHint
      elif crucibleCompileTarget == ctCuda:
        threads_per_threadgroup.x * threads_per_threadgroup.y * threads_per_threadgroup.z
      else:
        when crucibleCompileTarget in {ctNone, ctCpu}:
          32
        else:
          getLaneWidth()
    rowOrigin = crd[0] * tileM
    kOrigin = crd[1] * tileK
    dstBase = addr dstSlot.data[dstSlot.offset]
    dstAligned = (cast[uint64](dstBase) and 15'u64) == 0'u64
    lay = src.layout
    srcKStride = lay.stride[1]
    srcRowStride = lay.stride[0]
    rowBound = src.shape[0]
    kBound = src.shape[1]
    srcBase = addr src.data[src.offset]
  var pred = make_tensor(bool, (1,))
  template srcOffset(row, col: int): int =
    when srcRank == 2:
      crd2idx(lay, (row, col))
    else:
      crd2idx(lay, row + col * size(dimension(lay, 0)))
  template dstChunkPtr(elemOff: int): ptr UncheckedArray[T] =
    cast[ptr UncheckedArray[T]](addr dstSlot.data[dstSlot.offset + elemOff])
  template dstElemOff(rc, kLocal: int): int =
    when swizzled:
      when swColStride == 1 and swRowInner == (rowStride xor chunkElems) and
          swRowOuter == rowGroup * rowStride:
        (rc * rowStride + kLocal) xor ((rc mod rowGroup) * chunkElems)
      else:
        let ri = rc mod rowGroup
        let ro = rc div rowGroup
        f2MulConst(ri, swRowInner) xor
          f2MulConst(ro, swRowOuter) xor
          f2MulConst(kLocal, swColStride)
    else:
      rc * rowStride + kLocal
  template emitChunk(dstPtr: ptr UncheckedArray[T], srcPtr: ptr UncheckedArray[T], predicate: bool) =
    var dstChunk = make_view(cast[ptr UncheckedArray[uint32]](dstPtr), make_layout((4,)))
    let srcChunk = make_view(cast[ptr UncheckedArray[uint32]](srcPtr), make_layout((4,)))
    pred.data[0] = predicate
    copyFromIfAsync(dstChunk, srcChunk, pred)
  let
    tileIn = (rowOrigin + tileM <= rowBound) and (kOrigin + tileK <= kBound)
    srcStartFlat = srcOffset(rowOrigin, kOrigin)
    srcFast = when srcRank == 2:
      dstAligned and tileIn and srcKStride === 1 and
        srcRowStride mod chunkElems === 0 and srcStartFlat mod chunkElems === 0 and
        ((cast[uint64](srcBase) + uint64(srcStartFlat) * uint64(elemBytes)) and 15'u64) == 0'u64
    else:
      false
  if srcFast:
    when threadsHint > 0 and threadsHint mod chunksPerRow == 0 and
        totalChunks mod threadsHint == 0:
      let
        kc = tid mod chunksPerRow
        rcBase = tid div chunksPerRow
        kLocal = kc * chunkElems
        rowStep = threadsHint div chunksPerRow
      staticFor chunkIdx, 0, totalChunks div threadsHint:
        let rc = rcBase + chunkIdx * rowStep
        let elemOff = dstElemOff(rc, kLocal)
        let srcOff = srcStartFlat + rc * srcRowStride + kLocal
        emitChunk(dstChunkPtr(elemOff),
          cast[ptr UncheckedArray[T]](addr src.data[src.offset + srcOff]), true)
    else:
      for c in countup(tid, totalChunks - 1, copyThreads):
        let
          kc = c mod chunksPerRow
          rc = c div chunksPerRow
          kLocal = kc * chunkElems
          elemOff = dstElemOff(rc, kLocal)
          srcOff = srcStartFlat + rc * srcRowStride + kLocal
        emitChunk(dstChunkPtr(elemOff), cast[ptr UncheckedArray[T]](addr src.data[src.offset + srcOff]), true)
  else:
    for c in countup(tid, totalChunks - 1, copyThreads):
      let
        kc = c mod chunksPerRow
        rc = c div chunksPerRow
        kLocal = kc * chunkElems
        elemOff = dstElemOff(rc, kLocal)
        row = rowOrigin + rc
        kStart = kOrigin + kLocal
        rowIn = row < rowBound
        kIn = max(min(kBound - kStart, chunkElems), 0)
        flat = srcOffset(row, kStart)
        dstPtr = dstChunkPtr(elemOff)
      if not rowIn:
        if dstAligned:
          emitChunk(dstPtr, dstPtr, false)
        else:
          for j in 0 ..< chunkElems:
            dstPtr[j] = zero(T)
      elif dstAligned and kIn == chunkElems and srcKStride === 1 and
          flat mod chunkElems == 0 and
          ((cast[uint64](srcBase) + uint64(flat) * uint64(elemBytes)) and 15'u64) == 0'u64:
        emitChunk(dstPtr, cast[ptr UncheckedArray[T]](addr src.data[src.offset + flat]), true)
      else:
        for j in 0 ..< kIn:
          dstPtr[j] = src.data[src.offset + srcOffset(row, kStart + j)]
        for j in kIn ..< chunkElems:
          dstPtr[j] = zero(T)

macro copy*(dst: typed, slot: untyped, src: typed, tileCrd: untyped, threadsHint: static int = 0): untyped =
  ## Copies the `(TM, TK)` source tile at `tileCrd = (m, k)` into slot `slot`
  ## of a staged destination.
  ##
  ##   tileCrd → dst(slot) → chunk loop → copyFromIfAsync
  ##
  ## Args:
  ##   - dst: staged tile or TensorView with static rank-3 layout `(S, TM, TK)`
  ##     and K stride 1, for example `tile(T, make_layout((S, TM, TK), LayoutRight))`
  ##     or `stageView(T, S, TM, TK, addr words[0])`
  ##   - slot: destination stage slot
  ##   - src: source `TensorView[T, ...]` of rank 2 or more with fields
  ##     `src.shape[0]`, `src.shape[1]` and element offset `src.offset`
  ##   - tileCrd: tile coordinate pair `(m, k)` giving global origin `(m * TM, k * TK)`
  ##
  ## Invariant:
  ##   - chunk `(rc, kc)` maps to element offset `rc * rowStride + kc * chunkElems`
  ##     inside the slot
  ##   - a fully in-bounds k-contiguous chunk with 16-byte aligned source and slot
  ##     addresses issues one async copy
  ##   - an out-of-bounds tile line zero-fills the chunk
  ##   - k-tail chunks, k-strided views and misaligned addresses copy in-bounds
  ##     elements elementwise and zero-fill the tail
  let g = stagedGeometry(dst, src)
  let implSym = bindSym"stagedCopyImpl"
  let checkSym = bindSym"validateStageCount"
  let tileM = newLit(g.tileM)
  let tileK = newLit(g.tileK)
  let rowStride = newLit(g.rowStride)
  let slotStride = newLit(g.slotStride)
  let srcRank = newLit(g.srcRank)
  let swizzled = newLit(g.swizzled)
  let rowGroup = newLit(g.rowGroup)
  let swRowInner = newLit(g.swRowInner)
  let swRowOuter = newLit(g.swRowOuter)
  let swColStride = newLit(g.swColStride)
  let threadsHintLit = newLit(threadsHint)
  result = quote do:
    block:
      when declared(pipelineHeaderStages):
        `checkSym`(`dst`, pipelineHeaderStages)
      let slotVal = `slot`
      let crdVal = `tileCrd`
      let dstSlot = `dst`(slotVal, _, _)
      let srcView = `src`
      `implSym`(dstSlot, srcView, crdVal, `tileM`, `tileK`, `rowStride`, `slotStride`, `srcRank`,
        `swizzled`, `rowGroup`, `swRowInner`, `swRowOuter`, `swColStride`, `threadsHintLit`)
