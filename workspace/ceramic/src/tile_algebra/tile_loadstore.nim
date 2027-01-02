# Tattletale
# Copyright (c) 2026 Mamy André-Ratsimbazafy
# Licensed and distributed under either of
#   * MIT license (license terms in the root directory or at http://opensource.org/licenses/MIT).
#   * Apache v2 license (license terms in the root directory or at http://www.apache.org/licenses/LICENSE-2.0).
# at your option. This file may not be copied, modified, or distributed except according to those terms.

import std/macros
import workspace/crucible
import workspace/ceramic/src/int_tuples
import workspace/ceramic/src/int_tuples/int_tuples_unsanctioned_helpers
import workspace/ceramic/src/layout_algebra
import workspace/ceramic/src/layout_algebra/layouts
import workspace/ceramic/src/layout_algebra/layouts_unsanctioned_helpers
import workspace/macroutils
import workspace/ceramic/src/tensors
import workspace/ceramic/src/hardware/h_copy_registry
import workspace/ceramic/src/hardware/h_copy_dispatch
import ./tile_loadasync {.all.}
import ./tile_matmul
import ./tile_ops_unary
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

macro checkLdMatrixFragmentLayout(layoutTy: typedesc, matricesPerAtom, repOuter, repLast: typed): untyped =
  var ty = layoutTy.getTypeInst()
  if ty.kind == nnkBracketExpr and ty[0].kind == nnkSym and ty[0].strVal == "typeDesc":
    ty = ty[1]
  let (sh, st) = layoutTypeArgs(ty)
  let shVals = toSeqStaticInts(sh)
  let stVals = toSeqStaticInts(st)
  if DynamicSentinel in shVals or DynamicSentinel in stVals:
    raiseAssert "ldmatrix destination fragment layout must be static"
  if shVals.len == 0 or stVals.len == 0:
    raiseAssert "ldmatrix destination fragment layout is empty"
  let mpa = matricesPerAtom.getStaticInt()
  let ro = repOuter.getStaticInt()
  let rl = repLast.getStaticInt()
  if mpa == DynamicSentinel or ro == DynamicSentinel or rl == DynamicSentinel:
    raiseAssert "ldmatrix destination fragment geometry must be static"
  let vpt = 2 * mpa
  if shVals != @[vpt, ro, rl]:
    raiseAssert "ldmatrix destination fragment layout does not match the atom blocks and repetitions"
  if stVals != @[1, vpt, vpt * ro]:
    raiseAssert "ldmatrix destination fragment layout must lay out registers in repetition order"
  result = newStmtList()

func resolveLdMatrixFragmentRowAxis[Sh, St](layout: Layout[Sh, St]): int =
  ## Axis (0 = M/N, 1 = K) indexed by the `lane div 4` digit of the fragment
  ## thread/value map, -1 when the map is not an ldmatrix fragment.
  var rowAxis = -1
  var m0, k0, m4, k4, m1, k1: int
  for slot in 0 ..< 2:
    for lane in 0 ..< 32:
      let coord = idx2crd(layout.shape, slot * 32 + lane)
      let pos = crd2idx(layout, coord)
      when typeof(pos) is (int, int):
        let (m, k) = pos
        if slot == 0 and lane == 0:
          m0 = m
          k0 = k
        elif slot == 0 and lane == 4:
          m4 = m
          k4 = k
        elif slot == 0 and lane == 1:
          m1 = m
          k1 = k
  if m4 - m0 == 1 and k4 - k0 == 0 and m1 - m0 == 0 and k1 - k0 == 2:
    rowAxis = 0
  elif m4 - m0 == 0 and k4 - k0 == 1 and m1 - m0 == 2 and k1 - k0 == 0:
    rowAxis = 1
  rowAxis

func checkLdMatrixThreadValueMap[Sh, St](layout: Layout[Sh, St], M, K: static int, srcAxis: static int, transposed: static bool) =
  when layout.shape.rank() != 2:
    raiseAssert "ldmatrix thread/value map domain must be a rank-2 (threads, values) x repetitions layout"
  elif layout.shape[0].rank() != 2 or layout.shape[1].rank() != 2:
    raiseAssert "ldmatrix thread/value map must group threads, values and repetitions"
  elif layout.shape[0][1].rank() notin {1, 2, 3}:
    raiseAssert "ldmatrix fragment value shape must have 1 to 3 modes"
  else:
    const atomMBlocks =
      when layout.shape[0][1].rank() == 3:
        layout.shape[0][1][1].size()
      else:
        1
    const atomKBlocks =
      when layout.shape[0][1].rank() == 3:
        layout.shape[0][1][2].size()
      elif layout.shape[0][1].rank() == 2:
        layout.shape[0][1][1].size()
      else:
        1
    const repOuter = layout.shape[1][0].size()
    const repLast = layout.shape[1][1].size()
    const thrCount = layout.shape[0][0].size()
    const slotCount = layout.shape.size() div thrCount
    const halfCount = layout.shape[0][1][0].size()
    const vpt = 2 * atomMBlocks * atomKBlocks
    if thrCount !== 32:
      raiseAssert "ldmatrix thread/value map must cover one 32-lane fragment"
    if halfCount !== 2:
      raiseAssert "ldmatrix fragment values must pair 16-bit halves first"
    if slotCount !== vpt * repOuter * repLast:
      raiseAssert "ldmatrix thread/value map does not cover the fragment values and repetitions"
    if M !== atomMBlocks * 8 * repOuter or K !== atomKBlocks * 8 * repLast:
      raiseAssert "ldmatrix thread/value map repetitions do not cover the tile shape"
    for lane in 0 ..< 32:
      for slot in 0 ..< slotCount:
        let coord = idx2crd(layout.shape, slot * thrCount + lane)
        let pos = crd2idx(layout, coord)
        when typeof(pos) is (int, int):
          let (m, k) = pos
          let half = slot mod 2
          let word = (slot mod vpt) div 2
          let repFlat = slot div vpt
          let r0 = repFlat mod repOuter
          let r1 = repFlat div repOuter
          let blockM = r0 * atomMBlocks + (word mod atomMBlocks)
          let blockK = r1 * atomKBlocks + (word div atomMBlocks)
          let laneRow = lane div 4
          let lanePair = 2 * (lane mod 4) + half
          let addrDigit = if transposed: lanePair else: laneRow
          let chunkDigit = if transposed: laneRow else: lanePair
          let expectedM = blockM * 8 + (if srcAxis == 0: chunkDigit else: addrDigit)
          let expectedK = blockK * 8 + (if srcAxis == 0: addrDigit else: chunkDigit)
          if m != expectedM or k != expectedK:
            raiseAssert "ldmatrix thread/value map does not match the atom's lane mapping"
        else:
          raiseAssert "ldmatrix thread/value map must target tile coordinates"

proc loadImpl[T, LD, LS, Sh, St, TSh](
    dst: var Tile[T, LD], src: TensorView[T, LS],
    tvm: static ThreadValueMap[Sh, St, TSh], threadIdx: int,
    tileID: (int, int), padWith: T = zero(T)) =
  ## Tile load through the operand's thread->value map `tvm`.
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

proc loadMatrixImpl[T, LD, LS, Sh, St, TSh](
    dst: var Tile[T, LD], src: SharedTensorView[T, LS],
    tvm: static ThreadValueMap[Sh, St, TSh], threadIdx: int,
    tileID: (int, int), padWith: T = zero(T)) =
  ## Shared-memory tile load through SM75 ldmatrix atoms normal or transposed.
  ## The source contiguous axis and the fragment thread/value map select
  ## `SM75_U32x{1,2,4}_LDSM_N` or `SM75_U16x{2,4,8}_LDSM_T`.
  ## Per-warp tiles whose fragment map partitions into 8x8 atom blocks of 1, 2 or 4
  ## matrices with outer M/N and K repetitions use ldmatrix,
  ## unsupported per-warp tile shapes fall back to `loadImpl`.
  ##
  ## Precondition:
  ## - `threadIdx` is the calling warp's lane index in `[0, 32)`
  ## - `tileID` is the per-warp tile coordinate in the source tile grid, `(wr, wc)`
  ##   for a warp loading from a CTA block stage
  ## - shared chunk starts are 16-byte aligned (base plus view offset)
  ## - the shared source covers the complete tile subtile: staged GEMM fills full
  ##   stages through `loadAsync` zero-fill, partial shared views are outside contract
  const M = tvm.tileShape[0]
  const K = tvm.tileShape[1]
  when M mod 8 == 0 and K mod 8 == 0:
    const atomMBlocks =
      when tvm.layout.shape[0][1].rank() == 3:
        tvm.layout.shape[0][1][1].size()
      else:
        1
    const atomKBlocks =
      when tvm.layout.shape[0][1].rank() == 3:
        tvm.layout.shape[0][1][2].size()
      elif tvm.layout.shape[0][1].rank() == 2:
        tvm.layout.shape[0][1][1].size()
      else:
        1
    const repOuter = tvm.layout.shape[1][0].size()
    const repLast = tvm.layout.shape[1][1].size()
    const matricesPerAtom = atomMBlocks * atomKBlocks
    when matricesPerAtom === 1 or matricesPerAtom === 2 or matricesPerAtom === 4:
      const vpt = 2 * matricesPerAtom
      const reps = repOuter * repLast
      checkLayout(typeof(src.layout), sizeof(T), allowF2 = true, requireInjective = false,
                  allowFirstContiguous = true, "ldmatrix source")
      checkLdMatrixFragmentLayout(typeof(dst.getLayout()), matricesPerAtom, repOuter, repLast)
      const srcAxis = resolveLayoutContiguousAxis(typeof(src.layout), allowFirstContiguous = true)
      const fragRowAxis = resolveLdMatrixFragmentRowAxis(tvm.layout)
      const transposed = srcAxis == fragRowAxis
      static: checkLdMatrixThreadValueMap(tvm.layout, M, K, srcAxis, transposed)
      const atom =
        when transposed:
          when matricesPerAtom === 4:
            SM75_U16x8_LDSM_T
          elif matricesPerAtom === 2:
            SM75_U16x4_LDSM_T
          else:
            SM75_U16x2_LDSM_T
        else:
          when matricesPerAtom === 4:
            SM75_U32x4_LDSM_N
          elif matricesPerAtom === 2:
            SM75_U32x2_LDSM_N
          else:
            SM75_U32x1_LDSM_N
      let lane = threadIdx
      let tileRow = tileID[0] * M
      let tileCol = tileID[1] * K
      for c in 0 ..< reps:
        let r0 = c mod repOuter
        let r1 = c div repOuter
        let matrixIdx = (lane div 8) mod matricesPerAtom
        let blockM = r0 * atomMBlocks + (matrixIdx mod atomMBlocks)
        let blockK = r1 * atomKBlocks + (matrixIdx div atomMBlocks)
        let (srcRow, srcCol) =
          when srcAxis == 0:
            (tileRow + blockM * 8, tileCol + blockK * 8 + (lane mod 8))
          else:
            (tileRow + blockM * 8 + (lane mod 8), tileCol + blockK * 8)
        let off = crd2idx(src.layout, (srcRow, srcCol), src.offset)
        let words = ldmatrix(atom, addr src.data[off])
        staticFor w, 0, words.rank():
          when T is float16:
            dst.data[vpt * c + 2 * w] = cast[float16](uint16(words[w] and 0xffff'u32))
            dst.data[vpt * c + 2 * w + 1] = cast[float16](uint16(words[w] shr 16))
          else:
            dst.data[vpt * c + 2 * w] = cast[bfloat16](uint16(words[w] and 0xffff'u32))
            dst.data[vpt * c + 2 * w + 1] = cast[bfloat16](uint16(words[w] shr 16))
    else:
      loadImpl(dst, src, tvm, threadIdx, tileID, padWith)
  else:
    loadImpl(dst, src, tvm, threadIdx, tileID, padWith)

proc loadSharedImpl[T, LD, LS, Sh, St, TSh](
    dst: var Tile[T, LD], src: SharedTensorView[T, LS],
    tvm: static ThreadValueMap[Sh, St, TSh], threadIdx: int,
    tileID: (int, int), padWith: T = zero(T)) =
  ## Shared-memory tile load. CUDA 16-bit per-warp tiles with matching ldmatrix layouts use ldmatrix,
  ## non-CUDA, non-16-bit, and unsupported per-warp tile shapes use `loadImpl` with `padWith`.
  ##
  ## Precondition:
  ## - the shared source covers the complete tile subtile: staged GEMM fills full
  ##   stages through `loadAsync` zero-fill, partial shared views are outside contract
  when crucibleCompileTarget == ctCuda and (T is float16 or T is bfloat16):
    loadMatrixImpl(dst, src, tvm, threadIdx, tileID, padWith)
  else:
    loadImpl(dst, src, tvm, threadIdx, tileID, padWith)

proc storeImpl[T, LD, LS, Sh, St, TSh](
    dst: TensorView[T, LD], src: Tile[T, LS],
    tvm: static ThreadValueMap[Sh, St, TSh], threadIdx: int,
    tileID: (int, int)) =
  ## Elementwise tile store through the operand's thread->value map `tvm`.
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

proc storeVectorized[TD: float16 or bfloat16, LD, LS, Sh, St, TSh](
    dst: TensorView[TD, LD], src: Tile[float32, LS],
    tvm: static ThreadValueMap[Sh, St, TSh], threadIdx: int,
    tileID: (int, int)) =
  ## Packed tile store for matching 16-bit MMA output fragments.
  ##
  ## Two fp32 elements from the innermost register pair are converted and packed into one 32-bit word.
  ## Word offsets come from the register slice layout scaled by the pair width.
  ## Partial tiles, non-unit last destination stride, and unaligned origins
  ## use the elementwise path.
  let tiled = dst.logical_divide(tvm.layout)
  let thrCrd = idx2crd(tvm.getThreadPartitioning(), threadIdx)
  let thrSel = (((thrCrd, _), _), tileID)
  let dstReg = tiled.slice(thrSel)
  let tiledCrd = dst.getIdentityLayout().logical_divide(tvm.layout)
  let regCrd = tiledCrd.slice(thrSel)
  let tileSel = (((_, _), _), tileID)
  let tileCrd = tiledCrd.slice(tileSel)
  let inBounds = tileInBounds(tiledCrd, tileCrd, tileSel, dst)
  let colStride =
    when typeof(dst.stride[1]) is int:
      dst.stride[1]
    elif typeof(dst.stride[1]) is Int[1]:
      1
    else:
      0
  var packed = false
  # TODO(#235): derive vector width from layout algebra (maxCommonVector/common domain).
  if inBounds and colStride === 1:
    let wordOrigin = dstReg.getOriginPtr()
    if (cast[uint64](wordOrigin) and 3'u64) == 0'u64:
      let
        regLayout = dstReg.layout
        words = cast[ptr UncheckedArray[uint32]](wordOrigin)
      for p in 0 ..< regLayout.size() div 2:
        let word =
          when TD is float16:
            packFloat32x2ToFp16x2(src[2 * p], src[2 * p + 1])
          else:
            packFloat32x2ToBf16x2(src[2 * p], src[2 * p + 1])
        words[regLayout.crd2idx(2 * p) div 2] = word
      packed = true
  if not packed:
    storeImpl(dst, src.downcast(TD), tvm, threadIdx, tileID)

template store*[TD, TS, LD, LS, Sh, St, TSh](
    dst: TensorView[TD, LD], src: Tile[TS, LS],
    tvm: static ThreadValueMap[Sh, St, TSh], threadIdx: int,
    tileID: (int, int)) =
  ## Tile store from a register tile to global memory through `tvm`.
  ##
  ## `tvm` maps one atom's (thread, value) slots to an atom-shaped subtile
  ## of `dst`, repeated over tile `tileID`. `threadIdx` selects the calling
  ## thread's slots. Element (m, n) of the tile has coordinate
  ## tileID*tileShape + (m, n).
  ##
  ## Args:
  ##   - dst: the global tensor stored into
  ##   - src: the register tile, sized by `tvm`'s register layout
  when crucibleCompileTarget == ctCuda and
      (TD is float16 or TD is bfloat16) and
      TS is float32 and
      typeof(tvm.layout.shape[0][1]) is (Int[2], Int[2]) and
      typeof(tvm.layout.stride[0][1][0]) is CoordStride[(0, 1)]:
    storeVectorized(dst, src, tvm, threadIdx, tileID)
  elif TD is TS:
    storeImpl(dst, src, tvm, threadIdx, tileID)
  else:
    storeImpl(dst, src.downcast(TD), tvm, threadIdx, tileID)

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

template load*[T, LD, LS, Sh, St, TSh](
    dst: var Tile[T, LD], src: TensorView[T, LS],
    tvm: static ThreadValueMap[Sh, St, TSh], threadIdx: int,
    tileID: (int, int)) =
  ## Tile load through `tvm`.
  ##
  ## Precondition:
  ## - shared sources cover the complete tile subtile
  ## - staged GEMM fills full stages through `loadAsync` zero-fill, partial shared views are outside contract
  when hasSmemTag(src):
    loadSharedImpl(dst, src, tvm, threadIdx, tileID)
  else:
    loadImpl(dst, src, tvm, threadIdx, tileID)

template load*[T, LD, LS, Sh, St, TSh](
    dst: var Tile[T, LD], src: TensorView[T, LS],
    tvm: static ThreadValueMap[Sh, St, TSh], threadIdx: int,
    tileID: (int, int), padWith: T) =
  ## Tile load through `tvm` with out-of-bounds reads using `padWith`.
  ##
  ## Precondition:
  ## - shared sources cover the complete tile subtile
  ## - staged GEMM fills full stages through `loadAsync` zero-fill, partial shared views are outside contract
  when hasSmemTag(src):
    loadSharedImpl(dst, src, tvm, threadIdx, tileID, padWith)
  else:
    loadImpl(dst, src, tvm, threadIdx, tileID, padWith)

template load*[T, LD, LS, Sh, St, TSh](
    _: typedesc[Tile[T, LD]], src: TensorView[T, LS],
    tvm: static ThreadValueMap[Sh, St, TSh], threadIdx: int,
    tileID: (int, int)): Tile[T, LD] =
  block:
    var res: Tile[T, LD]
    load(res, src, tvm, threadIdx, tileID)
    res

template load*[T, LD, LS, Sh, St, TSh](
    _: typedesc[Tile[T, LD]], src: TensorView[T, LS],
    tvm: static ThreadValueMap[Sh, St, TSh], threadIdx: int,
    tileID: (int, int), padWith: T): Tile[T, LD] =
  block:
    var res: Tile[T, LD]
    load(res, src, tvm, threadIdx, tileID, padWith)
    res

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
  const nLeaves: int = Layout[Sh, St]().shape.flatten().rank()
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
