# Tattletale
# Copyright (c) 2026 Mamy André-Ratsimbazafy
# Licensed and distributed under either of
#   * MIT license (license terms in the root directory or at http://opensource.org/licenses/MIT).
#   * Apache v2 license (license terms in the root directory or at http://www.apache.org/licenses/LICENSE-2.0).
# at your option. This file may not be copied, modified, or distributed except according to those terms.

## Asynchronous loading verbs: global view to shared tile chunk copies,
## copy-group commit, and static-depth wait.

import std/macros
import workspace/crucible
import workspace/ceramic/src/int_tuples
import workspace/ceramic/src/integer_semi_modules
import workspace/ceramic/src/layout_algebra
import workspace/ceramic/src/layout_algebra/layouts_unsanctioned_helpers
import workspace/ceramic/src/tensors
import workspace/ceramic/src/hardware/h_copy_registry
import workspace/ceramic/src/hardware/h_copy_properties
import workspace/ceramic/src/hardware/h_copy_dispatch

func layoutShapeStrideTypes(layoutTy: NimNode): tuple[shapeTy, strideTy: NimNode] {.compileTime.} =
  var lt = layoutTy
  if lt.kind == nnkBracketExpr and lt[0].kind == nnkSym and lt[0].strVal == "typeDesc":
    lt = lt[1]
  layoutTypeArgs(lt)

func resolveLayoutContiguousAxis[Sh, St](_: typedesc[Layout[Sh, St]], allowFirstContiguous: static bool = false): int =
  ## Axis (0 first, 1 last) whose stride is statically unit.
  ## The last axis takes precedence. The first axis is only accepted when `allowFirstContiguous`.
  let l = Layout[Sh, St]()
  if l.stride[1] === 1:
    return 1
  if allowFirstContiguous and l.stride[0] === 1:
    return 0
  when typeof(l.stride[0]) is F2:
    if allowFirstContiguous:
      raiseAssert "layout: last or first stride must be F2[1] for contiguous chunks"
    else:
      raiseAssert "layout: last stride must be F2[1] for contiguous chunks"
  else:
    if allowFirstContiguous:
      raiseAssert "layout: last or first stride must be statically 1"
    else:
      raiseAssert "layout: last stride must be statically 1"

func checkF2Layout(layoutTy: NimNode, elemBytes: int, role: string, allowFirstContiguous: bool) {.compileTime.} =
  let chunkElems = 16 div elemBytes
  if chunkElems == 1:
    raiseAssert role & ": F2 chunk layout requires element size below 16 bytes"
  let (sh, st) = layoutShapeStrideTypes(layoutTy)
  if not sh.isTupleTy() or sh.len != 2 or
      not st.isTupleTy() or st.len != 2:
    raiseAssert role & ": layout must use flat rank-2 shape and stride tuples"
  if not isScalarTy(sh[0]) or not isScalarTy(sh[1]):
    raiseAssert role & ": shape dimensions must be scalar integers"
  if not isF2Ty(st[0]) or not isF2Ty(st[1]):
    raiseAssert role & ": strides must both be F2 strides"
  let rows = sh[0].getStaticInt()
  let cols = sh[1].getStaticInt()
  if rows == DynamicSentinel or cols == DynamicSentinel:
    raiseAssert role & ": F2 layout requires statically known shape dimensions"
  if rows <= 0 or cols <= 0 or
      (rows and (rows - 1)) != 0 or (cols and (cols - 1)) != 0:
    raiseAssert role & ": F2 layout shape dimensions must be positive powers of two"
  let sr = st[0].getF2StaticInt()
  let sc = st[1].getF2StaticInt()
  var contiguousAxis: int
  if sc == 1:
    contiguousAxis = 1
  elif allowFirstContiguous and sr == 1:
    contiguousAxis = 0
  elif allowFirstContiguous:
    raiseAssert role & ": last or first stride must be F2[1] for contiguous chunks"
  else:
    raiseAssert role & ": last stride must be F2[1] for contiguous chunks"
  let contiguousExtent = if contiguousAxis == 0: rows else: cols
  let stridedExtent = if contiguousAxis == 0: cols else: rows
  let stridedStride = if contiguousAxis == 0: sc else: sr
  if contiguousExtent mod chunkElems != 0:
    raiseAssert role & ": " & (if contiguousAxis == 0: "first" else: "last") &
      " dimension must be a multiple of " & $chunkElems & " elements"
  let stridedAxis = 1 - contiguousAxis
  if stridedExtent > 1:
    if (stridedStride and (chunkElems - 1)) != 0:
      raiseAssert role & ": dimension " & $stridedAxis & " stride must be a multiple of " & $chunkElems & " elements"
    if stridedStride < contiguousExtent or stridedStride >= 2 * contiguousExtent:
      raiseAssert role & ": dimension " & $stridedAxis & " stride must have its top bit at " & $contiguousExtent & " with no higher bit"

macro checkLayout(layoutTy: typedesc, elemBytes: static int,
                  allowF2: static bool, requireInjective: static bool,
                  allowFirstContiguous: static bool,
                  role: static string): untyped =
  let ty = layoutTy.getTypeInst()
  let (sh, st) = layoutShapeStrideTypes(ty)
  let isF2Layout = sh.isTupleTy() and sh.len == 2 and
                   st.isTupleTy() and st.len == 2 and
                   isF2Ty(st[0]) and isF2Ty(st[1])
  if isF2Layout:
    if not allowF2:
      raiseAssert role & ": F2 strides are only allowed on the destination"
    checkF2Layout(ty, elemBytes, role, allowFirstContiguous)
  elif sh.isTupleTy() and sh.len == 2 and st.isTupleTy() and st.len == 2 and
       isScalarTy(st[0]) and isScalarTy(st[1]):
    if not isScalarTy(sh[0]) or not isScalarTy(sh[1]):
      raiseAssert role & ": shape dimensions must be scalar integers"
    if st[1].getStaticInt() != 1 and
        (not allowFirstContiguous or st[0].getStaticInt() != 1):
      if allowFirstContiguous:
        raiseAssert role & ": last or first stride must be statically 1"
      else:
        raiseAssert role & ": last stride must be statically 1"
    let chunkElems = 16 div elemBytes
    let rows = sh[0].getStaticInt()
    let cols = sh[1].getStaticInt()
    let rowStride = st[0].getStaticInt()
    let contiguousAxis = if st[1].getStaticInt() == 1: 1 else: 0
    let contiguousExtent = if contiguousAxis == 0: rows else: cols
    let stridedExtent = if contiguousAxis == 0: cols else: rows
    let stridedStride = if contiguousAxis == 0: st[1].getStaticInt() else: rowStride
    let stridedAxis = 1 - contiguousAxis
    if stridedExtent != DynamicSentinel and stridedExtent <= 0:
      raiseAssert role & ": dimension " & $stridedAxis & " size must be positive"
    if contiguousExtent != DynamicSentinel and (contiguousExtent <= 0 or contiguousExtent mod chunkElems != 0):
      raiseAssert role & ": " & (if contiguousAxis == 0: "first" else: "last") &
        " dimension must be a multiple of " & $chunkElems & " elements"
    if stridedStride != DynamicSentinel and (stridedStride * elemBytes) mod 16 != 0:
      raiseAssert role & ": dimension " & $stridedAxis & " stride must be 16-byte aligned"
    if requireInjective and stridedExtent != DynamicSentinel and contiguousExtent != DynamicSentinel and
        stridedStride != DynamicSentinel and stridedExtent > 1 and stridedStride < contiguousExtent:
      raiseAssert role & ": destination dimension " & $stridedAxis & " modes must not overlap"
  else:
    raiseAssert role & ": strides must be scalar integers or all-F2"
  result = newStmtList()

func loadAsync*[D: SharedTensorView; S: TensorView](dst: D, src: S, tileCoord: (int, int), threadIdx: int, num_threads: int) {.inline.} =
  ## Copy the shared tile `dst` from `src` at `tileCoord`.
  ##
  ## Emits one 16-byte cp.async chunk per owned chunk without committing.
  ## Static leaves are rejected at compile time.
  ## Runtime shape values, offsets, `tileCoord` values, and source last dimensions are caller contracts.
  ##
  ## Precondition:
  ## - CUDA target, tagged `SharedTensorView` destination, untagged `TensorView` source
  ## - source and destination element types match
  ## - rank-2 flat shapes with scalar-integer shape dimensions, `sizeof(T) <= 16`,
  ##   `16 mod sizeof(T) == 0`, and destination and source last dimensions are multiples
  ##   of `16 div sizeof(T)`
  ## - chunk start addresses (base + view offset + layout offset) and `tileCoord`
  ##   arithmetic are 16-byte aligned
  ##
  ## Static layout proof:
  ## - scalar-integer strides require last-dimension stride 1, 16-byte aligned
  ##   dimension-0 stride, and injective destination dimension-0 modes
  ## - F2-swizzled destination:
  ##   power-of-two static shape, `F2[1]` last stride, element size below 16 bytes
  ##   chunk-aligned `F2[sr]` top bit at destination width, scalar-integer source layout
  # Note: the D and S indirection trick allows keeping the {.smem.} pragma on dst and src
  when not hasSmemTag(dst):
    {.error: "loadAsync: destination must be a tagged SharedTensorView".}
  elif hasSmemTag(src):
    {.error: "loadAsync: source must be an untagged TensorView".}
  elif crucibleCompileTarget != ctCuda:
    {.error: "loadAsync: CUDA target required".}
  elif not (typeof(dst.data[0]) is typeof(src.data[0])):
    {.error: "loadAsync: source and destination element types must match".}
  elif dst.layout.rank() != 2:
    {.error: "loadAsync: destination layout rank must be 2".}
  elif src.layout.rank() != 2:
    {.error: "loadAsync: source layout rank must be 2".}
  else:
    const elemBytes = sizeof(dst.data[0])
    const chunkElems = 16 div elemBytes
    const atom = typeof(dst.data[0]).getCopyAsyncAtom()
    const atomVecBytes = atom.getVecBytes()
    static:
      doAssert elemBytes <= 16, "loadAsync: element size must be at most 16 bytes"
      doAssert 16 mod elemBytes == 0, "loadAsync: element size must divide 16"
      doAssert atomVecBytes div elemBytes == chunkElems,
        "loadAsync: chunk width must equal the copy atom vector width"

    checkLayout(typeof(dst.layout), elemBytes, allowF2 = true, requireInjective = true, allowFirstContiguous = false, "loadAsync destination")
    checkLayout(typeof(src.layout), elemBytes, allowF2 = false, requireInjective = false, allowFirstContiguous = false, "loadAsync source")

    let dstRows = dst.layout.shape[0]
    let dstCols = dst.layout.shape[1]
    let srcRows = src.layout.shape[0]
    let srcCols = src.layout.shape[1]
    let chunksPerRow = dstCols div chunkElems
    let totalChunks = dstRows * chunksPerRow
    let rowOrigin = tileCoord[0] * dstRows
    let colOrigin = tileCoord[1] * dstCols

    for c in countup(threadIdx, totalChunks - 1, num_threads):
      let row = c div chunksPerRow
      let chunkCol = c mod chunksPerRow
      let col = chunkCol * chunkElems
      let srcRow = rowOrigin + row
      let srcCol = colOrigin + col
      let pred = srcRow >= 0 and (srcRow - srcRows) < 0 and
        srcCol >= 0 and (srcCol + chunkElems - srcCols) <= 0
      let dstOff = crd2idx(dst.layout, (row, col), dst.offset)
      let srcOff = crd2idx(src.layout, (srcRow, srcCol), src.offset)
      copyIf(atom,
             make_view(addr dst.data[dstOff], make_layout(chunkElems)),
             make_view(addr src.data[srcOff], make_layout(chunkElems)),
             pred, chunkElems)

template loadAsyncCommit*() =
  ## Close one cp.async copy group containing all chunks issued since the last commit.
  commit_group(SM80_CP_ASYNC_COMMIT)

template loadAsyncWait*(depth: static int) =
  ## Block until at most `depth` committed copy groups remain pending.
  wait_group(SM80_CP_ASYNC_WAIT, depth)
