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

proc layoutShapeStrideTypes(layoutTy: NimNode): tuple[shapeTy, strideTy: NimNode] {.compileTime.} =
  var lt = layoutTy
  if lt.kind == nnkBracketExpr and lt[0].kind == nnkSym and lt[0].strVal == "typeDesc":
    lt = lt[1]
  layoutTypeArgs(lt)

proc layoutIsScalarInt(layoutTy: NimNode): bool {.compileTime.} =
  let (sh, st) = layoutShapeStrideTypes(layoutTy)
  if not sh.isTupleTy() or not st.isTupleTy():
    return false
  if sh.len != 2 or st.len != 2:
    return false
  isScalarTy(sh[0]) and isScalarTy(sh[1]) and
    isScalarTy(st[0]) and isScalarTy(st[1])

macro layoutScalarInt(layoutTy: typedesc): untyped =
  result = newLit(layoutIsScalarInt(layoutTy.getTypeInst()))

template requireLastStrideOne(layout: untyped) =
  when typeof(layout.stride[1]) is Int:
    static:
      doAssert layout.stride[1] === 1,
        "loadAsync: last-dimension stride must be 1"
  else:
    {.error: "loadAsync: last-dimension stride must be statically 1".}

template requireDestinationColsMultiple(layout: untyped, chunkElems: static int) =
  when typeof(layout.shape[1]) is Int:
    static:
      doAssert (layout.shape[1] mod chunkElems) === 0,
        "loadAsync: destination last dimension must be a multiple of chunkElems"

template requireSourceColsMultiple(layout: untyped, chunkElems: static int) =
  when typeof(layout.shape[1]) is Int:
    static:
      doAssert (layout.shape[1] mod chunkElems) === 0,
        "loadAsync: source last dimension must be a multiple of chunkElems"

template requireInjectiveDestination(layout: untyped) =
  when typeof(layout.shape[0]) is Int and typeof(layout.shape[1]) is Int and
      typeof(layout.stride[0]) is Int:
    static:
      doAssert layout.shape[0] <= 1 or layout.stride[0] >= layout.shape[1],
        "loadAsync: destination layout rows must not overlap"

template requireRowStrideAligned(layout: untyped, elemType: typedesc) =
  when typeof(layout.stride[0]) is Int:
    static:
      doAssert (layout.stride[0] * sizeof(elemType)) mod 16 === 0,
        "loadAsync: row stride must be 16-byte aligned"

func loadAsync*[D: SharedTensorView; S: TensorView](dst: D, src: S, tileCoord: (int, int), threadIdx: int, num_threads: int) {.inline.} =
  ## Copy the shared tile `dst` from `src` at `tileCoord`.
  ##
  ## Emits one 16-byte cp.async chunk per owned chunk without committing.
  ## Static leaves are rejected at compile time.
  ## Runtime shape values, offsets, `tileCoord` values, and source last dimensions are caller contracts.
  ##
  ## Precondition:
  ## - CUDA target, tagged `SharedTensorView` destination, untagged `TensorView` source,
  ##   and rank-2 scalar-integer layouts with last-dimension stride 1
  ## - source and destination element types match
  ## - `sizeof(T) <= 16` and `16 mod sizeof(T) == 0`
  ## - destination and source last dimensions are multiples of `16 div sizeof(T)`
  ## - destination layout injective: `shape[0] <= 1` or `stride[0] >= shape[1]`
  ## - chunk start addresses (base + view offset + layout offset) and `tileCoord` arithmetic are 16-byte aligned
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
  elif not layoutScalarInt(typeof(dst.layout)) or not layoutScalarInt(typeof(src.layout)):
    {.error: "loadAsync: layouts must use scalar integer dimensions and strides".}
  else:
    const chunkElems = 16 div sizeof(dst.data[0])
    const atom = typeof(dst.data[0]).getCopyAsyncAtom()
    const atomVecBytes = atom.getVecBytes()
    static:
      doAssert sizeof(dst.data[0]) <= 16, "loadAsync: element size must be at most 16 bytes"
      doAssert 16 mod sizeof(dst.data[0]) == 0, "loadAsync: element size must divide 16"
      doAssert atomVecBytes div sizeof(dst.data[0]) == chunkElems,
        "loadAsync: chunk width must equal the copy atom vector width"

    requireLastStrideOne(dst.layout)
    requireLastStrideOne(src.layout)
    requireDestinationColsMultiple(dst.layout, chunkElems)
    requireSourceColsMultiple(src.layout, chunkElems)
    requireInjectiveDestination(dst.layout)
    requireRowStrideAligned(dst.layout, typeof(dst.data[0]))
    requireRowStrideAligned(src.layout, typeof(dst.data[0]))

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
