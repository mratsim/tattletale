# Tattletale
# Copyright (c) 2026 Mamy André-Ratsimbazafy
# Licensed and distributed under either of
#   * MIT license (license terms in the root directory or at http://opensource.org/licenses/MIT).
#   * Apache v2 license (license terms in the root directory or at http://www.apache.org/licenses/LICENSE-2.0).
# at your option. This file may not be copied, modified, or distributed except according to those terms.

import workspace/crucible
import workspace/ceramic/src/layout_algebra
import workspace/ceramic/src/hardware/h_mma_configgen
import workspace/ceramic/src/hardware/h_mma_registry
import workspace/ceramic/src/hardware/h_mma_properties

# ############################################################
#
#            Matrix Multiply Accumulate (MMA)
#
# ############################################################

# ═══════════════════════════════════════════════════════════════
#  MMA atom resolution, tile descriptor
# ═══════════════════════════════════════════════════════════════

proc getMmaAtom*(TAcc, TA, TB: typedesc): static MmaAtom {.inline.} =
  ## Backend-appropriate MMA atom for the requested element types.
  ## Must run inside a cuda:/metal:/opencl: block, the backend picks the atom.
  static:
    doAssert TAcc is float32, "the picked atoms accumulate in fp32"
  when ccGetBackend() == ctMetal:
    static:
      doAssert TA is TB, "the Metal simdgroup atoms require equal operand types"
    when TA is float16: APPLE_8x8x8_F16
    elif TA is float32: APPLE_8x8x8_F32
    elif TA is bfloat16: APPLE_8x8x8_BF16
    else: {.error: "no Metal MMA atom for the requested element types".}
  elif ccGetBackend() == ctCuda:
    when TAcc is float32 and TA is float16 and TB is float16:
      SM80_16x8x16_F32F16F16F32_TN
    elif TAcc is float32 and TA is bfloat16 and TB is bfloat16:
      SM80_16x8x16_F32BF16BF16F32_TN
    elif TAcc is float32 and TA is float32 and TB is float32:
      UNIVERSAL_1x1x1_F32F32F32F32
    else: {.error: "no CUDA MMA atom for the requested element types".}
  else:
    when TAcc is float32 and TA is float16 and TB is float16:
      UNIVERSAL_1x1x1_F32F16F16F32
    elif TAcc is float32 and TA is float32 and TB is float32:
      UNIVERSAL_1x1x1_F32F32F32F32
    elif TAcc is float32 and TA is bfloat16 and TB is bfloat16:
      UNIVERSAL_1x1x1_F32BF16BF16F32
    else: {.error: "no MMA atom for the requested element types".}

type TiledMma*[TAcc, TA, TB; MT, NT, KT: static int; Mw, Nw, Kw: static int = 1; buffering: static int = 2] = object
  ## A tile-shaped MMA schedule: per-warp tile (MT, NT, KT) repeats the atom cell
  ## over a (Mw, Nw) warp grid per CTA.
  ##
  ## - each warp owns one (MT, NT) output tile
  ## - the CTA block tile is (Mb, Nb) = (MT * Mw, NT * Nw) over K block Kb = KT * Kw
  ## - warp ids decompose in M-fastest order: wr = warpId mod Mw, wc = warpId div Mw
  ## - Kw must be 1, K-warp splitting is unsupported
  #
  # buffering is the pipeline stage count for staged kernels, default 2.
  atom*: MmaAtom

proc tiledMma*[TAcc, TA, TB](
      _: typedesc[TAcc], _: typedesc[TA], _: typedesc[TB],
      MT, NT, KT: static int,
      Mw: static int = 1, Nw: static int = 1, Kw: static int = 1,
      buffering: static int = 2
    ): TiledMma[TAcc, TA, TB, MT, NT, KT, Mw, Nw, Kw, buffering] {.inline.} =
  const atom = getMmaAtom(TAcc, TA, TB)
  static:
    if Mw <= 0 or Nw <= 0:
      raiseAssert "tiledMma: warp grid dimensions must be positive"
    if Kw != 1:
      raiseAssert "tiledMma: K-warp splitting is unsupported, Kw must be 1"
    if buffering < 2 or buffering > 4:
      raiseAssert "tiledMma: buffering must be in 2..4, got " & $buffering
    if MT mod atom.getM() != 0 or NT mod atom.getN() != 0 or KT mod atom.getK() != 0:
      raiseAssert "tiledMma: the tile dimensions are not multiples of the resolved atom's cell dimensions"
  result = TiledMma[TAcc, TA, TB, MT, NT, KT, Mw, Nw, Kw, buffering](atom: atom)

# ═══════════════════════════════════════════════════════════════════════
#  Warp grid and CTA block geometry
# ═══════════════════════════════════════════════════════════════════════

template Mb*(mma: static TiledMma): int =
  ## CTA block tile M dimension, MT * Mw.
  mma.MT * mma.Mw

template Nb*(mma: static TiledMma): int =
  ## CTA block tile N dimension, NT * Nw.
  mma.NT * mma.Nw

template Kb*(mma: static TiledMma): int =
  ## CTA block tile K dimension, KT * Kw.
  mma.KT * mma.Kw

template getWarpCoord*(mma: static TiledMma, thrID: int): (int, int) =
  ## M-fastest warp coordinate (wr, wc) of CTA thread `thrID`.
  let warpId = thrID div getLaneWidth()
  (warpId mod mma.Mw, warpId div mma.Mw)

template getWarpTileCoord*(mma: static TiledMma, m, n, thrID: int): (int, int) =
  ## Per-warp tile coordinate (m * Mw + wr, n * Nw + wc) for CTA block tile (m, n).
  let (wr, wc) = mma.getWarpCoord(thrID)
  (m * mma.Mw + wr, n * mma.Nw + wc)

# ═══════════════════════════════════════════════════════════════
#  Per-operand register tiles and thread->value maps
# ═══════════════════════════════════════════════════════════════

template getMmaLayout*(mma: static TiledMma, op: static MmaOperand): untyped =
  ## Register tile shape of one thread for one operand:
  ## (values-per-thread, (outer repetitions, last-dimension repetitions))
  const
    vpt = mma.atom.valuesPerThread(op)
    cellOuter = (when op == opB: mma.atom.getN() else: mma.atom.getM())
    cellLast = (when op == opC: mma.atom.getN() else: mma.atom.getK())
    repOuter = (when op == opB: mma.NT else: mma.MT) div cellOuter
    repLast = (when op == opC: mma.NT else: mma.KT) div cellLast
  make_layout((vpt, (repOuter, repLast)))

template getMatmulThreadmap*(mma: static TiledMma, op: static MmaOperand): untyped =
  ## Thread map for one operand: each thread's register slot within the GEMM tile,
  ## (atom part, cell-repetition part).
  ##
  ## Contract:
  ## - the atom layout is pre-converted to tile-flat integer strides
  ##   (flat_tile o shard_id o atom_map, one static composition per atom)
  ##   before the cell strides are attached
  ## - the pre-conversion keeps the map injective: composing the raw
  ##   atom map lets two (thread, value) slots claim the same tile element
  const
    atomMap = mma.atom.getLayout(op)
    cellOuter = (when op == opB: mma.atom.getN() else: mma.atom.getM())
    cellLast = (when op == opC: mma.atom.getN() else: mma.atom.getK())
    repOuter = (when op == opB: mma.NT else: mma.MT) div cellOuter
    repLast = (when op == opC: mma.NT else: mma.KT) div cellLast
    tileOuter = cellOuter * repOuter
    atomTileFlat = compose(make_layout((cellOuter, cellLast), (1, tileOuter)), atomMap)
  make_layout((atomTileFlat.shape, (repOuter, repLast)),
              (atomTileFlat.stride, (cellOuter, tileOuter * cellLast)))

# ═══════════════════════════════════════════════════════════════
#  The thread->value map over one tile
# ═══════════════════════════════════════════════════════════════

type ThreadValueMap*[Sh, St, TSh] = object
  ## Thread->value layout of one operand over one tile shape
  layout*: Layout[Sh, St]
  tileShape*: TSh

proc toThreadValueMap*[Sh, St, TSh](l: Layout[Sh, St], tileShape: TSh):
    ThreadValueMap[Sh, St, TSh] =
  ThreadValueMap[Sh, St, TSh](layout: l, tileShape: tileShape)

template getThreadPartitioning*(tv: ThreadValueMap): untyped =
  tv.layout.shape[0][0]

template getThreadValueMap*(mma: static TiledMma, op: static MmaOperand): untyped =
  const threadMap = mma.getMatmulThreadmap(op)
  const tileShape = ((when op == opB: mma.NT else: mma.MT),
                     (when op == opC: mma.NT else: mma.KT))
  toThreadValueMap(compose(make_identity_layout(tileShape), threadMap),
                   tileShape)
