# Tattletale
# Copyright (c) 2026 Mamy André-Ratsimbazafy
# Licensed and distributed under either of
#   * MIT license (license terms in the root directory or at http://opensource.org/licenses/MIT).
#   * Apache v2 license (license terms in the root directory or at http://www.apache.org/licenses/LICENSE-2.0).
# at your option. This file may not be copied, modified, or distributed except according to those terms.

import workspace/crucible
import workspace/ceramic/src/layout_algebra
import workspace/ceramic/src/integer_semi_modules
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
    # NVIDIA tensor cores: mma.sync m16n8k16, sm_80 and up, Blackwell included
    when TAcc is float32 and TA is float16 and TB is float16:
      SM80_16x8x16_F32F16F16F32_TN
    elif TAcc is float32 and TA is bfloat16 and TB is bfloat16:
      SM80_16x8x16_F32BF16BF16F32_TN
    elif TAcc is float32 and TA is float32 and TB is float32:
      # no scalar-f32 mma atom on NVIDIA: tf32 would silently
      # truncate the mantissa, keep the exact scalar FMA fallback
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

type TiledMma*[TAcc, TA, TB; MT, NT, KT: static int] = object
  ## A tile-shaped MMA schedule: (MT, NT, KT) = repetitions of the atom's cell.
  atom*: MmaAtom

proc tiledMma*[TAcc, TA, TB](
      _: typedesc[TAcc], _: typedesc[TA], _: typedesc[TB],
      MT, NT, KT: static int
    ): TiledMma[TAcc, TA, TB, MT, NT, KT] {.inline.} =
  const atom = TAcc.getMmaAtom(TA, TB)
  when MT mod atom.getM() == 0 and NT mod atom.getN() == 0 and KT mod atom.getK() == 0:
    result = TiledMma[TAcc, TA, TB, MT, NT, KT](atom: atom)
  else:
    {.error: "the tile dimensions are not multiples of the resolved atom's cell dimensions".}

# ═══════════════════════════════════════════════════════════════════════
#  Block-shaped MMA schedule: warp grid over a block tile
# ═══════════════════════════════════════════════════════════════════════

type BlockMma*[TAcc, TA, TB; BM, BN, BK, WM, WN, S: static int] = object
  ## A block-shaped MMA schedule: a WM x WN warp grid covering a (BM, BN)
  ## output tile over reduction tiles of BK, staged in S shared-memory slots.
  ##
  ## - each warp owns a (BM div WM, BN div WN) tile of output values
  ## - the atom k-step is the resolved atom's K dimension
  atom*: MmaAtom

proc blockMma*[TAcc, TA, TB](
      _: typedesc[TAcc], _: typedesc[TA], _: typedesc[TB],
      BM, BN, BK, WM, WN, S: static int
    ): BlockMma[TAcc, TA, TB, BM, BN, BK, WM, WN, S] {.inline.} =
  const atom = TAcc.getMmaAtom(TA, TB)
  when BM mod WM != 0 or BN mod WN != 0:
    {.error: "blockMma: block tile dimensions must divide evenly over the warp grid".}
  when WM <= 0 or WN <= 0 or S < 2:
    {.error: "blockMma: warp grid dimensions must be positive and S must be at least 2".}
  when (BM div WM) mod atom.getM() != 0 or (BN div WN) mod atom.getN() != 0:
    {.error: "blockMma: warp tile dimensions must be multiples of the atom cell".}
  when BK mod atom.getK() != 0:
    {.error: "blockMma: block K tile must be a multiple of the atom K".}
  result = BlockMma[TAcc, TA, TB, BM, BN, BK, WM, WN, S](atom: atom)

template warpTileM*(mma: static BlockMma): int =
  mma.BM div mma.WM

template warpTileN*(mma: static BlockMma): int =
  mma.BN div mma.WN

template warpGridLayout*(mma: static BlockMma): untyped =
  make_layout((Int[mma.WM](), Int[mma.WN]()), (Int[1](), Int[mma.WM]()))

template warpCoord*(mma: static BlockMma, thrID: int): (int, int) =
  let warpID = thrID div getLaneWidth()
  let wr = warpID mod mma.WM
  let wc = warpID div mma.WM
  (wr, wc)

template warpTileCoord*(mma: static BlockMma, m, n, thrID: int): (int, int) =
  let (wr, wc) = warpCoord(mma, thrID)
  (m * mma.WM + wr, n * mma.WN + wc)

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

template getMmaLayout*(mma: static BlockMma, op: static MmaOperand): untyped =
  const
    warpM = mma.BM div mma.WM
    warpN = mma.BN div mma.WN
    stepK = mma.atom.getK()
    vpt = mma.atom.valuesPerThread(op)
    cellOuter = (when op == opB: mma.atom.getN() else: mma.atom.getM())
    cellLast = (when op == opC: mma.atom.getN() else: mma.atom.getK())
    repOuter = (when op == opB: warpN else: warpM) div cellOuter
    repLast = (when op == opC: warpN else: stepK) div cellLast
  make_layout((vpt, (repOuter, repLast)))

template getMatmulThreadmap*(mma: static BlockMma, op: static MmaOperand): untyped =
  const
    atomMap = mma.atom.getLayout(op)
    warpM = mma.BM div mma.WM
    warpN = mma.BN div mma.WN
    cellOuter = (when op == opB: mma.atom.getN() else: mma.atom.getM())
    cellLast = (when op == opC: mma.atom.getN() else: mma.atom.getK())
    repOuter = (when op == opB: warpN else: warpM) div cellOuter
    repLast = (when op == opC: warpN else: mma.atom.getK()) div cellLast
    tileOuter = cellOuter * repOuter
    atomTileFlat = compose(make_layout((cellOuter, cellLast), (1, tileOuter)), atomMap)
  make_layout((atomTileFlat.shape, (repOuter, repLast)),
              (atomTileFlat.stride, (cellOuter, tileOuter * cellLast)))

template getThreadValueMap*(mma: static BlockMma, op: static MmaOperand): untyped =
  const
    warpM = mma.BM div mma.WM
    warpN = mma.BN div mma.WN
    stepK = mma.atom.getK()
    threadMap = mma.getMatmulThreadmap(op)
    tileShape = ((when op == opB: warpN else: warpM),
                 (when op == opC: warpN else: stepK))
  toThreadValueMap(compose(make_identity_layout(tileShape), threadMap),
                   tileShape)

# ═══════════════════════════════════════════════════════════════════════
#  Block tile class selection
# ═══════════════════════════════════════════════════════════════════════

type BlockTileClass* = enum
  btcCompact
  btcWide

proc selectBlockTileClass*(M, N, smCount: int): BlockTileClass =
  ## Choose a block tile class from the output grid's device coverage.
  ##
  ## Returns:
  ##   - `btcWide` when the 128x64 output grid covers at least half `smCount` blocks
  ##   - `btcCompact` otherwise, keeping 64x64 parallelism on small grids
  let wideBlocks = M.ceil_div(128) * N.ceil_div(64)
  if wideBlocks * 2 >= smCount:
    btcWide
  else:
    btcCompact
