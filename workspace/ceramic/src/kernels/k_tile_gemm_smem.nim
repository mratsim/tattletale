# Tattletale
# Copyright (c) 2026 Mamy André-Ratsimbazafy
# Licensed and distributed under either of
#   * MIT license (license terms in the root directory or at http://opensource.org/licenses/MIT).
#   * Apache v2 license (license terms in the root directory or at http://www.apache.org/licenses/LICENSE-2.0).
# at your option. This file may not be copied, modified, or distributed except according to those terms.

## Pipelined shared-memory tiled matmul with one squadron per (MT, NT) tile.
##
## - `gemm_smem` computes D = alpha·A·Bᵀ + beta·C over two shared-memory stages
## - `matmul_smem` gives D = A·B with alpha = 1 and beta = 0
## - ring stages live in word-backed `{.smem.}` storage viewed through
##   `stageView`, with `Tile.load` consumption over `aStage(slot, _, _)`

import workspace/crucible
import workspace/macroutils
import workspace/ceramic/src/int_tuples
import workspace/ceramic/src/layout_algebra
import workspace/ceramic/src/tensors
import workspace/ceramic/src/tile_algebra
import workspace/ceramic/src/kernels/k_layout_gemm
import workspace/ceramic/src/kernels/k_layout_fillwith_gpu
import workspace/ceramic/src/pipeline

proc gemm_smem*[TAcc, TA, TB, MT, NT, KT](
    mma: static TiledMma[TAcc, TA, TB, MT, NT, KT],
    D: distinct TensorView, alpha: float32,
    A, B: distinct TensorView, beta: float32, C: distinct TensorView) =
  ## D = alpha·A·Bᵀ + beta·C, staged in two shared-memory buffers.
  ##
  ## Args:
  ##   - mma: tile schedule, one squadron covers an (MT, NT) D tile over KT
  ##   - D: destination
  ##   - alpha, beta: epilogue scales with beta = 0 skipping the C read
  ##   - A, B, C: operand views of (M, K), (N, K) and (M, N)
  ##
  ## Precondition:
  ##   - block threads == getLaneWidth() == 32
  ##   - D.T float32 stores the fp32 accumulator
  ##   - D.T float16 and bfloat16 convert the fp32 accumulator round-to-nearest
  ##   - M, N and K outside the tensor bounds zero-fill the staged tiles
  const
    S = 2
    tvmA = mma.getThreadValueMap(opA)
    tvmB = mma.getThreadValueMap(opB)
    tvmC = mma.getThreadValueMap(opC)
    cLayout = mma.getMmaLayout(opC)
    aLayout = mma.getMmaLayout(opA)
    bLayout = mma.getMmaLayout(opB)
    BM = mma.MT
    BN = mma.NT
    BK = mma.KT
    aWordCount = stageWordCount(TA, S, BM, BK)
    bWordCount = stageWordCount(TB, S, BN, BK)

  var
    aWords {.smem.}: array[aWordCount, uint32]
    bWords {.smem.}: array[bWordCount, uint32]

  let
    aStage = stageView(TA, S, BM, BK, addr aWords[0])
    bStage = stageView(TB, S, BN, BK, addr bWords[0])
    thrID = getLocalThreadID()
    cGeom = D.tileWith((mma.MT, mma.NT))
    aGeom = A.tileWith((mma.MT, mma.KT))
    cGrid = cGeom.getTileGrid()
    (_, kTiles) = aGeom.getTileGrid()
    gridStride = getGridSize()

  if thrID < getLaneWidth():
    let cSize = cGrid.size()
    for tileID in countup(cGrid.getLocalTileID(), cSize - 1, gridStride):
      let (m, n) = idx2crd(cGrid, tileID)
      pipelined(slot, k in 0 ..< kTiles, stages = S):
        prologue:
          var rD: tile(TAcc, cLayout)
          rD.fillWith(zero(TAcc))
        fetch:
          aStage.copy(slot, A, (m, k))
          bStage.copy(slot, B, (n, k))
        loop:
          var rA: tile(TA, aLayout)
          var rB: tile(TB, bLayout)
          rA.load(aStage(slot, _, _), tvmA, thrID, (0, 0))
          rB.load(bStage(slot, _, _), tvmB, thrID, (0, 0))
          mma.atom.gemm_tile(rD, rA, rB, rD)
        epilogue:
          if alpha != 1.0'f32:
            for i in 0 ..< cLayout.size():
              rD[i] = alpha * rD[i]
          if beta != 0.0'f32:
            let rC = tile(C.T, cLayout).load(C, tvmC, thrID, (m, n))
            for i in 0 ..< cLayout.size():
              rD[i] += beta * to(rC[i], float32)
          when D.T is float32:
            D.store(rD, tvmC, thrID, (m, n))
          elif D.T is float16 or D.T is bfloat16:
            let rOut = rD.downcast(D.T)
            D.store(rOut, tvmC, thrID, (m, n))
          else:
            D.store(rD, tvmC, thrID, (m, n))

proc matmul_smem*[TAcc, TA, TB, MT, NT, KT](mma: static TiledMma[TAcc, TA, TB, MT, NT, KT], D, A, B: distinct TensorView) =
  ## D = A·B, same staging and launch mapping as `gemm_smem` with
  ## alpha = 1 and beta = 0.
  gemm_smem(mma, D, 1.0'f32, A, B, 0.0'f32, D)

proc gemm_smem*[TAcc, TA, TB, BM, BN, BK, WM, WN, S](
    mma: static BlockMma[TAcc, TA, TB, BM, BN, BK, WM, WN, S],
    D: distinct TensorView, alpha: float32,
    A, B: distinct TensorView, beta: float32, C: distinct TensorView) =
  ## D = alpha·A·Bᵀ + beta·C over a (BM, BN) block tile staged in S shared-memory slots.
  ##
  ## Args:
  ##   - mma: block schedule with a WM x WN warp grid, atom-k-step reduction and S stages
  ##   - D: destination
  ##   - alpha, beta: epilogue scales with beta = 0 skipping the C read
  ##   - A, B, C: operand views of (M, K), (N, K) and (M, N)
  ##
  ## Flow:
  ##   tileCrd → fetch → stage slot → warp partition → fragment load → mma → epilogue
  ##
  ## Precondition:
  ##   - block threads == WM * WN * getLaneWidth()
  ##   - D.T float32 stores the fp32 accumulator
  ##   - D.T float16 and bfloat16 convert the fp32 accumulator round-to-nearest
  ##   - M, N and K outside the tensor bounds zero-fill the staged tiles
  const
    stepK = mma.atom.getK()
    warpM = BM div WM
    warpN = BN div WN
    kSteps = BK div stepK
    useSwizzle = sizeof(TA) == 2 and sizeof(TB) == 2
    padA = if useSwizzle: 0 else: 16 div sizeof(TA)
    padB = if useSwizzle: 0 else: 16 div sizeof(TB)
    tvmA = mma.getThreadValueMap(opA)
    tvmB = mma.getThreadValueMap(opB)
    tvmC = mma.getThreadValueMap(opC)
    cLayout = mma.getMmaLayout(opC)
    aLayout = mma.getMmaLayout(opA)
    bLayout = mma.getMmaLayout(opB)
    aWordCount = stageWordCount(TA, S, BM, BK, padA)
    bWordCount = stageWordCount(TB, S, BN, BK, padB)

  var
    aWords {.smem.}: array[aWordCount, uint32]
    bWords {.smem.}: array[bWordCount, uint32]

  let
    aStage = stageView(TA, S, BM, BK, addr aWords[0], padA, swizzle = useSwizzle)
    bStage = stageView(TB, S, BN, BK, addr bWords[0], padB, swizzle = useSwizzle)
    thrID = getLocalThreadID()
    laneID = thrID mod getLaneWidth()
    (wr, wc) = warpCoord(mma, thrID)
    cGeom = D.tileWith((BM, BN))
    aGeom = A.tileWith((BM, BK))
    cGrid = cGeom.getTileGrid()
    (_, kTiles) = aGeom.getTileGrid()
    gridStride = getGridSize()

  let cSize = cGrid.size()
  for tileID in countup(cGrid.getLocalTileID(), cSize - 1, gridStride):
    let (m, n) = idx2crd(cGrid, tileID)
    # Narrow blocks retain the entry barrier.
    # Wider blocks skip it on single-tile launches.
    pipelinedGuarded(slot, k in 0 ..< kTiles, stages = S, entryGuard = (when BM <= 32: gridStride < cSize or cSize >= 0 else: gridStride < cSize)):
      prologue:
        var rD: tile(TAcc, cLayout)
        rD.fillWith(zero(TAcc))
      fetch:
        aStage.copy(slot, A, (m, k),
          (when WM * WN <= 8: WM * WN * getLaneWidth() else: 0))
        bStage.copy(slot, B, (n, k),
          (when WM * WN <= 8: WM * WN * getLaneWidth() else: 0))
      loop:
        let aSlot = aStage(slot, _, _)
        let bSlot = bStage(slot, _, _)
        when warpN == 8:
          var rA0, rA1: tile(TA, aLayout)
          var rB0, rB1: tile(TB, bLayout)
          rA0.loadLdsm(aSlot, mma, opA, laneID, (wr, 0))
          rB0.loadLdsm(bSlot, mma, opB, laneID, (wc, 0))
          staticFor kStep, 0, kSteps:
            when kStep + 1 < kSteps:
              when (kStep and 1) == 0:
                rA1.loadLdsm(aSlot, mma, opA, laneID, (wr, kStep + 1))
                rB1.loadLdsm(bSlot, mma, opB, laneID, (wc, kStep + 1))
              else:
                rA0.loadLdsm(aSlot, mma, opA, laneID, (wr, kStep + 1))
                rB0.loadLdsm(bSlot, mma, opB, laneID, (wc, kStep + 1))
            when (kStep and 1) == 0:
              mma.atom.gemm_tile(rD, rA0, rB0, rD)
            else:
              mma.atom.gemm_tile(rD, rA1, rB1, rD)
        else:
          var rA: tile(TA, aLayout)
          var rB: tile(TB, bLayout)
          staticFor kStep, 0, kSteps:
            rA.loadLdsm(aSlot, mma, opA, laneID, (wr, kStep))
            rB.loadLdsm(bSlot, mma, opB, laneID, (wc, kStep))
            mma.atom.gemm_tile(rD, rA, rB, rD)
      epilogue:
        if alpha != 1.0'f32:
          for i in 0 ..< cLayout.size():
            rD[i] = alpha * rD[i]
        let dTile = warpTileCoord(mma, m, n, thrID)
        if beta != 0.0'f32:
          let rC = tile(C.T, cLayout).load(C, tvmC, laneID, dTile)
          for i in 0 ..< cLayout.size():
            rD[i] += beta * to(rC[i], float32)
        when D.T is float32:
          D.store(rD, tvmC, laneID, dTile)
        elif D.T is float16 or D.T is bfloat16:
          when warpM mod 16 == 0:
            let dRowStride = D.stride[0]
            let dColStride = D.stride[1]
            let outFull = m * BM + BM <= D.shape[0] and n * BN + BN <= D.shape[1]
            let rowBase = m * BM + wr * warpM + laneID div 4
            let colBase = n * BN + wc * warpN + (laneID mod 4) * 2
            let baseOff = D.offset + rowBase * dRowStride + colBase * dColStride
            let aligned = (cast[uint64](addr D.data[baseOff]) and 3'u64) == 0'u64
            if outFull and dColStride == 1 and aligned:
              const
                mReps = warpM div 16
                pairs = mReps * (warpN div 4)
              for p in 0 ..< pairs:
                let i = 2 * p
                let atomPair = p div 2
                let repM = when mReps == 1: 0 else: atomPair mod mReps
                let repN = when mReps == 1: atomPair else: atomPair div mReps
                let row = rowBase + repM * 16 + (p mod 2) * 8
                let col = colBase + repN * 8
                let off = D.offset + row * dRowStride + col
                let packed = pack16Pair(D.T, rD[i], rD[i + 1])
                let pOut = cast[ptr uint32](addr D.data[off])
                pOut[] = packed
            else:
              let rOut = rD.downcast(D.T)
              D.store(rOut, tvmC, laneID, dTile)
          else:
            let rOut = rD.downcast(D.T)
            D.store(rOut, tvmC, laneID, dTile)
        else:
          D.store(rD, tvmC, laneID, dTile)

proc matmul_smem*[TAcc, TA, TB, BM, BN, BK, WM, WN, S](
    mma: static BlockMma[TAcc, TA, TB, BM, BN, BK, WM, WN, S],
    D, A, B: distinct TensorView) =
  ## D = A·B, same staging and launch mapping as the block `gemm_smem` with
  ## alpha = 1 and beta = 0.
  gemm_smem(mma, D, 1.0'f32, A, B, 0.0'f32, D)
