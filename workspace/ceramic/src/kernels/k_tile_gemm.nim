# Tattletale
# Copyright (c) 2026 Mamy André-Ratsimbazafy
# Licensed and distributed under either of
#   * MIT license (license terms in the root directory or at http://opensource.org/licenses/MIT).
#   * Apache v2 license (license terms in the root directory or at http://www.apache.org/licenses/LICENSE-2.0).
# at your option. This file may not be copied, modified, or distributed except according to those terms.

## Tiled matmul on the tile algebra, one warp per (MT, NT) tile over a CTA block tile (Mb, Nb).
##
## - `matmul`: D = A·B
## - `gemm`: D = alpha·A·B + beta·C, beta = 0 skips the C read
## - a (Mw, Nw) warp grid owns the (Mb, Nb) block tile, warp-local loads use the lane index
## - per-lane operand register tiles load through the atom's thread->value map
## - ragged edge tiles go through paddedLoad / guardedStore, interior tiles take the unchecked flat path

import workspace/ceramic/src/tile_algebra
import workspace/ceramic/src/kernels/k_layout_gemm
import workspace/ceramic/src/kernels/k_layout_fillwith_gpu

# ═══════════════════════════════════════════════════════════════
#  Tile-level matmul
# ═══════════════════════════════════════════════════════════════

proc gemm*(mma: static TiledMma, D: distinct TensorView, alpha: float32, A, B: distinct TensorView, beta: float32, C: distinct TensorView) =
  ## D = alpha·A·B + beta·C.
  ##
  ## Args:
  ##   - mma: the tile schedule, each warp covers one (MT, NT) D tile in the CTA block tile (Mb, Nb)
  ##   - D: destination, receives alpha·A·B + beta·C
  ##   - A, B, C: operand tensor views
  ##   - beta = 0 skips the C read, D may hold uninitialized memory
  const tvmA = mma.getThreadValueMap(opA)
  const tvmB = mma.getThreadValueMap(opB)
  const tvmC = mma.getThreadValueMap(opC)
  const cLayout = mma.getMmaLayout(opC)

  let cGeom = D.tileWith((mma.Mb, mma.Nb))
  let aGeom = A.tileWith((mma.Mb, mma.Kb))

  let cGrid = cGeom.getTileGrid()
  let (_, kTiles) = aGeom.getTileGrid()
  let thrID = getLocalThreadID()
  let laneID = thrID mod getLaneWidth()
  let ctaThreads = getLaneWidth() * mma.Mw * mma.Nw

  if thrID < ctaThreads:
    let
      cSize = cGrid.size()
      gridStride = getGridSize()
    for tileID in countup(cGrid.getLocalTileID(), cSize - 1, gridStride):
      let (m, n) = idx2crd(cGrid, tileID)
      let (wM, wN) = mma.getWarpTileCoord(m, n, thrID)
      var rD: tile(D.T, cLayout)
      var rA: tile(A.T, mma.getMmaLayout(opA))
      var rB: tile(B.T, mma.getMmaLayout(opB))
      rD.fillWith(zero(D.T))
      for k in 0 ..< kTiles:
        rA.load(A, tvmA, laneID, (wM, k))
        rB.load(B, tvmB, laneID, (wN, k))
        mma.atom.gemm_tile(rD, rA, rB, rD)

      if alpha != 1.0'f32:
        for i in 0 ..< cLayout.size():
          rD[i] = alpha * rD[i]

      if beta != 0.0'f32:
        let rC = tile(C.T, cLayout).load(C, tvmC, laneID, (wM, wN))
        for i in 0 ..< cLayout.size():
          rD[i] += beta * rC[i]
      D.store(rD, tvmC, laneID, (wM, wN))

proc matmul*(mma: static TiledMma, D, A, B: distinct TensorView) =
  ## D = A·B, same tile grid and launch mapping as gemm.
  gemm(mma, D, 1.0'f32, A, B, 0.0'f32, D)
