## Bench-only single-stage GEMM control.
##
## Runs `gemm_smem` with one staged slot and a serial per-k-tile schedule:
## fetch -> commit_group -> wait_group(0) -> barrier -> Tile.load + MMA -> barrier.
## The production `pipelined` schedule rejects stages < 2, so this stays in the bench
## directory and leaves production kernel or pipeline surface unchanged.

import workspace/crucible
import workspace/ceramic/src/int_tuples
import workspace/ceramic/src/layout_algebra
import workspace/ceramic/src/tensors
import workspace/ceramic/src/tile_algebra
import workspace/ceramic/src/kernels/k_layout_gemm
import workspace/ceramic/src/kernels/k_layout_fillwith_gpu
import workspace/ceramic/src/hardware/h_copy_dispatch
import workspace/ceramic/src/pipeline

proc gemm_smem_s1*[TAcc, TA, TB, MT, NT, KT](
    mma: static TiledMma[TAcc, TA, TB, MT, NT, KT],
    D: distinct TensorView, alpha: float32,
    A, B: distinct TensorView, beta: float32, C: distinct TensorView) =
  ## One-stage serial control for `gemm_smem`:
  ## each k-tile is fetched, waited on, then consumed before the next fetch.
  const
    S = 1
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
      var rD: tile(TAcc, cLayout)
      rD.fillWith(zero(TAcc))
      for k in 0 ..< kTiles:
        aStage.copy(0, A, (m, k))
        bStage.copy(0, B, (n, k))
        commit_group(uint32)
        wait_group(uint32, 0)
        threadgroup_barrier()
        var rA: tile(TA, aLayout)
        var rB: tile(TB, bLayout)
        rA.load(aStage(0, _, _), tvmA, thrID, (0, 0))
        rB.load(bStage(0, _, _), tvmB, thrID, (0, 0))
        mma.atom.gemm_tile(rD, rA, rB, rD)
        threadgroup_barrier()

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

proc matmul_smem_s1*[TAcc, TA, TB, MT, NT, KT](mma: static TiledMma[TAcc, TA, TB, MT, NT, KT], D, A, B: distinct TensorView) =
  ## D = A·B with the one-stage serial schedule and alpha = 1, beta = 0.
  gemm_smem_s1(mma, D, 1.0'f32, A, B, 0.0'f32, D)
