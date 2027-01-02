# Tattletale
# Copyright (c) 2026 Mamy André-Ratsimbazafy
# Licensed and distributed under either of
#   * MIT license (license terms in the root directory or at http://opensource.org/licenses/MIT).
#   * Apache v2 license (license terms in the root directory or at http://www.apache.org/licenses/LICENSE-2.0).
# at your option. This file may not be copied, modified, or distributed except according to those terms.

## Tiled matmul on the tile algebra, one warp per (MT, NT) tile over a CTA block tile (Mb, Nb).
##
## - `gemm` / `matmul`: public dispatch to `gemm_pipelined` (CUDA 16-bit) or `gemm_direct`
## - `gemm_direct` / `gemm_pipelined`: private global-loading and staged shared-memory implementations
## - a (Mw, Nw) warp grid owns the (Mb, Nb) block tile, warp-local loads use the lane index
## - `mma.buffering` is the ring depth in 2..4 for the staged path

import workspace/crucible
import workspace/ceramic/src/layout_algebra
import workspace/ceramic/src/tensors
import workspace/ceramic/src/tile_algebra
import workspace/ceramic/src/pipeline
import workspace/ceramic/src/kernels/k_layout_gemm
import workspace/ceramic/src/kernels/k_layout_fillwith_gpu

proc gemm_direct(mma: static TiledMma, D: distinct TensorView, alpha: float32, A, B: distinct TensorView, beta: float32, C: distinct TensorView) =
  ## D = alpha·A·B + beta·C over the global-loading tile loop.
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

proc stageTileSync[T, LDS, LGS](dst: SharedTensorView[T, LDS], src: TensorView[T, LGS], rowStart, colStart, threadIdx, numThreads: int) =
  ## Copy a padded tile from `src` at `(rowStart, colStart)` into `dst`.
  ## Out-of-bounds source reads zero-fill.
  let
    rows = dst.layout.shape[0]
    cols = dst.layout.shape[1]
  for i in countup(threadIdx, rows * cols - 1, numThreads):
    let
      r = i div cols
      c = i mod cols
      row = rowStart + r
      col = colStart + c
    if row < src.shape[0] and col < src.shape[1]:
      dst[r, c] = src[row, col]
    else:
      dst[r, c] = zero(T)

template gemmPipelinedCore(mma: static TiledMma, D: distinct TensorView,
                           alpha: float32, aSrc, bSrc: distinct TensorView,
                           beta: float32, C: distinct TensorView,
                           depth: static int, nMajor: static bool,
                           aBuf, bBuf: untyped) =
  ## Pipelined block stages fed by 16-byte chunk-aligned async loads.
  ## `aSrc` is K-contiguous. `bSrc` is K-contiguous when `nMajor` is false, otherwise transposed `(K, N)` K-contiguous.
  const
    Mb = mma.Mb
    Nb = mma.Nb
    Kb = mma.Kb
    tvmA = mma.getThreadValueMap(opA)
    tvmB = mma.getThreadValueMap(opB)
    tvmC = mma.getThreadValueMap(opC)
    aLayout = mma.getMmaLayout(opA)
    bLayout = mma.getMmaLayout(opB)
    cLayout = mma.getMmaLayout(opC)
    chunkElems = 16 div sizeof(mma.TA)
    stageKbF2 = Kb > 0 and ((Kb and (Kb - 1)) == 0) and (Kb mod chunkElems == 0)
    kSwizzle = if Kb > chunkElems: Kb + chunkElems else: Kb
    nSwizzle = if Nb > chunkElems: Nb + chunkElems else: Nb
    aStageLayout =
      when stageKbF2 and Mb > 0 and ((Mb and (Mb - 1)) == 0):
        make_layout((Mb, Kb), (F2[kSwizzle](), F2[1]()))
      else:
        make_layout((Mb, Kb), LayoutRight)
    bStageLayout =
      when nMajor:
        when stageKbF2 and Nb > 0 and ((Nb and (Nb - 1)) == 0) and (Nb mod chunkElems == 0):
          make_layout((Kb, Nb), (F2[nSwizzle](), F2[1]()))
        else:
          make_layout((Kb, Nb), LayoutRight)
      else:
        when stageKbF2 and Nb > 0 and ((Nb and (Nb - 1)) == 0):
          make_layout((Nb, Kb), (F2[kSwizzle](), F2[1]()))
        else:
          make_layout((Nb, Kb), LayoutRight)

  let cGeom = D.tileWith((Mb, Nb))
  let aGeom = aSrc.tileWith((Mb, Kb))
  let cGrid = cGeom.getTileGrid()
  let (_, kTiles) = aGeom.getTileGrid()
  let thrID = getLocalThreadID()
  let lane = thrID mod getLaneWidth()
  let ctaThreads = getLaneWidth() * mma.Mw * mma.Nw
  let (wr, wc) = mma.getWarpCoord(thrID)

  if thrID < ctaThreads:
    let
      cSize = cGrid.size()
      gridStride = getGridSize()
    for tileID in countup(cGrid.getLocalTileID(), cSize - 1, gridStride):
      let (m, n) = idx2crd(cGrid, tileID)
      let (wM, wN) = (m * mma.Mw + wr, n * mma.Nw + wc)
      pipelined(slot, k in 0 ..< kTiles, stages = depth):
        prologue:
          var rD: tile(float32, cLayout)
          rD.fillWith(zero(float32))
        fetch:
          let aStage = make_view_smem(addr aBuf[0], aStageLayout, slot * Mb * Kb)
          let bStage = make_view_smem(addr bBuf[0], bStageLayout, slot * Nb * Kb)
          loadAsync(aStage, aSrc, (m, k), thrID, ctaThreads)
          when nMajor:
            loadAsync(bStage, bSrc, (k, n), thrID, ctaThreads)
          else:
            loadAsync(bStage, bSrc, (n, k), thrID, ctaThreads)
        loop:
          let aStage = make_view_smem(addr aBuf[0], aStageLayout, slot * Mb * Kb)
          let bStage = make_view_smem(addr bBuf[0], bStageLayout, slot * Nb * Kb)
          var rA: tile(aSrc.T, aLayout)
          var rB: tile(bSrc.T, bLayout)
          rA.load(aStage, tvmA, lane, (wr, 0))
          when nMajor:
            rB.load(bStage.transpose(0, 1), tvmB, lane, (wc, 0))
          else:
            rB.load(bStage, tvmB, lane, (wc, 0))
          mma.atom.gemm_tile(rD, rA, rB, rD)
        epilogue:
          if alpha != 1.0'f32:
            for i in 0 ..< cLayout.size():
              rD[i] = alpha * rD[i]
          if beta != 0.0'f32:
            let rC = tile(C.T, cLayout).load(C, tvmC, lane, (wM, wN))
            for i in 0 ..< cLayout.size():
              rD[i] += beta * to(rC[i], float32)
          when D.T is float32:
            D.store(rD, tvmC, lane, (wM, wN))
          elif D.T is float16 or D.T is bfloat16:
            when crucibleCompileTarget == ctCuda:
              static:
                if mma.atom.getM() != 16 or mma.atom.getN() != 8:
                  raiseAssert "gemm_pipelined: packed 16-bit epilogue requires an m16n8 atom"
              let
                dRowStride = D.stride[0]
                dColStride = D.stride[1]
                warpInBounds = (wM * mma.MT + mma.MT <= D.shape[0]) and
                               (wN * mma.NT + mma.NT <= D.shape[1])
                rowBase = wM * mma.MT + lane div 4
                colBase = wN * mma.NT + (lane mod 4) * 2
                baseOff = D.offset + rowBase * dRowStride + colBase * dColStride
                aligned = (cast[uint64](addr D.data[baseOff]) and 3'u64) == 0'u64
              if warpInBounds and dColStride === 1 and aligned:
                const
                  mReps = mma.MT div 16
                  pairs = mReps * (mma.NT div 4)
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
                D.store(rOut, tvmC, lane, (wM, wN))
            else:
              let rOut = rD.downcast(D.T)
              D.store(rOut, tvmC, lane, (wM, wN))

template gemmPipelinedSync(mma: static TiledMma, D: distinct TensorView,
                           alpha: float32, A, B: distinct TensorView,
                           beta: float32, C: distinct TensorView,
                           depth: static int,
                           aBuf, bBuf: untyped) =
  ## Pipelined block stages fed by synchronous padded tile staging.
  const
    Mb = mma.Mb
    Nb = mma.Nb
    Kb = mma.Kb
    tvmA = mma.getThreadValueMap(opA)
    tvmB = mma.getThreadValueMap(opB)
    tvmC = mma.getThreadValueMap(opC)
    aLayout = mma.getMmaLayout(opA)
    bLayout = mma.getMmaLayout(opB)
    cLayout = mma.getMmaLayout(opC)
    chunkElems = 16 div sizeof(mma.TA)
    stageKbF2 = Kb > 0 and ((Kb and (Kb - 1)) == 0) and (Kb mod chunkElems == 0)
    kSwizzle = if Kb > chunkElems: Kb + chunkElems else: Kb
    aStageLayout =
      when stageKbF2 and Mb > 0 and ((Mb and (Mb - 1)) == 0):
        make_layout((Mb, Kb), (F2[kSwizzle](), F2[1]()))
      else:
        make_layout((Mb, Kb), LayoutRight)
    bStageLayout =
      when stageKbF2 and Nb > 0 and ((Nb and (Nb - 1)) == 0):
        make_layout((Nb, Kb), (F2[kSwizzle](), F2[1]()))
      else:
        make_layout((Nb, Kb), LayoutRight)

  let cGeom = D.tileWith((Mb, Nb))
  let aGeom = A.tileWith((Mb, Kb))
  let cGrid = cGeom.getTileGrid()
  let (_, kTiles) = aGeom.getTileGrid()
  let thrID = getLocalThreadID()
  let lane = thrID mod getLaneWidth()
  let ctaThreads = getLaneWidth() * mma.Mw * mma.Nw
  let (wr, wc) = mma.getWarpCoord(thrID)

  if thrID < ctaThreads:
    let
      cSize = cGrid.size()
      gridStride = getGridSize()
    for tileID in countup(cGrid.getLocalTileID(), cSize - 1, gridStride):
      let (m, n) = idx2crd(cGrid, tileID)
      let (wM, wN) = (m * mma.Mw + wr, n * mma.Nw + wc)
      pipelined(slot, k in 0 ..< kTiles, stages = depth):
        prologue:
          var rD: tile(float32, cLayout)
          rD.fillWith(zero(float32))
        fetch:
          let aStage = make_view_smem(addr aBuf[0], aStageLayout, slot * Mb * Kb)
          let bStage = make_view_smem(addr bBuf[0], bStageLayout, slot * Nb * Kb)
          stageTileSync(aStage, A, m * Mb, k * Kb, thrID, ctaThreads)
          stageTileSync(bStage, B, n * Nb, k * Kb, thrID, ctaThreads)
        loop:
          let aStage = make_view_smem(addr aBuf[0], aStageLayout, slot * Mb * Kb)
          let bStage = make_view_smem(addr bBuf[0], bStageLayout, slot * Nb * Kb)
          var rA: tile(A.T, aLayout)
          var rB: tile(B.T, bLayout)
          rA.load(aStage, tvmA, lane, (wr, 0))
          rB.load(bStage, tvmB, lane, (wc, 0))
          mma.atom.gemm_tile(rD, rA, rB, rD)
        epilogue:
          if alpha != 1.0'f32:
            for i in 0 ..< cLayout.size():
              rD[i] = alpha * rD[i]
          if beta != 0.0'f32:
            let rC = tile(C.T, cLayout).load(C, tvmC, lane, (wM, wN))
            for i in 0 ..< cLayout.size():
              rD[i] += beta * to(rC[i], float32)
          when D.T is float32:
            D.store(rD, tvmC, lane, (wM, wN))
          elif D.T is float16 or D.T is bfloat16:
            when crucibleCompileTarget == ctCuda:
              static:
                if mma.atom.getM() != 16 or mma.atom.getN() != 8:
                  raiseAssert "gemm_pipelined: packed 16-bit epilogue requires an m16n8 atom"
              let
                dRowStride = D.stride[0]
                dColStride = D.stride[1]
                warpInBounds = (wM * mma.MT + mma.MT <= D.shape[0]) and
                               (wN * mma.NT + mma.NT <= D.shape[1])
                rowBase = wM * mma.MT + lane div 4
                colBase = wN * mma.NT + (lane mod 4) * 2
                baseOff = D.offset + rowBase * dRowStride + colBase * dColStride
                aligned = (cast[uint64](addr D.data[baseOff]) and 3'u64) == 0'u64
              if warpInBounds and dColStride === 1 and aligned:
                const
                  mReps = mma.MT div 16
                  pairs = mReps * (mma.NT div 4)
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
                D.store(rOut, tvmC, lane, (wM, wN))
            else:
              let rOut = rD.downcast(D.T)
              D.store(rOut, tvmC, lane, (wM, wN))

proc gemm_pipelined(mma: static TiledMma, D: distinct TensorView,
                     alpha: float32, A, B: distinct TensorView,
                     beta: float32, C: distinct TensorView) =
  ## D = alpha·A·B + beta·C over ring-buffered shared block stages.
  ##
  ## Args:
  ##   - mma: the tile schedule, each warp covers one (MT, NT) D tile in the CTA block tile (Mb, Nb), buffering is the ring depth in 2..4
  ##   - D, C: destination and addend views with fp32, f16 or bf16 elements
  ##   - A, B: matching 16-bit bf16 or f16 operands
  ##
  ## Precondition:
  ## - runtime-strided A and B sources with unit last stride have 16-byte chunk-aligned dimensions, strides, offsets, and base pointers
  ## - power-of-two (Mb, Nb, Kb) stages use F2 swizzled storage, other shapes use LayoutRight
  ## - beta = 0 skips the C read, D may hold uninitialized memory
  static:
    if mma.Kw != 1:
      raiseAssert "gemm_pipelined: K-warp splitting is unsupported, Kw must be 1"
    if not (mma.TAcc is float32):
      raiseAssert "gemm_pipelined: fp32 accumulation is required"
    if not (mma.TA is float16 or mma.TA is bfloat16) or not (mma.TA is mma.TB):
      raiseAssert "gemm_pipelined: matching 16-bit bf16 or f16 A and B operands are required"
    if not (D.T is float32 or D.T is float16 or D.T is bfloat16):
      raiseAssert "gemm_pipelined: D must be fp32, f16 or bf16"
    if not (C.T is float32 or C.T is float16 or C.T is bfloat16):
      raiseAssert "gemm_pipelined: C must be fp32, f16 or bf16"
    if not (A.T is mma.TA) or not (B.T is mma.TB):
      raiseAssert "gemm_pipelined: A and B element types must match the mma operands"

  const
    chunkElems = 16 div sizeof(mma.TA)
    Mb = mma.Mb
    Nb = mma.Nb
    Kb = mma.Kb

  var aBuf {.smem, align(16).}: array[mma.buffering * Mb * Kb, A.T]
  var bBuf {.smem, align(16).}: array[mma.buffering * Nb * Kb, B.T]

  when typeof(A.stride[1]) is Int or typeof(B.stride[1]) is Int:
    gemmPipelinedSync(mma, D, alpha, A, B, beta, C, mma.buffering, aBuf, bBuf)
  else:
    let aFast = A.stride[1] === 1 and
      (A.shape[1] mod chunkElems) === 0 and
      (A.stride[0] mod chunkElems) === 0 and
      A.offset mod chunkElems == 0 and
      (cast[uint64](addr A.data[0]) and 15'u64) == 0'u64
    let bKFast = B.stride[1] === 1 and
      (B.shape[1] mod chunkElems) === 0 and
      (B.stride[0] mod chunkElems) === 0 and
      B.offset mod chunkElems == 0 and
      (cast[uint64](addr B.data[0]) and 15'u64) == 0'u64
    let bNFast = B.stride[0] === 1 and
      (B.shape[0] mod chunkElems) === 0 and
      (B.stride[1] mod chunkElems) === 0 and
      B.offset mod chunkElems == 0 and
      (cast[uint64](addr B.data[0]) and 15'u64) == 0'u64
    if aFast and bKFast:
      let
        aSrc = make_view(A, (A.shape[0], A.shape[1]), (A.stride[0], 1))
        bSrc = make_view(B, (B.shape[0], B.shape[1]), (B.stride[0], 1))
      gemmPipelinedCore(mma, D, alpha, aSrc, bSrc, beta, C, mma.buffering, false, aBuf, bBuf)
    elif aFast and bNFast:
      let
        aSrc = make_view(A, (A.shape[0], A.shape[1]), (A.stride[0], 1))
        bSrc = make_view(B, (B.shape[1], B.shape[0]), (B.stride[1], 1))
      gemmPipelinedCore(mma, D, alpha, aSrc, bSrc, beta, C, mma.buffering, true, aBuf, bBuf)
    else:
      gemmPipelinedSync(mma, D, alpha, A, B, beta, C, mma.buffering, aBuf, bBuf)

# ═══════════════════════════════════════════════════════════════════════
#  Public API
# ═══════════════════════════════════════════════════════════════════════

proc gemm*(mma: static TiledMma, D: distinct TensorView, alpha: float32, A, B: distinct TensorView, beta: float32, C: distinct TensorView) =
  ## D = alpha·A·B + beta·C.
  ##
  ## - CUDA calls with matching 16-bit operands and supported destination and addend types route to `gemm_pipelined`.
  ## - Other backends, operand types, and output types use `gemm_direct`.
  when ccGetBackend() == ctCuda and
       (A.T is float16 or A.T is bfloat16) and
       A.T is B.T and
       A.T is mma.TA and B.T is mma.TB and
       (D.T is float32 or D.T is float16 or D.T is bfloat16) and
       (C.T is float32 or C.T is float16 or C.T is bfloat16):
    gemm_pipelined(mma, D, alpha, A, B, beta, C)
  else:
    gemm_direct(mma, D, alpha, A, B, beta, C)

proc matmul*(mma: static TiledMma, D, A, B: distinct TensorView) =
  ## D = A·B.
  gemm(mma, D, 1.0'f32, A, B, 0.0'f32, D)
