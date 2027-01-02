## Multi-warp CTA gemm geometry
##
## Test that staged CTA block tiles are covered by a 2-warp and a 4-warp grid
## and that each warp writes its (MT, NT) output tile against the host reference.
## Production gemm/matmul lowering is exercised through the call-site checks.
##
## Run:
##   nim c -r --hints:off --warnings:off \
##     --outdir:build/tests/hardware --nimcache:nimcache/tests/hardware \
##     workspace/ceramic/tests/hardware/nvidia_gemm_multi_warp.nim

import workspace/crucible
import workspace/ceramic/src/int_tuples
import workspace/ceramic/src/layout_algebra
import workspace/ceramic/src/tensors
import workspace/ceramic/src/tile_algebra
import workspace/ceramic/src/kernels/k_tile_gemm
import workspace/ceramic/src/kernels/k_layout_fillwith_gpu

const gemmCallSiteKernels = cuda:

  proc gemmCallSites(outp: ptr UncheckedArray[float32], a, b: ptr UncheckedArray[bfloat16], M, N, K: int32) {.global.} =
    const mma1 = tiledMma(float32, bfloat16, bfloat16, 16, 8, 16)
    const mma2 = tiledMma(float32, bfloat16, bfloat16, 16, 8, 16, 2, 1, 1)
    const mma4 = tiledMma(float32, bfloat16, bfloat16, 16, 8, 16, 2, 2, 1)
    let d = make_view(addr outp[0], make_layout((int(M), int(N)), (int(N), 1)))
    let av = make_view(addr a[0], make_layout((int(M), int(K)), (int(K), 1)))
    let bv = make_view(addr b[0], make_layout((int(N), int(K)), (int(K), 1)))
    matmul(mma1, d, av, bv)
    matmul(mma2, d, av, bv)
    gemm(mma4, d, 1.0'f32, av, bv, 0.0'f32, d)

const warpGemmKernels = cuda:

  proc warpGemm2x1(outp: ptr UncheckedArray[float32], srcA, srcB: ptr UncheckedArray[bfloat16], M, N, K, numThreads: int32) {.global.} =
    const mma = tiledMma(float32, bfloat16, bfloat16, 16, 8, 16, 2, 1, 1)
    const tvmC = mma.getThreadValueMap(opC)
    const cLayout = mma.getMmaLayout(opC)
    var sA {.smem, align(16).}: tile(bfloat16, make_layout((32, 16), LayoutRight))
    var sB {.smem, align(16).}: tile(bfloat16, make_layout((8, 16), LayoutRight))
    let A = make_view(addr srcA[0], make_layout((int(M), int(K)), (int(K), 1)))
    let B = make_view(addr srcB[0], make_layout((int(N), int(K)), (int(K), 1)))
    let D = make_view(addr outp[0], make_layout((int(M), int(N)), (int(N), 1)))
    let thr = getLocalThreadID()
    let lane = thr mod 32
    let (wr, wc) = mma.getWarpCoord(thr)
    let thrCrd = idx2crd(tvmC.getThreadPartitioning(), lane)
    let regCrd = tvmC.layout.slice(((thrCrd, _), _))
    let crdBase = tvmC.layout.crd2idx(((thrCrd, _), _))
    let cGrid = D.tileWith((mma.Mb, mma.Nb)).getTileGrid()
    let (_, kTiles) = A.tileWith((mma.Mb, mma.Kb)).getTileGrid()
    if thr < 32 * mma.Mw * mma.Nw:
      let gridStride = getGridSize()
      for tileID in countup(cGrid.getLocalTileID(), cGrid.size() - 1, gridStride):
        let (m, n) = idx2crd(cGrid, tileID)
        let (wM, wN) = mma.getWarpTileCoord(m, n, thr)
        var rD: tile(float32, cLayout)
        rD.fillWith(zero(float32))
        for k in 0 ..< kTiles:
          loadAsync(sA(_, _), A, (m, k), thr, int(numThreads))
          loadAsync(sB(_, _), B, (n, k), thr, int(numThreads))
          loadAsyncCommit()
          loadAsyncWait(0)
          syncthreads()
          forEach idx, var dv in rD:
            let (mOff, nOff) = crdBase + regCrd.crd2idx(idx)
            let aRow = wr * 16 + mOff
            let bRow = wc * 8 + nOff
            for kk in 0 ..< 16:
              dv += toBf32(sA.data[aRow * 16 + kk]) * toBf32(sB.data[bRow * 16 + kk])
          syncthreads()
        D.store(rD, tvmC, lane, (wM, wN))

  proc warpGemm2x2(outp: ptr UncheckedArray[float32], srcA, srcB: ptr UncheckedArray[bfloat16], M, N, K, numThreads: int32) {.global.} =
    const mma = tiledMma(float32, bfloat16, bfloat16, 16, 8, 16, 2, 2, 1)
    const tvmC = mma.getThreadValueMap(opC)
    const cLayout = mma.getMmaLayout(opC)
    var sA {.smem, align(16).}: tile(bfloat16, make_layout((32, 16), LayoutRight))
    var sB {.smem, align(16).}: tile(bfloat16, make_layout((16, 16), LayoutRight))
    let A = make_view(addr srcA[0], make_layout((int(M), int(K)), (int(K), 1)))
    let B = make_view(addr srcB[0], make_layout((int(N), int(K)), (int(K), 1)))
    let D = make_view(addr outp[0], make_layout((int(M), int(N)), (int(N), 1)))
    let thr = getLocalThreadID()
    let lane = thr mod 32
    let (wr, wc) = mma.getWarpCoord(thr)
    let thrCrd = idx2crd(tvmC.getThreadPartitioning(), lane)
    let regCrd = tvmC.layout.slice(((thrCrd, _), _))
    let crdBase = tvmC.layout.crd2idx(((thrCrd, _), _))
    let cGrid = D.tileWith((mma.Mb, mma.Nb)).getTileGrid()
    let (_, kTiles) = A.tileWith((mma.Mb, mma.Kb)).getTileGrid()
    if thr < 32 * mma.Mw * mma.Nw:
      let gridStride = getGridSize()
      for tileID in countup(cGrid.getLocalTileID(), cGrid.size() - 1, gridStride):
        let (m, n) = idx2crd(cGrid, tileID)
        let (wM, wN) = mma.getWarpTileCoord(m, n, thr)
        var rD: tile(float32, cLayout)
        rD.fillWith(zero(float32))
        for k in 0 ..< kTiles:
          loadAsync(sA(_, _), A, (m, k), thr, int(numThreads))
          loadAsync(sB(_, _), B, (n, k), thr, int(numThreads))
          loadAsyncCommit()
          loadAsyncWait(0)
          syncthreads()
          forEach idx, var dv in rD:
            let (mOff, nOff) = crdBase + regCrd.crd2idx(idx)
            let aRow = wr * 16 + mOff
            let bRow = wc * 8 + nOff
            for kk in 0 ..< 16:
              dv += toBf32(sA.data[aRow * 16 + kk]) * toBf32(sB.data[bRow * 16 + kk])
          syncthreads()
        D.store(rD, tvmC, lane, (wM, wN))

proc checkWarpGemm(engine: CudaEngine, kernel: string, ctaThreads: int, grid: (int, int), M, N, K: int) =
  var aHost: array[64 * 32, bfloat16]
  var bHost: array[48 * 32, bfloat16]
  for m in 0 ..< M:
    for k in 0 ..< K:
      aHost[m * K + k] = toBf16(float32(((m * 3 + k * 5) mod 7) - 3))
  for n in 0 ..< N:
    for k in 0 ..< K:
      bHost[n * K + k] = toBf16(float32(((n * 2 + k * 3) mod 5) - 2))
  var want: array[64 * 48, float32]
  for m in 0 ..< M:
    for n in 0 ..< N:
      var acc = 0.0'f32
      for k in 0 ..< K:
        acc += toBf32(aHost[m * K + k]) * toBf32(bHost[n * K + k])
      want[m * N + n] = acc
  let aDev = engine.allocDevice(bfloat16, M * K)
  let bDev = engine.allocDevice(bfloat16, N * K)
  let dDev = engine.allocDevice(float32, M * N)
  engine.copyToDeviceFromHost(aDev, aHost.toOpenArray(0, M * K - 1))
  engine.copyToDeviceFromHost(bDev, bHost.toOpenArray(0, N * K - 1))
  engine.launchKernel<<(grid: grid, blk: (ctaThreads, 1))>>(
    kernel, dDev, (aDev, bDev, int32(M), int32(N), int32(K), int32(ctaThreads)))
  var got: array[64 * 48, float32]
  engine.copyToHostFromDevice(got.toOpenArray(0, M * N - 1), dDev)
  for i in 0 ..< M * N:
    doAssert got[i] == want[i],
      kernel & " mismatch at flat " & $i & ": got " & $got[i] & " want " & $want[i]

proc runTests() =
  var engine = newEngine(runCuda)
  engine.ingest(warpGemmKernels)
  # 2-warp CTA, grid-stride over all block tiles, two K block tiles
  engine.checkWarpGemm("warpGemm2x1", 64, (1, 1), 64, 24, 32)
  # 4-warp CTA, full block grid, two K block tiles
  engine.checkWarpGemm("warpGemm2x2", 128, (2, 3), 64, 48, 32)
  # 4-warp CTA, ragged M, N and K with zero-filled edges
  engine.checkWarpGemm("warpGemm2x2", 128, (2, 2), 50, 20, 24)

when isMainModule:
  runTests()
