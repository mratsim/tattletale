## Pipelined shared-memory GEMM correctness
##
## Test that gemm_smem and matmul_smem match the host reference over bf16 and f16 inputs.
##
## Run:
##   nim c -r --outdir:build/tests workspace/ceramic/tests/kernels/k_gemm/t_kernel_gemm_smem.nim

import std/[random, times]
import workspace/crucible
import workspace/ceramic/tests/ceramic_testutils
import workspace/ceramic/tests/kernels/k_gemm/kernel_gemm_template
import workspace/ceramic/src/kernels/k_tile_gemm_smem
import workspace/ceramic/src/kernels/k_layout_fillwith_cpu

const GemmSmemHighlights = [
  (alpha: 1.0'f32, A: ((32, 16), (16, 1)), B: ((32, 16), (16, 1)), beta: 0.0'f32, C: ((32, 32), (32, 1))),
  (alpha: 2.0'f32, A: ((32, 32), (32, 1)), B: ((32, 32), (32, 1)), beta: 1.0'f32, C: ((32, 32), (32, 1))),
  (alpha: 1.0'f32, A: ((32, 32), (1, 32)), B: ((32, 32), (1, 32)), beta: 1.0'f32, C: ((32, 32), (1, 32))),
  # ragged dims and k-tail
  (alpha: 1.0'f32, A: ((17, 23), (23, 1)), B: ((19, 23), (1, 19)), beta: 1.0'f32, C: ((17, 19), (19, 1))),
  (alpha: 2.0'f32, A: ((65, 62), (62, 1)), B: ((63, 62), (63, 1)), beta: 2.0'f32, C: ((65, 63), (63, 1))),
  # multi-tile grid-stride
  (alpha: 2.0'f32, A: ((70, 100), (100, 1)), B: ((50, 100), (1, 50)), beta: 1.0'f32, C: ((70, 50), (50, 1))),
  (alpha: 1.0'f32, A: ((128, 64), (64, 1)), B: ((128, 64), (1, 128)), beta: 0.0'f32, C: ((128, 128), (128, 1))),
  # sub-tile and alpha/beta edge
  (alpha: 1.0'f32, A: ((8, 8), (8, 1)), B: ((8, 8), (8, 1)), beta: 0.0'f32, C: ((8, 8), (8, 1))),
  (alpha: 0.5'f32, A: ((48, 40), (40, 1)), B: ((24, 40), (1, 24)), beta: 2.0'f32, C: ((48, 24), (24, 1))),
  (alpha: 1.0'f32, A: ((2, 16), (16, 1)), B: ((130, 16), (1, 130)), beta: 1.0'f32, C: ((2, 130), (130, 1)))]

const GemmSmemShortK = [
  (alpha: 1.0'f32, A: ((32, 16), (16, 1)), B: ((32, 16), (16, 1)), beta: 0.0'f32, C: ((32, 32), (32, 1))),
  (alpha: 2.0'f32, A: ((48, 32), (32, 1)), B: ((24, 32), (32, 1)), beta: 1.0'f32, C: ((48, 24), (24, 1))),
  (alpha: 1.0'f32, A: ((32, 48), (48, 1)), B: ((40, 48), (1, 40)), beta: 1.0'f32, C: ((32, 40), (40, 1))),
  (alpha: 1.0'f32, A: ((32, 80), (80, 1)), B: ((64, 80), (1, 64)), beta: 1.0'f32, C: ((32, 64), (64, 1)))]

const GemmSmemOffset = [
  (alpha: 1.0'f32, A: ((32, 16), (-16, 1)), B: ((32, 16), (16, 1)), beta: 0.0'f32, C: ((32, 32), (32, 1))),
  (alpha: 2.0'f32, A: ((64, 32), (-32, 1)), B: ((48, 32), (1, 48)), beta: 1.0'f32, C: ((64, 48), (48, 1)))]

proc checkGemmSmem[E: HwEngine, TAcc, TIn](
    rng: var Rand, engine: E, _: typedesc[TAcc], _: typedesc[TIn],
    MT, NT, KT: static int, cs: GemmCase) =
  let (aShape, aStrides) = cs.A
  let (bShape, bStrides) = cs.B
  let (cShape, cStrides) = cs.C
  let (M, N, K) = (aShape[0], bShape[0], aShape[1])
  when TIn is float16:
    type Stg = float16
  elif TIn is bfloat16:
    type Stg = bfloat16
  else:
    type Stg = TIn
  var
    aHost = rng.randomHostTensor(Stg, aShape, aStrides)
    bHost = rng.randomHostTensor(Stg, bShape, bStrides)
    cHost = rng.randomHostTensor(float32, cShape, cStrides)
    dHost = makeHostTensor(float32, cShape, cStrides)
    refHost = makeHostTensor(float32, (M, N), (N, 1))
  var dView = dHost.view()
  fillWith_cpu(dView, -12345.0'f32)
  let
    aDev = engine.bridge(aHost)
    bDev = engine.bridge(bHost)
    cDev = engine.bridge(cHost)
    dDev = engine.bridge(dHost)
  engine.launchDeviceFn gemm_smem(tiledMma(TAcc, TIn, TIn, MT, NT, KT),
      dDev, cs.alpha, aDev, bDev, cs.beta, cDev) do:
    grid = (rng.rand(1 .. 2 * ceil_div(M, MT)),
            rng.rand(1 .. 2 * ceil_div(N, NT)))
    blk = (32, 1)
  engine.copyToHostFromDevice(dHost.data.toOpenArray(0, dHost.len - 1), dDev.data)
  gemm_ref(refHost, cs.alpha, aHost, bHost, cs.beta, cHost)
  assertAllClose(dHost.view(), refHost.view(), rtol = 1e-5, abstol = 1e-3,
    msg = "gemm_smem " & $M & "x" & $N & "x" & $K & " strides " & $aStrides &
          " " & $bStrides & " " & $cStrides)

proc checkGemmSmemOut[E: HwEngine, TAcc, TIn, TOut](
    rng: var Rand, engine: E, _: typedesc[TAcc], _: typedesc[TIn], _: typedesc[TOut],
    MT, NT, KT: static int, cs: GemmCase, rtol, abstol: float64) =
  let (aShape, aStrides) = cs.A
  let (bShape, bStrides) = cs.B
  let (cShape, cStrides) = cs.C
  let (M, N, K) = (aShape[0], bShape[0], aShape[1])
  when TIn is float16:
    type Stg = float16
  elif TIn is bfloat16:
    type Stg = bfloat16
  else:
    type Stg = TIn
  var
    aHost = rng.randomHostTensor(Stg, aShape, aStrides)
    bHost = rng.randomHostTensor(Stg, bShape, bStrides)
    cHost = rng.randomHostTensor(float32, cShape, cStrides)
    dHost = makeHostTensor(TOut, cShape, cStrides)
    refHost = makeHostTensor(float32, (M, N), (N, 1))
  let
    aDev = engine.bridge(aHost)
    bDev = engine.bridge(bHost)
    cDev = engine.bridge(cHost)
    dDev = engine.bridge(dHost)
  engine.launchDeviceFn gemm_smem(tiledMma(TAcc, TIn, TIn, MT, NT, KT),
      dDev, cs.alpha, aDev, bDev, cs.beta, cDev) do:
    grid = (rng.rand(1 .. 2 * ceil_div(M, MT)),
            rng.rand(1 .. 2 * ceil_div(N, NT)))
    blk = (32, 1)
  engine.copyToHostFromDevice(dHost.data.toOpenArray(0, dHost.len - 1), dDev.data)
  gemm_ref(refHost, cs.alpha, aHost, bHost, cs.beta, cHost)
  let got = dHost.to(float32)
  assertAllClose(got.view(), refHost.view(), rtol = rtol, abstol = abstol,
    msg = "gemm_smem out " & $TOut & " " & $M & "x" & $N & "x" & $K)

proc checkMatmulSmem[E: HwEngine, TIn](rng: var Rand, engine: E, _: typedesc[TIn], MT, NT, KT: static int, cs: GemmCase) =
  let (aShape, aStrides) = cs.A
  let (bShape, bStrides) = cs.B
  let (cShape, cStrides) = cs.C
  let (M, N, K) = (aShape[0], bShape[0], aShape[1])
  var
    aHost = rng.randomHostTensor(TIn, aShape, aStrides)
    bHost = rng.randomHostTensor(TIn, bShape, bStrides)
    dGemm = makeHostTensor(float32, cShape, cStrides)
    dMatmul = makeHostTensor(float32, cShape, cStrides)
  let
    aGemmDev = engine.bridge(aHost)
    bGemmDev = engine.bridge(bHost)
    dGemmDev = engine.bridge(dGemm)
    cGemmDev = engine.bridge(dGemm)
    aMatmulDev = engine.bridge(aHost)
    bMatmulDev = engine.bridge(bHost)
    dMatmulDev = engine.bridge(dMatmul)
  engine.launchDeviceFn gemm_smem(tiledMma(float32, TIn, TIn, MT, NT, KT),
      dGemmDev, 1.0'f32, aGemmDev, bGemmDev, 0.0'f32, cGemmDev) do:
    grid = (ceil_div(M, MT), ceil_div(N, NT))
    blk = (32, 1)
  engine.launchDeviceFn matmul_smem(tiledMma(float32, TIn, TIn, MT, NT, KT),
      dMatmulDev, aMatmulDev, bMatmulDev) do:
    grid = (ceil_div(M, MT), ceil_div(N, NT))
    blk = (32, 1)
  engine.copyToHostFromDevice(dGemm.data.toOpenArray(0, dGemm.len - 1), dGemmDev.data)
  engine.copyToHostFromDevice(dMatmul.data.toOpenArray(0, dMatmul.len - 1), dMatmulDev.data)
  for i in 0 ..< dGemm.len:
    doAssert dGemm.data[i] == dMatmul.data[i],
      "matmul_smem diverges at flat " & $i

proc main() =
  var engine = newEngine(runCuda)
  var rng: Rand
  let seedVal = uint32(getTime().toUnix() and (1'i64 shl 32 - 1))
  rng.seed(int64(seedVal))
  echo "t_kernel_gemm_smem seed: ", seedVal
  for iter in 0 ..< 2:
    for cs in GemmSmemHighlights:
      rng.checkGemmSmem(engine, float32, bfloat16, 32, 32, 16, cs)
      rng.checkGemmSmem(engine, float32, float16, 32, 32, 16, cs)
  for cs in GemmSmemShortK:
    rng.checkGemmSmem(engine, float32, bfloat16, 32, 32, 16, cs)
    rng.checkGemmSmem(engine, float32, float16, 32, 32, 16, cs)
  for cs in GemmSmemOffset:
    rng.checkGemmSmem(engine, float32, bfloat16, 32, 32, 16, cs)
    rng.checkGemmSmem(engine, float32, float16, 32, 32, 16, cs)
  for cs in [GemmSmemHighlights[0], GemmSmemHighlights[3]]:
    rng.checkGemmSmemOut(engine, float32, bfloat16, bfloat16, 32, 32, 16, cs, 2e-2, 2e-2)
    rng.checkGemmSmemOut(engine, float32, float16, float16, 32, 32, 16, cs, 2e-2, 2e-2)
    rng.checkGemmSmemOut(engine, float32, bfloat16, float16, 32, 32, 16, cs, 2e-2, 2e-2)
    rng.checkMatmulSmem(engine, bfloat16, 32, 32, 16, cs)
    rng.checkMatmulSmem(engine, float16, 32, 32, 16, cs)
  echo "[OK] t_kernel_gemm_smem"

main()
