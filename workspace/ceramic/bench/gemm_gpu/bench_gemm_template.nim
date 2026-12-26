# Tattletale
# Copyright (c) 2026 Mamy André-Ratsimbazafy
# Licensed and distributed under either of
#   * MIT license (license terms in the root directory or at http://opensource.org/licenses/MIT).
#   * Apache v2 license (license terms in the root directory or at http://www.apache.org/licenses/LICENSE-2.0).
# at your option. This file may not be copied, modified, or distributed except according to those terms.

# Benchmark: GEMM on GPU, effective TFLOP/s.
#
# Flops: 2*M*N*K, one multiply-add per output element.
#
# Run:
#   nim c -r -d:release --outdir:build/bench workspace/ceramic/bench/gemm_gpu/bench_gemm_cuda.nim

import std/[monotimes, strformat, strutils, times]
import workspace/crucible
import workspace/ceramic/src/int_tuples
import workspace/ceramic/src/layout_algebra
import workspace/ceramic/src/tensors
import workspace/ceramic/src/hardware/h_mma_configgen
import workspace/ceramic/src/hardware/h_mma_registry
import workspace/ceramic/src/hardware/h_mma_properties
import workspace/ceramic/src/hardware/h_mma_dispatch
import workspace/ceramic/src/kernels/k_tile_gemm
import workspace/ceramic/src/kernels/k_tile_gemm_smem
import workspace/ceramic/bench/gemm_gpu/bench_kernel_gemm_smem_s1
import workspace/ceramic/src/tile_algebra
import workspace/ceramic/tests/ceramic_testutils
import workspace/ceramic/bench/gemm_gpu/bench_blueprint

export bench_blueprint
export int_tuples
export layout_algebra
export tensors
export tile_algebra
export ceramic_testutils

proc fillGemmInputs*[TVa, TVb](aTV: TVa, bTV: TVb, M, N, K: int) =
  for m in 0 ..< M:
    for k in 0 ..< K:
      aTV[m, k] = to(float32(1 + (2 * m + 7 * k) mod 13), typeof(aTV[0, 0]))
  for n in 0 ..< N:
    for k in 0 ..< K:
      bTV[n, k] = to(float32(1 + (3 * k + 11 * n) mod 17), typeof(bTV[0, 0]))

proc gemmLoop*(mma: static TiledMma, D, A, B: distinct TensorView, iters: int) =
  for _ in 0 ..< iters:
    matmul(mma, D, A, B)

proc smemGemmLoop*(mma: static TiledMma, D, A, B: distinct TensorView, iters: int) =
  for _ in 0 ..< iters:
    matmul_smem(mma, D, A, B)

proc s1GemmLoop*(mma: static TiledMma, D, A, B: distinct TensorView, iters: int) =
  for _ in 0 ..< iters:
    matmul_smem_s1(mma, D, A, B)

func computeGemmFlops*(M, N, K: int): float64 =
  ## 2*M*N*K, one multiply-add per output element
  2.0 * M.float * N.float * K.float

template benchGemm*(op: string, M, N, K, iters: int, body: untyped) =
  let
    config = $M & "x" & $N & "x" & $K
    flops = computeGemmFlops(M, N, K)
    benchStart = getMonoTime()
  body
  let benchStop = getMonoTime()
  discard report(op & ": gemm", config, benchStart, benchStop, iters, flops)

proc benchCeramic*[E: HwEngine](engine: E, M, N, K, iters: int): auto =
  ## Original `k_tile_gemm`: f16 A k-contiguous, f16 B n-contiguous, f32 D.
  let one = 1  # runtime int, the layouts stay dynamic
  var
    aHost = makeHostTensor(float16, (M, K), (K, one))
    bHost = makeHostTensor(float16, (N, K), (one, N))
    dHost = makeHostTensor(float32, (M, N), (N, one))
  fillGemmInputs(aHost.view(), bHost.view(), M, N, K)
  # warmup, the kernel loops 5 times inside one launch
  block:
    let
      aDev = engine.bridge(aHost)
      bDev = engine.bridge(bHost)
      dDev = engine.bridge(dHost)
    engine.launchDeviceFn gemmLoop(tiledMma(float32, float16, float16, 32, 32, 16), dDev, aDev, bDev, 5) do:
      grid = (ceil_div(M, 32), ceil_div(N, 32))
      blk = (32, 1)
  # timed, the launch overhead leaves the measurement
  let
    aDev = engine.bridge(aHost)
    bDev = engine.bridge(bHost)
    dDev = engine.bridge(dHost)
  benchGemm("Tattletale Ceramic gemm f16/f32", M, N, K, iters):
    engine.launchDeviceFn gemmLoop(tiledMma(float32, float16, float16, 32, 32, 16), dDev, aDev, bDev, iters) do:
      grid = (ceil_div(M, 32), ceil_div(N, 32))
      blk = (32, 1)
  engine.copyToHostFromDevice(dHost.data.toOpenArray(0, M * N - 1), dDev.data)
  dHost

proc benchOriginalBf16F32*[E: HwEngine](engine: E, M, N, K, iters: int): auto =
  ## Original `k_tile_gemm`: bf16 A/B k-contiguous, f32 D.
  let one = 1
  var
    aHost = makeHostTensor(bfloat16, (M, K), (K, one))
    bHost = makeHostTensor(bfloat16, (N, K), (K, one))
    dHost = makeHostTensor(float32, (M, N), (N, one))
  fillGemmInputs(aHost.view(), bHost.view(), M, N, K)
  block:
    let
      aDev = engine.bridge(aHost)
      bDev = engine.bridge(bHost)
      dDev = engine.bridge(dHost)
    engine.launchDeviceFn gemmLoop(tiledMma(float32, bfloat16, bfloat16, 32, 32, 16), dDev, aDev, bDev, 5) do:
      grid = (ceil_div(M, 32), ceil_div(N, 32))
      blk = (32, 1)
  let
    aDev = engine.bridge(aHost)
    bDev = engine.bridge(bHost)
    dDev = engine.bridge(dHost)
  benchGemm("Tattletale Ceramic gemm bf16/f32", M, N, K, iters):
    engine.launchDeviceFn gemmLoop(tiledMma(float32, bfloat16, bfloat16, 32, 32, 16), dDev, aDev, bDev, iters) do:
      grid = (ceil_div(M, 32), ceil_div(N, 32))
      blk = (32, 1)
  engine.copyToHostFromDevice(dHost.data.toOpenArray(0, M * N - 1), dDev.data)
  dHost

proc benchOriginalBf16F32NContig*[E: HwEngine](engine: E, M, N, K, iters: int): auto =
  ## Original `k_tile_gemm`: bf16 A k-contiguous, bf16 B n-contiguous
  ## (baseline B layout), f32 D.
  let one = 1
  var
    aHost = makeHostTensor(bfloat16, (M, K), (K, one))
    bHost = makeHostTensor(bfloat16, (N, K), (one, N))
    dHost = makeHostTensor(float32, (M, N), (N, one))
  fillGemmInputs(aHost.view(), bHost.view(), M, N, K)
  block:
    let
      aDev = engine.bridge(aHost)
      bDev = engine.bridge(bHost)
      dDev = engine.bridge(dHost)
    engine.launchDeviceFn gemmLoop(tiledMma(float32, bfloat16, bfloat16, 32, 32, 16), dDev, aDev, bDev, 5) do:
      grid = (ceil_div(M, 32), ceil_div(N, 32))
      blk = (32, 1)
  let
    aDev = engine.bridge(aHost)
    bDev = engine.bridge(bHost)
    dDev = engine.bridge(dHost)
  benchGemm("Tattletale Ceramic gemm bf16/f32 B-ncontig", M, N, K, iters):
    engine.launchDeviceFn gemmLoop(tiledMma(float32, bfloat16, bfloat16, 32, 32, 16), dDev, aDev, bDev, iters) do:
      grid = (ceil_div(M, 32), ceil_div(N, 32))
      blk = (32, 1)
  engine.copyToHostFromDevice(dHost.data.toOpenArray(0, M * N - 1), dDev.data)
  dHost

proc benchSmemBf16Out*[E: HwEngine](engine: E, M, N, K, iters: int): auto =
  ## Production `gemm_smem` (stages = 2): bf16 A/B k-contiguous, bf16 D, fp32 accumulation.
  let one = 1
  var
    aHost = makeHostTensor(bfloat16, (M, K), (K, one))
    bHost = makeHostTensor(bfloat16, (N, K), (K, one))
    dHost = makeHostTensor(bfloat16, (M, N), (N, one))
  fillGemmInputs(aHost.view(), bHost.view(), M, N, K)
  block:
    let
      aDev = engine.bridge(aHost)
      bDev = engine.bridge(bHost)
      dDev = engine.bridge(dHost)
    engine.launchDeviceFn smemGemmLoop(tiledMma(float32, bfloat16, bfloat16, 32, 32, 16), dDev, aDev, bDev, 5) do:
      grid = (ceil_div(M, 32), ceil_div(N, 32))
      blk = (32, 1)
  let
    aDev = engine.bridge(aHost)
    bDev = engine.bridge(bHost)
    dDev = engine.bridge(dHost)
  benchGemm("Tattletale Ceramic smem S2 bf16/bf16", M, N, K, iters):
    engine.launchDeviceFn smemGemmLoop(tiledMma(float32, bfloat16, bfloat16, 32, 32, 16), dDev, aDev, bDev, iters) do:
      grid = (ceil_div(M, 32), ceil_div(N, 32))
      blk = (32, 1)
  engine.copyToHostFromDevice(dHost.data.toOpenArray(0, M * N - 1), dDev.data)
  dHost

proc benchSmemF32Out*[E: HwEngine](engine: E, M, N, K, iters: int): auto =
  ## Production `gemm_smem` (stages = 2): bf16 A/B k-contiguous, f32 D.
  let one = 1
  var
    aHost = makeHostTensor(bfloat16, (M, K), (K, one))
    bHost = makeHostTensor(bfloat16, (N, K), (K, one))
    dHost = makeHostTensor(float32, (M, N), (N, one))
  fillGemmInputs(aHost.view(), bHost.view(), M, N, K)
  block:
    let
      aDev = engine.bridge(aHost)
      bDev = engine.bridge(bHost)
      dDev = engine.bridge(dHost)
    engine.launchDeviceFn smemGemmLoop(tiledMma(float32, bfloat16, bfloat16, 32, 32, 16), dDev, aDev, bDev, 5) do:
      grid = (ceil_div(M, 32), ceil_div(N, 32))
      blk = (32, 1)
  let
    aDev = engine.bridge(aHost)
    bDev = engine.bridge(bHost)
    dDev = engine.bridge(dHost)
  benchGemm("Tattletale Ceramic smem S2 bf16/f32", M, N, K, iters):
    engine.launchDeviceFn smemGemmLoop(tiledMma(float32, bfloat16, bfloat16, 32, 32, 16), dDev, aDev, bDev, iters) do:
      grid = (ceil_div(M, 32), ceil_div(N, 32))
      blk = (32, 1)
  engine.copyToHostFromDevice(dHost.data.toOpenArray(0, M * N - 1), dDev.data)
  dHost

proc benchS1Bf16Out*[E: HwEngine](engine: E, M, N, K, iters: int): auto =
  ## Bench-only stages = 1 serial control: bf16 A/B k-contiguous, bf16 D, fp32 accumulation.
  let one = 1
  var
    aHost = makeHostTensor(bfloat16, (M, K), (K, one))
    bHost = makeHostTensor(bfloat16, (N, K), (K, one))
    dHost = makeHostTensor(bfloat16, (M, N), (N, one))
  fillGemmInputs(aHost.view(), bHost.view(), M, N, K)
  block:
    let
      aDev = engine.bridge(aHost)
      bDev = engine.bridge(bHost)
      dDev = engine.bridge(dHost)
    engine.launchDeviceFn s1GemmLoop(tiledMma(float32, bfloat16, bfloat16, 32, 32, 16), dDev, aDev, bDev, 5) do:
      grid = (ceil_div(M, 32), ceil_div(N, 32))
      blk = (32, 1)
  let
    aDev = engine.bridge(aHost)
    bDev = engine.bridge(bHost)
    dDev = engine.bridge(dHost)
  benchGemm("Tattletale Ceramic smem S1 bf16/bf16", M, N, K, iters):
    engine.launchDeviceFn s1GemmLoop(tiledMma(float32, bfloat16, bfloat16, 32, 32, 16), dDev, aDev, bDev, iters) do:
      grid = (ceil_div(M, 32), ceil_div(N, 32))
      blk = (32, 1)
  engine.copyToHostFromDevice(dHost.data.toOpenArray(0, M * N - 1), dDev.data)
  dHost

proc benchS1F32Out*[E: HwEngine](engine: E, M, N, K, iters: int): auto =
  ## Bench-only stages = 1 serial control: bf16 A/B k-contiguous, f32 D.
  let one = 1
  var
    aHost = makeHostTensor(bfloat16, (M, K), (K, one))
    bHost = makeHostTensor(bfloat16, (N, K), (K, one))
    dHost = makeHostTensor(float32, (M, N), (N, one))
  fillGemmInputs(aHost.view(), bHost.view(), M, N, K)
  block:
    let
      aDev = engine.bridge(aHost)
      bDev = engine.bridge(bHost)
      dDev = engine.bridge(dHost)
    engine.launchDeviceFn s1GemmLoop(tiledMma(float32, bfloat16, bfloat16, 32, 32, 16), dDev, aDev, bDev, 5) do:
      grid = (ceil_div(M, 32), ceil_div(N, 32))
      blk = (32, 1)
  let
    aDev = engine.bridge(aHost)
    bDev = engine.bridge(bHost)
    dDev = engine.bridge(dHost)
  benchGemm("Tattletale Ceramic smem S1 bf16/f32", M, N, K, iters):
    engine.launchDeviceFn s1GemmLoop(tiledMma(float32, bfloat16, bfloat16, 32, 32, 16), dDev, aDev, bDev, iters) do:
      grid = (ceil_div(M, 32), ceil_div(N, 32))
      blk = (32, 1)
  engine.copyToHostFromDevice(dHost.data.toOpenArray(0, M * N - 1), dDev.data)
  dHost
