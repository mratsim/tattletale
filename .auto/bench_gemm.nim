## Benchmark staged CUDA GEMM bf16/bf16 and emit METRIC lines.
import std/[algorithm, math, monotimes, strutils, times]
import workspace/crucible
import ./gemm_harness

const Sizes = [256, 512, 1024, 2048, 4096]
const CublasTflops = [6.84, 54.30, 190.43, 326.41, 422.15]

proc itersFor(sz: int): int =
  if sz >= 4096:
    20
  elif sz >= 2048:
    100
  else:
    1000

proc rounded3(v: float): string =
  v.formatFloat(ffDecimal, 3)

proc main() =
  var engine = newEngine(runCuda)
  var ratios: seq[float]
  var logSum = 0.0
  for idx, mnk in Sizes:
    let one = 1
    var
      aHost = makeHostTensor(bfloat16, (mnk, mnk), (mnk, one))
      bHost = makeHostTensor(bfloat16, (mnk, mnk), (mnk, one))
      dHost = makeHostTensor(bfloat16, (mnk, mnk), (mnk, one))
    fillInputs(aHost.view(), bHost.view(), mnk, mnk, mnk)
    let aDev = engine.bridge(aHost)
    let bDev = engine.bridge(bHost)
    let dDev = engine.bridge(dHost)
    let iters = itersFor(mnk)
    launchSmem(engine, dDev, aDev, bDev, mnk, mnk, mnk, 5)
    var samples: seq[float]
    for _ in 0 ..< 3:
      let start = getMonoTime()
      launchSmem(engine, dDev, aDev, bDev, mnk, mnk, mnk, iters)
      let stop = getMonoTime()
      let dt = float64(inNanoseconds(stop - start))
      let flops = 2.0 * mnk.float * mnk.float * mnk.float * iters.float
      samples.add flops / dt / 1e3
    samples.sort()
    let tflops = samples[1]
    let pct = 100.0 * tflops / CublasTflops[idx]
    ratios.add pct
    logSum += ln(tflops)
    echo "METRIC tflops_", mnk, "=", rounded3(tflops)
    echo "METRIC pct_cublas_", mnk, "=", rounded3(pct)
    echo "  MNK ", mnk, ": ", rounded3(tflops), " TFLOP/s, ",
      rounded3(pct), "% cuBLAS"
  let gmean = exp(logSum / Sizes.len.float)
  var minPct = 1.0e9
  var sumPct = 0.0
  for r in ratios:
    if r < minPct:
      minPct = r
    sumPct += r
  echo "METRIC tflops_gmean=", rounded3(gmean)
  echo "METRIC min_pct_cublas=", rounded3(minPct)
  echo "METRIC mean_pct_cublas=", rounded3(sumPct / ratios.len.float)
  var gmRatio = 0.0
  for r in ratios:
    gmRatio += ln(r)
  echo "METRIC gmean_pct_cublas=", rounded3(exp(gmRatio / ratios.len.float))

main()
