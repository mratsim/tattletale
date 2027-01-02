# Benchmark: CUDA tiled GEMM, effective TFLOP/s.
#
# Flops: 2*M*N*K, one multiply-add per output element.
#
# Run:
#   nim c -r -d:release --outdir:build/bench workspace/ceramic/bench/gemm_gpu/bench_gemm_cuda.nim

import std/[os, strutils]
import workspace/crucible
import workspace/ceramic/bench/gemm_gpu/bench_blueprint
import workspace/ceramic/bench/gemm_gpu/bench_gemm_template

const ProblemSizes = [256, 512, 1024, 2048, 4096]

template to*(src: int, T: typedesc[float16]): float16 = toFp16(float32(src))

proc main() =
  var engine = newEngine(runCuda)
  var wanted: seq[int]
  for p in commandLineParams():
    wanted.add parseInt(p)
  separator()
  for mnk in ProblemSizes:
    if wanted.len == 0 or mnk in wanted:
      let iters = if mnk >= 4096: 20 elif mnk >= 2048: 100 else: 1000
      discard benchCeramic(engine, mnk, mnk, mnk, iters)
      separator()
  separator()

when isMainModule:
  main()
