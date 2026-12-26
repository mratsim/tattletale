# Run:
#   nim c -r -d:release --outdir:build/bench workspace/ceramic/bench/gemm_gpu/bench_gemm_cuda.nim
#
# Measures the original `k_tile_gemm` kernel:
#   - f16 in / f32 out, baseline B layout (n-contiguous)
#   - bf16 in / f32 out, k-contiguous B (matches the staged GEMM fast path)
#   - bf16 in / f32 out, baseline B layout (n-contiguous)

import std/[os, strutils]
import workspace/crucible
import workspace/ceramic/bench/gemm_gpu/bench_gemm_template

const ProblemSizes = [256, 512, 1024, 2048, 4096]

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
  for mnk in ProblemSizes:
    if wanted.len == 0 or mnk in wanted:
      let iters = if mnk >= 4096: 20 elif mnk >= 2048: 100 else: 1000
      discard benchOriginalBf16F32(engine, mnk, mnk, mnk, iters)
      separator()
  for mnk in ProblemSizes:
    if wanted.len == 0 or mnk in wanted:
      let iters = if mnk >= 4096: 20 elif mnk >= 2048: 100 else: 1000
      discard benchOriginalBf16F32NContig(engine, mnk, mnk, mnk, iters)
      separator()
  separator()

when isMainModule:
  main()
