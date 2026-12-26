#!/bin/bash
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
BUILD=/tmp/c17d01-autoresearch
mkdir -p "$BUILD"
nim c -d:release --hints:off --warnings:off \
  --outdir:"$BUILD" --nimcache:"$BUILD/nimcache" \
  .auto/bench_gemm.nim >"$BUILD/build.log" 2>&1
CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}" "$BUILD/bench_gemm"
