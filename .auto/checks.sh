#!/bin/bash
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
BUILD=/tmp/c17d01-autoresearch
mkdir -p "$BUILD"
nim c -d:release --hints:off --warnings:off \
  --outdir:"$BUILD" --nimcache:"$BUILD/check-nimcache" \
  .auto/check_gemm.nim >"$BUILD/check-build.log" 2>&1
CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}" "$BUILD/check_gemm"
