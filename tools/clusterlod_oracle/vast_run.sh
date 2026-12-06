#!/usr/bin/env bash
# Build and run clusterlod_oracle on a Vast.ai CUDA box (RTX 3060).
#
# Usage:
#   ./tools/clusterlod_oracle/vast_run.sh CUTS_DIR [OUT_JSON]
#
# Env (optional):
#   BUILD_DIR, REPEATS, WARMUP, DEVICE, FILTER_THR, CMAKE_CUDA_ARCHITECTURES
#   VAST_API_KEY is unused here (controller rents the box).
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
CUTS_DIR="${1:-${CUTS_DIR:-}}"
OUT_JSON="${2:-${OUT_JSON:-$PWD/curast_timings.json}}"
REPEATS="${REPEATS:-30}"
WARMUP="${WARMUP:-5}"
DEVICE="${DEVICE:-0}"
FILTER_THR="${FILTER_THR:-}"
BUILD_DIR="${BUILD_DIR:-$ROOT/build/clusterlod_oracle}"
# RTX 3060 = sm_86; override with CMAKE_CUDA_ARCHITECTURES=75;86;89 if needed
CMAKE_CUDA_ARCHITECTURES="${CMAKE_CUDA_ARCHITECTURES:-86}"

if [[ -z "$CUTS_DIR" ]]; then
	echo "usage: vast_run.sh CUTS_DIR [OUT_JSON]" >&2
	echo "  CUTS_DIR is a clusterlod_cut_export/v1 tree (manifest.json + cuts/)." >&2
	exit 1
fi

if ! command -v nvcc >/dev/null 2>&1 && [[ -z "${CUDACXX:-}" ]]; then
	echo "vast_run.sh: nvcc not on PATH. Install CUDA toolkit 12.x (or set CUDACXX)." >&2
	exit 1
fi

export CC="${CC:-gcc}"
export CXX="${CXX:-g++}"

cmake -S "$ROOT/tools/clusterlod_oracle" -B "$BUILD_DIR" \
	-DCMAKE_BUILD_TYPE=Release \
	-DCMAKE_CXX_COMPILER="${CXX}" \
	-DCMAKE_CUDA_ARCHITECTURES="${CMAKE_CUDA_ARCHITECTURES}"

cmake --build "$BUILD_DIR" --target clusterlod_oracle clusterlod_oracle_test -j"$(nproc)"

if [[ -x "$BUILD_DIR/clusterlod_oracle_test" ]]; then
	"$BUILD_DIR/clusterlod_oracle_test"
fi

BIN="$BUILD_DIR/clusterlod_oracle"
if [[ ! -x "$BIN" ]]; then
	echo "vast_run.sh: clusterlod_oracle binary missing (CUDA configure failed?)" >&2
	exit 1
fi

mkdir -p "$(dirname "$OUT_JSON")"
ARGS=(--cuts-dir "$CUTS_DIR" --out-json "$OUT_JSON" --repeats "$REPEATS" --warmup "$WARMUP" --device "$DEVICE")
if [[ -n "$FILTER_THR" ]]; then
	ARGS+=(--filter-thr "$FILTER_THR")
fi

"$BIN" "${ARGS[@]}"
echo "wrote $OUT_JSON"
