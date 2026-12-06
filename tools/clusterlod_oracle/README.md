# clusterlod_oracle

Headless Linux CUDA batch oracle for meshoptimizer `clusterlod_cut_export/v1` cuts. Times upload + opaque raster on GPU and writes `curast_timings_batch/v1` for `clusterlod_hierarchy_search --timings-json`.

This target does **not** build the Windows-first CuRast GUI (no GLFW, Vulkan, ImGui, or TurboJPEG).

Linux `mmap` for `src/MappedFile.h` is implemented (open/fstat/mmap/munmap) so a future full-app Linux build can progress past that stub.

## Pipeline implementation

JSON field `"pipeline_impl": "standalone_atomic_depth"`.

v1 rasters each triangle with one CUDA thread, barycentric coverage, and `atomicMin` into a `uint64` depth+id buffer (same `pack_pixel` layout as CuRast visbuffer: 28-bit depth `<< 33` | triangle id). Framebuffer clear matches `kernel_clearFramebuffer` (`0xFFFFFFF000000000`).

**Not** the three-stage visbuffer in `src/kernels/triangles_visbuffer.cu` (cooperative grid, small/medium/huge queues, NVRTC, Vulkan interop). Extracting those kernels without dragging GLFW/Vulkan/NVRTC was too tangled for this slice. Numeric parity with `"<triangles visbuffer pipeline>"` is a **follow-up**; until then harness consumers should treat these times as a Nanite-like small-tri load proxy, not bit-identical visbuffer milliseconds.

**Round-two decision (2026-12-06):** keep shipping/reporting `standalone_atomic_depth` for F2 multi-mesh confirmation (spot/teapot/bunny on Vast RTX 3060). Do **not** claim full visbuffer parity; always label `pipeline_impl` and `timing_label` accordingly. A full 3-stage Linux extract remains optional later work, not a blocker for hierarchy search.

**Converge F2 (2026-12-06):** reconfirmed the same proxy on a hard-Q0 recovery candidate (spatial clustering + simplify_ratio≈0.505 + conservative error merge). Spot thr2 cut_tris fell (~5152→5032) but full-frame geomean was **slower** (~1.07×) vs stock — pipeline cost rose with more massive tris. Timings: Project store `docs/autoresearch/curast_timings_f2_cv_rtx3060.json`.
**Converge pass 2 F2 (2026-12-06):** GPU-aware Q0 bridge (`cluster_fill_weight=0.3`, `cluster_split_factor=2`, error merge 2.25/0.25) stays hard Q0 on spot+teapot+bunny and is **faster** than stock on full-frame geomean (~0.932×, ~6.8%) under `standalone_atomic_depth` — spot shows **numMassive=0** (unlike pass-1 heavy island). Timings: Project store `docs/autoresearch/curast_timings_f2_cv2_rtx3060.json`.


Near-plane intersecting triangles are skipped (no clip). Stage buckets `numSmall` / `numLarge` / `numMassive` use the same fragment-bbox thresholds as CuRast (`128` / `4096`) but all triangles run through the single kernel.

## Build (Ubuntu 22.04 + CUDA 12.x)


The tool vendors `third_party/json/json.hpp` (nlohmann) so a tarball of `tools/clusterlod_oracle/` alone builds without the rest of CuRast `libs/`.

Standalone (preferred on Vast; does not configure the main CuRast app):

```bash
cmake -S tools/clusterlod_oracle -B build/clusterlod_oracle -DCMAKE_BUILD_TYPE=Release
cmake --build build/clusterlod_oracle --target clusterlod_oracle clusterlod_oracle_test -j$(nproc)
./build/clusterlod_oracle/clusterlod_oracle_test
```

CUDA architectures default to `75;86;89` (RTX 3060 is **sm_86**). Override with `-DCMAKE_CUDA_ARCHITECTURES=86`.

Host tests build **without** CUDA. If `nvcc` is missing, CMake warns and skips the GPU binary.

From the CuRast root (optional): `-DCURAST_BUILD_CLUSTERLOD_ORACLE=ON` (default ON).

## CLI

```text
clusterlod_oracle --cuts-dir DIR --out-json PATH [--repeats 30] [--warmup 5] [--filter-thr 2] [--device 0]
```

`--help` works with no GPU. If no CUDA device is present the process prints a clear message and exits `2` (does not crash).

Input layout (must match `research/clusterlod_curast_hook.h`):

```text
export_dir/
  manifest.json
  cuts/<cut_id>.json      # eye, fovy_deg, znear, proj_px, resolution, paths
  cuts/<cut_id>.pos.f32   # float32 xyz tightly packed
  cuts/<cut_id>.idx.u32   # uint32 indices
```

Camera: JSON `eye` + `lookat` (original-mesh AABB center from the exporter) + `fovy_deg` + `znear` + `resolution`. If `lookat` is missing (legacy exports), fall back to packed-cut AABB center (Y-up, Z-up fallback). Prefer exports that include `lookat` so CuRast framing matches soft-raster quality gates.

## Timing schema

`full_frame_ms = cut_assemble_ms + curast_visbuffer_pipeline_ms`

| Field | Meaning |
|-------|---------|
| `cut_assemble_ms` | **Preferred:** CPU graph-cut assemble time exported in cut JSON (`timing.cut_assemble_ms`). **Legacy fallback:** host file load + H2D (contaminated — not graph cut). |
| `cut_assemble_from_export` | `true` when assemble came from the exporter |
| `upload_h2d_ms` | Host load of `.pos.f32`/`.idx.u32` + H2D (always measured; not part of full_frame when export assemble is present) |
| `curast_visbuffer_pipeline_ms` | Median GPU clear+raster over `--repeats` after `--warmup` |
| `full_frame_ms` | Sum of assemble + pipeline |

Batch file also carries `gpu`, `repeats_default`, `warmup`, `pipeline_impl`, and per-cut `curast_frame_timing/v1` objects (`flip_vs_ref` is `null`).

## Vast helper

On a rented RTX 3060 CUDA container:

```bash
./tools/clusterlod_oracle/vast_run.sh /path/to/export_dir /tmp/curast_timings.json
```

Optional env: `REPEATS`, `WARMUP`, `DEVICE`, `FILTER_THR`, `BUILD_DIR`. `VAST_API_KEY` is not used by this script (the controller rents the box).
