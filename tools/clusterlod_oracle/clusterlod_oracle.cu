// Headless CUDA oracle for clusterlod_cut_export/v1 cuts.
// pipeline_impl = standalone_atomic_depth (see README). Does not link GLFW/Vulkan.

#include "cut_io.h"
#include "oracle_math.h"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include <cuda_runtime.h>

static void usage()
{
	fprintf(stderr,
		"clusterlod_oracle --cuts-dir DIR --out-json PATH [options]\n"
		"\n"
		"  --cuts-dir DIR       clusterlod_cut_export/v1 directory (manifest.json + cuts/)\n"
		"  --out-json PATH      write curast_timings_batch/v1\n"
		"  --repeats N          timed GPU runs per cut (default 30)\n"
		"  --warmup N           untimed GPU runs per cut (default 5)\n"
		"  --filter-thr PX      keep cuts with thr_px == PX\n"
		"  --device I           CUDA device index (default 0)\n"
		"  --help               this message (no GPU required)\n"
		"\n"
		"pipeline_impl=standalone_atomic_depth: opaque uint64 depth+id atomicMin raster.\n"
		"Parity with CuRast visbuffer stages 1-3 is a follow-up.\n");
}

#define CUDA_CHECK(expr)                                                       \
	do                                                                         \
	{                                                                          \
		cudaError_t _e = (expr);                                               \
		if (_e != cudaSuccess)                                                 \
		{                                                                      \
			fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__,      \
				cudaGetErrorString(_e));                                       \
			exit(3);                                                           \
		}                                                                      \
	} while (0)

__global__ void kClearFramebuffer(uint64_t* fb, uint32_t num_pixels)
{
	uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
	if (i < num_pixels)
		fb[i] = ORACLE_CLEAR_PIXEL;
}

__global__ void kRasterTriangles(
	const float* positions,
	const uint32_t* indices,
	uint32_t triangle_count,
	OracleView view,
	uint64_t* framebuffer,
	int width,
	int height,
	uint32_t* stage_counts,
	uint32_t* vis_count)
{
	uint32_t t = blockIdx.x * blockDim.x + threadIdx.x;
	if (t >= triangle_count)
		return;
	uint32_t i0 = indices[3 * t + 0];
	uint32_t i1 = indices[3 * t + 1];
	uint32_t i2 = indices[3 * t + 2];
	int bucket = oracleRasterTriangle(
		positions[3 * i0 + 0], positions[3 * i0 + 1], positions[3 * i0 + 2],
		positions[3 * i1 + 0], positions[3 * i1 + 1], positions[3 * i1 + 2],
		positions[3 * i2 + 0], positions[3 * i2 + 1], positions[3 * i2 + 2],
		t, view, framebuffer, width, height);
	if (bucket < 0)
		return;
	atomicAdd(vis_count, 1u);
	atomicAdd(&stage_counts[bucket], 1u);
}

struct DeviceBuffers
{
	float* pos = nullptr;
	size_t pos_cap = 0;
	uint32_t* idx = nullptr;
	size_t idx_cap = 0;
	uint64_t* fb = nullptr;
	size_t fb_cap = 0;
	uint32_t* stages = nullptr;
	uint32_t* vis = nullptr;

	void ensureGeom(size_t nfloat, size_t nidx)
	{
		if (nfloat > pos_cap)
		{
			if (pos)
				CUDA_CHECK(cudaFree(pos));
			CUDA_CHECK(cudaMalloc(&pos, nfloat * sizeof(float)));
			pos_cap = nfloat;
		}
		if (nidx > idx_cap)
		{
			if (idx)
				CUDA_CHECK(cudaFree(idx));
			CUDA_CHECK(cudaMalloc(&idx, nidx * sizeof(uint32_t)));
			idx_cap = nidx;
		}
	}

	void ensureFb(size_t npixels)
	{
		if (npixels > fb_cap)
		{
			if (fb)
				CUDA_CHECK(cudaFree(fb));
			CUDA_CHECK(cudaMalloc(&fb, npixels * sizeof(uint64_t)));
			fb_cap = npixels;
		}
		if (!stages)
			CUDA_CHECK(cudaMalloc(&stages, 3 * sizeof(uint32_t)));
		if (!vis)
			CUDA_CHECK(cudaMalloc(&vis, sizeof(uint32_t)));
	}

	void release()
	{
		if (pos)
			cudaFree(pos);
		if (idx)
			cudaFree(idx);
		if (fb)
			cudaFree(fb);
		if (stages)
			cudaFree(stages);
		if (vis)
			cudaFree(vis);
		*this = {};
	}
};

static double nowMs()
{
	using clock = std::chrono::steady_clock;
	return std::chrono::duration<double, std::milli>(clock::now().time_since_epoch()).count();
}

static void launchPipeline(DeviceBuffers& d, const OracleView& view, uint32_t ntris, int w, int h)
{
	uint32_t npix = uint32_t(w) * uint32_t(h);
	int tpb = 256;
	int fb_blocks = int((npix + tpb - 1) / tpb);
	kClearFramebuffer<<<fb_blocks, tpb>>>(d.fb, npix);

	CUDA_CHECK(cudaMemset(d.stages, 0, 3 * sizeof(uint32_t)));
	CUDA_CHECK(cudaMemset(d.vis, 0, sizeof(uint32_t)));

	if (ntris > 0)
	{
		int tri_blocks = int((ntris + tpb - 1) / tpb);
		kRasterTriangles<<<tri_blocks, tpb>>>(
			d.pos, d.idx, ntris, view, d.fb, w, h, d.stages, d.vis);
	}
}

int main(int argc, char** argv)
{
	std::string cuts_dir;
	std::string out_json;
	int repeats = 30;
	int warmup = 5;
	int filter_thr = -1;
	int device = 0;

	for (int i = 1; i < argc; ++i)
	{
		auto need = [&](const char* name) -> const char* {
			if (i + 1 >= argc)
			{
				fprintf(stderr, "missing value for %s\n", name);
				usage();
				exit(1);
			}
			return argv[++i];
		};
		if (!strcmp(argv[i], "--help") || !strcmp(argv[i], "-h"))
		{
			usage();
			return 0;
		}
		else if (!strcmp(argv[i], "--cuts-dir"))
			cuts_dir = need("--cuts-dir");
		else if (!strcmp(argv[i], "--out-json"))
			out_json = need("--out-json");
		else if (!strcmp(argv[i], "--repeats"))
			repeats = atoi(need("--repeats"));
		else if (!strcmp(argv[i], "--warmup"))
			warmup = atoi(need("--warmup"));
		else if (!strcmp(argv[i], "--filter-thr"))
			filter_thr = atoi(need("--filter-thr"));
		else if (!strcmp(argv[i], "--device"))
			device = atoi(need("--device"));
		else
		{
			fprintf(stderr, "unknown arg: %s\n", argv[i]);
			usage();
			return 1;
		}
	}

	if (cuts_dir.empty() || out_json.empty())
	{
		usage();
		return 1;
	}
	if (repeats < 1)
		repeats = 1;
	if (warmup < 0)
		warmup = 0;

	int dev_count = 0;
	cudaError_t en = cudaGetDeviceCount(&dev_count);
	if (en != cudaSuccess || dev_count <= 0)
	{
		fprintf(stderr,
			"clusterlod_oracle: no CUDA device (cudaGetDeviceCount -> %s, count=%d).\n"
			"This oracle requires a GPU. Runtime test is deferred to Vast RTX 3060.\n",
			cudaGetErrorString(en), dev_count);
		return 2;
	}
	if (device < 0 || device >= dev_count)
	{
		fprintf(stderr, "clusterlod_oracle: --device %d out of range (0..%d)\n", device, dev_count - 1);
		return 1;
	}
	CUDA_CHECK(cudaSetDevice(device));

	cudaDeviceProp prop{};
	CUDA_CHECK(cudaGetDeviceProperties(&prop, device));
	std::string gpu_name = prop.name;
	fprintf(stderr, "clusterlod_oracle: GPU[%d] %s  sm_%d%d\n",
		device, prop.name, prop.major, prop.minor);

	std::string err;
	std::vector<CutSpec> cuts = listCuts(cuts_dir, filter_thr, &err);
	if (!err.empty() && cuts.empty())
	{
		fprintf(stderr, "clusterlod_oracle: %s\n", err.c_str());
		return 1;
	}
	if (cuts.empty())
	{
		fprintf(stderr, "clusterlod_oracle: no cuts in %s (filter_thr=%d)\n",
			cuts_dir.c_str(), filter_thr);
		return 1;
	}
	fprintf(stderr, "clusterlod_oracle: %zu cut(s)\n", cuts.size());

	TimingsBatch batch;
	batch.gpu = gpu_name;
	batch.repeats_default = repeats;
	batch.warmup = warmup;
	batch.pipeline_impl = kPipelineImplStandalone;

	DeviceBuffers d;
	cudaEvent_t ev0, ev1;
	CUDA_CHECK(cudaEventCreate(&ev0));
	CUDA_CHECK(cudaEventCreate(&ev1));

	for (const CutSpec& spec : cuts)
	{
		int w = spec.resolution[0] > 0 ? spec.resolution[0] : 1920;
		int h = spec.resolution[1] > 0 ? spec.resolution[1] : 1080;
		d.ensureFb(size_t(w) * size_t(h));

		double t0 = nowMs();
		CutGeom geom;
		std::string gerr;
		if (!loadCutGeom(cuts_dir, spec, &geom, &gerr))
		{
			fprintf(stderr, "clusterlod_oracle: skip %s: %s\n", spec.cut_id.c_str(), gerr.c_str());
			continue;
		}
		d.ensureGeom(geom.positions.size(), geom.indices.size());
		if (!geom.positions.empty())
			CUDA_CHECK(cudaMemcpy(d.pos, geom.positions.data(),
				geom.positions.size() * sizeof(float), cudaMemcpyHostToDevice));
		if (!geom.indices.empty())
			CUDA_CHECK(cudaMemcpy(d.idx, geom.indices.data(),
				geom.indices.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));
		CUDA_CHECK(cudaDeviceSynchronize());
		double upload_h2d_ms = nowMs() - t0;

		// Prefer exported original-mesh lookat (matches soft-raster / cut assembly).
		// Fall back to packed-cut AABB only for legacy exports without lookat.
		float center[3];
		if (spec.has_lookat)
		{
			center[0] = spec.lookat[0];
			center[1] = spec.lookat[1];
			center[2] = spec.lookat[2];
		}
		else if (geom.vertex_count > 0)
		{
			OracleAabb aabb = oracleAabbFromPositions(geom.positions.data(), size_t(geom.vertex_count));
			oracleAabbCenter(aabb, center);
		}
		else
		{
			center[0] = center[1] = center[2] = 0.f;
		}
		OracleView view = oracleMakeView(
			spec.eye[0], spec.eye[1], spec.eye[2],
			center, spec.fovy_deg, spec.znear, w, h);

		uint32_t ntris = uint32_t(geom.triangle_count);
		for (int i = 0; i < warmup; ++i)
		{
			launchPipeline(d, view, ntris, w, h);
			CUDA_CHECK(cudaDeviceSynchronize());
		}

		std::vector<float> samples;
		samples.reserve(size_t(repeats));
		for (int i = 0; i < repeats; ++i)
		{
			CUDA_CHECK(cudaEventRecord(ev0));
			launchPipeline(d, view, ntris, w, h);
			CUDA_CHECK(cudaEventRecord(ev1));
			CUDA_CHECK(cudaEventSynchronize(ev1));
			float ms = 0.f;
			CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
			samples.push_back(ms);
		}

		uint32_t stages_h[3] = {0, 0, 0};
		uint32_t vis_h = 0;
		CUDA_CHECK(cudaMemcpy(stages_h, d.stages, 3 * sizeof(uint32_t), cudaMemcpyDeviceToHost));
		CUDA_CHECK(cudaMemcpy(&vis_h, d.vis, sizeof(uint32_t), cudaMemcpyDeviceToHost));

		FrameTiming t;
		t.cut_id = spec.cut_id;
		t.upload_h2d_ms = float(upload_h2d_ms);
		if (spec.has_exported_cut_assemble_ms)
		{
			t.cut_assemble_ms = spec.exported_cut_assemble_ms;
			t.cut_assemble_from_export = true;
		}
		else
		{
			// Legacy fallback: file load + H2D is NOT graph-cut time.
			t.cut_assemble_ms = float(upload_h2d_ms);
			t.cut_assemble_from_export = false;
		}
		t.curast_visbuffer_pipeline_ms = oracleMedian(samples);
		t.full_frame_ms = t.cut_assemble_ms + t.curast_visbuffer_pipeline_ms;
		t.num_visible_tris = int(vis_h);
		t.stage_counts.numSmall = stages_h[0];
		t.stage_counts.numLarge = stages_h[1];
		t.stage_counts.numMassive = stages_h[2];
		t.resolution[0] = w;
		t.resolution[1] = h;
		t.gpu = gpu_name;
		t.repeats = repeats;
		batch.timings.push_back(t);

		fprintf(stderr, "  %s  assemble=%.3fms (export=%s) upload=%.3fms  pipeline_med=%.3fms  full=%.3fms  vis_tris=%u  (%d tris)\n",
			spec.cut_id.c_str(), t.cut_assemble_ms, t.cut_assemble_from_export ? "yes" : "no",
			t.upload_h2d_ms, t.curast_visbuffer_pipeline_ms, t.full_frame_ms,
			vis_h, geom.triangle_count);
	}

	CUDA_CHECK(cudaEventDestroy(ev0));
	CUDA_CHECK(cudaEventDestroy(ev1));
	d.release();

	std::string werr;
	if (!writeTimingsBatch(out_json, batch, &werr))
	{
		fprintf(stderr, "clusterlod_oracle: %s\n", werr.c_str());
		return 1;
	}
	fprintf(stderr, "clusterlod_oracle: wrote %s (%zu timings)\n", out_json.c_str(), batch.timings.size());
	return 0;
}
