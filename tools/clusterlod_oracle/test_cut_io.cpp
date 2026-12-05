// Host-only tests for clusterlod_oracle cut I/O, camera, schema, and raster math.
// No CUDA required. Built as clusterlod_oracle_test.

#include "oracle_math.h"
#include "cut_io.h"

#include "MappedFile.h"

#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

namespace fs = std::filesystem;

static fs::path makeTempDir()
{
	fs::path dir = fs::temp_directory_path() / "clusterlod_oracle_test";
	fs::remove_all(dir);
	fs::create_directories(dir / "cuts");
	return dir;
}

static void writeFile(const fs::path& p, const std::string& s)
{
	fs::create_directories(p.parent_path());
	std::ofstream o(p, std::ios::binary);
	assert(o);
	o << s;
}

static void writeBin(const fs::path& p, const void* data, size_t bytes)
{
	fs::create_directories(p.parent_path());
	std::ofstream o(p, std::ios::binary);
	assert(o);
	o.write(reinterpret_cast<const char*>(data), std::streamsize(bytes));
}

static void testMedian()
{
	std::vector<float> odd{3.f, 1.f, 2.f};
	assert(oracleMedian(odd) == 2.f);
	std::vector<float> even{4.f, 1.f, 2.f, 3.f};
	assert(oracleMedian(even) == 2.5f);
	std::vector<float> one{7.f};
	assert(oracleMedian(one) == 7.f);
	std::vector<float> empty;
	assert(oracleMedian(empty) == 0.f);
}

static void testPackPixel()
{
	uint64_t packed = oraclePackPixel(1.0f, 42);
	float depth = 0.f;
	uint64_t id = 0;
	oracleUnpackPixel(packed, &depth, &id);
	assert(id == 42);
	assert(std::fabs(depth - 1.0f) < 1e-5f);

	uint64_t nearp = oraclePackPixel(0.1f, 1);
	uint64_t farp = oraclePackPixel(10.f, 2);
	assert(nearp < farp); // atomicMin prefers nearer
}

static void testLookAtRasterCenterPixel()
{
	// Unit triangle in XY at z=0, camera on +Z looking at origin.
	float positions[] = {
		-1.f, -1.f, 0.f,
		 1.f, -1.f, 0.f,
		 0.f,  1.f, 0.f,
	};
	uint32_t indices[] = {0, 1, 2};

	OracleAabb aabb = oracleAabbFromPositions(positions, 3);
	assert(aabb.min[0] == -1.f);
	assert(aabb.max[1] == 1.f);

	float center[3];
	oracleAabbCenter(aabb, center);
	assert(std::fabs(center[0]) < 1e-6f);
	assert(std::fabs(center[1]) < 1e-6f);
	assert(std::fabs(center[2]) < 1e-6f);

	const int w = 64, h = 64;
	OracleView view = oracleMakeView(
		/*eye*/ 0.f, 0.f, 5.f,
		center,
		/*fovy_deg*/ 45.f,
		/*znear*/ 0.01f,
		w, h);

	std::vector<uint64_t> fb(size_t(w * h), ORACLE_CLEAR_PIXEL);
	OracleStageCounts stages = {};
	uint32_t vis = 0;
	oracleRasterMeshHost(positions, indices, 1, view, fb.data(), w, h, &stages, &vis);

	assert(vis == 1);
	assert(stages.numSmall + stages.numLarge + stages.numMassive == 1);

	int cx = w / 2, cy = h / 2;
	uint64_t pix = fb[size_t(cy * w + cx)];
	assert(pix != ORACLE_CLEAR_PIXEL);
	float depth = 0.f;
	uint64_t id = 0;
	oracleUnpackPixel(pix, &depth, &id);
	assert(id == 0);
	assert(depth > 0.f);
}

static void testCutJsonRoundtrip()
{
	fs::path root = makeTempDir();
	const char* json = R"({
  "schema": "clusterlod_cut_export/v1",
  "mesh": "spot",
  "method": "stock",
  "config_id": 0,
  "thr_px": 2,
  "resolution": [1920, 1080],
  "fovy_deg": 45,
  "znear": 0.012,
  "proj_px": 2.41421356,
  "eye": [0.1, 0.2, 3.0],
  "lookat": [0.5, 0.25, -0.125],
  "triangle_count": 1,
  "vertex_count": 3,
  "positions_file": "cuts/spot_stock_cfg0_thr2.pos.f32",
  "indices_file": "cuts/spot_stock_cfg0_thr2.idx.u32",
  "timing": {
    "schema": "curast_frame_timing/v1",
    "cut_id": "spot_stock_cfg0_thr2",
    "cut_assemble_ms": 0.42,
    "curast_visbuffer_pipeline_ms": null,
    "full_frame_ms": null,
    "num_visible_tris": null
  }
}
)";
	writeFile(root / "cuts" / "spot_stock_cfg0_thr2.json", json);

	float pos[9] = {0, 0, 0, 1, 0, 0, 0, 1, 0};
	uint32_t idx[3] = {0, 1, 2};
	writeBin(root / "cuts" / "spot_stock_cfg0_thr2.pos.f32", pos, sizeof(pos));
	writeBin(root / "cuts" / "spot_stock_cfg0_thr2.idx.u32", idx, sizeof(idx));

	writeFile(root / "manifest.json", R"({
  "schema": "clusterlod_cut_export/v1",
  "cuts": [
    {"id": "spot_stock_cfg0_thr2", "json": "cuts/spot_stock_cfg0_thr2.json",
     "positions": "cuts/spot_stock_cfg0_thr2.pos.f32",
     "indices": "cuts/spot_stock_cfg0_thr2.idx.u32",
     "triangle_count": 1, "vertex_count": 3}
  ]
}
)");

	std::string err;
	std::vector<CutSpec> cuts = listCuts(root.string(), /*filter_thr*/ 2, &err);
	assert(err.empty());
	assert(cuts.size() == 1);
	assert(cuts[0].cut_id == "spot_stock_cfg0_thr2");
	assert(cuts[0].thr_px == 2);
	assert(cuts[0].resolution[0] == 1920);
	assert(cuts[0].resolution[1] == 1080);
	assert(std::fabs(cuts[0].fovy_deg - 45.f) < 1e-5f);
	assert(std::fabs(cuts[0].eye[2] - 3.0f) < 1e-5f);
	assert(cuts[0].has_lookat);
	assert(std::fabs(cuts[0].lookat[0] - 0.5f) < 1e-5f);
	assert(std::fabs(cuts[0].lookat[1] - 0.25f) < 1e-5f);
	assert(std::fabs(cuts[0].lookat[2] + 0.125f) < 1e-5f);
	assert(cuts[0].has_exported_cut_assemble_ms);
	assert(std::fabs(cuts[0].exported_cut_assemble_ms - 0.42f) < 1e-5f);

	std::vector<CutSpec> none = listCuts(root.string(), /*filter_thr*/ 4, &err);
	assert(none.empty());

	CutGeom geom;
	assert(loadCutGeom(root.string(), cuts[0], &geom, &err));
	assert(geom.vertex_count == 3);
	assert(geom.triangle_count == 1);
	assert(geom.positions[3] == 1.f);
	assert(geom.indices[2] == 2);

	// Scan without manifest should still find the cut json.
	fs::remove(root / "manifest.json");
	std::vector<CutSpec> scanned = listCuts(root.string(), -1, &err);
	assert(err.empty());
	assert(scanned.size() == 1);
	assert(scanned[0].cut_id == "spot_stock_cfg0_thr2");
}

static void testTimingsBatchJson()
{
	TimingsBatch batch;
	batch.gpu = "NVIDIA GeForce RTX 3060";
	batch.repeats_default = 30;
	batch.warmup = 5;
	batch.pipeline_impl = "standalone_atomic_depth";

	FrameTiming t;
	t.cut_id = "spot_stock_cfg0_thr2";
	t.cut_assemble_ms = 1.25f;
	t.curast_visbuffer_pipeline_ms = 2.5f;
	t.full_frame_ms = 3.75f;
	t.num_visible_tris = 12;
	t.stage_counts.numSmall = 10;
	t.stage_counts.numLarge = 2;
	t.stage_counts.numMassive = 0;
	t.resolution[0] = 1920;
	t.resolution[1] = 1080;
	t.gpu = batch.gpu;
	t.repeats = 30;
	batch.timings.push_back(t);

	fs::path out = fs::temp_directory_path() / "curast_timings_test.json";
	std::string err;
	assert(writeTimingsBatch(out.string(), batch, &err));
	assert(err.empty());

	std::ifstream in(out);
	std::string body((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
	assert(body.find("\"schema\": \"curast_timings_batch/v1\"") != std::string::npos);
	assert(body.find("\"schema\": \"curast_frame_timing/v1\"") != std::string::npos);
	assert(body.find("\"cut_assemble_ms\"") != std::string::npos);
	assert(body.find("\"curast_visbuffer_pipeline_ms\"") != std::string::npos);
	assert(body.find("\"full_frame_ms\"") != std::string::npos);
	assert(body.find("\"pipeline_impl\": \"standalone_atomic_depth\"") != std::string::npos);
	assert(body.find("\"flip_vs_ref\": null") != std::string::npos);
	assert(body.find("\"cut_id\": \"spot_stock_cfg0_thr2\"") != std::string::npos);
}

static void testMappedFileLinux()
{
	fs::path p = fs::temp_directory_path() / "mappedfile_oracle_test.bin";
	uint32_t vals[4] = {0x11111111u, 0x22222222u, 0x33333333u, 0x44444444u};
	writeBin(p, vals, sizeof(vals));

	auto file = Mapping::mapFile(p.string());
	assert(file);
	assert(file->data != nullptr);
	assert(file->read<uint32_t>(0) == 0x11111111u);
	assert(file->read<uint32_t>(8) == 0x33333333u);
	const uint32_t* p32 = reinterpret_cast<const uint32_t*>(file->data);
	assert(p32[3] == 0x44444444u);
	file->unmap();
	fs::remove(p);
}

static void testThrFromCutId()
{
	assert(thrFromCutId("spot_stock_cfg0_thr2") == 2);
	assert(thrFromCutId("bunny_diffsimp_cfg12_thr4") == 4);
	assert(thrFromCutId("no_thr_here") < 0);
}

int main()
{
	testMedian();
	testPackPixel();
	testLookAtRasterCenterPixel();
	testCutJsonRoundtrip();
	testTimingsBatchJson();
	testMappedFileLinux();
	testThrFromCutId();
	std::printf("clusterlod_oracle_test: all passed\n");
	return 0;
}
