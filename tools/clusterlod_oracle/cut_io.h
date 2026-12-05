#pragma once

// clusterlod_cut_export/v1 loader and curast_timings_batch/v1 writer.
// Layout matches meshoptimizer research/clusterlod_curast_hook.h.

#include "oracle_math.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#include "third_party/json/json.hpp"

namespace fs = std::filesystem;
using nlohmann::json;

static const char kCutExportSchema[] = "clusterlod_cut_export/v1";
static const char kFrameTimingSchema[] = "curast_frame_timing/v1";
static const char kTimingsBatchSchema[] = "curast_timings_batch/v1";
static const char kPipelineImplStandalone[] = "standalone_atomic_depth";
static const char kPipelineImplVisbuffer[] = "curast_visbuffer";

struct CutSpec
{
	std::string cut_id;
	std::string json_rel;
	std::string positions_rel;
	std::string indices_rel;
	std::string mesh;
	std::string method;
	int config_id = 0;
	int thr_px = -1;
	int resolution[2] = {1920, 1080};
	float fovy_deg = 45.f;
	float znear = 0.01f;
	float proj_px = 0.f;
	float eye[3] = {0.f, 0.f, 1.f};
	float lookat[3] = {0.f, 0.f, 0.f};
	bool has_lookat = false;
	// Exported CPU graph-cut assemble time from meshoptimizer (preferred for full_frame_ms).
	bool has_exported_cut_assemble_ms = false;
	float exported_cut_assemble_ms = 0.f;
	int triangle_count = 0;
	int vertex_count = 0;
};

struct CutGeom
{
	std::vector<float> positions;
	std::vector<uint32_t> indices;
	int vertex_count = 0;
	int triangle_count = 0;
};

struct FrameTiming
{
	std::string cut_id;
	float cut_assemble_ms = 0.f;
	float curast_visbuffer_pipeline_ms = 0.f;
	float full_frame_ms = 0.f;
	// Host file load + H2D only (not graph cut). Reported for transparency when
	// cut_assemble_ms comes from the export.
	float upload_h2d_ms = 0.f;
	bool cut_assemble_from_export = false;
	int num_visible_tris = 0;
	OracleStageCounts stage_counts = {};
	int resolution[2] = {1920, 1080};
	std::string gpu;
	int repeats = 0;
};

struct TimingsBatch
{
	std::string gpu;
	int repeats_default = 30;
	int warmup = 5;
	std::string pipeline_impl = kPipelineImplStandalone;
	std::vector<FrameTiming> timings;
};

inline std::string jsonEscape(const std::string& s)
{
	std::string o;
	o.reserve(s.size());
	for (char c : s)
	{
		if (c == '"' || c == '\\')
		{
			o.push_back('\\');
			o.push_back(c);
		}
		else if (c == '\n')
			o += "\\n";
		else
			o.push_back(c);
	}
	return o;
}

inline bool parseCutJson(const fs::path& json_path, const fs::path& export_root, CutSpec* out, std::string* err)
{
	std::ifstream in(json_path);
	if (!in)
	{
		if (err)
			*err = "failed to open " + json_path.string();
		return false;
	}
	json j;
	try
	{
		in >> j;
	}
	catch (const std::exception& e)
	{
		if (err)
			*err = std::string("json parse: ") + e.what();
		return false;
	}

	out->json_rel = fs::relative(json_path, export_root).generic_string();
	out->cut_id = json_path.stem().string();
	if (j.contains("mesh") && j["mesh"].is_string())
		out->mesh = j["mesh"].get<std::string>();
	if (j.contains("method") && j["method"].is_string())
		out->method = j["method"].get<std::string>();
	if (j.contains("config_id"))
		out->config_id = j["config_id"].get<int>();
	if (j.contains("thr_px"))
		out->thr_px = j["thr_px"].get<int>();
	else
		out->thr_px = thrFromCutId(out->cut_id);
	if (j.contains("resolution") && j["resolution"].is_array() && j["resolution"].size() >= 2)
	{
		out->resolution[0] = j["resolution"][0].get<int>();
		out->resolution[1] = j["resolution"][1].get<int>();
	}
	if (j.contains("fovy_deg"))
		out->fovy_deg = j["fovy_deg"].get<float>();
	if (j.contains("znear"))
		out->znear = j["znear"].get<float>();
	if (j.contains("proj_px"))
		out->proj_px = j["proj_px"].get<float>();
	if (j.contains("eye") && j["eye"].is_array() && j["eye"].size() >= 3)
	{
		out->eye[0] = j["eye"][0].get<float>();
		out->eye[1] = j["eye"][1].get<float>();
		out->eye[2] = j["eye"][2].get<float>();
	}
	if (j.contains("lookat") && j["lookat"].is_array() && j["lookat"].size() >= 3)
	{
		out->lookat[0] = j["lookat"][0].get<float>();
		out->lookat[1] = j["lookat"][1].get<float>();
		out->lookat[2] = j["lookat"][2].get<float>();
		out->has_lookat = true;
	}
	if (j.contains("timing") && j["timing"].is_object())
	{
		const json& t = j["timing"];
		if (t.contains("cut_assemble_ms") && t["cut_assemble_ms"].is_number())
		{
			out->has_exported_cut_assemble_ms = true;
			out->exported_cut_assemble_ms = t["cut_assemble_ms"].get<float>();
		}
	}
	if (j.contains("triangle_count"))
		out->triangle_count = j["triangle_count"].get<int>();
	if (j.contains("vertex_count"))
		out->vertex_count = j["vertex_count"].get<int>();

	auto rel_or = [&](const char* key, const std::string& fallback) {
		if (j.contains(key) && j[key].is_string())
			return j[key].get<std::string>();
		return fallback;
	};
	out->positions_rel = rel_or("positions_file", "cuts/" + out->cut_id + ".pos.f32");
	out->indices_rel = rel_or("indices_file", "cuts/" + out->cut_id + ".idx.u32");
	return true;
}

inline std::vector<CutSpec> listCuts(const std::string& export_dir, int filter_thr, std::string* err)
{
	std::vector<CutSpec> cuts;
	fs::path root(export_dir);
	if (!fs::exists(root))
	{
		if (err)
			*err = "cuts dir does not exist: " + export_dir;
		return cuts;
	}

	fs::path manifest = root / "manifest.json";
	std::vector<fs::path> json_paths;
	if (fs::exists(manifest))
	{
		std::ifstream in(manifest);
		json j;
		try
		{
			in >> j;
		}
		catch (const std::exception& e)
		{
			if (err)
				*err = std::string("manifest parse: ") + e.what();
			return cuts;
		}
		if (j.contains("cuts") && j["cuts"].is_array())
		{
			for (const auto& c : j["cuts"])
			{
				if (c.contains("json") && c["json"].is_string())
					json_paths.push_back(root / c["json"].get<std::string>());
			}
		}
	}

	if (json_paths.empty())
	{
		fs::path cuts_dir = root / "cuts";
		if (!fs::exists(cuts_dir))
			cuts_dir = root;
		if (fs::exists(cuts_dir))
		{
			for (auto& ent : fs::directory_iterator(cuts_dir))
			{
				if (ent.path().extension() == ".json")
					json_paths.push_back(ent.path());
			}
		}
		std::sort(json_paths.begin(), json_paths.end());
	}

	for (const auto& jp : json_paths)
	{
		CutSpec spec;
		std::string perr;
		if (!parseCutJson(jp, root, &spec, &perr))
		{
			if (err && err->empty())
				*err = perr;
			continue;
		}
		if (filter_thr >= 0 && spec.thr_px != filter_thr)
			continue;
		cuts.push_back(spec);
	}
	return cuts;
}

inline bool loadCutGeom(const std::string& export_dir, const CutSpec& spec, CutGeom* geom, std::string* err)
{
	fs::path root(export_dir);
	fs::path pos_path = root / spec.positions_rel;
	fs::path idx_path = root / spec.indices_rel;

	std::ifstream pos(pos_path, std::ios::binary);
	if (!pos)
	{
		if (err)
			*err = "failed to open " + pos_path.string();
		return false;
	}
	pos.seekg(0, std::ios::end);
	std::streamoff pos_bytes = pos.tellg();
	pos.seekg(0, std::ios::beg);
	if (pos_bytes < 0 || (pos_bytes % sizeof(float)) != 0)
	{
		if (err)
			*err = "invalid positions file " + pos_path.string();
		return false;
	}
	size_t nfloat = size_t(pos_bytes) / sizeof(float);
	geom->positions.resize(nfloat);
	if (nfloat && !pos.read(reinterpret_cast<char*>(geom->positions.data()), pos_bytes))
	{
		if (err)
			*err = "short read " + pos_path.string();
		return false;
	}
	geom->vertex_count = int(nfloat / 3);

	std::ifstream idx(idx_path, std::ios::binary);
	if (!idx)
	{
		if (err)
			*err = "failed to open " + idx_path.string();
		return false;
	}
	idx.seekg(0, std::ios::end);
	std::streamoff idx_bytes = idx.tellg();
	idx.seekg(0, std::ios::beg);
	if (idx_bytes < 0 || (idx_bytes % sizeof(uint32_t)) != 0)
	{
		if (err)
			*err = "invalid indices file " + idx_path.string();
		return false;
	}
	size_t nidx = size_t(idx_bytes) / sizeof(uint32_t);
	geom->indices.resize(nidx);
	if (nidx && !idx.read(reinterpret_cast<char*>(geom->indices.data()), idx_bytes))
	{
		if (err)
			*err = "short read " + idx_path.string();
		return false;
	}
	geom->triangle_count = int(nidx / 3);
	return true;
}

inline bool writeTimingsBatch(const std::string& path, const TimingsBatch& batch, std::string* err)
{
	FILE* js = fopen(path.c_str(), "wb");
	if (!js)
	{
		if (err)
			*err = "failed to write " + path;
		return false;
	}

	fprintf(js, "{\n");
	fprintf(js, "  \"schema\": \"%s\",\n", kTimingsBatchSchema);
	fprintf(js, "  \"gpu\": \"%s\",\n", jsonEscape(batch.gpu).c_str());
	fprintf(js, "  \"repeats_default\": %d,\n", batch.repeats_default);
	fprintf(js, "  \"warmup\": %d,\n", batch.warmup);
	fprintf(js, "  \"pipeline_impl\": \"%s\",\n", jsonEscape(batch.pipeline_impl).c_str());
	fprintf(js, "  \"timings\": [\n");
	for (size_t i = 0; i < batch.timings.size(); ++i)
	{
		const FrameTiming& t = batch.timings[i];
		fprintf(js, "    {\n");
		fprintf(js, "      \"schema\": \"%s\",\n", kFrameTimingSchema);
		fprintf(js, "      \"cut_id\": \"%s\",\n", jsonEscape(t.cut_id).c_str());
		fprintf(js, "      \"cut_assemble_ms\": %.6g,\n", t.cut_assemble_ms);
		fprintf(js, "      \"cut_assemble_from_export\": %s,\n", t.cut_assemble_from_export ? "true" : "false");
		fprintf(js, "      \"upload_h2d_ms\": %.6g,\n", t.upload_h2d_ms);
		fprintf(js, "      \"curast_visbuffer_pipeline_ms\": %.6g,\n", t.curast_visbuffer_pipeline_ms);
		fprintf(js, "      \"full_frame_ms\": %.6g,\n", t.full_frame_ms);
		fprintf(js, "      \"num_visible_tris\": %d,\n", t.num_visible_tris);
		fprintf(js, "      \"stage_counts\": {\"numSmall\": %u, \"numLarge\": %u, \"numMassive\": %u},\n",
			t.stage_counts.numSmall, t.stage_counts.numLarge, t.stage_counts.numMassive);
		fprintf(js, "      \"resolution\": [%d, %d],\n", t.resolution[0], t.resolution[1]);
		fprintf(js, "      \"gpu\": \"%s\",\n", jsonEscape(t.gpu.empty() ? batch.gpu : t.gpu).c_str());
		fprintf(js, "      \"repeats\": %d,\n", t.repeats);
		fprintf(js, "      \"flip_vs_ref\": null,\n");
		fprintf(js, "      \"pipeline_impl\": \"%s\"\n", jsonEscape(batch.pipeline_impl).c_str());
		fprintf(js, "    }%s\n", (i + 1 < batch.timings.size()) ? "," : "");
	}
	fprintf(js, "  ]\n");
	fprintf(js, "}\n");
	fclose(js);
	return true;
}
