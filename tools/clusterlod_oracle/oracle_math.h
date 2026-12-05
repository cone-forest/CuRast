#pragma once

// Host/device raster math for the standalone clusterlod oracle.
// Matches CuRast visbuffer conventions where cheap:
//   view looks down -Z, depth = -view.z, NDC xy in [-1,1], uint64 pack is
//   (28-bit positive depth bits << 33) | triangle id  (see pack_pixel).
// Stage buckets use the same fragment-bbox thresholds as HostDeviceInterface.h.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

#ifndef ORACLE_HD
#ifdef __CUDACC__
#define ORACLE_HD __host__ __device__
#else
#define ORACLE_HD
#endif
#endif

static constexpr uint32_t ORACLE_THRESHOLD_SMALL = 128;
static constexpr uint32_t ORACLE_THRESHOLD_LARGE = 4096;

// Matches kernel_clearFramebuffer in resolve.cu (not DEFAULT_PIXEL's <<32 inf).
// High bits must exceed any pack_pixel value (udepth << 33) so atomicMin works.
static constexpr uint64_t ORACLE_CLEAR_PIXEL = 0xFFFFFFF000000000ULL;

struct OracleAabb
{
	float min[3];
	float max[3];
};

struct OracleView
{
	float world_view[16]; // column-major, like OpenGL/GLM
	float f;              // cot(fovy/2) == proj[1][1]
	float aspect;
	float znear;
	int width;
	int height;
};

struct OracleStageCounts
{
	uint32_t numSmall;
	uint32_t numLarge;
	uint32_t numMassive;
};

ORACLE_HD inline uint64_t oraclePackPixel(float depth, uint64_t triangle_id)
{
	uint32_t udepth;
#if defined(__CUDA_ARCH__)
	udepth = __float_as_uint(depth);
#else
	std::memcpy(&udepth, &depth, sizeof(udepth));
#endif
	udepth = udepth & 0b01111111'11111111'11111111'11111000u;
#if defined(__CUDA_ARCH__)
	if (!isfinite(depth))
#else
	if (!std::isfinite(depth))
#endif
		udepth = 0b01111111'11111111'11111111'11111000u;
	return (uint64_t(udepth) << 33) | (triangle_id & 0x1ffffffffull);
}

ORACLE_HD inline void oracleUnpackPixel(uint64_t packed, float* depth, uint64_t* triangle_id)
{
	uint32_t udepth = uint32_t(packed >> 33);
	udepth = udepth & 0b01111111'11111111'11111111'11111000u;
	if (udepth == 0b01111111'11111111'11111111'11111000u)
	{
		*depth = INFINITY;
	}
	else
	{
#if defined(__CUDA_ARCH__)
		*depth = __uint_as_float(udepth);
#else
		std::memcpy(depth, &udepth, sizeof(udepth));
#endif
	}
	*triangle_id = packed & 0x1ffffffffull;
}

inline float oracleMedian(std::vector<float> values)
{
	if (values.empty())
		return 0.f;
	std::sort(values.begin(), values.end());
	size_t n = values.size();
	if (n % 2 == 1)
		return values[n / 2];
	return 0.5f * (values[n / 2 - 1] + values[n / 2]);
}

inline int thrFromCutId(const std::string& cut_id)
{
	auto pos = cut_id.rfind("_thr");
	if (pos == std::string::npos || pos + 4 >= cut_id.size())
		return -1;
	try
	{
		return std::stoi(cut_id.substr(pos + 4));
	}
	catch (...)
	{
		return -1;
	}
}

inline OracleAabb oracleAabbFromPositions(const float* xyz, size_t vertex_count)
{
	OracleAabb a;
	a.min[0] = a.min[1] = a.min[2] = 1e30f;
	a.max[0] = a.max[1] = a.max[2] = -1e30f;
	for (size_t i = 0; i < vertex_count; ++i)
	{
		for (int k = 0; k < 3; ++k)
		{
			float v = xyz[i * 3 + k];
			if (v < a.min[k])
				a.min[k] = v;
			if (v > a.max[k])
				a.max[k] = v;
		}
	}
	return a;
}

inline void oracleAabbCenter(const OracleAabb& a, float out[3])
{
	out[0] = 0.5f * (a.min[0] + a.max[0]);
	out[1] = 0.5f * (a.min[1] + a.max[1]);
	out[2] = 0.5f * (a.min[2] + a.max[2]);
}

ORACLE_HD inline void oracleNormalize3(float v[3])
{
	float l = sqrtf(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
	if (l <= 1e-20f)
	{
		v[0] = 0.f;
		v[1] = 0.f;
		v[2] = 1.f;
		return;
	}
	v[0] /= l;
	v[1] /= l;
	v[2] /= l;
}

// Column-major lookAt matching GLM / clusterlod_eval (forward = center-eye, camera looks down -Z).
inline void oracleLookAt(float eye[3], float center[3], float up_in[3], float m[16])
{
	float f[3] = {center[0] - eye[0], center[1] - eye[1], center[2] - eye[2]};
	oracleNormalize3(f);
	float up[3] = {up_in[0], up_in[1], up_in[2]};
	float d = f[0] * up[0] + f[1] * up[1] + f[2] * up[2];
	if (fabsf(d) > 0.99f)
	{
		up[0] = 0.f;
		up[1] = 0.f;
		up[2] = 1.f;
	}
	// s = normalize(cross(f, up))
	float s[3] = {
		f[1] * up[2] - f[2] * up[1],
		f[2] * up[0] - f[0] * up[2],
		f[0] * up[1] - f[1] * up[0],
	};
	oracleNormalize3(s);
	// u = cross(s, f)
	float u[3] = {
		s[1] * f[2] - s[2] * f[1],
		s[2] * f[0] - s[0] * f[2],
		s[0] * f[1] - s[1] * f[0],
	};

	m[0] = s[0];
	m[1] = u[0];
	m[2] = -f[0];
	m[3] = 0.f;
	m[4] = s[1];
	m[5] = u[1];
	m[6] = -f[1];
	m[7] = 0.f;
	m[8] = s[2];
	m[9] = u[2];
	m[10] = -f[2];
	m[11] = 0.f;
	m[12] = -(s[0] * eye[0] + s[1] * eye[1] + s[2] * eye[2]);
	m[13] = -(u[0] * eye[0] + u[1] * eye[1] + u[2] * eye[2]);
	m[14] = (f[0] * eye[0] + f[1] * eye[1] + f[2] * eye[2]);
	m[15] = 1.f;
}

inline OracleView oracleMakeView(
	float eye_x, float eye_y, float eye_z,
	const float center[3],
	float fovy_deg, float znear,
	int width, int height)
{
	OracleView v = {};
	float eye[3] = {eye_x, eye_y, eye_z};
	float c[3] = {center[0], center[1], center[2]};
	float up[3] = {0.f, 1.f, 0.f};
	oracleLookAt(eye, c, up, v.world_view);
	float fovy = fovy_deg * 3.14159265358979323846f / 180.f;
	v.f = 1.f / tanf(fovy * 0.5f);
	v.aspect = (height > 0) ? (float(width) / float(height)) : 1.f;
	v.znear = znear;
	v.width = width;
	v.height = height;
	return v;
}

ORACLE_HD inline void oracleMulPoint(const float m[16], float x, float y, float z, float out[3])
{
	out[0] = m[0] * x + m[4] * y + m[8] * z + m[12];
	out[1] = m[1] * x + m[5] * y + m[9] * z + m[13];
	out[2] = m[2] * x + m[6] * y + m[10] * z + m[14];
}

ORACLE_HD inline void oracleViewToNdc(const float view[3], float f, float aspect, float ndc[3])
{
	float depth = -view[2];
	ndc[0] = (f / aspect) * view[0] / depth;
	ndc[1] = f * view[1] / depth;
	ndc[2] = depth;
}

ORACLE_HD inline void oracleNdcToScreen(const float ndc[3], float width, float height, float screen[2])
{
	screen[0] = (ndc[0] * 0.5f + 0.5f) * width;
	screen[1] = (ndc[1] * 0.5f + 0.5f) * height;
}

ORACLE_HD inline uint32_t oracleStageBucket(int num_fragments)
{
	if (num_fragments <= int(ORACLE_THRESHOLD_SMALL))
		return 0;
	if (num_fragments <= int(ORACLE_THRESHOLD_LARGE))
		return 1;
	return 2;
}

// Raster one triangle into a uint64 depth+id buffer. Host: sequential min.
// Near-plane / behind-camera triangles are skipped (v1; visbuffer stages 2/3 clip them).
ORACLE_HD inline int oracleRasterTriangle(
	float ax, float ay, float az,
	float bx, float by, float bz,
	float cx, float cy, float cz,
	uint32_t tri_id,
	const OracleView& view,
	uint64_t* framebuffer,
	int width,
	int height)
{
	float a_view[3], b_view[3], c_view[3];
	oracleMulPoint(view.world_view, ax, ay, az, a_view);
	oracleMulPoint(view.world_view, bx, by, bz, b_view);
	oracleMulPoint(view.world_view, cx, cy, cz, c_view);

	if (a_view[2] >= -view.znear && b_view[2] >= -view.znear && c_view[2] >= -view.znear)
		return -1; // all behind / at near

	// Skip mixed near-plane cases in v1 (no clip).
	if (a_view[2] > -view.znear || b_view[2] > -view.znear || c_view[2] > -view.znear)
		return -1;

	float a_ndc[3], b_ndc[3], c_ndc[3];
	oracleViewToNdc(a_view, view.f, view.aspect, a_ndc);
	oracleViewToNdc(b_view, view.f, view.aspect, b_ndc);
	oracleViewToNdc(c_view, view.f, view.aspect, c_ndc);

	if (a_ndc[0] > 1.f && b_ndc[0] > 1.f && c_ndc[0] > 1.f)
		return -1;
	if (a_ndc[0] < -1.f && b_ndc[0] < -1.f && c_ndc[0] < -1.f)
		return -1;
	if (a_ndc[1] > 1.f && b_ndc[1] > 1.f && c_ndc[1] > 1.f)
		return -1;
	if (a_ndc[1] < -1.f && b_ndc[1] < -1.f && c_ndc[1] < -1.f)
		return -1;

	// Backface in view space (same sign test as triangles_visbuffer.cu).
	float abx = b_view[0] - a_view[0], aby = b_view[1] - a_view[1], abz = b_view[2] - a_view[2];
	float acx = c_view[0] - a_view[0], acy = c_view[1] - a_view[1], acz = c_view[2] - a_view[2];
	float nx = aby * acz - abz * acy;
	float ny = abz * acx - abx * acz;
	float nz = abx * acy - aby * acx;
	if (a_view[0] * nx + a_view[1] * ny + a_view[2] * nz >= 0.f)
		return -1;

	float a_s[2], b_s[2], c_s[2];
	oracleNdcToScreen(a_ndc, float(width), float(height), a_s);
	oracleNdcToScreen(b_ndc, float(width), float(height), b_s);
	oracleNdcToScreen(c_ndc, float(width), float(height), c_s);

	// Pixel-center samples: offset screen coords by -0.5 like visbuffer.
	a_s[0] -= 0.5f;
	a_s[1] -= 0.5f;
	b_s[0] -= 0.5f;
	b_s[1] -= 0.5f;
	c_s[0] -= 0.5f;
	c_s[1] -= 0.5f;

	float min_x = fminf(a_s[0], fminf(b_s[0], c_s[0]));
	float max_x = fmaxf(a_s[0], fmaxf(b_s[0], c_s[0]));
	float min_y = fminf(a_s[1], fminf(b_s[1], c_s[1]));
	float max_y = fmaxf(a_s[1], fmaxf(b_s[1], c_s[1]));
	min_x = fmaxf(min_x, 0.f);
	max_x = fminf(max_x, float(width - 1));
	min_y = fmaxf(min_y, 0.f);
	max_y = fminf(max_y, float(height - 1));

	int x0 = int(ceilf(min_x));
	int y0 = int(ceilf(min_y));
	int x1 = int(floorf(max_x));
	int y1 = int(floorf(max_y));
	if (x1 < x0 || y1 < y0)
		return -1;

	int size_x = x1 - x0 + 1;
	int size_y = y1 - y0 + 1;
	int num_fragments = size_x * size_y;

	float v_abx = b_s[0] - a_s[0], v_aby = b_s[1] - a_s[1];
	float v_acx = c_s[0] - a_s[0], v_acy = c_s[1] - a_s[1];
	float area = v_abx * v_acy - v_aby * v_acx;
	if (fabsf(area) < 1e-20f)
		return -1;
	float factor = 1.f / area;

	float inv_z_a = 1.f / a_ndc[2];
	float inv_z_b = 1.f / b_ndc[2];
	float inv_z_c = 1.f / c_ndc[2];

	int wrote = 0;
	for (int y = y0; y <= y1; ++y)
	{
		for (int x = x0; x <= x1; ++x)
		{
			float sx = float(x) - a_s[0];
			float sy = float(y) - a_s[1];
			float s = (sx * v_acy - sy * v_acx) * factor;
			float t = (v_abx * sy - v_aby * sx) * factor;
			float w = 1.f - (s + t);
			if (s < 0.f || t < 0.f || w < 0.f)
				continue;
			float inv_depth = w * inv_z_a + s * inv_z_b + t * inv_z_c;
			if (inv_depth <= 0.f)
				continue;
			float depth = 1.f / inv_depth;
			uint64_t packed = oraclePackPixel(depth, tri_id);
			int pixel_id = x + y * width;
			if (pixel_id < 0 || pixel_id >= width * height)
				continue;
#if defined(__CUDA_ARCH__)
			atomicMin((unsigned long long*)&framebuffer[pixel_id], (unsigned long long)packed);
#else
			if (packed < framebuffer[pixel_id])
				framebuffer[pixel_id] = packed;
#endif
			wrote = 1;
		}
	}
	if (!wrote)
		return -1;
	return oracleStageBucket(num_fragments);
}

inline void oracleRasterMeshHost(
	const float* positions,
	const uint32_t* indices,
	uint32_t triangle_count,
	const OracleView& view,
	uint64_t* framebuffer,
	int width,
	int height,
	OracleStageCounts* stages,
	uint32_t* num_visible_tris)
{
	if (stages)
		*stages = {};
	if (num_visible_tris)
		*num_visible_tris = 0;
	for (uint32_t t = 0; t < triangle_count; ++t)
	{
		uint32_t i0 = indices[3 * t + 0];
		uint32_t i1 = indices[3 * t + 1];
		uint32_t i2 = indices[3 * t + 2];
		int bucket = oracleRasterTriangle(
			positions[3 * i0 + 0], positions[3 * i0 + 1], positions[3 * i0 + 2],
			positions[3 * i1 + 0], positions[3 * i1 + 1], positions[3 * i1 + 2],
			positions[3 * i2 + 0], positions[3 * i2 + 1], positions[3 * i2 + 2],
			t, view, framebuffer, width, height);
		if (bucket < 0)
			continue;
		if (num_visible_tris)
			(*num_visible_tris)++;
		if (stages)
		{
			if (bucket == 0)
				stages->numSmall++;
			else if (bucket == 1)
				stages->numLarge++;
			else
				stages->numMassive++;
		}
	}
}
