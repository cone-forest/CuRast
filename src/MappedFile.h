#pragma once

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>

#ifdef _WIN32
	#define NOMINMAX
	#include "windows.h"
#elif defined(__linux__)
	#include <cerrno>
	#include <fcntl.h>
	#include <sys/mman.h>
	#include <sys/stat.h>
	#include <unistd.h>
#endif

using std::shared_ptr;
using namespace std;

namespace Mapping{

// Usage:
//
// // Map file so that OS automatically loads accessed bytes
// auto file = Mapping::mapFile(path);
// 
// // Now load whatever data from anywhere in the file with this helper:
// file->read<uint32_t>(byteOffset);
// 
// // Or use the pointer to the mapped file data, and maybe cast it to whatever you want
// uint32_t* intArray = (uint32_t*)file->data;
//
struct MappedFile{

	string path;
	void* data = nullptr;
	size_t size = 0;

	#ifdef _WIN32
		HANDLE h_file = INVALID_HANDLE_VALUE;
		HANDLE h_mapping = nullptr;
	#elif defined(__linux__)
		int fd = -1;
	#endif

	~MappedFile(){
		unmap();
	}

	void unmap(){
		#ifdef _WIN32
			if(data != nullptr){
				UnmapViewOfFile(data);
				if (h_mapping) CloseHandle(h_mapping);
				if (h_file != INVALID_HANDLE_VALUE) CloseHandle(h_file);
				data = nullptr;
				h_mapping = nullptr;
				h_file = INVALID_HANDLE_VALUE;
			}
		#elif defined(__linux__)
			if(data != nullptr && data != MAP_FAILED){
				munmap(data, size);
				data = nullptr;
			}
			if(fd >= 0){
				close(fd);
				fd = -1;
			}
			size = 0;
		#endif
	}

	template<typename T>
	T read(int64_t byteOffset) {
		uint8_t* buffer_u8 = (uint8_t*)data;

		T value;
		memcpy(&value, buffer_u8 + byteOffset, sizeof(T));

		return value;
	}

};

shared_ptr<MappedFile> mapFile(string path){

	shared_ptr<MappedFile> file = make_shared<MappedFile>();
	file->path = path;

	#ifdef _WIN32
		file->h_file = CreateFileA(
			path.c_str(),
			GENERIC_READ,
			FILE_SHARE_READ,
			nullptr,
			OPEN_EXISTING,
			FILE_ATTRIBUTE_NORMAL,
			nullptr
		);

		if (file->h_file == INVALID_HANDLE_VALUE) {
			fprintf(stderr, "failed to map file %s\n", path.c_str());
			exit(143146);
		}

		file->h_mapping = CreateFileMappingA(
			file->h_file,
			nullptr,
			PAGE_READONLY,
			0,
			0,
			nullptr
		);

		if (!file->h_mapping) {
			fprintf(stderr, "CreateFileMapping failed\n");
			exit(524631);
		}

		file->data = MapViewOfFile(
			file->h_mapping,
			FILE_MAP_READ,
			0,
			0,
			0
		);

		if (!file->data) {
			fprintf(stderr, "MapViewOfFile failed\n");
			exit(642324);
		}

		LARGE_INTEGER sz{};
		if (GetFileSizeEx(file->h_file, &sz)) {
			file->size = size_t(sz.QuadPart);
		}

	#elif defined(__linux__)
		file->fd = open(path.c_str(), O_RDONLY);
		if (file->fd < 0) {
			fprintf(stderr, "failed to map file %s: %s\n", path.c_str(), strerror(errno));
			exit(143146);
		}

		struct stat st{};
		if (fstat(file->fd, &st) != 0) {
			fprintf(stderr, "fstat failed for %s: %s\n", path.c_str(), strerror(errno));
			exit(524631);
		}
		file->size = size_t(st.st_size);

		if (file->size == 0) {
			// mmap of a zero-length file is not useful; leave data null.
			close(file->fd);
			file->fd = -1;
			file->data = nullptr;
			return file;
		}

		file->data = mmap(nullptr, file->size, PROT_READ, MAP_PRIVATE, file->fd, 0);
		if (file->data == MAP_FAILED) {
			fprintf(stderr, "mmap failed for %s: %s\n", path.c_str(), strerror(errno));
			file->data = nullptr;
			exit(642324);
		}

		// Mapping holds the pages; the fd can be closed.
		close(file->fd);
		file->fd = -1;
	#endif

	return file;

}


}
