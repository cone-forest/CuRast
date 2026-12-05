cmake_minimum_required(VERSION 3.18)

# Standalone: cmake -S tools/clusterlod_oracle -B build/oracle
# Or via root: -DCURAST_BUILD_CLUSTERLOD_ORACLE=ON (default ON)
if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
	project(clusterlod_oracle LANGUAGES CXX)
	set(CURAST_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../..")
else()
	set(CURAST_ROOT "${CMAKE_SOURCE_DIR}")
endif()

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

add_executable(clusterlod_oracle_test test_cut_io.cpp)
target_include_directories(clusterlod_oracle_test PRIVATE
	${CMAKE_CURRENT_SOURCE_DIR}
	${CURAST_ROOT}/src
	${CURAST_ROOT}/libs
)
if(UNIX)
	target_compile_definitions(clusterlod_oracle_test PRIVATE _FILE_OFFSET_BITS=64)
endif()

include(CheckLanguage)
check_language(CUDA)
if(CMAKE_CUDA_COMPILER)
	enable_language(CUDA)
	set(CMAKE_CUDA_STANDARD 17)
	if(NOT CMAKE_CUDA_ARCHITECTURES)
		# 86 = RTX 3060 (Vast target); 75/89 for nearby boxes
		set(CMAKE_CUDA_ARCHITECTURES 75 86 89)
	endif()

	add_executable(clusterlod_oracle clusterlod_oracle.cu)
	target_include_directories(clusterlod_oracle PRIVATE
		${CMAKE_CURRENT_SOURCE_DIR}
		${CURAST_ROOT}/src
		${CURAST_ROOT}/libs
	)
	set_target_properties(clusterlod_oracle PROPERTIES
		CUDA_SEPARABLE_COMPILATION OFF
		RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
	)
	target_compile_options(clusterlod_oracle PRIVATE
		$<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr>
	)
	message(STATUS "clusterlod_oracle: CUDA compiler ${CMAKE_CUDA_COMPILER}")
else()
	message(WARNING "clusterlod_oracle: CUDA toolkit not found; GPU binary skipped. Host test clusterlod_oracle_test still builds.")
endif()
