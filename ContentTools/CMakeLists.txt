cmake_minimum_required(VERSION 3.15)
project(ContentTools)

# 设置C++标准
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
# R3（Windows 首编）：xcrun 只在 Apple 工具链存在。此前无条件执行导致
# Windows 上 MACOSX_PREFIX 为空、CMAKE_OSX_SYSROOT 被置空串、include 列表
# 混入 "/usr/include" 等不存在路径。APPLE 门控后 Windows 分支零 macOS 残留。
if(APPLE)
    execute_process(
            COMMAND xcrun --sdk macosx --show-sdk-path
            OUTPUT_VARIABLE MACOSX_PREFIX
            OUTPUT_STRIP_TRAILING_WHITESPACE
        )
    set(CMAKE_OSX_SYSROOT "${MACOSX_PREFIX}")
endif()

# 添加源文件
set(PROJECTION_SOURCES
    ContentTools.cpp
    FbxImporter.cpp
    Geometry.cpp
    GltfImporter.cpp
    SceneImport.cpp
    SceneImport.h
    NormalMapIdentification.cpp
    ObjImporter.cpp
    PrimitiveMesh.cpp
    TextureImporter.cpp
    FbxImporter.h
    Geometry.h
    GltfImporter.h
    ObjImporter.h
    PrimitiveMesh.h
    NormalMapIdentification.h
    # character-animation S1：双格式骨骼/蒙皮/动画导入（FbxSkeletal 在有 FBX
    # SDK 的平台经 target_sources 追加）
    SkeletalTypes.h
    SkeletalTypes.cpp
    GltfSkeletal.cpp
    # glTF 解析复用引擎自研无异常 JSON 解析器（单一事实源，见 PfxJson.h 头注释）
    ${CMAKE_SOURCE_DIR}/Engine/ParticleFX/core/PfxJson.cpp
    # Phase 1 asset pipeline shared sources (M2)
    common/SDF.h
    common/SDF.cpp
    common/CardBake.h
    common/CardBake.cpp
    common/CardSurfaceBake.h
    common/CardSurfaceBake.cpp
    common/ProcessableMesh.h
    common/ProcessableMesh.cpp
    common/ErrorReport.h
    common/PipelineTypes.h
    common/MeshConverters.h
    common/MeshConverters.cpp
)

set(MESHOPT_DIR "${CMAKE_SOURCE_DIR}/third_party/meshoptimizer/src")

# 检查meshoptimizer是否存在
if(NOT EXISTS "${MESHOPT_DIR}/meshoptimizer.h")
    message(FATAL_ERROR "meshoptimizer submodule not found at ${MESHOPT_DIR}. Please run 'git submodule update --init --recursive'.")
endif()

# ---------------------------------------------------------------------------
# Phase 1 AI asset pipeline submodules (see Docs/completed/2026-08-07-asset-pipeline-
# phase1-library-survey.md and ~/.claude/plans/memoized-dancing-boot.md).
# ---------------------------------------------------------------------------
set(PHASE1_SUBMODULES
    "third_party/eigen/Eigen/Dense"
    "third_party/libigl/include/igl/igl_inline.h"
    "third_party/pmp-library/CMakeLists.txt"
    "third_party/VHACD/src/VHACD_Lib/public/VHACD.h"
    "third_party/xatlas/source/xatlas/xatlas.h"
)
foreach(_submod_path IN LISTS PHASE1_SUBMODULES)
    if(NOT EXISTS "${CMAKE_SOURCE_DIR}/${_submod_path}")
        message(FATAL_ERROR "Phase 1 submodule missing: ${_submod_path}. "
            "Run 'git submodule update --init --recursive'.")
    endif()
endforeach()

set(MESHOPT_SOURCES
    ${MESHOPT_DIR}/meshoptimizer.h
    ${MESHOPT_DIR}/allocator.cpp
    ${MESHOPT_DIR}/clusterizer.cpp
    ${MESHOPT_DIR}/indexanalyzer.cpp
    ${MESHOPT_DIR}/indexcodec.cpp
    ${MESHOPT_DIR}/indexgenerator.cpp
    ${MESHOPT_DIR}/overdrawoptimizer.cpp
    ${MESHOPT_DIR}/partition.cpp
    ${MESHOPT_DIR}/quantization.cpp
    ${MESHOPT_DIR}/rasterizer.cpp
    ${MESHOPT_DIR}/simplifier.cpp
    ${MESHOPT_DIR}/spatialorder.cpp
    ${MESHOPT_DIR}/stripifier.cpp
    ${MESHOPT_DIR}/vcacheoptimizer.cpp
    ${MESHOPT_DIR}/vertexcodec.cpp
    ${MESHOPT_DIR}/vertexfilter.cpp
    ${MESHOPT_DIR}/vfetchoptimizer.cpp
    ${MESHOPT_DIR}/meshletutils.cpp
    ${MESHOPT_DIR}/meshletcodec.cpp
)

set(CONTENT_TOOLS_SOURCES
    ${PROJECTION_SOURCES}
    ${MESHOPT_SOURCES}
)

# 调试信息
message(STATUS "ContentTools Sources: ${CONTENT_TOOLS_SOURCES}")

# 添加头文件目录
include_directories(
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_SOURCE_DIR}/Engine
    ${CMAKE_SOURCE_DIR}/Engine/Common
    ${MESHOPT_DIR}
    ${CMAKE_SOURCE_DIR}/OSAPI/MAC/
    ${MACOSX_PREFIX}/usr/include
    ${MACOSX_PREFIX}/System/Library/Frameworks
    # Phase 1 asset pipeline: header-only Eigen + libigl core (no [cgal]).
    ${CMAKE_SOURCE_DIR}/third_party/eigen
    ${CMAKE_SOURCE_DIR}/third_party/libigl/include
)

# Phase 1: PMP Library compiled static lib (repair / remesh / subdivide).
# Disable everything we don't need before add_subdirectory.
set(PMP_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
set(PMP_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(PMP_BUILD_DOCS OFF CACHE BOOL "" FORCE)
set(PMP_BUILD_VIS OFF CACHE BOOL "" FORCE)
set(PMP_STRICT_COMPILATION OFF CACHE BOOL "" FORCE)
add_subdirectory(${CMAKE_SOURCE_DIR}/third_party/pmp-library ${CMAKE_BINARY_DIR}/pmp-library EXCLUDE_FROM_ALL)

# 创建库
add_library(${PROJECT_NAME} SHARED ${CONTENT_TOOLS_SOURCES})

# Phase 1 atomic modules. CMakeLists.txt are M1 stubs; M3-M7 populates
# each with module sources (Repair / Remesh / Subdivide / UVAtlas / Lod /
# Meshlet / Collision).
add_subdirectory(modules/repair)
add_subdirectory(modules/remesh)
add_subdirectory(modules/subdivide)
add_subdirectory(modules/uvatlas)
add_subdirectory(modules/lod)
add_subdirectory(modules/meshlet)
add_subdirectory(modules/cluster_dag)
add_subdirectory(modules/collision)
add_subdirectory(modules/derive_attributes)

# Phase 1 M8: pipeline orchestration layer (AssetPipeline + SceneBlobWriter).
add_subdirectory(pipeline)

# Compose Phase 1 module static libs into the SHARED ContentTools dylib.
# Each module exposes its symbols as PUBLIC so callers of the dylib can
# reach them.
target_link_libraries(${PROJECT_NAME} PRIVATE
    contenttools_repair
    contenttools_remesh
    contenttools_subdivide
    contenttools_uvatlas
    contenttools_lod
    contenttools_meshlet
    contenttools_cluster_dag
    contenttools_collision
    contenttools_derive
    contenttools_pipeline
)

# 平台特定设置
if(WIN32)
    # Windows平台设置
    target_sources(${PROJECT_NAME} PRIVATE FbxSkeletal.cpp)
    target_compile_definitions(${PROJECT_NAME} PRIVATE
        _WINDOWS
        _USRDLL
        _HAS_EXCEPTIONS=0
        UNICODE
        _UNICODE
    )
    
    # 查找FBX SDK
    find_package(FBX REQUIRED)
    target_include_directories(${PROJECT_NAME} PRIVATE ${FBX_INCLUDE_DIRS})
    target_link_libraries(${PROJECT_NAME} PRIVATE ${FBX_LIBRARIES})
    
    # 查找DirectXTex
    find_package(DirectXTex REQUIRED)
    target_include_directories(${PROJECT_NAME} PRIVATE ${DirectXTex_INCLUDE_DIRS})
    target_link_libraries(${PROJECT_NAME} PRIVATE ${DirectXTex_LIBRARIES})

elseif(APPLE)
    target_compile_definitions(${PROJECT_NAME} PRIVATE
        APPLE
        __APPLE__
    )

    # 查找必要的框架
    find_library(FOUNDATION_LIBRARY Foundation)
    find_library(COCOA_LIBRARY Cocoa)

    if(FBX_SDK_FOUND)
        target_sources(${PROJECT_NAME} PRIVATE FbxSkeletal.cpp)

        # 动态查找 FBX SDK 库
        # FBX SDK 2020.x on macOS ships libs at lib/clang/{debug,release}/fbxsdk.dylib
        # (the clang/ tier was introduced in 2020.2+). Older builds and the .pkg
        # installer-only layout use lib/{debug,release}/ directly, so we probe
        # both. PATH_SUFFIXES order matters — clang/ first matches 2020.2+
        # installs, the bare fallback catches everything else.
        find_library(FBX_LIB_DEBUG
            NAMES fbxsdk
            HINTS ${FBX_SDK_ROOT}/lib
            PATH_SUFFIXES clang/debug clang/release debug release
            NO_DEFAULT_PATH
        )

        find_library(FBX_LIB_RELEASE
            NAMES fbxsdk
            HINTS ${FBX_SDK_ROOT}/lib
            PATH_SUFFIXES clang/release clang/debug release debug
            NO_DEFAULT_PATH
        )

        if (NOT FBX_LIB_DEBUG OR NOT FBX_LIB_RELEASE)
            message(FATAL_ERROR "Could not find FBX SDK libraries under ${FBX_SDK_ROOT}/lib. "
                "Tried lib/{clang/debug,clang/release,debug,release}.")
        endif()

        # Use the resolved paths from find_library (which point at the actual
        # libfbxsdk.dylib in clang/debug/clang/release) instead of -lfbxsdk,
        # which the linker can't find without LIBRARY_PATH set.
        target_link_libraries(${PROJECT_NAME} PRIVATE
            debug ${FBX_LIB_DEBUG}
            optimized ${FBX_LIB_RELEASE}
        )
    else()
        message(STATUS "ContentTools: FBX SDK unavailable — building with stub ImportFbx/ImportFbxSkeletal (glTF/OBJ active)")
    endif()

    find_library(METAL_LIBRARY Metal)
    find_library(METALKIT_LIBRARY MetalKit)
    find_library(QUARTZ_CORE_LIBRARY QuartzCore)

    target_link_libraries(${PROJECT_NAME} 
        PRIVATE 
        ${FOUNDATION_LIBRARY}
        ${COCOA_LIBRARY}
        ${METAL_LIBRARY}
        ${METALKIT_LIBRARY}
        ${QUARTZ_CORE_LIBRARY}

        "-framework CoreGraphics"
        "-framework ImageIO"
    )
    # 为 FBX SDK 禁用特定警告
    target_compile_options(${PROJECT_NAME} PRIVATE
        -Wno-deprecated-declarations
        -Wno-unused-parameter
        -Wno-deprecated-copy
        -Wno-unknown-pragmas
        -std=c++17
        -stdlib=libc++
    )

else()
    # Linux/MacOS平台设置
    target_compile_definitions(${PROJECT_NAME} PRIVATE
        LINUX
    )
    
    # 查找OpenGL
    # find_package(OpenGL REQUIRED)
    # target_include_directories(${PROJECT_NAME} PRIVATE ${OPENGL_INCLUDE_DIRS})
    # target_link_libraries(${PROJECT_NAME} PRIVATE ${OPENGL_LIBRARIES})
endif()

# Phase 1 unit tests (M2.6+) and skeletal importer tests. Added after platform
# SDK discovery so WIN32 (FBX_INCLUDE_DIRS/FBX_LIBRARIES) and APPLE
# (FBX_LIB_DEBUG/FBX_LIB_RELEASE) are populated before tests configure.
add_subdirectory(tests)

# 编译器选项
target_compile_options(${PROJECT_NAME} PRIVATE
    $<$<CXX_COMPILER_ID:MSVC>:
        /W4
        /MP
        /permissive-
        /fp:fast
        /GR-
    >
    $<$<NOT:$<CXX_COMPILER_ID:MSVC>>:
        -Wall
        -Wextra
        -fPIC
        -Wno-uninitialized-const-reference
    >
)

# 链接选项
target_link_options(${PROJECT_NAME} PRIVATE
    $<$<CXX_COMPILER_ID:MSVC>:
        /DEBUG
        /INCREMENTAL
    >
)

# 安装目标
install(TARGETS ${PROJECT_NAME}
    RUNTIME DESTINATION bin
    LIBRARY DESTINATION lib
    ARCHIVE DESTINATION lib
)

# CLI Tool for converting FBX to intermediate binary format
if(APPLE OR UNIX)
    add_executable(ContentToolsCLI main.cpp)
    
    target_include_directories(ContentToolsCLI PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}
        ${CMAKE_SOURCE_DIR}/Engine
        ${CMAKE_SOURCE_DIR}/Engine/Common
        ${MESHOPT_DIR}
        ${CMAKE_SOURCE_DIR}/OSAPI/MAC/
    )

    target_link_libraries(ContentToolsCLI PRIVATE ${PROJECT_NAME})
    
    if(APPLE)
        target_compile_options(ContentToolsCLI PRIVATE -std=c++17 -stdlib=libc++)
    endif()
endif()
# =============================================================================
# pfx_converter — PFX 离线缓存转换器（Alembic → .pcache；架构文档 §5/N4）
# 离线工具：链接 vendored Alembic/Imath；运行时（libEngine）零第三方依赖。
#
# 2026-11-03 R2（Windows 首编）：pfx_converter 此前在所有平台无条件配置，
# 而 find_package(TBB) 只给了 third_party/TBB/Mac 的 vendored 路径——
# Windows 上 BUILD_CONTENT_TOOLS=ON 时 configure 直接失败（用户报告的
# "TBB 配置引用了 macOS 路径"）。真正的平台约束比 TBB 更深：Alembic/
# Imath/OpenVDB 只有 vendored Mac 预编译（third_party/{Alembic,OpenVDB}/Mac，
# 按绝对路径链接 .dylib），Windows 没有对应二进制——本阶段 pfx_converter
# 仅 APPLE 构建，其他平台显式跳过。Windows 侧 TBB/Alembic/OpenVDB 的
# 接线方案（含已实测的 oneTBB Windows 预编译包版本+SHA256 pin）见
# Docs/RHI/D3D12_Windows_Integration_Runbook.md 的 ContentTools 章节；
# APPLE 分支行为零变化（同一路径、同一 REQUIRED、同一 RPATH）。
# =============================================================================
option(PRIMAL_BUILD_PFX_CONVERTER "Build pfx_converter offline Alembic/VDB tool (macOS requires Homebrew boost/tbb)" ON)
if(APPLE AND PRIMAL_BUILD_PFX_CONVERTER)
    # vendored libopenvdb.dylib dynamically references Homebrew's boost and tbb.
    # Skip pfx_converter gracefully on fresh Macs that haven't installed them.
    if(EXISTS "/opt/homebrew/opt/boost/lib/libboost_iostreams.dylib"
       AND EXISTS "/opt/homebrew/opt/tbb/lib/libtbb.12.dylib")
        add_executable(pfx_converter
            pipeline/PfxCacheConvert.cpp
            pipeline/PfxCacheConvertVdb.cpp
            pipeline/PfxCacheConvertMain.cpp
        )
        find_package(TBB CONFIG REQUIRED
            PATHS ${CMAKE_SOURCE_DIR}/third_party/TBB/Mac/lib/cmake/TBB
            NO_DEFAULT_PATH)
        target_include_directories(pfx_converter PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}
            ${CMAKE_SOURCE_DIR}
            ${CMAKE_SOURCE_DIR}/third_party/Alembic/Mac/include
            ${CMAKE_SOURCE_DIR}/third_party/Alembic/Mac/include/Imath
            ${CMAKE_SOURCE_DIR}/third_party/OpenVDB/Mac/include
            ${CMAKE_SOURCE_DIR}/third_party/TBB/Mac/include
            /opt/homebrew/include
        )
        target_link_libraries(pfx_converter PRIVATE
            ${CMAKE_SOURCE_DIR}/third_party/Alembic/Mac/lib/libAlembic.dylib
            ${CMAKE_SOURCE_DIR}/third_party/Alembic/Mac/lib/libImath-3_1.dylib
            ${CMAKE_SOURCE_DIR}/third_party/OpenVDB/Mac/lib/libopenvdb.dylib
            TBB::tbb
        )
        if(PRIMAL_ISOLATED_OUTPUTS AND APPLE)
            set(PRIMAL_PFX_OUTPUT_DIR "${CMAKE_RUNTIME_OUTPUT_DIRECTORY}")
        else()
            set(PRIMAL_PFX_OUTPUT_DIR "${CMAKE_SOURCE_DIR}/${CMAKE_SYSTEM_NAME}/$<CONFIG>/")
        endif()
        set_target_properties(pfx_converter PROPERTIES
            RUNTIME_OUTPUT_DIRECTORY "${PRIMAL_PFX_OUTPUT_DIR}"
            BUILD_RPATH "${CMAKE_SOURCE_DIR}/third_party/Alembic/Mac/lib;${CMAKE_SOURCE_DIR}/third_party/TBB/Mac/lib;${CMAKE_SOURCE_DIR}/third_party/OpenVDB/Mac/lib"
            INSTALL_RPATH "${CMAKE_SOURCE_DIR}/third_party/Alembic/Mac/lib;${CMAKE_SOURCE_DIR}/third_party/TBB/Mac/lib;${CMAKE_SOURCE_DIR}/third_party/OpenVDB/Mac/lib"
        )
    else()
        message(STATUS "pfx_converter skipped: Homebrew boost/tbb not found (install with 'brew install boost tbb' if you need Alembic/VDB conversion)")
    endif()
elseif(APPLE)
    message(STATUS "pfx_converter skipped (-DPRIMAL_BUILD_PFX_CONVERTER=OFF)")
else()
    message(STATUS "pfx_converter skipped on ${CMAKE_SYSTEM_NAME}: vendored "
        "Alembic/Imath/OpenVDB binaries are macOS-only (see "
        "Docs/RHI/D3D12_Windows_Integration_Runbook.md — ContentTools/TBB chapter)")
endif()
