# EngineShaderBlob.cmake
#
# Builds the engine shaders metallib and the legacy packed blob that
# Engine/Graphics/Metal/MetalShader.cpp::load_engine_shaders expects.
# Driven by build_engine_shader_blob.py which handles the actual
# xcrun metal/metallib calls and binary packing.
#
# Adds one target: BuildEngineShaderBlob
# Outputs to ${CMAKE_BINARY_DIR}/shaders/metal/shaders.metallib
# (the cwd-relative path that load_engine_shaders uses when launched
# from Darwin/<Config>/PrimalEditor_Avalonia)

if(NOT APPLE)
    return()
endif()

set(_ENGINE_SHADERS_DIR "${CMAKE_SOURCE_DIR}/Engine/Graphics/Metal/shaders")
set(_ENGINE_BLOB_OUT_DIR "${CMAKE_BINARY_DIR}/shaders/metal")
set(_ENGINE_BLOB_TEMP     "${CMAKE_BINARY_DIR}/_shader_blob_temp")
set(_ENGINE_METALLIB      "${_ENGINE_BLOB_OUT_DIR}/shaders.metallib")
set(_ENGINE_BLIT_METALLIB "${_ENGINE_BLOB_OUT_DIR}/BlitToDrawable.metallib")
set(_ENGINE_PACKED_BLOB   "${_ENGINE_BLOB_OUT_DIR}/shaders.metallib.packed")

# EditorShaders.metal includes shaders from nested directories. Track every
# Metal source so changing an included lighting/pass file rebuilds the packed
# blob instead of silently continuing to run stale shader code.
file(GLOB_RECURSE _ENGINE_METAL_SHADER_SOURCES CONFIGURE_DEPENDS
    "${_ENGINE_SHADERS_DIR}/*.metal")

file(MAKE_DIRECTORY ${_ENGINE_BLOB_OUT_DIR})

find_package(Python3 COMPONENTS Interpreter REQUIRED)

# iOS 包的 AIR 目标平台必须与真机一致（air64-apple-ios），否则 metallib
# 在设备上 newLibrary 失败；模拟器树必须编 iphonesimulator（设备 AIR 报
# "library was not compiled for the simulator"）；桌面维持 macosx。
if(PRIMAL_IOS)
    if(CMAKE_OSX_SYSROOT MATCHES "iphonesimulator")
        set(_ENGINE_SHADER_SDK "iphonesimulator")
    else()
        set(_ENGINE_SHADER_SDK "iphoneos")
    endif()
else()
    set(_ENGINE_SHADER_SDK "macosx")
endif()

add_custom_command(
    OUTPUT ${_ENGINE_METALLIB} ${_ENGINE_PACKED_BLOB} ${_ENGINE_BLIT_METALLIB}
    COMMAND ${Python3_EXECUTABLE}
        "${CMAKE_SOURCE_DIR}/CMake/build_engine_shader_blob.py"
        --source-dir "${_ENGINE_SHADERS_DIR}"
        --metallib-out "${_ENGINE_METALLIB}"
        --packed-out "${_ENGINE_PACKED_BLOB}"
        --air-temp-dir "${_ENGINE_BLOB_TEMP}"
        --sdk "${_ENGINE_SHADER_SDK}"
    # legacy 引擎 shader 加载器（ContentLoader→MetalShader.cpp）按 9 等份
    # packed 格式消费 engine_shader_paths[] 命中的 "shaders/metal/shaders.metallib"
    # ——桌面 Player 等以构建树为 cwd 的宿主此前读到的是裸 metallib，首 8 字节
    # 被当 entry size 读炸（症状：mode 0 Metal 黑帧，2026-11-26 定位）。
    # 裸 metallib 改名 .raw 供 BlitToDrawable 兜底等直接 newLibrary 的消费者。
    COMMAND ${CMAKE_COMMAND} -E rename
        "${_ENGINE_METALLIB}" "${_ENGINE_BLOB_OUT_DIR}/shaders.metallib.raw"
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
        "${_ENGINE_PACKED_BLOB}" "${_ENGINE_METALLIB}"
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
        "${_ENGINE_BLOB_OUT_DIR}/shaders.metallib.raw"
        "${_ENGINE_BLIT_METALLIB}"
    DEPENDS
        "${CMAKE_SOURCE_DIR}/CMake/build_engine_shader_blob.py"
        ${_ENGINE_METAL_SHADER_SOURCES}
    COMMENT "Building engine shaders metallib and packed legacy blob"
    VERBATIM
)

add_custom_target(BuildEngineShaderBlob
    DEPENDS ${_ENGINE_PACKED_BLOB} ${_ENGINE_BLIT_METALLIB}
    COMMENT "Engine shaders packed legacy blob"
)

# Windowed Player resolves both files relative to its executable directory.
if(PRIMAL_ISOLATED_OUTPUTS AND NOT PRIMAL_IOS)
    set(_runtime_metal_dir "${CMAKE_RUNTIME_OUTPUT_DIRECTORY}/shaders/metal")
    add_custom_command(TARGET BuildEngineShaderBlob POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E make_directory "${_runtime_metal_dir}"
        COMMAND ${CMAKE_COMMAND} -E copy_if_different
            "${_ENGINE_METALLIB}" "${_ENGINE_BLIT_METALLIB}" "${_runtime_metal_dir}"
        VERBATIM)
endif()

# Backend-isolated builds never deploy into the shared editor output.
# iOS 构建树同样不写桌面编辑器输出目录（产物随 App bundle 走）。
if(NOT PRIMAL_ISOLATED_OUTPUTS AND NOT PRIMAL_IOS)
# Make the editor copy the blob into its working directory at build time
# so the engine can find it. This runs as part of the editor's PostBuild.
add_custom_command(
    OUTPUT "${CMAKE_SOURCE_DIR}/Darwin/PrimalEditor_Avalonia/DebugEditor/shaders/metal/shaders.metallib"
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
        "${_ENGINE_PACKED_BLOB}"
        "${CMAKE_SOURCE_DIR}/Darwin/PrimalEditor_Avalonia/DebugEditor/shaders/metal/shaders.metallib"
    DEPENDS ${_ENGINE_PACKED_BLOB}
    COMMENT "Copying engine shaders blob to editor output"
    VERBATIM
)

# Mirror the dedicated BlitToDrawable.metallib name so the editor's
# MetalBlitToDrawable helper can find it by the expected filename.
# Same content as shaders.metallib — the script auto-discovers
# BlitToDrawable.metal alongside EditorShaders.metal during the build.
add_custom_command(
    OUTPUT "${CMAKE_SOURCE_DIR}/Darwin/PrimalEditor_Avalonia/DebugEditor/shaders/metal/BlitToDrawable.metallib"
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
        "${_ENGINE_BLIT_METALLIB}"
        "${CMAKE_SOURCE_DIR}/Darwin/PrimalEditor_Avalonia/DebugEditor/shaders/metal/BlitToDrawable.metallib"
    DEPENDS ${_ENGINE_BLIT_METALLIB}
    COMMENT "Copying BlitToDrawable metallib to editor output"
    VERBATIM
)

endif()
