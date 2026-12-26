# 设置项目名称
set(PROJECT_NAME EngineDLL)

# CMake最低版本要求
cmake_minimum_required(VERSION 3.20)

# 源文件和头文件
set(SOURCE_FILES
    "DllMain.cpp"
    "EngineAPI.cpp"
    "EngineAPI_win32.cpp"
    "DiagnosticsAPI.cpp"
    "EngineEventsAPI.cpp"
    "CrashHandler.cpp"
    "EntityAPI.cpp"
    "AnimationAPI.cpp"
    "UiAPI.cpp"
    "ScriptStateAPI.cpp"
    "AssetAPI.cpp"
    "RenderPipelineAPI.cpp"
    "LightmapAPI.cpp"
    "EntityIdentityAPI.cpp"
    "PCGAPI.cpp"
    "GeometryAPI.cpp"
    "MaterialAPI.cpp"
    "MaterialPreviewAPI.cpp"
    "MaterialGraphAPI.cpp"
    "MaterialGraphReflectionAPI.cpp"
    "ParticleMaterialAPI.cpp"
    "ParticleEmitterAPI.cpp"
    "ScriptAPI.cpp"
    "AudioAPI.cpp"
    "ParticleFXAPI.cpp"
    "ShaderCompilerAPI.cpp"
    "FrameAPI.cpp"
    "ResourceAPI.cpp"
    "DebugDrawAPI.cpp"
    "CaptureAPI.cpp"
    "RenderTargetAPI.cpp"
    "PlayerVulkanSurface.cpp"
    "PlayerD3D12Surface.cpp"
    "LightAPI.cpp"
    "CameraAPI.cpp"
    "PhysicsAPI.cpp"
    "NavigationAPI.cpp"
    "GameplayAPI.cpp"
    "WorldStateAPI.cpp"
    "PrintAPI.cpp"
    "ProceduralMeshAPI.cpp"
    "HeadlessRender.cpp"
    "${CMAKE_SOURCE_DIR}/Engine/Graphics/EditorShaderManager.cpp"
)

option(PRIMAL_EDITOR_RECOVERY_TEST_PROBE "Enable the isolated editor recording-discard test" OFF)
if(PRIMAL_EDITOR_RECOVERY_TEST_PROBE)
    set_property(SOURCE RenderPipelineAPI.cpp APPEND PROPERTY COMPILE_DEFINITIONS PRIMAL_EDITOR_RECOVERY_TEST_PROBE=1)
endif()

if(APPLE)
    list(APPEND SOURCE_FILES "EngineAPI_mac.mm")
endif()

if(APPLE AND ENABLE_VULKAN AND NOT PRIMAL_IOS)
    # The Engine's Vulkan definitions and header search path are private.
    # Only the Player WSI bridge uses backend-specific types in this DLL.
    set_source_files_properties(PlayerVulkanSurface.cpp PROPERTIES
        COMPILE_DEFINITIONS ENABLE_VULKAN=1
        COMPILE_OPTIONS "-I${Vulkan_INCLUDE_DIR}")
elseif(WIN32 AND ENABLE_VULKAN)
    set_source_files_properties(PlayerVulkanSurface.cpp PROPERTIES
        COMPILE_DEFINITIONS ENABLE_VULKAN=1
        INCLUDE_DIRECTORIES "${Vulkan_INCLUDE_DIR}")
endif()
if(WIN32 AND ENABLE_D3D12)
    set_source_files_properties(PlayerD3D12Surface.cpp PROPERTIES
        COMPILE_DEFINITIONS ENABLE_D3D12=1)
endif()

set(HEADER_FILES
    "Common.h"
    "DiagnosticsAPI.h"
    "EngineEventsAPI.h"
    "CrashHandler.h"
    "EngineAPIInternal.h"
    "FrameAPI.h"
    "PipelineLightDesc.h"
    "AssetAPI.h"
    "EntityIdentityAPI.h"
)

# 添加库目标：iOS 下静态链入宿主 App（.app 内嵌 dylib 需要独立 framework
# 签名，静态链接省去整层打包复杂度）；桌面维持 SHARED（编辑器 P/Invoke 契约）。
if(PRIMAL_IOS)
    add_library(${PROJECT_NAME} STATIC ${SOURCE_FILES} ${HEADER_FILES})
else()
    add_library(${PROJECT_NAME} SHARED ${SOURCE_FILES} ${HEADER_FILES})
endif()

# 设置C++标准
set_target_properties(${PROJECT_NAME} PROPERTIES
    CXX_STANDARD 20
    CXX_STANDARD_REQUIRED ON
)

# Keep the C ABI dependency in the same isolated tree as its test consumers.
if(PRIMAL_IOS)
    set(PRIMAL_DLL_OUTPUT_DIR "${CMAKE_LIBRARY_OUTPUT_DIRECTORY}")
elseif(PRIMAL_ISOLATED_OUTPUTS AND APPLE)
    set(PRIMAL_DLL_OUTPUT_DIR "${CMAKE_LIBRARY_OUTPUT_DIRECTORY}")
else()
    set(PRIMAL_DLL_OUTPUT_DIR "${CMAKE_SOURCE_DIR}/${CMAKE_SYSTEM_NAME}/$<CONFIG>/")
endif()
set_target_properties(${PROJECT_NAME} PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${PRIMAL_DLL_OUTPUT_DIR}"
    LIBRARY_OUTPUT_DIRECTORY "${PRIMAL_DLL_OUTPUT_DIR}"
    ARCHIVE_OUTPUT_DIRECTORY "${PRIMAL_DLL_OUTPUT_DIR}"
)

# 包含目录
target_include_directories(${PROJECT_NAME} PUBLIC
    # "${CMAKE_CURRENT_SOURCE_DIR}/../Engine"
    # "${CMAKE_CURRENT_SOURCE_DIR}/../Engine/Common"
    ${CMAKE_SOURCE_DIR}/Engine
    ${CMAKE_SOURCE_DIR}/Engine/Common
    ${CMAKE_SOURCE_DIR}/Engine/Content
    ${CMAKE_SOURCE_DIR}/Content
)

# 平台特定设置
if(WIN32)
    # Windows特定的编译选项和定义
    target_compile_definitions(${PROJECT_NAME} PRIVATE
        "PRIMAL_PLUS"
        "USE_WITH_EDITOR"
        "ENGINEDLL_EXPORTS"
        "_WINDOWS"
        "_USRDLL"
        "_HAS_EXCEPTIONS=0"
        "UNICODE"
        "_UNICODE"
        "$<$<CONFIG:Debug>:DEBUG>"
        "$<$<CONFIG:DebugEditor>:DEBUG>"
        "$<$<CONFIG:Release>:DEBUG>"
        "$<$<CONFIG:ReleaseEditor>:NDEBUG>"
    )
    
    target_compile_options(${PROJECT_NAME} PRIVATE
        /W4
        /MP
        /GR             # 与 Engine 一致：RTTI 开（/GR- 下 dynamic_cast 运行时抛
                        # bad_cast，异常已禁 → 0xc0000409）
        /fp:fast         # 快速浮点运算
        /EHs-c-         # 禁用异常处理
        /Y-             # 禁用预编译头
        $<$<CONFIG:Debug>:/Od /ZI>
        $<$<CONFIG:DebugEditor>:/Od /ZI>
        $<$<CONFIG:Release>:/Od /ZI>
        $<$<CONFIG:ReleaseEditor>:/Ox /Oi /Oy /Gy ${DEFAULT_CXX_DEBUG_INFORMATION_FORMAT}>
    )

    target_link_options(${PROJECT_NAME} PRIVATE
        /SUBSYSTEM:WINDOWS
        /ignore:4099
        $<$<CONFIG:Debug>:/DEBUG /INCREMENTAL>
        $<$<CONFIG:DebugEditor>:/DEBUG /INCREMENTAL>
        $<$<CONFIG:Release>:/DEBUG /INCREMENTAL>
        $<$<CONFIG:ReleaseEditor>:/DEBUG:FULL /OPT:REF /OPT:ICF /INCREMENTAL:NO>
    )
elseif(APPLE)
    # macOS特定的编译选项和定义
    target_compile_definitions(${PROJECT_NAME} PRIVATE
        "PRIMAL_PLUS"
        "USE_WITH_EDITOR"
        "_HAS_EXCEPTIONS=0"
        "$<$<CONFIG:Debug>:DEBUG>"
        "$<$<CONFIG:Release>:NDEBUG>"
    )
    
    target_compile_options(${PROJECT_NAME} PRIVATE
        -Wall
        # -fno-rtti              # 禁用RTTI
        -ffast-math            # 快速浮数运算
        -fno-exceptions        # 禁用异常处理
        $<$<CONFIG:Debug>:-O0 -g>
        $<$<CONFIG:Release>:-O3>
    )

    # macOS特定的框架
    # target_link_libraries(${PROJECT_NAME} PRIVATE
    #     "-framework Cocoa"
    #     "-framework Metal"
    #     "-framework QuartzCore"
    #     "-framework AppKit"
        
    # )
else()
    # Linux特定的编译选项和定义
    target_compile_definitions(${PROJECT_NAME} PRIVATE
        "PRIMAL_PLUS"
        "USE_WITH_EDITOR"
        "_HAS_EXCEPTIONS=0"
        "$<$<CONFIG:Debug>:DEBUG>"
        "$<$<CONFIG:Release>:NDEBUG>"
    )
    
    target_compile_options(${PROJECT_NAME} PRIVATE
        -Wall
        # -fno-rtti              # 禁用RTTI
        -ffast-math            # 快速浮点运算
        -fno-exceptions        # 禁用异常处理
        -fPIC                  # 位置无关代码
        $<$<CONFIG:Debug>:-O0 -g>
        $<$<CONFIG:Release>:-O3>
    )

    # Linux特定的库
    target_link_libraries(${PROJECT_NAME} PRIVATE
        dl
        pthread
        X11
        vulkan
    )
endif()

# 链接依赖项
# 2026-11-03 R2（Windows 首编）：ContentTools 链接按目标存在性门控——
# BUILD_CONTENT_TOOLS=OFF 时该目标不存在，无条件链接导致 libEngineDLL
# 链接失败（NoCT 实测：ld: library 'ContentTools' not found）。EngineDLL
# 源级零 ContentTools 符号使用（CaptureAPI.cpp 的 Geometry 匹配是
# CoreGraphics/CGGeometry.h 框架头；GeometryAPI.cpp include 的是引擎自身
# Geometry/Geometry.h）——此前的无条件链接是残留依赖，OFF 路径去掉后若
# 有隐藏符号需求会在链接期显式暴露（fail-closed）。
target_link_libraries(${PROJECT_NAME} PRIVATE Engine)
if(PRIMAL_IOS)
    # The external iOS host compiles the same Player source against this static library.
    target_link_libraries(${PROJECT_NAME} PUBLIC PrimalNeuralForecast)
endif()
if(TARGET ContentTools)
    target_link_libraries(${PROJECT_NAME} PRIVATE ContentTools)
endif()

# R13-B（Windows 十二测）：HeadlessRender.cpp 用 zlib.h/z_stream/deflate/crc32
# 写 PNG——Windows 无系统 zlib（C1083），接 R5 的 vendored primal_zlib_static
# （root CMakeLists WIN32 FetchContent，ALIAS zlibstatic；PUBLIC include 含
# source+binary 两目录，zlibstatic 链接即得 zlib.h 与生成的 zconf.h）。
# 非 WIN32 维持现状：macOS libSystem 自带 zlib 符号（EngineDLL 一直无显式链接）。
# 注意 Engine 的 primal_zlib_static 是 PRIVATE 链接——include 路径不传递，
# 本目标必须自己链接才能拿到头文件路径。
if(WIN32)
    if(TARGET primal_zlib_static)
        target_link_libraries(${PROJECT_NAME} PRIVATE primal_zlib_static)
    else()
        message(FATAL_ERROR "EngineDLL(WIN32): primal_zlib_static target missing — root CMakeLists zlib FetchContent block did not run")
    endif()
endif()

# EngineDLL.dll 部署到测试输出目录：TestMaterialGraphAPI / TestParticleMaterialAPI /
# TestMaterialAPIExtended 直接链接本 DLL。此前 DLL 只输出到源码树 Windows/，exe
# 启动时找不到 → STATUS_DLL_NOT_FOUND(0xc0000135)。VS 生成器把 exe 放在
# Tests/UnitTests/$<CONFIG>/（自动追加配置子目录），Ninja/Makefile 直接放
# Tests/UnitTests/——两个布局各拷一份（make_directory 保证目录存在）。
if(NOT PRIMAL_IOS)
add_custom_command(TARGET ${PROJECT_NAME} POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E make_directory
            ${CMAKE_BINARY_DIR}/Tests/UnitTests/$<CONFIG>
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
            $<TARGET_FILE:${PROJECT_NAME}>
            ${CMAKE_BINARY_DIR}/Tests/UnitTests/$<CONFIG>/
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
            $<TARGET_FILE:${PROJECT_NAME}>
            ${CMAKE_BINARY_DIR}/Tests/UnitTests/
    COMMENT "Deploying EngineDLL to Tests/UnitTests (config + root layouts)"
)
endif()

# 配置编译器特性
target_compile_features(${PROJECT_NAME} PRIVATE cxx_std_17)

# 如果是MSVC，设置运行时库
if(MSVC)
    set_target_properties(${PROJECT_NAME} PROPERTIES
        MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>DLL"
    )
endif()
