# PrimalPlayer — 运行时宿主（规划 §Run/Stop，2026-09-03）
# 编辑器 Run 按钮的启动目标：读运行时场景包（primal-runtime-scene v1）→
# EngineDLL C ABI 注入 → 窗口 + 渲染循环。C ABI 消费者纪律与 PrimalEngineCli
# 相同：只依赖导出面，链接期 dyld 校验符号。
# 分图形API/分 debug/release = 各构建树（Darwin/Debug = Metal、
# Darwin/DebugVulkan = Vulkan、Darwin/Release）各自产出一份本宿主。
set(PROJECT_NAME PrimalPlayer)

cmake_minimum_required(VERSION 3.20)

if(APPLE)
    set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -stdlib=libc++")
endif()

# Apple：既有 AppKit player_window.mm；Win/Linux：PlayerWindowHost 桌面桥
# （runtime-ui S1——零外部依赖 Win32/X11/Wayland）。
if(APPLE)
    add_executable(${PROJECT_NAME} "main.cpp" "player_window.mm" "PlayerContentUI.mm")
elseif(WIN32)
    add_executable(${PROJECT_NAME} "main.cpp" "player_window_desktop.cpp"
        "${CMAKE_SOURCE_DIR}/Engine/Platform/PlayerWindowHost.cpp"
        "${CMAKE_SOURCE_DIR}/Engine/Platform/PlayerWindowHostWin32.cpp")
elseif(UNIX)
    add_executable(${PROJECT_NAME} "main.cpp" "player_window_desktop.cpp"
        "${CMAKE_SOURCE_DIR}/Engine/Platform/PlayerWindowHost.cpp"
        "${CMAKE_SOURCE_DIR}/Engine/Platform/PlayerWindowHostLinux.cpp")
else()
    add_executable(${PROJECT_NAME} "main.cpp")
endif()

if(ENABLE_VULKAN)
    target_compile_definitions(${PROJECT_NAME} PRIVATE PRIMAL_PLAYER_WITH_VULKAN=1)
endif()
if(ENABLE_VULKAN AND (WIN32 OR (APPLE AND NOT CMAKE_SYSTEM_NAME STREQUAL "iOS")))
    target_compile_definitions(${PROJECT_NAME} PRIVATE PRIMAL_PLAYER_VULKAN_SURFACE=1)
endif()

if(APPLE)
    # .mm 走 C++ 编译器 + per-source `-x objective-c++`（enable_language(OBJCXX)
    # 在子目录启用太晚，缺 CMAKE_OBJCXX_COMPILE_OBJECT）。
    set_source_files_properties("PlayerContentUI.mm" PROPERTIES LANGUAGE CXX COMPILE_FLAGS "-x objective-c++ -fobjc-arc")
    set_source_files_properties("player_window.mm" PROPERTIES
        LANGUAGE CXX
        COMPILE_FLAGS "-x objective-c++")
endif()

if(PRIMAL_ISOLATED_OUTPUTS AND APPLE)
    set(PRIMAL_TOOL_OUTPUT_DIR "${CMAKE_RUNTIME_OUTPUT_DIRECTORY}")
else()
    set(PRIMAL_TOOL_OUTPUT_DIR "${CMAKE_SOURCE_DIR}/${CMAKE_SYSTEM_NAME}/$<CONFIG>/")
endif()
set_target_properties(${PROJECT_NAME} PROPERTIES
    CXX_STANDARD 20
    CXX_STANDARD_REQUIRED ON
    RUNTIME_OUTPUT_DIRECTORY "${PRIMAL_TOOL_OUTPUT_DIR}"
)

target_include_directories(${PROJECT_NAME} PRIVATE
    ${CMAKE_SOURCE_DIR}/Engine
    ${CMAKE_SOURCE_DIR}/Engine/Common
    ${CMAKE_SOURCE_DIR}/EngineDLL
    ${CMAKE_CURRENT_SOURCE_DIR}
)

if(WIN32)
    target_compile_definitions(${PROJECT_NAME} PRIVATE
        "PRIMAL_PLUS"
        "USE_WITH_EDITOR"
        "_HAS_EXCEPTIONS=0"
        "_WINDOWS"
        "UNICODE"
        "_UNICODE"
        "PRIMAL_PLAYER_WINDOW=1"
    )
    target_compile_options(${PROJECT_NAME} PRIVATE /W4 /GR /EHs-c- /Y- /MP)
    target_link_libraries(${PROJECT_NAME} PRIVATE user32 gdi32 imm32)
elseif(APPLE)
    target_compile_definitions(${PROJECT_NAME} PRIVATE "PRIMAL_PLUS" "USE_WITH_EDITOR")
    target_compile_options(${PROJECT_NAME} PRIVATE -Wall -fno-exceptions)
    target_link_libraries(${PROJECT_NAME} PRIVATE "-framework Cocoa" "-framework QuartzCore" "-framework Metal" "-framework AVFoundation")
else()
    target_compile_definitions(${PROJECT_NAME} PRIVATE "PRIMAL_PLUS" "USE_WITH_EDITOR" "PRIMAL_PLAYER_WINDOW=1")
    target_compile_options(${PROJECT_NAME} PRIVATE -Wall -fno-exceptions -fPIC)
    find_package(X11 REQUIRED)
    target_link_libraries(${PROJECT_NAME} PRIVATE dl pthread ${X11_LIBRARIES})
endif()

# C ABI 消费者：只依赖 EngineDLL 的导出面（与编辑器/primal-engine 平级）。
target_link_libraries(${PROJECT_NAME} PRIVATE EngineDLL)
target_link_libraries(${PROJECT_NAME} PRIVATE PrimalNeuralForecast)

if(ENABLE_VULKAN AND NOT CMAKE_CROSSCOMPILING)
    find_package(Python3 REQUIRED COMPONENTS Interpreter)
    # World shader tools are needed when the player target is built.
    set(PRIMAL_NAGA "naga" CACHE STRING "WGSL compiler for the player world shaders")
    set(PRIMAL_GLSLANG "glslangValidator" CACHE STRING "GLSL compiler for the player world shaders")
    set(vk_shader_dir "${CMAKE_SOURCE_DIR}/Engine/Graphics/Vulkan/shaders")
    set(world_shader_dir "${CMAKE_CURRENT_BINARY_DIR}/world_shaders")
    file(GLOB_RECURSE world_shader_includes CONFIGURE_DEPENDS "${vk_shader_dir}/Lumen/*.glsl")
    add_custom_command(OUTPUT "${world_shader_dir}/built.stamp"
        COMMAND "${Python3_EXECUTABLE}" "${CMAKE_SOURCE_DIR}/scripts/build_player_world_shaders.py"
                "${world_shader_dir}" --naga "${PRIMAL_NAGA}" --glslang "${PRIMAL_GLSLANG}"
        COMMAND "${CMAKE_COMMAND}" -E touch "${world_shader_dir}/built.stamp"
        DEPENDS "${CMAKE_SOURCE_DIR}/scripts/build_player_world_shaders.py"
                "${CMAKE_SOURCE_DIR}/scripts/build_surface_transport_spv.py"
                "${CMAKE_SOURCE_DIR}/scripts/build_vulkan_tangent_frame_spv.py"
                "${CMAKE_SOURCE_DIR}/scripts/build_builtin_scene_shaders.py"
                "${CMAKE_SOURCE_DIR}/Engine/Graphics/Dawn/shaders/ForwardScene/DeferredMultiLight.wgsl"
                "${CMAKE_SOURCE_DIR}/Engine/Graphics/Dawn/shaders/IBL_EquirectangularToCube.wgsl"
                "${CMAKE_SOURCE_DIR}/Engine/Graphics/Dawn/shaders/Nanite/GPUCullingPipeline.wgsl"
                "${CMAKE_SOURCE_DIR}/Engine/Graphics/Dawn/shaders/Nanite/StaticOcclusion.wgsl"
                "${CMAKE_SOURCE_DIR}/Engine/Graphics/Dawn/shaders/Nanite/StaticDag.wgsl"
                "${CMAKE_SOURCE_DIR}/Engine/Graphics/Dawn/shaders/Nanite/StaticOccluderDepth.wgsl"
                "${CMAKE_SOURCE_DIR}/Engine/Graphics/Dawn/shaders/Nanite/StaticOccluderMax.wgsl"
                "${CMAKE_SOURCE_DIR}/Engine/Graphics/Dawn/shaders/Nanite/GlobalSDFVoxelization.wgsl"
                "${vk_shader_dir}/Nanite/GPUDrivenDraw.wgsl" "${vk_shader_dir}/Nanite/EditorTextureCopy.wgsl"
                "${CMAKE_SOURCE_DIR}/Engine/Graphics/Dawn/shaders/Nanite/ShadowDepth.wgsl"
                "${CMAKE_SOURCE_DIR}/Engine/Graphics/Dawn/shaders/Nanite/ShadowBlit.wgsl"
                "${CMAKE_SOURCE_DIR}/Engine/Graphics/Dawn/shaders/Nanite/ShadowCulling.wgsl"
                "${vk_shader_dir}/ShadowMerge.comp"
                "${vk_shader_dir}/Nanite/build_world_surface.py" "${vk_shader_dir}/Nanite/WorldSurfaceMaterial.wgsl"
                "${vk_shader_dir}/Nanite/VisibilityBuffer.vert" "${vk_shader_dir}/Nanite/VisibilityBuffer.frag"
                "${vk_shader_dir}/Nanite/CardCapture.frag" "${vk_shader_dir}/Nanite/WorldSurfaceMaterial.glsl"
                "${vk_shader_dir}/Forward/DeferredLighting.frag" "${vk_shader_dir}/Lumen/SurfaceCacheLightEval.comp"
                "${vk_shader_dir}/Forward/ScreenSunAudit.glsl"
                "${vk_shader_dir}/Lumen/DDGITraceSDF.comp"
                "${vk_shader_dir}/Lumen/DDGITraceFinalize.comp"
                "${vk_shader_dir}/Lumen/TAA.comp"
                "${vk_shader_dir}/Lumen/DDGIUpdateIrradiance.comp"
                "${vk_shader_dir}/Lumen/DDGIUpdateDepth.comp"
                "${vk_shader_dir}/Lumen/DDGIGIGather.comp"
                "${vk_shader_dir}/Lumen/SSRTrace.comp"
                "${vk_shader_dir}/Lumen/SSRComposite.comp"
                "${vk_shader_dir}/Lumen/ScreenProbeDenoise.comp"
                "${vk_shader_dir}/Lumen/ScreenProbeGather.comp"
                "${vk_shader_dir}/Lumen/ScreenProbeTemporal.comp"
                "${vk_shader_dir}/Lumen/ScreenProbeTraceFinalize.comp"
                "${vk_shader_dir}/Lumen/ScreenProbeTraceHZB.comp"
                "${vk_shader_dir}/Lumen/SSGITrace.comp"
                "${vk_shader_dir}/Lumen/SSGIFilter.comp"
                "${vk_shader_dir}/Lumen/SSGITemporal.comp"
                "${vk_shader_dir}/Lumen/SSAOFilter.comp"
                "${vk_shader_dir}/Lumen/SurfaceCachePageClear.comp"
                "${vk_shader_dir}/Lumen/WorldBounceReference.comp"
                "${vk_shader_dir}/Lumen/WorldBounceReconstruct.comp"
                ${world_shader_includes}
        VERBATIM)
    set(player_shader_dir "$<TARGET_FILE_DIR:PrimalPlayer>/Engine/Graphics/Vulkan/shaders")
    # Shader-only edits must also refresh an already-linked Player.
    add_custom_target(PrimalPlayerWorldShaders
        COMMAND "${CMAKE_COMMAND}" -E copy_directory "${vk_shader_dir}" "${player_shader_dir}"
        COMMAND "${CMAKE_COMMAND}" -E copy_directory "${world_shader_dir}" "${player_shader_dir}"
        DEPENDS "${world_shader_dir}/built.stamp" VERBATIM)
    add_dependencies(PrimalPlayer PrimalPlayerWorldShaders)
    if(BUILD_TESTING)
        add_test(NAME PlayerVulkanSceneEnvironment COMMAND "${Python3_EXECUTABLE}"
            "${CMAKE_SOURCE_DIR}/Testing/DynamicGI/player_environment.py" $<TARGET_FILE:PrimalPlayer>)
        add_test(NAME PlayerVulkanGraphLightParity COMMAND "${Python3_EXECUTABLE}"
            "${CMAKE_SOURCE_DIR}/Testing/DynamicGI/player_graph_lights.py" $<TARGET_FILE:PrimalPlayer>)
        add_test(NAME PlayerVulkanWorldLights COMMAND "${Python3_EXECUTABLE}"
            "${CMAKE_SOURCE_DIR}/Testing/DynamicGI/player_world_lights.py" $<TARGET_FILE:PrimalPlayer>)
    endif()
endif()

# 运行时依赖部署：dylib 与宿主同目录（引擎 shader blob 亦按 cwd=exe 目录解析，
# main() 自己 chdir 到 exe 目录）。
add_custom_command(TARGET ${PROJECT_NAME} POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
            "$<TARGET_FILE:EngineDLL>" "$<TARGET_FILE_DIR:${PROJECT_NAME}>"
    COMMENT "Deploying EngineDLL next to PrimalPlayer"
)

# R9: Agility runtime DLL staging (.\D3D12\ next to this exe; no-op outside
# Windows+D3D12 trees).
primal_stage_d3d12_agility(${PROJECT_NAME})

if(APPLE AND NOT CMAKE_SYSTEM_NAME STREQUAL "iOS" AND BUILD_TESTING)
    add_executable(TestPlayerWindow "${CMAKE_SOURCE_DIR}/Testing/PlayerFoundations/TestPlayerWindow.mm" player_window.mm PlayerContentUI.mm)
    set_source_files_properties("${CMAKE_SOURCE_DIR}/Testing/PlayerFoundations/TestPlayerWindow.mm"
        PROPERTIES LANGUAGE CXX COMPILE_FLAGS "-x objective-c++ -fobjc-arc")
    target_compile_features(TestPlayerWindow PRIVATE cxx_std_20)
    target_compile_definitions(TestPlayerWindow PRIVATE PRIMAL_WINDOW_TEST=1)
    target_link_libraries(TestPlayerWindow PRIVATE "-framework Cocoa" "-framework QuartzCore" "-framework AVFoundation")
    add_test(NAME PlayerWindowLifecycleAndContent COMMAND TestPlayerWindow "${CMAKE_SOURCE_DIR}/Testing/PlayerFoundations/player-ui.json")
endif()

if(BUILD_TESTING AND NOT CMAKE_CROSSCOMPILING)
    find_package(Python3 QUIET COMPONENTS Interpreter)
    if(Python3_Interpreter_FOUND)
        add_test(NAME PlayerWorldSession COMMAND "${Python3_EXECUTABLE}"
            "${CMAKE_SOURCE_DIR}/Testing/WorldSession/static_world.py" $<TARGET_FILE:PrimalPlayer>)
        add_test(NAME PlayerWorldPrefabs COMMAND "${Python3_EXECUTABLE}"
            "${CMAKE_SOURCE_DIR}/Testing/WorldSession/verify.py" $<TARGET_FILE:PrimalPlayer>)
        add_test(NAME PlayerPrefabLifecycle COMMAND "${Python3_EXECUTABLE}"
            "${CMAKE_SOURCE_DIR}/Testing/RuntimePrefabs/verify_player.py" $<TARGET_FILE:PrimalPlayer>)
        if(PRIMAL_ENABLE_SOFT_BODY)
            add_test(NAME PlayerNeuralObservation COMMAND "${Python3_EXECUTABLE}"
                "${CMAKE_SOURCE_DIR}/Testing/Neural/verify_player_observation.py" --player $<TARGET_FILE:PrimalPlayer>)
            set_tests_properties(PlayerNeuralObservation PROPERTIES TIMEOUT 60)
        endif()
    endif()
endif()
