cmake_minimum_required(VERSION 3.20)

# 设置C++标准
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# 设置测试输出目录
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/Tests/UnitTests)


# ======================
# Shared test-assets copy (stale-test port)
# Previously ~28 targets each ran an identical POST_BUILD copy_directory into the
# same destination; under `ninja -j` those copies raced and failed with
# "Error copying directory ... No such file or directory". A stamp-based custom
# target runs the copy exactly once and all test targets depend on it.
# ======================
set(UNITTEST_ASSETS_STAMP ${CMAKE_BINARY_DIR}/Tests/UnitTests/assets_copy.stamp)
# Build Vulkan fixtures in this tree. Copy them after the asset directory so
# stale developer-generated SPIR-V cannot overwrite the modules under test.
set(UNITTEST_VULKAN_SHADER_COPY_COMMAND)
set(UNITTEST_VULKAN_SHADER_INPUTS)
if(ENABLE_VULKAN)
    find_package(Python3 REQUIRED COMPONENTS Interpreter)
    find_program(UNITTEST_GLSLANG NAMES glslangValidator REQUIRED)
    set(PRIMAL_NAGA "naga" CACHE STRING "WGSL to SPIR-V compiler")
    find_program(UNITTEST_NAGA NAMES "${PRIMAL_NAGA}" naga
        HINTS /opt/homebrew/bin /usr/local/bin "$ENV{HOME}/.cargo/bin")
    set(fixture_spv_dir "${CMAKE_CURRENT_BINARY_DIR}/fixture_shaders")
    set(dawn_shader_dir "${CMAKE_SOURCE_DIR}/Engine/Graphics/Dawn/shaders")
    set(prefilter_source "${CMAKE_SOURCE_DIR}/Engine/Graphics/Vulkan/shaders/IBL_SpecularPrefilter.comp")
    set(prefilter_spv "${fixture_spv_dir}/IBL_SpecularPrefilter.spv")
    add_custom_command(OUTPUT "${prefilter_spv}"
        COMMAND ${CMAKE_COMMAND} -E make_directory "${fixture_spv_dir}"
        COMMAND "${UNITTEST_GLSLANG}" -V --source-entrypoint main -e cs_main
                "${prefilter_source}" -o "${prefilter_spv}"
        DEPENDS "${prefilter_source}"
        VERBATIM)
    list(APPEND UNITTEST_VULKAN_SHADER_INPUTS "${prefilter_spv}")

    # SSRTrace and SSRComposite use the Tier 3.6 bindings and CPU references.
    # SSRPass and the IBL tests use the corresponding engine sources.
    if(UNITTEST_NAGA)
        set(compile_wgsl "${CMAKE_CURRENT_SOURCE_DIR}/compile_test_wgsl.py")
        foreach(source IN ITEMS
                "${CMAKE_CURRENT_SOURCE_DIR}/RHI/Core/Shaders/SSRTrace.wgsl"
                "${CMAKE_CURRENT_SOURCE_DIR}/RHI/Core/Shaders/SSRComposite.wgsl"
                "${dawn_shader_dir}/SSRPass.wgsl"
                "${dawn_shader_dir}/IBL_BRDFIntegration.wgsl"
                "${dawn_shader_dir}/IBL_EquirectangularToCube.wgsl"
                "${dawn_shader_dir}/IBL_IrradianceConvolution.wgsl")
            get_filename_component(name "${source}" NAME_WE)
            set(spv "${fixture_spv_dir}/${name}.spv")
            set(includes)
            if(name STREQUAL "IBL_IrradianceConvolution" OR name STREQUAL "IBL_BRDFIntegration")
                set(includes "${dawn_shader_dir}/IBL_Hammersley.wgsl")
            endif()
            add_custom_command(OUTPUT "${spv}"
                COMMAND "${Python3_EXECUTABLE}" "${compile_wgsl}" "${UNITTEST_NAGA}" "${source}" "${spv}"
                DEPENDS "${compile_wgsl}" "${source}" ${includes}
                VERBATIM)
            list(APPEND UNITTEST_VULKAN_SHADER_INPUTS "${spv}")
        endforeach()
    else()
        message(STATUS "naga not found — UnitTestAssetsCopy skipping WGSL->SPIR-V rebuild (install via 'brew install naga-cli' or pass -DPRIMAL_NAGA=<path>)")
    endif()
    set(UNITTEST_VULKAN_SHADER_COPY_COMMAND
        COMMAND ${CMAKE_COMMAND} -E make_directory ${CMAKE_RUNTIME_OUTPUT_DIRECTORY}/Assets/Shaders
        COMMAND ${CMAKE_COMMAND} -E copy_if_different
            ${UNITTEST_VULKAN_SHADER_INPUTS} ${CMAKE_RUNTIME_OUTPUT_DIRECTORY}/Assets/Shaders)
endif()

# Private actual ScreenProbePlace GPU fixture; never overwrites production SPV.
if(ENABLE_VULKAN)
    set(SPGI_PLACE_TEST_LUMEN ${CMAKE_SOURCE_DIR}/Engine/Graphics/Vulkan/shaders/Lumen)
    set(SPGI_PLACE_TEST_SPV ${CMAKE_BINARY_DIR}/Tests/UnitTests/ScreenProbePlaceShaders/ScreenProbePlace.comp.spv)
    add_custom_command(OUTPUT ${SPGI_PLACE_TEST_SPV}
        COMMAND ${CMAKE_COMMAND} -E make_directory ${CMAKE_BINARY_DIR}/Tests/UnitTests/ScreenProbePlaceShaders
        COMMAND ${UNITTEST_GLSLANG} -V -I${SPGI_PLACE_TEST_LUMEN} --source-entrypoint main
            -e screen_probe_place ${SPGI_PLACE_TEST_LUMEN}/ScreenProbePlace.comp -o ${SPGI_PLACE_TEST_SPV}
        DEPENDS ${SPGI_PLACE_TEST_LUMEN}/ScreenProbePlace.comp ${SPGI_PLACE_TEST_LUMEN}/ShaderLib/EncodeLib.glsl
        VERBATIM)
    add_custom_target(ScreenProbePlaceTestShader DEPENDS ${SPGI_PLACE_TEST_SPV})
    add_executable(TestVulkanScreenProbePlaceCenter RHI/Core/TestVulkanScreenProbePlaceCenter.cpp)
    target_include_directories(TestVulkanScreenProbePlaceCenter PRIVATE ${CMAKE_SOURCE_DIR} ${CMAKE_SOURCE_DIR}/Engine ${CMAKE_SOURCE_DIR}/Engine/Common)
    target_link_libraries(TestVulkanScreenProbePlaceCenter PRIVATE Engine)
    target_compile_definitions(TestVulkanScreenProbePlaceCenter PRIVATE ENABLE_VULKAN=1 SPGI_PLACE_TEST_SPV="${SPGI_PLACE_TEST_SPV}")
    if(CMAKE_CXX_COMPILER_ID MATCHES "Clang|GNU")
        target_compile_options(TestVulkanScreenProbePlaceCenter PRIVATE -fno-fast-math)
    endif()
    set_target_properties(TestVulkanScreenProbePlaceCenter PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/Tests/UnitTests)
    add_dependencies(TestVulkanScreenProbePlaceCenter ScreenProbePlaceTestShader)
    add_test(NAME TestVulkanScreenProbePlaceCenter COMMAND TestVulkanScreenProbePlaceCenter)
endif()
add_custom_command(OUTPUT ${UNITTEST_ASSETS_STAMP}
    COMMAND ${CMAKE_COMMAND} -E copy_directory
            ${CMAKE_SOURCE_DIR}/EngineTest/assets
            ${CMAKE_BINARY_DIR}/Tests/UnitTests/Assets
    ${UNITTEST_VULKAN_SHADER_COPY_COMMAND}
    COMMAND ${CMAKE_COMMAND} -E touch ${UNITTEST_ASSETS_STAMP}
    DEPENDS ${CMAKE_SOURCE_DIR}/EngineTest/assets ${CMAKE_SOURCE_DIR}/EngineTest/assets/shaders ${UNITTEST_VULKAN_SHADER_INPUTS}
    COMMENT "Copying EngineTest/assets to Tests/UnitTests/Assets"
    VERBATIM
)
add_custom_target(UnitTestAssetsCopy DEPENDS ${UNITTEST_ASSETS_STAMP})

add_executable(TestCookedMeshAdapter
    Content/TestCookedMeshAdapter.cpp
    ${CMAKE_SOURCE_DIR}/Engine/Content/CookedMeshAdapter.cpp
)
target_include_directories(TestCookedMeshAdapter PRIVATE ${CMAKE_SOURCE_DIR})
add_test(NAME TestCookedMeshAdapter COMMAND TestCookedMeshAdapter)
set_target_properties(TestCookedMeshAdapter PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/Tests/UnitTests
)

# M0 神经渲染：.pnn 解析 + CPU 参考前向（自包含，零 GPU/Engine-lib 依赖）。
add_executable(TestNeuralWeights
    Neural/TestNeuralWeights.cpp
)
target_include_directories(TestNeuralWeights PRIVATE ${CMAKE_SOURCE_DIR})
target_link_libraries(TestNeuralWeights PRIVATE PrimalNeuralCPU)
primal_neural_precise_fp(TestNeuralWeights)
add_test(NAME TestNeuralWeights COMMAND TestNeuralWeights
    "${CMAKE_SOURCE_DIR}/EngineTest/assets/Neural")
set_target_properties(TestNeuralWeights PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/Tests/UnitTests
)

include("${CMAKE_CURRENT_SOURCE_DIR}/Neural/SessionTest.cmake")

# Lightmap M1 契约 + M2 烘焙器（2026-10-19 计划）：MaxRects 装箱 + LMAP 容器
# 往返 + CPU BVH 积分解析解/确定性/扩张/trace-only（自包含，零 GPU/
# Engine-lib 依赖；JobSystem 未初始化时烘焙器自动串行回退）。
add_executable(TestLightmapBaking
    Graphics/TestLightmapBaking.cpp
    ${CMAKE_SOURCE_DIR}/Engine/Graphics/Baking/LightmapAtlasPacker.cpp
    ${CMAKE_SOURCE_DIR}/Engine/Graphics/Baking/LightmapContainer.cpp
    ${CMAKE_SOURCE_DIR}/Engine/Graphics/Baking/LightmapBaker.cpp
    ${CMAKE_SOURCE_DIR}/Engine/Graphics/Baking/LightmapPagePng.cpp
    ${CMAKE_SOURCE_DIR}/Engine/Graphics/Utilities/BVH.cpp
    ${CMAKE_SOURCE_DIR}/Engine/JobSystem/JobSystem.cpp
    ${CMAKE_SOURCE_DIR}/Engine/JobSystem/JobScheduler.cpp
    ${CMAKE_SOURCE_DIR}/Engine/JobSystem/WorkStealingQueue.cpp
)
target_include_directories(TestLightmapBaking PRIVATE ${CMAKE_SOURCE_DIR})
add_test(NAME TestLightmapBaking COMMAND TestLightmapBaking)
set_target_properties(TestLightmapBaking PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/Tests/UnitTests
)

# R6（Windows 五测）：TestLightmapBaking.cpp(170) MSVC C1001 ICE（用户日志）。
# 已做 Meshlet.cpp R4 同构微重构（CHECK 宏实参内联 path 聚合临时 → 命名
# 局部）；本条 per-source /Od 为双保险兜底，对齐 LumenDDGIPass（R2-5）/
# Meshlet（R4）先例：per-source 选项追加在 target 选项之后（非 Debug 的
# /Ox 被压住；Debug 本就 /Od）；属性读回 + STATUS 凭证（Windows configure
# 输出必须含下述行，空=未生效）。测试 TU 非热路径，/Od 零代价。
if(MSVC)
    set_source_files_properties(
        "${CMAKE_CURRENT_SOURCE_DIR}/Graphics/TestLightmapBaking.cpp"
        PROPERTIES COMPILE_OPTIONS "/Od")
    get_source_file_property(PRIMAL_LMAP_ICE_OD_FLAGS
        "${CMAKE_CURRENT_SOURCE_DIR}/Graphics/TestLightmapBaking.cpp" COMPILE_OPTIONS)
    message(STATUS "C1001 mitigation (lightmap): TestLightmapBaking.cpp='${PRIMAL_LMAP_ICE_OD_FLAGS}'")
endif()

# EntityIdentityRegistry（2026-11-05 lightmap 稳定键轮）：upsert/未命中回退/
# 键解析回退/整批校验拒绝 + 线程安全冒烟（自包含，零 GPU/Engine-lib 依赖；
# registry cpp 直接编入，沿 TestLightmapBaking 注册惯例）。
add_executable(TestEntityIdentityRegistry
    Graphics/TestEntityIdentityRegistry.cpp
    ${CMAKE_SOURCE_DIR}/Engine/Graphics/EntityIdentityRegistry.cpp
)
target_include_directories(TestEntityIdentityRegistry PRIVATE ${CMAKE_SOURCE_DIR})
add_test(NAME TestEntityIdentityRegistry COMMAND TestEntityIdentityRegistry)
set_target_properties(TestEntityIdentityRegistry PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/Tests/UnitTests
)

# M1-a MLX 后端对拍门禁：shim 缺失 SKIP，库存在而对拍失败 FAIL。
# 依赖 Tools/NeuralMLXShim 的构建产物（dylib + mlx.metallib），见
# scripts/build_neural_mlx_metallib.sh 与 Docs/2026-09-15-neural-mlx-backend-plan.md。
# R4（Windows 四测）：测试本体直接 dlopen libNeuralMLXShim.dylib（dlfcn.h +
# Swift/MLX shim 均 macOS 专属）→ APPLE-only 门控，非 Apple 平台不编不注册。
# 与 R3-2 的后端 stub 降级语义一致：Windows 的 NeuralMLXBackend 编 stub
# （Initialize 恒 false），本对拍门禁在那边本就无意义。
if(APPLE)
add_executable(TestNeuralMLXShim
    Neural/TestNeuralMLXShim.cpp
    ${CMAKE_SOURCE_DIR}/Engine/Graphics/Neural/NeuralMLXBackend.cpp
)
target_link_libraries(TestNeuralMLXShim PRIVATE PrimalNeuralCPU PrimalNeuralMLX)
target_include_directories(TestNeuralMLXShim PRIVATE
    ${CMAKE_SOURCE_DIR} ${CMAKE_SOURCE_DIR}/Engine)
add_test(NAME TestNeuralMLXShim COMMAND TestNeuralMLXShim
    WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})
set_target_properties(TestNeuralMLXShim PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/Tests/UnitTests
)
endif()

# R2.1 神经帧生成机制门禁：shim 缺失 SKIP，插值机制失败 FAIL。
add_executable(TestNeuralFrameGen
    Neural/TestNeuralFrameGen.cpp
    ${CMAKE_SOURCE_DIR}/Engine/Graphics/Neural/NeuralFrameGenBackend.cpp
)
target_link_libraries(TestNeuralFrameGen PRIVATE PrimalNeuralMLX)
target_include_directories(TestNeuralFrameGen PRIVATE
    ${CMAKE_SOURCE_DIR} ${CMAKE_SOURCE_DIR}/Engine)
add_test(NAME TestNeuralFrameGen COMMAND TestNeuralFrameGen
    WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})
set_target_properties(TestNeuralFrameGen PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/Tests/UnitTests
)

# M1-b 端到端 PSNR 门禁工具（离线；需要 MLX shim + 采集 take 数据，
# 无数据时 SKIP）。非 CTest 用例——数据是会话产物。
add_executable(NeuralMLXGate
    ${CMAKE_SOURCE_DIR}/Tools/NeuralMLXGate/NeuralMLXGateMain.cpp
    ${CMAKE_SOURCE_DIR}/Engine/Graphics/Neural/NeuralMLXBackend.cpp
)
target_link_libraries(NeuralMLXGate PRIVATE PrimalNeuralCPU PrimalNeuralMLX)
target_include_directories(NeuralMLXGate PRIVATE
    ${CMAKE_SOURCE_DIR} ${CMAKE_SOURCE_DIR}/Engine)
set_target_properties(NeuralMLXGate PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/Tests/UnitTests
)

add_executable(TestCookedMeshImport Content/TestCookedMeshImport.cpp)
target_include_directories(TestCookedMeshImport PRIVATE ${CMAKE_SOURCE_DIR})
target_link_libraries(TestCookedMeshImport PRIVATE EngineDLL)
set_target_properties(TestCookedMeshImport PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/Tests/UnitTests
)

# ======================
# 独立RHI测试目标 - 不依赖任何外部库
# ======================

# 创建RHI类型系统测试
add_executable(StandaloneRHI_Test RHI/Core/TestRHITypes.cpp)
# 不依赖任何Engine头文件或库，完全独立
add_test(NAME StandaloneRHI_Test COMMAND StandaloneRHI_Test)
set_target_properties(StandaloneRHI_Test PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/Tests/UnitTests
)
target_compile_definitions(StandaloneRHI_Test PRIVATE $<$<CONFIG:Debug>:DEBUG> $<$<CONFIG:Debug>:_DEBUG>)

# 创建RHI设备管理测试
add_executable(StandaloneRHI_Device_Test RHI/Core/TestRHIDevice.cpp)
# 不依赖任何Engine头文件或库，完全独立
add_test(NAME StandaloneRHI_Device_Test COMMAND StandaloneRHI_Device_Test)
set_target_properties(StandaloneRHI_Device_Test PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/Tests/UnitTests
)
target_compile_definitions(StandaloneRHI_Device_Test PRIVATE $<$<CONFIG:Debug>:DEBUG> $<$<CONFIG:Debug>:_DEBUG>)

# 创建RHI设备工厂测试（端到端验证 CreateRHIDevice/DestroyRHIDevice）
add_executable(TestRHIDeviceFactory RHI/Core/TestRHIDeviceFactory.cpp)
target_include_directories(TestRHIDeviceFactory PRIVATE
    ${CMAKE_SOURCE_DIR}
    ${CMAKE_SOURCE_DIR}/Engine
    ${CMAKE_SOURCE_DIR}/Engine/Common
    ${CMAKE_SOURCE_DIR}/OSAPI/MAC
)
target_link_libraries(TestRHIDeviceFactory PRIVATE Engine)
if(APPLE)
    # macOS 框架；Windows 上这些链接项会变成无法识别的链接器选项
    target_link_libraries(TestRHIDeviceFactory PRIVATE
        "-framework Foundation"
        "-framework Metal"
        "-framework MetalKit"
        "-framework QuartzCore"
    )
endif()
if(ENABLE_VULKAN)
    # Vulkan 后端测试需要 ENABLE_VULKAN 编译定义,以匹配 Engine 内对 VulkanDevice 的启用逻辑。
    target_compile_definitions(TestRHIDeviceFactory PRIVATE ENABLE_VULKAN=1)
endif()
# F0-9（D3D12 M0）：Windows + ENABLE_D3D12 时工厂测试翻转 D3D12 断言
# （非 nullptr），与 Engine 内 ENABLE_D3D12=1 门控对齐（对齐上方 Vulkan 先例）。
if(WIN32 AND ENABLE_D3D12)
    target_compile_definitions(TestRHIDeviceFactory PRIVATE ENABLE_D3D12=1)
endif()
add_test(NAME TestRHIDeviceFactory COMMAND TestRHIDeviceFactory)
set_target_properties(TestRHIDeviceFactory PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/Tests/UnitTests
)

# ======================
# D3D12 平台中立核单测（F0-6/F0-7/F0-5 预算器）——无 Windows 头，
# 所有平台（含 macOS）编译运行；Engine 静态库内 D3D12 中立核由
# Engine/CMakeLists.txt 白名单编入。
# ======================
add_executable(UnitD3D12Format RHI/D3D12/TestD3D12Format.cpp)
target_include_directories(UnitD3D12Format PRIVATE
    ${CMAKE_SOURCE_DIR}
    ${CMAKE_SOURCE_DIR}/Engine
    ${CMAKE_SOURCE_DIR}/Engine/Common
)
target_link_libraries(UnitD3D12Format PRIVATE Engine)
add_test(NAME UnitD3D12Format COMMAND UnitD3D12Format)
set_target_properties(UnitD3D12Format PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/Tests/UnitTests
)

add_executable(UnitD3D12StateTracker RHI/D3D12/TestD3D12StateTracker.cpp)
target_include_directories(UnitD3D12StateTracker PRIVATE
    ${CMAKE_SOURCE_DIR}
    ${CMAKE_SOURCE_DIR}/Engine
    ${CMAKE_SOURCE_DIR}/Engine/Common
)
target_link_libraries(UnitD3D12StateTracker PRIVATE Engine)
add_test(NAME UnitD3D12StateTracker COMMAND UnitD3D12StateTracker)
set_target_properties(UnitD3D12StateTracker PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/Tests/UnitTests
)

add_executable(UnitD3D12RootSigBudget RHI/D3D12/TestD3D12RootSigBudget.cpp)
target_include_directories(UnitD3D12RootSigBudget PRIVATE
    ${CMAKE_SOURCE_DIR}
    ${CMAKE_SOURCE_DIR}/Engine
    ${CMAKE_SOURCE_DIR}/Engine/Common
)
target_link_libraries(UnitD3D12RootSigBudget PRIVATE Engine)
add_test(NAME UnitD3D12RootSigBudget COMMAND UnitD3D12RootSigBudget)
set_target_properties(UnitD3D12RootSigBudget PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/Tests/UnitTests
)

# R21-B：命令列表槽位绑定镜像（指针+世代）生命周期单测——纯 C++ 模型
# （D3D12CommandBuffer.h Windows 守卫之外），macOS 直接编译运行。
add_executable(UnitD3D12BindSlotMirror RHI/D3D12/TestD3D12BindSlotMirror.cpp)
target_include_directories(UnitD3D12BindSlotMirror PRIVATE
    ${CMAKE_SOURCE_DIR}
    ${CMAKE_SOURCE_DIR}/Engine
    ${CMAKE_SOURCE_DIR}/Engine/Common
)
target_link_libraries(UnitD3D12BindSlotMirror PRIVATE Engine)
add_test(NAME UnitD3D12BindSlotMirror COMMAND UnitD3D12BindSlotMirror)
set_target_properties(UnitD3D12BindSlotMirror PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/Tests/UnitTests
)

# P0/P1 跨后端基线：RHI 资源账本 / P1 按需生命周期 / D3D12 时间戳状态机 / Metal encoder 计时单测
foreach(_p0_test_spec
        "UnitRHIResourceLedger;RHI/Core/TestRHIResourceLedger.cpp"
        "UnitP2GeometryPagePool;RHI/Core/TestP2GeometryPagePool.cpp"
        "UnitP2GeometryLoadBatch;RHI/Core/TestP2GeometryLoadBatch.cpp"
        "UnitP2DynamicUbo;RHI/Core/TestP2DynamicUbo.cpp"
        "UnitP1OnDemandLifecycle;RHI/Core/TestP1OnDemandLifecycle.cpp"
        "UnitSponzaTextureUpload;RHI/Core/TestSponzaTextureUpload.cpp"
        "UnitSurfaceCacheOptionalAtlases;Graphics/TestSurfaceCacheOptionalAtlases.cpp"
        "UnitLightDispatchSlots;Graphics/TestLightDispatchSlots.cpp"
        "UnitCardUpload;Graphics/TestCardUpload.cpp"
        "UnitFieldRegistry;Graphics/TestFieldRegistry.cpp"
        "UnitSCDDGIIntegration;Graphics/TestSCDDGIIntegration.cpp"
        "UnitAssetJobLifetime;Content/TestAssetJobLifetime.cpp"
        "UnitHZBMipViews;Graphics/TestHZBMipViews.cpp"
        "UnitD3D12TimestampTracker;RHI/D3D12/TestD3D12TimestampTracker.cpp"
        "UnitMetalEncoderTiming;RHI/Metal/TestMetalEncoderTiming.cpp")
    list(GET _p0_test_spec 0 _p0_name)
    list(GET _p0_test_spec 1 _p0_src)
    add_executable(${_p0_name} ${_p0_src})
    target_include_directories(${_p0_name} PRIVATE
        ${CMAKE_SOURCE_DIR}
        ${CMAKE_SOURCE_DIR}/Engine
        ${CMAKE_SOURCE_DIR}/Engine/Common
    )
    add_test(NAME ${_p0_name} COMMAND ${_p0_name})
    set_target_properties(${_p0_name} PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/Tests/UnitTests
    )
endforeach()
target_link_libraries(UnitP2GeometryPagePool PRIVATE Engine)
target_link_libraries(UnitP2GeometryLoadBatch PRIVATE Engine)
target_link_libraries(UnitP2DynamicUbo PRIVATE Engine)
target_link_libraries(UnitCardUpload PRIVATE Engine)
target_link_libraries(UnitFieldRegistry PRIVATE Engine)
target_link_libraries(UnitSCDDGIIntegration PRIVATE Engine)
target_link_libraries(UnitAssetJobLifetime PRIVATE Engine)
set_tests_properties(UnitAssetJobLifetime PROPERTIES TIMEOUT 60)

# Exercise the existing world-light packer and WLG1 builder without a device.
# Timings and exported trajectories are opt-in via Testing/DynamicGI/wlg1_cpu.py.
add_executable(UnitWorldLightGrid Graphics/TestWorldLightGrid.cpp)
target_include_directories(UnitWorldLightGrid PRIVATE
    ${CMAKE_SOURCE_DIR} ${CMAKE_SOURCE_DIR}/Engine ${CMAKE_SOURCE_DIR}/Engine/Common)
if(APPLE)
    target_include_directories(UnitWorldLightGrid PRIVATE ${CMAKE_SOURCE_DIR}/OSAPI/MAC)
endif()
add_test(NAME UnitWorldLightGrid COMMAND UnitWorldLightGrid)
set_target_properties(UnitWorldLightGrid PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/Tests/UnitTests)

add_executable(UnitMeshletSynthesis
    Nanite/TestMeshletSynthesis.cpp
    ${CMAKE_SOURCE_DIR}/Engine/Graphics/Nanite/MeshletSynthesis.cpp)
target_include_directories(UnitMeshletSynthesis PRIVATE
    ${CMAKE_SOURCE_DIR} ${CMAKE_SOURCE_DIR}/Engine ${CMAKE_SOURCE_DIR}/Engine/Common)
if(APPLE)
    target_include_directories(UnitMeshletSynthesis PRIVATE ${CMAKE_SOURCE_DIR}/OSAPI/MAC)
endif()
add_test(NAME UnitMeshletSynthesis COMMAND UnitMeshletSynthesis)
set_target_properties(UnitMeshletSynthesis PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/Tests/UnitTests)

add_executable(UnitGlobalSDFMotion TestGlobalSDFMotion.cpp)
add_test(NAME UnitGlobalSDFMotion COMMAND UnitGlobalSDFMotion)

add_executable(UnitOfflineSDFInput Nanite/TestOfflineSDFInput.cpp)
target_include_directories(UnitOfflineSDFInput PRIVATE
    ${CMAKE_SOURCE_DIR} ${CMAKE_SOURCE_DIR}/Engine ${CMAKE_SOURCE_DIR}/Engine/Common)
if(APPLE)
    target_include_directories(UnitOfflineSDFInput PRIVATE ${CMAKE_SOURCE_DIR}/OSAPI/MAC)
endif()
target_link_libraries(UnitOfflineSDFInput PRIVATE Engine)
add_test(NAME UnitOfflineSDFInput COMMAND UnitOfflineSDFInput)
set_target_properties(UnitOfflineSDFInput PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/Tests/UnitTests)

# Use the production page manager with a CPU-allocated mock RHI on every platform.
add_executable(TestNaniteStreamingManager
    Graphics/TestNaniteStreamingManager.cpp
    ${CMAKE_SOURCE_DIR}/Engine/Graphics/Nanite/NanitePoolPressure.cpp
    ${CMAKE_SOURCE_DIR}/Engine/Graphics/Nanite/NaniteStreamingManager.cpp
    ${CMAKE_SOURCE_DIR}/Engine/Graphics/RHI/Core/RHIGarbageCollector.cpp)
# Exercise the controller against the test's CPU budget/return stubs, without the Vulkan SDK.
target_compile_definitions(TestNaniteStreamingManager PRIVATE ENABLE_VULKAN=1)
target_include_directories(TestNaniteStreamingManager PRIVATE
    ${CMAKE_SOURCE_DIR} ${CMAKE_SOURCE_DIR}/Engine ${CMAKE_SOURCE_DIR}/Engine/Common)
if(APPLE)
    target_include_directories(TestNaniteStreamingManager PRIVATE ${CMAKE_SOURCE_DIR}/OSAPI/MAC)
endif()
add_test(NAME TestNaniteStreamingManager COMMAND TestNaniteStreamingManager)

add_executable(UnitNaniteCullingPolicy Graphics/TestNaniteCullingPolicy.cpp)
target_include_directories(UnitNaniteCullingPolicy PRIVATE
    ${CMAKE_SOURCE_DIR} ${CMAKE_SOURCE_DIR}/Engine ${CMAKE_SOURCE_DIR}/Engine/Common)
target_link_libraries(UnitNaniteCullingPolicy PRIVATE Engine)
add_test(NAME UnitNaniteCullingPolicy COMMAND UnitNaniteCullingPolicy)

add_executable(UnitMemoryPressure Graphics/TestMemoryPressure.cpp)
target_include_directories(UnitMemoryPressure PRIVATE ${CMAKE_SOURCE_DIR}/Engine ${CMAKE_SOURCE_DIR}/Engine/Common)
add_test(NAME UnitMemoryPressure COMMAND UnitMemoryPressure)
set_target_properties(UnitMemoryPressure PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/Tests/UnitTests)

# R21-C：描述符帧槽线性分配 + 槽纪元策略（header-only 平台中立模型，
# Windows 生产侧 D3D12DescriptorHeapManager 同源引用）——所有平台编译运行。
add_executable(UnitD3D12DescriptorSlotPolicy RHI/D3D12/TestD3D12DescriptorSlotPolicy.cpp)
target_include_directories(UnitD3D12DescriptorSlotPolicy PRIVATE
    ${CMAKE_SOURCE_DIR}
    ${CMAKE_SOURCE_DIR}/Engine
    ${CMAKE_SOURCE_DIR}/Engine/Common
)
target_link_libraries(UnitD3D12DescriptorSlotPolicy PRIVATE Engine)
add_test(NAME UnitD3D12DescriptorSlotPolicy COMMAND UnitD3D12DescriptorSlotPolicy)
set_target_properties(UnitD3D12DescriptorSlotPolicy PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/Tests/UnitTests
)

# DirectXMath 改造阶段 3：数学后端对比单测（642829c9 可移植分支冻结参考 vs
# 当前后端公共 API）。UnitD3D12 前缀沿用"平台中立核、全平台编译运行"惯例
# （Windows CI -R "UnitD3D12|..." 与本地 -R Unit 均可选中）；链接 Engine。
add_executable(UnitD3D12MathDirectX Math/TestMathDirectXParity.cpp)
target_include_directories(UnitD3D12MathDirectX PRIVATE
    ${CMAKE_SOURCE_DIR}
    ${CMAKE_SOURCE_DIR}/Engine
    ${CMAKE_SOURCE_DIR}/Engine/Common
)
target_link_libraries(UnitD3D12MathDirectX PRIVATE Engine)
add_test(NAME UnitD3D12MathDirectX COMMAND UnitD3D12MathDirectX)
set_target_properties(UnitD3D12MathDirectX PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/Tests/UnitTests
)

# Vulkan RHI 后端设备测试 — 仅在 ENABLE_VULKAN 时编入 Vulkan 代码路径。
# ENABLE_VULKAN 未定义时此 TU 仍可编译（main 返回 0），但不会连接 Vulkan SDK。
if(ENABLE_VULKAN)
    # Xcode 15+ 的 SDK sysroot 不再默认搜索 /usr/local/include 或 /opt/homebrew/include，
    # 显式补上 Vulkan 头文件目录（优先 find_package 解析结果，再探测 LunarG SDK 与 Homebrew）。
    if(Vulkan_INCLUDE_DIR AND EXISTS "${Vulkan_INCLUDE_DIR}/vulkan/vulkan.h")
        include_directories("${Vulkan_INCLUDE_DIR}")
    elseif(EXISTS "$ENV{VULKAN_SDK}/Include/vulkan/vulkan.h")
        include_directories("$ENV{VULKAN_SDK}/Include")
    elseif(EXISTS "$ENV{VULKAN_SDK}/include/vulkan/vulkan.h")
        include_directories("$ENV{VULKAN_SDK}/include")
    elseif(EXISTS "/usr/local/include/vulkan/vulkan.h")
        include_directories("/usr/local/include")
    elseif(EXISTS "/opt/homebrew/include/vulkan/vulkan.h")
        include_directories("/opt/homebrew/include")
    endif()
    # Vulkan/Metal shader 共享拷贝（stamp 目标）：此前 6 个 TestVulkan* 目标各自
    # POST_BUILD copy_directory 到同一目的地，MSBuild --parallel 下并发写同一目录
    # 竞态失败（MSB3073，report-17）——与上方 UnitTestAssetsCopy 同模式收敛为单次
    # 拷贝。拷两份：exe 输出目录根（手动运行场景）+ ctest 工作目录（CTest 以
    # add_test 所在目录为 CWD，测试以相对路径 Engine/Graphics/*/shaders 读文件）。
    set(VULKAN_SHADERS_SRC ${CMAKE_SOURCE_DIR}/Engine/Graphics/Vulkan/shaders)
    if(EXISTS "${VULKAN_SHADERS_SRC}")
        file(GLOB_RECURSE VULKAN_TEST_MODULES CONFIGURE_DEPENDS "${VULKAN_SHADERS_SRC}/*.spv")
        set(VULKAN_SHADERS_STAMP ${CMAKE_BINARY_DIR}/Tests/UnitTests/vulkan_shaders_copy.stamp)
        add_custom_command(OUTPUT ${VULKAN_SHADERS_STAMP}
            COMMAND ${CMAKE_COMMAND} -E copy_directory
                    ${VULKAN_SHADERS_SRC}
                    ${CMAKE_BINARY_DIR}/Tests/UnitTests/Engine/Graphics/Vulkan/shaders
            COMMAND ${CMAKE_COMMAND} -E copy_directory
                    ${VULKAN_SHADERS_SRC}
                    ${CMAKE_BINARY_DIR}/EngineTest/UnitTests/Engine/Graphics/Vulkan/shaders
            COMMAND ${CMAKE_COMMAND} -E touch ${VULKAN_SHADERS_STAMP}
            DEPENDS ${VULKAN_SHADERS_SRC} ${VULKAN_TEST_MODULES}
            COMMENT "Copying Vulkan shaders for TestVulkan* tests"
            VERBATIM
        )
        add_custom_target(VulkanShadersCopy DEPENDS ${VULKAN_SHADERS_STAMP})
    endif()
    # Failure-injection fixture uses the production shader loaders and mock
    # RHI objects. Keep its modules private so it can run without a GPU or
    # prebuilt engine shader tree, including on case-sensitive filesystems.
    set(_lifetime_dir "${CMAKE_CURRENT_BINARY_DIR}/LumenLifetimeMock")
    set(_lifetime_sources "${CMAKE_SOURCE_DIR}/Engine/Graphics/Vulkan/shaders/Lumen")
    set(_lifetime_modules)
    set(_sc_fault_dir "${CMAKE_CURRENT_BINARY_DIR}/SurfaceCacheFault")
    set(_sc_fault_modules)
    file(GLOB _lifetime_includes CONFIGURE_DEPENDS "${_lifetime_sources}/*.glsl"
        "${_lifetime_sources}/ShaderLib/*.glsl")
    foreach(_module IN ITEMS
            "DDGITraceRays;ddgi_trace_rays" "DDGITraceSDF;ddgi_trace_sdf"
            "DDGITraceFinalize;ddgi_trace_finalize" "DDGIUpdateIrradiance;ddgi_update_irradiance"
            "DDGIUpdateDepth;ddgi_update_depth" "WRCTraceSDF;wrc_trace_sdf"
            "WRCTraceFinalize;wrc_trace_finalize" "WRCUpdateRadiance;wrc_update_radiance"
            "WRCPrefilterIrradiance;wrc_prefilter_irradiance" "WRCCardInject;wrc_card_inject"
            "SurfaceCachePageClear;surface_cache_page_clear"
            "SurfaceCacheIndirectResolve;surface_cache_indirect_resolve"
            "SurfaceCacheIndirectReconstruct;surface_cache_indirect_reconstruct")
        list(GET _module 0 _shader)
        list(GET _module 1 _entry)
        if(_shader MATCHES "^SurfaceCache")
            set(_fixture _sc_fault)
        else()
            set(_fixture _lifetime)
        endif()
        set(_dest "${${_fixture}_dir}/Engine/Graphics/Vulkan/shaders/Lumen")
        set(_source "${_lifetime_sources}/${_shader}.comp")
        set(_output "${_dest}/${_shader}.comp.spv")
        add_custom_command(OUTPUT "${_output}"
            COMMAND ${CMAKE_COMMAND} -E make_directory "${_dest}"
            COMMAND "${UNITTEST_GLSLANG}" -V --source-entrypoint main -e "${_entry}"
                --preamble-text "#extension GL_GOOGLE_include_directive : require"
                "${_source}" -o "${_output}"
            DEPENDS "${_source}" ${_lifetime_includes} "${UNITTEST_GLSLANG}" VERBATIM)
        list(APPEND ${_fixture}_modules "${_output}")
    endforeach()
    add_executable(UnitLumenPassLifetime Graphics/TestLumenPassLifetime.cpp ${_lifetime_modules})
    target_include_directories(UnitLumenPassLifetime PRIVATE ${CMAKE_SOURCE_DIR}
        ${CMAKE_SOURCE_DIR}/Engine ${CMAKE_SOURCE_DIR}/Engine/Common)
    target_link_libraries(UnitLumenPassLifetime PRIVATE Engine)
    add_test(NAME UnitLumenPassLifetime COMMAND UnitLumenPassLifetime)
    set_tests_properties(UnitLumenPassLifetime PROPERTIES WORKING_DIRECTORY "${_lifetime_dir}")
    set_target_properties(UnitLumenPassLifetime PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/Tests/UnitTests")

    add_executable(TestVulkanSurfaceCacheOptionalAtlases
        RHI/Core/TestVulkanSurfaceCacheOptionalAtlases.cpp ${_sc_fault_modules})
    target_include_directories(TestVulkanSurfaceCacheOptionalAtlases PRIVATE
        ${CMAKE_SOURCE_DIR} ${CMAKE_SOURCE_DIR}/Engine ${CMAKE_SOURCE_DIR}/Engine/Common)
    target_link_libraries(TestVulkanSurfaceCacheOptionalAtlases PRIVATE Engine)
    target_compile_definitions(TestVulkanSurfaceCacheOptionalAtlases PRIVATE ENABLE_VULKAN=1)
    # CTest PASS_REGULAR_EXPRESSION alone overrides a nonzero process exit.
    # Require the runtime's positive layer receipt AND a successful exit.
    file(GENERATE OUTPUT "${_sc_fault_dir}/check.cmake" CONTENT [=[
        execute_process(COMMAND "${TEST_EXE}" RESULT_VARIABLE result
            OUTPUT_VARIABLE log ERROR_VARIABLE log)
        message("${log}")
        if(NOT result STREQUAL "0" OR NOT log MATCHES "Initialized with validation layers enabled")
            message(FATAL_ERROR "Vulkan SC recovery failed or validation missing (exit ${result})")
        endif()
        if(log MATCHES "Vulkan validation. (WARN|ERROR)|validation disabled|debug messenger setup failed|VUID-|VK_ERROR_|Double-free")
            message(FATAL_ERROR "Vulkan SC recovery reported a driver or validation failure")
        endif()
        foreach(ordinal IN ITEMS 2 3)
            math(EXPR ticket "${ordinal} - 1")
            if(NOT log MATCHES "failAt=${ordinal} rollback=${ticket} cleared=6 valid=128 rejected=128 completed=${ticket} retiring=0")
                message(FATAL_ERROR "Missing SC recovery result for texture ${ordinal}")
            endif()
        endforeach()
        if(NOT log MATCHES "rollback=2,3,5,6 legacy=2 slotted=6 submitted=4 completed=4 verified_pairs=6")
            message(FATAL_ERROR "Missing verified SC light and dispatch slot contents")
        endif()
        if(NOT log MATCHES "frame=256 slot=2 before=0,1 completed=7,5 reset=0,1")
            message(FATAL_ERROR "Missing verified WRC counter readback and reset")
        endif()
        foreach(mode IN ITEMS tile direct)
            if(NOT log MATCHES "resolve=${mode} cold_mask=1 warm_mask=3 carry=1 invalid=2")
                message(FATAL_ERROR "Missing SC history result for ${mode}")
            endif()
        endforeach()
    ]=])
    add_test(NAME TestVulkanSurfaceCacheOptionalAtlases COMMAND "${CMAKE_COMMAND}"
        "-DTEST_EXE=$<TARGET_FILE:TestVulkanSurfaceCacheOptionalAtlases>" -P "${_sc_fault_dir}/check.cmake")
    set_tests_properties(TestVulkanSurfaceCacheOptionalAtlases PROPERTIES
        WORKING_DIRECTORY "${_sc_fault_dir}" TIMEOUT 60)

    set(METAL_SHADERS_SRC ${CMAKE_SOURCE_DIR}/Engine/Graphics/Metal/shaders)
    if(EXISTS "${METAL_SHADERS_SRC}")
        # TestVulkanStandardPipelineSmoke 的 ForwardSceneRenderer 以 Metal 源码作
        # #include 回退，需要 Metal shaders 一并就位。
        set(METAL_SHADERS_STAMP ${CMAKE_BINARY_DIR}/Tests/UnitTests/metal_shaders_copy.stamp)
        add_custom_command(OUTPUT ${METAL_SHADERS_STAMP}
            COMMAND ${CMAKE_COMMAND} -E copy_directory
                    ${METAL_SHADERS_SRC}
                    ${CMAKE_BINARY_DIR}/Tests/UnitTests/Engine/Graphics/Metal/shaders
            COMMAND ${CMAKE_COMMAND} -E copy_directory
                    ${METAL_SHADERS_SRC}
                    ${CMAKE_BINARY_DIR}/EngineTest/UnitTests/Engine/Graphics/Metal/shaders
            COMMAND ${CMAKE_COMMAND} -E touch ${METAL_SHADERS_STAMP}
            DEPENDS ${METAL_SHADERS_SRC}
            COMMENT "Copying Metal shaders for TestVulkanStandardPipelineSmoke"
            VERBATIM
        )
        add_custom_target(MetalShadersCopy DEPENDS ${METAL_SHADERS_STAMP})
    endif()

    # Phase 1: 设备骨架
    add_executable(TestVulkanDevice RHI/Core/TestVulkanDevice.cpp)
    target_include_directories(TestVulkanDevice PRIVATE
        ${CMAKE_SOURCE_DIR}
        ${CMAKE_SOURCE_DIR}/Engine
        ${CMAKE_SOURCE_DIR}/Engine/Common
    )
    target_link_libraries(TestVulkanDevice PRIVATE Engine)
    target_compile_definitions(TestVulkanDevice PRIVATE ENABLE_VULKAN=1)
    add_test(NAME TestVulkanDevice COMMAND TestVulkanDevice)
    set_target_properties(TestVulkanDevice PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/Tests/UnitTests
    )

    # Phase 2: Buffer / VMA persistent-map 路径
    add_executable(TestVulkanBuffer RHI/Core/TestVulkanBuffer.cpp)
    target_include_directories(TestVulkanBuffer PRIVATE
        ${CMAKE_SOURCE_DIR}
        ${CMAKE_SOURCE_DIR}/Engine
        ${CMAKE_SOURCE_DIR}/Engine/Common
    )
    target_link_libraries(TestVulkanBuffer PRIVATE Engine)
    target_compile_definitions(TestVulkanBuffer PRIVATE ENABLE_VULKAN=1)
    add_test(NAME TestVulkanBuffer COMMAND TestVulkanBuffer)
    set_target_properties(TestVulkanBuffer PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/Tests/UnitTests
    )

    # VT M0: readback ring / R16_UINT texelFetch / UpdateTextureRegion / ASTC query
    find_program(VT_PRIMITIVES_GLSLANG NAMES glslangValidator REQUIRED)
    set(VT_PRIMITIVES_SHADER_DIR "${CMAKE_BINARY_DIR}/Tests/UnitTests/VTPrimitivesShaders")
    set(VT_PRIMITIVES_WRITE_SPV "${VT_PRIMITIVES_SHADER_DIR}/VTTest_Write.comp.spv")
    set(VT_PRIMITIVES_FETCH_SPV "${VT_PRIMITIVES_SHADER_DIR}/VTTest_TexelFetch.comp.spv")
    foreach(vt_shader IN ITEMS VTTest_Write VTTest_TexelFetch)
        add_custom_command(OUTPUT "${VT_PRIMITIVES_SHADER_DIR}/${vt_shader}.comp.spv"
            COMMAND ${CMAKE_COMMAND} -E make_directory "${VT_PRIMITIVES_SHADER_DIR}"
            COMMAND ${VT_PRIMITIVES_GLSLANG} -V "${CMAKE_SOURCE_DIR}/EngineTest/assets/shaders/${vt_shader}.comp"
                -o "${VT_PRIMITIVES_SHADER_DIR}/${vt_shader}.comp.spv"
            DEPENDS "${CMAKE_SOURCE_DIR}/EngineTest/assets/shaders/${vt_shader}.comp" VERBATIM)
    endforeach()
    add_custom_target(VTPrimitivesTestShaders DEPENDS "${VT_PRIMITIVES_WRITE_SPV}" "${VT_PRIMITIVES_FETCH_SPV}")
    add_executable(TestVulkanVTPrimitives RHI/Core/TestVulkanVTPrimitives.cpp)
    target_include_directories(TestVulkanVTPrimitives PRIVATE
        ${CMAKE_SOURCE_DIR}
        ${CMAKE_SOURCE_DIR}/Engine
        ${CMAKE_SOURCE_DIR}/Engine/Common
    )
    target_link_libraries(TestVulkanVTPrimitives PRIVATE Engine)
    target_compile_definitions(TestVulkanVTPrimitives PRIVATE ENABLE_VULKAN=1
        VT_PRIMITIVES_WRITE_SPV="${VT_PRIMITIVES_WRITE_SPV}"
        VT_PRIMITIVES_FETCH_SPV="${VT_PRIMITIVES_FETCH_SPV}")
    add_test(NAME TestVulkanVTPrimitives COMMAND TestVulkanVTPrimitives)
    set_target_properties(TestVulkanVTPrimitives PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/Tests/UnitTests
    )
    add_dependencies(TestVulkanVTPrimitives UnitTestAssetsCopy VTPrimitivesTestShaders)

    # VirtualTextureSystem and RuntimeVTVolume open Assets/Shaders relative to
    # the process working directory. Compile there, away from UnitTestAssetsCopy
    # and any locally generated SPIR-V in the source tree.
    set(vt_shader_dir "${CMAKE_CURRENT_BINARY_DIR}/Assets/Shaders")
    set(vt_test_modules)
    foreach(vt_shader IN ITEMS
            VTProto_UpdatePageTable.comp VTProto_Sample.comp
            VTSys_UpdatePageTable.comp VTSys_TestSample.comp VTSys_LayerSample.comp
            VTTest_GBufferFill.vert GBufferVT.frag
            RVTCapture.vert RVTCapture.frag RVTCompress.comp RVTFinalize.comp)
        if(vt_shader STREQUAL "GBufferVT.frag")
            set(vt_source "${CMAKE_SOURCE_DIR}/Engine/Graphics/Vulkan/shaders/Forward/${vt_shader}")
        else()
            set(vt_source "${CMAKE_SOURCE_DIR}/EngineTest/assets/shaders/${vt_shader}")
        endif()
        set(vt_module "${vt_shader_dir}/${vt_shader}.spv")
        add_custom_command(OUTPUT "${vt_module}"
            COMMAND ${CMAKE_COMMAND} -E make_directory "${vt_shader_dir}"
            COMMAND "${UNITTEST_GLSLANG}" -V "${vt_source}" -o "${vt_module}"
            DEPENDS "${vt_source}" "${UNITTEST_GLSLANG}" VERBATIM)
        list(APPEND vt_test_modules "${vt_module}")
    endforeach()
    add_custom_target(VTTestShaders DEPENDS ${vt_test_modules})

    # VT M0 原型: 页表 + 物理 atlas + 两段式采样端到端
    add_executable(TestVulkanVTPrototype RHI/Core/TestVulkanVTPrototype.cpp)
    target_include_directories(TestVulkanVTPrototype PRIVATE
        ${CMAKE_SOURCE_DIR}
        ${CMAKE_SOURCE_DIR}/Engine
        ${CMAKE_SOURCE_DIR}/Engine/Common
    )
    target_link_libraries(TestVulkanVTPrototype PRIVATE Engine)
    target_compile_definitions(TestVulkanVTPrototype PRIVATE ENABLE_VULKAN=1)
    add_test(NAME TestVulkanVTPrototype COMMAND TestVulkanVTPrototype)
    set_target_properties(TestVulkanVTPrototype PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/Tests/UnitTests
    )
    add_dependencies(TestVulkanVTPrototype VTTestShaders)

    # Phase 2: Sync (VkFence + VkSemaphore) 句柄池 + timeout 行为
    add_executable(TestVulkanSync RHI/Core/TestVulkanSync.cpp)
    target_include_directories(TestVulkanSync PRIVATE
        ${CMAKE_SOURCE_DIR}
        ${CMAKE_SOURCE_DIR}/Engine
        ${CMAKE_SOURCE_DIR}/Engine/Common
    )
    target_link_libraries(TestVulkanSync PRIVATE Engine)
    target_compile_definitions(TestVulkanSync PRIVATE ENABLE_VULKAN=1)
    add_test(NAME TestVulkanSync COMMAND TestVulkanSync)
    set_target_properties(TestVulkanSync PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/Tests/UnitTests
    )

    # Phase 3: CommandBuffer Copy/Blit/Barrier/Mipmap + Begin/End/Submit/Wait
    add_executable(TestVulkanCommandBuffer RHI/Core/TestVulkanCommandBuffer.cpp)
    target_include_directories(TestVulkanCommandBuffer PRIVATE
        ${CMAKE_SOURCE_DIR}
        ${CMAKE_SOURCE_DIR}/Engine
        ${CMAKE_SOURCE_DIR}/Engine/Common
    )
    target_link_libraries(TestVulkanCommandBuffer PRIVATE Engine)
    target_compile_definitions(TestVulkanCommandBuffer PRIVATE ENABLE_VULKAN=1)
    add_test(NAME TestVulkanCommandBuffer COMMAND TestVulkanCommandBuffer)
    set_target_properties(TestVulkanCommandBuffer PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/Tests/UnitTests
    )

    # Phase 4: Triangle rendering (offscreen SPIR-V pipeline end-to-end)
    add_executable(TestVulkanTriangle RHI/Core/TestVulkanTriangle.cpp)
    target_include_directories(TestVulkanTriangle PRIVATE
        ${CMAKE_SOURCE_DIR}
        ${CMAKE_SOURCE_DIR}/Engine
        ${CMAKE_SOURCE_DIR}/Engine/Common
    )
    target_link_libraries(TestVulkanTriangle PRIVATE Engine)
    target_compile_definitions(TestVulkanTriangle PRIVATE ENABLE_VULKAN=1)
    add_test(NAME TestVulkanTriangle COMMAND TestVulkanTriangle)
    set_target_properties(TestVulkanTriangle PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/Tests/UnitTests
    )
    # Test reads "Assets/Shaders/SPIRV/*.spv" relative to its CWD — copy next to the binary.
    # stale-test port: shared UnitTestAssetsCopy target replaces racy per-target POST_BUILD copy
    add_dependencies(TestVulkanTriangle UnitTestAssetsCopy)

    # Phase 5: PushConstants + Shader HotReload
    add_executable(TestVulkanPushConstants RHI/Core/TestVulkanPushConstants.cpp)
    target_include_directories(TestVulkanPushConstants PRIVATE
        ${CMAKE_SOURCE_DIR}
        ${CMAKE_SOURCE_DIR}/Engine
        ${CMAKE_SOURCE_DIR}/Engine/Common
    )
    target_link_libraries(TestVulkanPushConstants PRIVATE Engine)
    target_compile_definitions(TestVulkanPushConstants PRIVATE ENABLE_VULKAN=1)
    add_test(NAME TestVulkanPushConstants COMMAND TestVulkanPushConstants)
    set_target_properties(TestVulkanPushConstants PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/Tests/UnitTests
    )
    # stale-test port: shared UnitTestAssetsCopy target replaces racy per-target POST_BUILD copy
    add_dependencies(TestVulkanPushConstants UnitTestAssetsCopy)

    # Phase 6: UBO DescriptorSet binding
    add_executable(TestVulkanDescriptorSet RHI/Core/TestVulkanDescriptorSet.cpp)
    target_include_directories(TestVulkanDescriptorSet PRIVATE
        ${CMAKE_SOURCE_DIR}
        ${CMAKE_SOURCE_DIR}/Engine
        ${CMAKE_SOURCE_DIR}/Engine/Common
    )
    target_link_libraries(TestVulkanDescriptorSet PRIVATE Engine)
    target_compile_definitions(TestVulkanDescriptorSet PRIVATE ENABLE_VULKAN=1)
    add_test(NAME TestVulkanDescriptorSet COMMAND TestVulkanDescriptorSet)
    set_target_properties(TestVulkanDescriptorSet PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/Tests/UnitTests
    )
    # stale-test port: shared UnitTestAssetsCopy target replaces racy per-target POST_BUILD copy
    add_dependencies(TestVulkanDescriptorSet UnitTestAssetsCopy)

    # Phase 4b-T2.4: Vulkan raw RHI PBR parity test.
    # Renders sphere via SimplePBR.{vert,frag}.spv → 64×64 RGBA16F RT →
    # readback → RGBA16F→RGBA8 tonemap → save sphere_vulkan.png for inspection.
    # Validates Vulkan end of raw RHI path (vertex/index/UBO/desc-set/pipeline).
    add_executable(TestVulkanSimplePBR
        RHI/Core/TestVulkanSimplePBR.cpp
        ${CMAKE_SOURCE_DIR}/EngineTest/Utils/ImageCompare.cpp
    )
    target_include_directories(TestVulkanSimplePBR PRIVATE
        ${CMAKE_SOURCE_DIR}
        ${CMAKE_SOURCE_DIR}/Engine
        ${CMAKE_SOURCE_DIR}/Engine/Common
        ${CMAKE_SOURCE_DIR}/EngineTest
        ${CMAKE_SOURCE_DIR}/third_party/stb
    )
    target_link_libraries(TestVulkanSimplePBR PRIVATE Engine)
    target_compile_definitions(TestVulkanSimplePBR PRIVATE ENABLE_VULKAN=1)
    add_test(NAME TestVulkanSimplePBR COMMAND TestVulkanSimplePBR)
    set_target_properties(TestVulkanSimplePBR PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/Tests/UnitTests
    )
    # stale-test port: shared UnitTestAssetsCopy target replaces racy per-target POST_BUILD copy
    add_dependencies(TestVulkanSimplePBR UnitTestAssetsCopy)

    # Phase 6: Rapid create/destroy stress (GC + free_list correctness)
    add_executable(TestVulkanStress RHI/Core/TestVulkanStress.cpp)
    target_include_directories(TestVulkanStress PRIVATE
        ${CMAKE_SOURCE_DIR}
        ${CMAKE_SOURCE_DIR}/Engine
        ${CMAKE_SOURCE_DIR}/Engine/Common
    )
    target_link_libraries(TestVulkanStress PRIVATE Engine)
    target_compile_definitions(TestVulkanStress PRIVATE ENABLE_VULKAN=1)
    add_test(NAME TestVulkanStress COMMAND TestVulkanStress)
    set_target_properties(TestVulkanStress PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/Tests/UnitTests
    )
    # stale-test port: shared UnitTestAssetsCopy target replaces racy per-target POST_BUILD copy
    add_dependencies(TestVulkanStress UnitTestAssetsCopy)

    # Phase 4b: SwapChain acquire/present end-to-end (uses platform window)
    # P4c-F2: + ResizeRecovery(自动重建 + 双 pass SSIM 对照,用 ImageCompare)
    add_executable(TestVulkanSwapChain
        RHI/Core/TestVulkanSwapChain.cpp
        ${CMAKE_SOURCE_DIR}/EngineTest/Utils/ImageCompare.cpp
    )
    target_include_directories(TestVulkanSwapChain PRIVATE
        ${CMAKE_SOURCE_DIR}
        ${CMAKE_SOURCE_DIR}/Engine
        ${CMAKE_SOURCE_DIR}/Engine/Common
        ${CMAKE_SOURCE_DIR}/OSAPI/MAC
        ${CMAKE_SOURCE_DIR}/EngineTest
        ${CMAKE_SOURCE_DIR}/third_party/stb
    )
    target_link_libraries(TestVulkanSwapChain PRIVATE Engine)
    target_compile_definitions(TestVulkanSwapChain PRIVATE ENABLE_VULKAN=1)
    add_test(NAME TestVulkanSwapChain COMMAND TestVulkanSwapChain)
    set_target_properties(TestVulkanSwapChain PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/Tests/UnitTests
    )
    # stale-test port: shared UnitTestAssetsCopy target replaces racy per-target POST_BUILD copy
    add_dependencies(TestVulkanSwapChain UnitTestAssetsCopy)

    # P4c-F1: DataFormat mapping parity — static traversal + per-format texture
    # creation + int roundtrip + gradient render + D16 DepthPrePass.
    add_executable(TestVulkanFormatParity
        RHI/Core/TestVulkanFormatParity.cpp
        ${CMAKE_SOURCE_DIR}/EngineTest/Utils/ImageCompare.cpp
    )
    target_include_directories(TestVulkanFormatParity PRIVATE
        ${CMAKE_SOURCE_DIR}
        ${CMAKE_SOURCE_DIR}/Engine
        ${CMAKE_SOURCE_DIR}/Engine/Common
        ${CMAKE_SOURCE_DIR}/EngineTest
        ${CMAKE_SOURCE_DIR}/third_party/stb
    )
    target_link_libraries(TestVulkanFormatParity PRIVATE Engine)
    target_compile_definitions(TestVulkanFormatParity PRIVATE ENABLE_VULKAN=1)
    add_test(NAME TestVulkanFormatParity COMMAND TestVulkanFormatParity)
    set_target_properties(TestVulkanFormatParity PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/Tests/UnitTests
    )
    # stale-test port: shared UnitTestAssetsCopy target replaces racy per-target POST_BUILD copy
    add_dependencies(TestVulkanFormatParity UnitTestAssetsCopy)

    # P4c-F3: texture updateData/Map — checkerboard exact sampling, progressive
    # subrect, no-clobber, map semantics.
    add_executable(TestVulkanTextureUpdate
        RHI/Core/TestVulkanTextureUpdate.cpp
        ${CMAKE_SOURCE_DIR}/EngineTest/Utils/ImageCompare.cpp
    )
    target_include_directories(TestVulkanTextureUpdate PRIVATE
        ${CMAKE_SOURCE_DIR}
        ${CMAKE_SOURCE_DIR}/Engine
        ${CMAKE_SOURCE_DIR}/Engine/Common
        ${CMAKE_SOURCE_DIR}/EngineTest
        ${CMAKE_SOURCE_DIR}/third_party/stb
    )
    target_link_libraries(TestVulkanTextureUpdate PRIVATE Engine)
    target_compile_definitions(TestVulkanTextureUpdate PRIVATE ENABLE_VULKAN=1)
    add_test(NAME TestVulkanTextureUpdate COMMAND TestVulkanTextureUpdate)
    set_target_properties(TestVulkanTextureUpdate PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/Tests/UnitTests
    )
    # stale-test port: shared UnitTestAssetsCopy target replaces racy per-target POST_BUILD copy
    add_dependencies(TestVulkanTextureUpdate UnitTestAssetsCopy)

    # P4c-F4: staging upload queue — 300-frame rolling churn, overflow fallback,
    # FlushBlocking without frame context.
    add_executable(TestVulkanStagingUpload
        RHI/Core/TestVulkanStagingUpload.cpp
        ${CMAKE_SOURCE_DIR}/EngineTest/Utils/ImageCompare.cpp
    )
    target_include_directories(TestVulkanStagingUpload PRIVATE
        ${CMAKE_SOURCE_DIR}
        ${CMAKE_SOURCE_DIR}/Engine
        ${CMAKE_SOURCE_DIR}/Engine/Common
        ${CMAKE_SOURCE_DIR}/EngineTest
        ${CMAKE_SOURCE_DIR}/third_party/stb
    )
    target_link_libraries(TestVulkanStagingUpload PRIVATE Engine)
    target_compile_definitions(TestVulkanStagingUpload PRIVATE ENABLE_VULKAN=1)
    add_test(NAME TestVulkanStagingUpload COMMAND TestVulkanStagingUpload)
    add_test(NAME TestVulkanUnconfirmedDrain COMMAND ${CMAKE_COMMAND}
        -DBINARY=$<TARGET_FILE:TestVulkanStagingUpload>
        -P ${CMAKE_CURRENT_SOURCE_DIR}/RHI/Core/CheckUnconfirmedDrain.cmake)
    add_test(NAME UnitVulkanUploadProbeFailure COMMAND ${CMAKE_COMMAND}
        -DBINARY=$<TARGET_FILE:TestVulkanStagingUpload>
        -P ${CMAKE_CURRENT_SOURCE_DIR}/RHI/Core/CheckUploadProbeFailure.cmake)
    # CTest starts in EngineTest/UnitTests, while UnitTestAssetsCopy deploys
    # the tracked Metal P4c-F4 image under Tests/UnitTests/Assets.
    add_dependencies(TestVulkanStagingUpload UnitTestAssetsCopy)
    set_tests_properties(TestVulkanStagingUpload PROPERTIES
        WORKING_DIRECTORY "${CMAKE_BINARY_DIR}/Tests/UnitTests")
    set_target_properties(TestVulkanStagingUpload PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/Tests/UnitTests
    )

    add_executable(TestVulkanP2StreamDraw
        RHI/Core/TestVulkanP2StreamDraw.cpp
        ${CMAKE_SOURCE_DIR}/EngineTest/IntegrationTests/P2StreamDrawHost.cpp
    )
    target_include_directories(TestVulkanP2StreamDraw PRIVATE
        ${CMAKE_SOURCE_DIR}
        ${CMAKE_SOURCE_DIR}/Engine
        ${CMAKE_SOURCE_DIR}/Engine/Common
        ${CMAKE_SOURCE_DIR}/EngineTest
        ${CMAKE_SOURCE_DIR}/EngineTest/IntegrationTests
    )
    target_link_libraries(TestVulkanP2StreamDraw PRIVATE Engine)
    target_compile_definitions(TestVulkanP2StreamDraw PRIVATE ENABLE_VULKAN=1)
    add_test(NAME TestVulkanP2StreamDraw COMMAND TestVulkanP2StreamDraw)
    set_tests_properties(TestVulkanP2StreamDraw PROPERTIES TIMEOUT 180)
    set_target_properties(TestVulkanP2StreamDraw PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/Tests/UnitTests
    )

    add_executable(TestVulkanP2DynamicUbo
        RHI/Core/TestVulkanP2DynamicUbo.cpp
    )
    target_include_directories(TestVulkanP2DynamicUbo PRIVATE
        ${CMAKE_SOURCE_DIR}
        ${CMAKE_SOURCE_DIR}/Engine
        ${CMAKE_SOURCE_DIR}/Engine/Common
        ${CMAKE_SOURCE_DIR}/EngineTest
    )
    target_link_libraries(TestVulkanP2DynamicUbo PRIVATE Engine)
    target_compile_definitions(TestVulkanP2DynamicUbo PRIVATE ENABLE_VULKAN=1)
    add_test(NAME TestVulkanP2DynamicUbo COMMAND TestVulkanP2DynamicUbo)
    set_tests_properties(TestVulkanP2DynamicUbo PROPERTIES TIMEOUT 180)
    set_target_properties(TestVulkanP2DynamicUbo PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/Tests/UnitTests
    )

    # P4c-F5: layered rendering — cascade self-parity, layer isolation, layered depth.
    add_executable(TestVulkanLayeredRendering
        RHI/Core/TestVulkanLayeredRendering.cpp
        ${CMAKE_SOURCE_DIR}/EngineTest/Utils/ImageCompare.cpp
    )
    target_include_directories(TestVulkanLayeredRendering PRIVATE
        ${CMAKE_SOURCE_DIR}
        ${CMAKE_SOURCE_DIR}/Engine
        ${CMAKE_SOURCE_DIR}/Engine/Common
        ${CMAKE_SOURCE_DIR}/EngineTest
        ${CMAKE_SOURCE_DIR}/third_party/stb
    )
    target_link_libraries(TestVulkanLayeredRendering PRIVATE Engine)
    target_compile_definitions(TestVulkanLayeredRendering PRIVATE ENABLE_VULKAN=1)
    add_test(NAME TestVulkanLayeredRendering COMMAND TestVulkanLayeredRendering)
    set_target_properties(TestVulkanLayeredRendering PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/Tests/UnitTests
    )
    # stale-test port: shared UnitTestAssetsCopy target replaces racy per-target POST_BUILD copy
    add_dependencies(TestVulkanLayeredRendering UnitTestAssetsCopy)

    # P4c-F6: SetComputeBytes >128B implicit-UBO fallback.
    add_executable(TestVulkanComputeBytesLarge
        RHI/Core/TestVulkanComputeBytesLarge.cpp
        ${CMAKE_SOURCE_DIR}/EngineTest/Utils/ImageCompare.cpp
    )
    target_include_directories(TestVulkanComputeBytesLarge PRIVATE
        ${CMAKE_SOURCE_DIR}
        ${CMAKE_SOURCE_DIR}/Engine
        ${CMAKE_SOURCE_DIR}/Engine/Common
        ${CMAKE_SOURCE_DIR}/EngineTest
        ${CMAKE_SOURCE_DIR}/third_party/stb
    )
    target_link_libraries(TestVulkanComputeBytesLarge PRIVATE Engine)
    target_compile_definitions(TestVulkanComputeBytesLarge PRIVATE ENABLE_VULKAN=1)
    add_test(NAME TestVulkanComputeBytesLarge COMMAND TestVulkanComputeBytesLarge)
    set_target_properties(TestVulkanComputeBytesLarge PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/Tests/UnitTests
    )
    # stale-test port: shared UnitTestAssetsCopy target replaces racy per-target POST_BUILD copy
    add_dependencies(TestVulkanComputeBytesLarge UnitTestAssetsCopy)

    # P4c-F7: secondary command buffers — same-commands parity, multi-count,
    # contract rejects, GC churn.
    add_executable(TestVulkanSecondaryCommandBuffer
        RHI/Core/TestVulkanSecondaryCommandBuffer.cpp
        ${CMAKE_SOURCE_DIR}/EngineTest/Utils/ImageCompare.cpp
    )
    target_include_directories(TestVulkanSecondaryCommandBuffer PRIVATE
        ${CMAKE_SOURCE_DIR}
        ${CMAKE_SOURCE_DIR}/Engine
        ${CMAKE_SOURCE_DIR}/Engine/Common
        ${CMAKE_SOURCE_DIR}/EngineTest
        ${CMAKE_SOURCE_DIR}/third_party/stb
    )
    target_link_libraries(TestVulkanSecondaryCommandBuffer PRIVATE Engine)
    target_compile_definitions(TestVulkanSecondaryCommandBuffer PRIVATE ENABLE_VULKAN=1)
    add_test(NAME TestVulkanSecondaryCommandBuffer COMMAND TestVulkanSecondaryCommandBuffer)
    set_target_properties(TestVulkanSecondaryCommandBuffer PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/Tests/UnitTests
    )
    # stale-test port: shared UnitTestAssetsCopy target replaces racy per-target POST_BUILD copy
    add_dependencies(TestVulkanSecondaryCommandBuffer UnitTestAssetsCopy)

    # Phase 4b-T3.0: D32_FLOAT aspect mask end-to-end (staging → tex → readback).
    add_executable(TestVulkanDepthAspect RHI/Core/TestVulkanDepthAspect.cpp)
    target_include_directories(TestVulkanDepthAspect PRIVATE
        ${CMAKE_SOURCE_DIR}
        ${CMAKE_SOURCE_DIR}/Engine
        ${CMAKE_SOURCE_DIR}/Engine/Common
    )
    target_link_libraries(TestVulkanDepthAspect PRIVATE Engine)
    target_compile_definitions(TestVulkanDepthAspect PRIVATE ENABLE_VULKAN=1)
    add_test(NAME TestVulkanDepthAspect COMMAND TestVulkanDepthAspect)
    set_target_properties(TestVulkanDepthAspect PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/Tests/UnitTests
    )

    # Phase 4b-T3.1: DepthPrePass (CameraDepth.wgsl via naga + hand-written noop.frag).
    add_executable(TestVulkanDepthPrePass
        RHI/Core/TestVulkanDepthPrePass.cpp
        ${CMAKE_SOURCE_DIR}/EngineTest/Utils/ImageCompare.cpp
    )
    target_include_directories(TestVulkanDepthPrePass PRIVATE
        ${CMAKE_SOURCE_DIR}
        ${CMAKE_SOURCE_DIR}/Engine
        ${CMAKE_SOURCE_DIR}/Engine/Common
        ${CMAKE_SOURCE_DIR}/EngineTest
        ${CMAKE_SOURCE_DIR}/third_party/stb
    )
    target_link_libraries(TestVulkanDepthPrePass PRIVATE Engine)
    target_compile_definitions(TestVulkanDepthPrePass PRIVATE ENABLE_VULKAN=1)
    add_test(NAME TestVulkanDepthPrePass COMMAND TestVulkanDepthPrePass)
    set_target_properties(TestVulkanDepthPrePass PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/Tests/UnitTests
    )
    # stale-test port: shared UnitTestAssetsCopy target replaces racy per-target POST_BUILD copy
    add_dependencies(TestVulkanDepthPrePass UnitTestAssetsCopy)

    # Phase 4b-T3.2: ShadowPass + CSM (ShadowDepth.wgsl + 4-layer D32 2D-array).
    # Renders sphere to 4 cascades of a D32 2D-array RT with same light VP, reads
    # back each layer individually, SSIM-compares per layer against Metal references.
    add_executable(TestVulkanShadowPass
        RHI/Core/TestVulkanShadowPass.cpp
        ${CMAKE_SOURCE_DIR}/EngineTest/Utils/ImageCompare.cpp
    )
    target_include_directories(TestVulkanShadowPass PRIVATE
        ${CMAKE_SOURCE_DIR}
        ${CMAKE_SOURCE_DIR}/Engine
        ${CMAKE_SOURCE_DIR}/Engine/Common
        ${CMAKE_SOURCE_DIR}/EngineTest
        ${CMAKE_SOURCE_DIR}/third_party/stb
    )
    target_link_libraries(TestVulkanShadowPass PRIVATE Engine)
    target_compile_definitions(TestVulkanShadowPass PRIVATE ENABLE_VULKAN=1)
    add_test(NAME TestVulkanShadowPass COMMAND TestVulkanShadowPass)
    set_tests_properties(TestVulkanShadowPass PROPERTIES WORKING_DIRECTORY "${CMAKE_BINARY_DIR}/Tests/UnitTests")
    set_target_properties(TestVulkanShadowPass PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/Tests/UnitTests
    )
    # stale-test port: shared UnitTestAssetsCopy target replaces racy per-target POST_BUILD copy
    add_dependencies(TestVulkanShadowPass UnitTestAssetsCopy)

    # Phase 4b-T3.3: RGBA16F blur (compute, 5-tap separable Gaussian).
    # Dispatches production BlurPass.spv on a 32×32 pattern, compares against
    # CPU-computed reference (no Metal reference needed — CPU is ground truth).
    add_executable(TestVulkanBlurPass
        RHI/Core/TestVulkanBlurPass.cpp
        ${CMAKE_SOURCE_DIR}/EngineTest/Utils/ImageCompare.cpp
    )
    target_include_directories(TestVulkanBlurPass PRIVATE
        ${CMAKE_SOURCE_DIR}
        ${CMAKE_SOURCE_DIR}/Engine
        ${CMAKE_SOURCE_DIR}/Engine/Common
        ${CMAKE_SOURCE_DIR}/EngineTest
        ${CMAKE_SOURCE_DIR}/third_party/stb
    )
    target_link_libraries(TestVulkanBlurPass PRIVATE Engine)
    target_compile_definitions(TestVulkanBlurPass PRIVATE ENABLE_VULKAN=1)
    add_test(NAME TestVulkanBlurPass COMMAND TestVulkanBlurPass)
    set_tests_properties(TestVulkanBlurPass PROPERTIES
        WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}")
    set_target_properties(TestVulkanBlurPass PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/Tests/UnitTests
    )
    add_executable(TestVulkanVSMMomentsBlur RHI/Core/TestVulkanVSMMomentsBlur.cpp)
    target_include_directories(TestVulkanVSMMomentsBlur PRIVATE
        ${CMAKE_SOURCE_DIR} ${CMAKE_SOURCE_DIR}/Engine ${CMAKE_SOURCE_DIR}/Engine/Common)
    target_link_libraries(TestVulkanVSMMomentsBlur PRIVATE Engine)
    if(CMAKE_CXX_COMPILER_ID MATCHES "Clang|GNU")
        target_compile_options(TestVulkanVSMMomentsBlur PRIVATE -fno-fast-math)
    endif()
    add_test(NAME TestVulkanVSMMomentsBlur COMMAND TestVulkanVSMMomentsBlur)
    set_tests_properties(TestVulkanVSMMomentsBlur PROPERTIES
        WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}"
        FAIL_REGULAR_EXPRESSION "Vulkan validation\\] (WARN|ERROR);Validation requested but VK_LAYER_KHRONOS_validation not present;debug messenger setup failed")

    # Phase 4b-T3.4: ToneMap (ACES + gamma, full-screen triangle).
    # Renders HDR gradient via ToneMapping.spv (multi-entry-point SPIR-V),
    # Y-flips readback, SSIM-compares vs Metal reference.
    add_executable(TestVulkanToneMap
        RHI/Core/TestVulkanToneMap.cpp
        ${CMAKE_SOURCE_DIR}/EngineTest/Utils/ImageCompare.cpp
    )
    target_include_directories(TestVulkanToneMap PRIVATE
        ${CMAKE_SOURCE_DIR}
        ${CMAKE_SOURCE_DIR}/Engine
        ${CMAKE_SOURCE_DIR}/Engine/Common
        ${CMAKE_SOURCE_DIR}/EngineTest
        ${CMAKE_SOURCE_DIR}/third_party/stb
    )
    target_link_libraries(TestVulkanToneMap PRIVATE Engine)
    target_compile_definitions(TestVulkanToneMap PRIVATE ENABLE_VULKAN=1)
    add_test(NAME TestVulkanToneMap COMMAND TestVulkanToneMap)
    set_target_properties(TestVulkanToneMap PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/Tests/UnitTests
    )
    # stale-test port: shared UnitTestAssetsCopy target replaces racy per-target POST_BUILD copy
    add_dependencies(TestVulkanToneMap UnitTestAssetsCopy)

    # TAA: two-frame accumulation through the real PostProcess::AddTAAPass +
    # RenderGraph path. Frame 0 = passthrough (alpha=1), frame 1 = exact
    # 1-texel history reproject blend (CPU closed-form reference).
    add_executable(TestVulkanTAA
        RHI/Core/TestVulkanTAA.cpp
    )
    target_include_directories(TestVulkanTAA PRIVATE
        ${CMAKE_SOURCE_DIR}
        ${CMAKE_SOURCE_DIR}/Engine
        ${CMAKE_SOURCE_DIR}/Engine/Common
        ${CMAKE_SOURCE_DIR}/EngineTest
    )
    target_link_libraries(TestVulkanTAA PRIVATE Engine)
    target_compile_definitions(TestVulkanTAA PRIVATE ENABLE_VULKAN=1)
    add_test(NAME TestVulkanTAA COMMAND TestVulkanTAA)
    set_target_properties(TestVulkanTAA PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/Tests/UnitTests
    )
    add_dependencies(TestVulkanTAA VulkanShadersCopy)

    # Toon: cel-shading post-process through the real AddToonPass + RenderGraph.
    # Quantization + depth Sobel edge split vs closed-form CPU reference.
    add_executable(TestVulkanToon
        RHI/Core/TestVulkanToon.cpp
    )
    target_include_directories(TestVulkanToon PRIVATE
        ${CMAKE_SOURCE_DIR}
        ${CMAKE_SOURCE_DIR}/Engine
        ${CMAKE_SOURCE_DIR}/Engine/Common
        ${CMAKE_SOURCE_DIR}/EngineTest
    )
    target_link_libraries(TestVulkanToon PRIVATE Engine)
    target_compile_definitions(TestVulkanToon PRIVATE ENABLE_VULKAN=1)
    add_test(NAME TestVulkanToon COMMAND TestVulkanToon)
    set_target_properties(TestVulkanToon PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/Tests/UnitTests
    )
    add_dependencies(TestVulkanToon VulkanShadersCopy)

    # Phase 4b-T3.4: Bloom bright-pass extraction.
    # Single-pass luminance threshold; CPU reference comparison (no Metal).
    add_executable(TestVulkanBloom
        RHI/Core/TestVulkanBloom.cpp
        ${CMAKE_SOURCE_DIR}/EngineTest/Utils/ImageCompare.cpp
    )
    target_include_directories(TestVulkanBloom PRIVATE
        ${CMAKE_SOURCE_DIR}
        ${CMAKE_SOURCE_DIR}/Engine
        ${CMAKE_SOURCE_DIR}/Engine/Common
        ${CMAKE_SOURCE_DIR}/EngineTest
        ${CMAKE_SOURCE_DIR}/third_party/stb
    )
    target_link_libraries(TestVulkanBloom PRIVATE Engine)
    target_compile_definitions(TestVulkanBloom PRIVATE ENABLE_VULKAN=1)
    add_test(NAME TestVulkanBloom COMMAND TestVulkanBloom)
    set_target_properties(TestVulkanBloom PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/Tests/UnitTests
    )
    # stale-test port: shared UnitTestAssetsCopy target replaces racy per-target POST_BUILD copy
    add_dependencies(TestVulkanBloom UnitTestAssetsCopy)

    # Phase 4b-T3.5a: IBL BRDF Integration LUT (compute, no input).
    # 1024-sample Hammersley integration; CPU reference comparison.
    add_executable(TestVulkanIBL_BRDFLUT
        RHI/Core/TestVulkanIBL_BRDFLUT.cpp
        ${CMAKE_SOURCE_DIR}/EngineTest/Utils/ImageCompare.cpp
    )
    target_include_directories(TestVulkanIBL_BRDFLUT PRIVATE
        ${CMAKE_SOURCE_DIR}
        ${CMAKE_SOURCE_DIR}/Engine
        ${CMAKE_SOURCE_DIR}/Engine/Common
        ${CMAKE_SOURCE_DIR}/EngineTest
        ${CMAKE_SOURCE_DIR}/third_party/stb
    )
    target_link_libraries(TestVulkanIBL_BRDFLUT PRIVATE Engine)
    target_compile_definitions(TestVulkanIBL_BRDFLUT PRIVATE ENABLE_VULKAN=1)
    add_test(NAME TestVulkanIBL_BRDFLUT COMMAND TestVulkanIBL_BRDFLUT
        WORKING_DIRECTORY ${CMAKE_BINARY_DIR}/Tests/UnitTests)
    set_target_properties(TestVulkanIBL_BRDFLUT PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/Tests/UnitTests
    )
    # stale-test port: shared UnitTestAssetsCopy target replaces racy per-target POST_BUILD copy
    add_dependencies(TestVulkanIBL_BRDFLUT UnitTestAssetsCopy)

    # Phase 4b-T4.0: production IBLPrecomputer path on Vulkan (smoke).
    # Validates T4.0.4 SPIR-V branch — IBLPrecomputer loads .spv via
    # ShaderRegistry path, dispatches, readback non-zero.
    add_executable(TestVulkanIBLPrecomputer
        RHI/Core/TestVulkanIBLPrecomputer.cpp
        ${CMAKE_SOURCE_DIR}/EngineTest/Utils/ImageCompare.cpp
    )
    target_include_directories(TestVulkanIBLPrecomputer PRIVATE
        ${CMAKE_SOURCE_DIR}
        ${CMAKE_SOURCE_DIR}/Engine
        ${CMAKE_SOURCE_DIR}/Engine/Common
        ${CMAKE_SOURCE_DIR}/EngineTest
        ${CMAKE_SOURCE_DIR}/third_party/stb
    )
    target_link_libraries(TestVulkanIBLPrecomputer PRIVATE Engine)
    target_compile_definitions(TestVulkanIBLPrecomputer PRIVATE ENABLE_VULKAN=1)
    add_test(NAME TestVulkanIBLPrecomputer COMMAND TestVulkanIBLPrecomputer)
    set_target_properties(TestVulkanIBLPrecomputer PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/Tests/UnitTests
    )
    # stale-test port: shared UnitTestAssetsCopy target replaces racy per-target POST_BUILD copy
    # Production IBL loads Engine/Graphics/Vulkan/shaders/*.spv, unlike
    # the math fixtures, which consume the generated Assets/Shaders files.
    add_dependencies(TestVulkanIBLPrecomputer UnitTestAssetsCopy VulkanShadersCopy)

    # Phase 4b-T4.2: production ForwardRenderer end-to-end smoke test on Vulkan.
    # Validates T4.1 bypassProd gating — ForwardRenderer::Initialize creates
    # dawn* bypass resources via the (isDawn || isVulkan) branch, Render()
    # completes without crash/validation errors, output matches clear color.
    add_executable(TestVulkanForwardRendererIntegration
        RHI/Core/TestVulkanForwardRendererIntegration.cpp
        ${CMAKE_SOURCE_DIR}/EngineTest/Utils/ImageCompare.cpp
    )
    target_include_directories(TestVulkanForwardRendererIntegration PRIVATE
        ${CMAKE_SOURCE_DIR}
        ${CMAKE_SOURCE_DIR}/Engine
        ${CMAKE_SOURCE_DIR}/Engine/Common
        ${CMAKE_SOURCE_DIR}/EngineTest
        ${CMAKE_SOURCE_DIR}/third_party/stb
    )
    target_link_libraries(TestVulkanForwardRendererIntegration PRIVATE Engine)
    target_compile_definitions(TestVulkanForwardRendererIntegration PRIVATE ENABLE_VULKAN=1)
    add_test(NAME TestVulkanForwardRendererIntegration COMMAND TestVulkanForwardRendererIntegration)
    set_target_properties(TestVulkanForwardRendererIntegration PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/Tests/UnitTests
    )
    add_dependencies(TestVulkanForwardRendererIntegration VulkanShadersCopy)

    # Tier 4.4.6: Nanite runtime smoke (HZBSystem + GlobalSDF + GPUCulling).
    # Validates that the 3 Nanite systems shipped in T4.4.0-T4.4.5 actually
    # initialize + execute on a Vulkan device without validation errors.
    add_executable(TestVulkanNaniteSmoke
        RHI/Core/TestVulkanNaniteSmoke.cpp
        ${CMAKE_SOURCE_DIR}/EngineTest/Utils/ImageCompare.cpp
    )
    target_include_directories(TestVulkanNaniteSmoke PRIVATE
        ${CMAKE_SOURCE_DIR}
        ${CMAKE_SOURCE_DIR}/Engine
        ${CMAKE_SOURCE_DIR}/Engine/Common
        ${CMAKE_SOURCE_DIR}/EngineTest
        ${CMAKE_SOURCE_DIR}/third_party/stb
    )
    target_link_libraries(TestVulkanNaniteSmoke PRIVATE Engine)
    target_compile_definitions(TestVulkanNaniteSmoke PRIVATE ENABLE_VULKAN=1)
    add_test(NAME TestVulkanNaniteSmoke COMMAND TestVulkanNaniteSmoke)
    add_test(NAME TestVulkanNaniteInstances COMMAND TestVulkanNaniteSmoke --vulkan-instances)
    foreach(audit IN ITEMS 0 1)
        add_test(NAME TestGeometryTiming${audit} COMMAND TestVulkanNaniteSmoke --vulkan-instances)
        set_tests_properties(TestGeometryTiming${audit} PROPERTIES
            ENVIRONMENT "PRIMAL_SHADER_ROOT=${CMAKE_SOURCE_DIR};PRIMAL_TEST_GEO_AUDIT=1;PRIMAL_CPU_STALL_AUDIT=${audit}")
    endforeach()
    add_test(NAME TestNaniteBatchDrawVulkan COMMAND TestVulkanNaniteSmoke --vulkan-batches)
    set_tests_properties(TestVulkanNaniteInstances TestNaniteBatchDrawVulkan PROPERTIES
        ENVIRONMENT "PRIMAL_SHADER_ROOT=${CMAKE_SOURCE_DIR}")
    set_property(TEST TestNaniteBatchDrawVulkan APPEND PROPERTY ENVIRONMENT "PRIMAL_BATCH_VISIBILITY=1")
    set_target_properties(TestVulkanNaniteSmoke PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/Tests/UnitTests
    )
    add_dependencies(TestVulkanNaniteSmoke VulkanShadersCopy)
    if(APPLE)
        add_test(NAME TestMetalNanitePageDraw COMMAND TestVulkanNaniteSmoke --metal-pages)
        add_test(NAME TestNaniteBatchDrawMetal COMMAND TestVulkanNaniteSmoke --metal-batches)
        set_tests_properties(TestMetalNanitePageDraw TestNaniteBatchDrawMetal PROPERTIES
            ENVIRONMENT "MTL_DEBUG_LAYER=1;PRIMAL_SHADER_ROOT=${CMAKE_SOURCE_DIR}")
        set_property(TEST TestNaniteBatchDrawMetal APPEND PROPERTY ENVIRONMENT "PRIMAL_BATCH_VISIBILITY=1")
    elseif(WIN32 AND ENABLE_D3D12)
        add_test(NAME TestD3D12NaniteInstances COMMAND TestVulkanNaniteSmoke --d3d12-instances)
        set_tests_properties(TestD3D12NaniteInstances PROPERTIES
            ENVIRONMENT "PRIMAL_SHADER_ROOT=${CMAKE_SOURCE_DIR};PRIMAL_P1_D3D12_SCENE=1;PRIMAL_D3D12_VALIDATION=1;PRIMAL_D3D12_ERROR_LOG=1;PRIMAL_P1_D3D12_EXACT_NANITE=1")
        add_test(NAME TestD3D12NanitePageDraw COMMAND TestVulkanNaniteSmoke --d3d12-pages)
        set_tests_properties(TestD3D12NanitePageDraw PROPERTIES
            ENVIRONMENT "PRIMAL_SHADER_ROOT=${CMAKE_SOURCE_DIR};PRIMAL_P1_D3D12_SCENE=1;PRIMAL_D3D12_VALIDATION=1;PRIMAL_D3D12_ERROR_LOG=1;PRIMAL_P1_D3D12_EXACT_NANITE=1;PRIMAL_P1_D3D12_PAGE_AUDIT=1;PRIMAL_P1_D3D12_TWIN_AUDIT=1")
    endif()

    # Tier 4.5.1: StandardRenderPipeline plumbing smoke on Vulkan.
    # Validates minimal Initialize() + no-op RenderWithCommandBuffer path.
    # Editor render itself is blocked — ForwardSceneRenderer hardcodes .metal
    # shaders; needs SPIR-V port (T4.6 scope).
    add_executable(TestVulkanStandardPipelineSmoke
        RHI/Core/TestVulkanStandardPipelineSmoke.cpp
        ${CMAKE_SOURCE_DIR}/EngineTest/Utils/ImageCompare.cpp
    )
    target_include_directories(TestVulkanStandardPipelineSmoke PRIVATE
        ${CMAKE_SOURCE_DIR}
        ${CMAKE_SOURCE_DIR}/Engine
        ${CMAKE_SOURCE_DIR}/Engine/Common
        ${CMAKE_SOURCE_DIR}/EngineTest
        ${CMAKE_SOURCE_DIR}/third_party/stb
    )
    target_link_libraries(TestVulkanStandardPipelineSmoke PRIVATE Engine)
    target_compile_definitions(TestVulkanStandardPipelineSmoke PRIVATE ENABLE_VULKAN=1)
    add_test(NAME TestVulkanStandardPipelineSmoke COMMAND TestVulkanStandardPipelineSmoke)
    add_test(NAME TestVulkanNanitePrefixAbort COMMAND TestVulkanStandardPipelineSmoke --nanite-prefix-abort)
    set_target_properties(TestVulkanStandardPipelineSmoke PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/Tests/UnitTests
    )
    # T4.6.5 part 16.2: Vulkan shaders + Metal sources (for #include fallback)
    # via shared stamp targets — ForwardSceneRenderer's relative shader dir resolves.
    add_dependencies(TestVulkanStandardPipelineSmoke VulkanShadersCopy MetalShadersCopy)

    # Phase 1 Vulkan Lumen/GI port: LumenSSAOPass smoke.
    # Validates hand-written GLSL SPIR-V (SSAOTrace.comp.spv / SSAOFilter.comp.spv)
    # initializes + executes on Vulkan with zero validation errors.
    # See Docs/2026-08-09-vulkan-lumen-gi-port-design.md §Phase 1.
    add_executable(TestVulkanLumenSSAO
        RHI/Core/TestVulkanLumenSSAO.cpp
    )
    target_include_directories(TestVulkanLumenSSAO PRIVATE
        ${CMAKE_SOURCE_DIR}
        ${CMAKE_SOURCE_DIR}/Engine
        ${CMAKE_SOURCE_DIR}/Engine/Common
        ${CMAKE_SOURCE_DIR}/EngineTest
        ${CMAKE_SOURCE_DIR}/third_party/stb
    )
    target_link_libraries(TestVulkanLumenSSAO PRIVATE Engine)
    target_compile_definitions(TestVulkanLumenSSAO PRIVATE ENABLE_VULKAN=1)
    add_test(NAME TestVulkanLumenSSAO COMMAND TestVulkanLumenSSAO)
    set_target_properties(TestVulkanLumenSSAO PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/Tests/UnitTests
    )
    add_dependencies(TestVulkanLumenSSAO VulkanShadersCopy)

    # Phase 4b-T3.5b: IBL Equirectangular → Cube (compute).
    add_executable(TestVulkanIBL_Equirect
        RHI/Core/TestVulkanIBL_Equirect.cpp
        ${CMAKE_SOURCE_DIR}/EngineTest/Utils/ImageCompare.cpp
    )
    target_include_directories(TestVulkanIBL_Equirect PRIVATE
        ${CMAKE_SOURCE_DIR}
        ${CMAKE_SOURCE_DIR}/Engine
        ${CMAKE_SOURCE_DIR}/Engine/Common
        ${CMAKE_SOURCE_DIR}/EngineTest
        ${CMAKE_SOURCE_DIR}/third_party/stb
    )
    target_link_libraries(TestVulkanIBL_Equirect PRIVATE Engine)
    target_compile_definitions(TestVulkanIBL_Equirect PRIVATE ENABLE_VULKAN=1)
    # R11: 测试用相对路径 Assets/Shaders/*.spv 读 SPIR-V。CTest 默认 CWD 是
    # CMAKE_CURRENT_BINARY_DIR(EngineTest/UnitTests)——该目录并无 Assets
    # （assets 由 UnitTestAssetsCopy 部署到 Tests/UnitTests/Assets），此前仅
    # 在手跑 exe 或个别 build 树遗留拷贝时侥幸通过（十测 Windows 上
    # Equirect 过/Prefilter 挂、macOS ctest 两个都挂）。锚定部署目录使两侧
    # 一致可复现。
    add_test(NAME TestVulkanIBL_Equirect COMMAND TestVulkanIBL_Equirect
        WORKING_DIRECTORY ${CMAKE_BINARY_DIR}/Tests/UnitTests)
    set_target_properties(TestVulkanIBL_Equirect PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/Tests/UnitTests
    )
    # stale-test port: shared UnitTestAssetsCopy target replaces racy per-target POST_BUILD copy
    add_dependencies(TestVulkanIBL_Equirect UnitTestAssetsCopy)

    # Phase 4b-T3.5c: IBL Irradiance Convolution + Specular Prefilter (compute).
    add_executable(TestVulkanIBL_IrradiancePrefilter
        RHI/Core/TestVulkanIBL_IrradiancePrefilter.cpp
        ${CMAKE_SOURCE_DIR}/EngineTest/Utils/ImageCompare.cpp
    )
    target_include_directories(TestVulkanIBL_IrradiancePrefilter PRIVATE
        ${CMAKE_SOURCE_DIR}
        ${CMAKE_SOURCE_DIR}/Engine
        ${CMAKE_SOURCE_DIR}/Engine/Common
        ${CMAKE_SOURCE_DIR}/EngineTest
        ${CMAKE_SOURCE_DIR}/third_party/stb
    )
    target_link_libraries(TestVulkanIBL_IrradiancePrefilter PRIVATE Engine)
    target_compile_definitions(TestVulkanIBL_IrradiancePrefilter PRIVATE ENABLE_VULKAN=1)
    add_test(NAME TestVulkanIBL_IrradiancePrefilter COMMAND TestVulkanIBL_IrradiancePrefilter
        WORKING_DIRECTORY ${CMAKE_BINARY_DIR}/Tests/UnitTests)
    set_target_properties(TestVulkanIBL_IrradiancePrefilter PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/Tests/UnitTests
    )
    # stale-test port: shared UnitTestAssetsCopy target replaces racy per-target POST_BUILD copy
    add_dependencies(TestVulkanIBL_IrradiancePrefilter UnitTestAssetsCopy)
    set_tests_properties(TestVulkanIBL_BRDFLUT TestVulkanIBLPrecomputer
        TestVulkanIBL_Equirect TestVulkanIBL_IrradiancePrefilter PROPERTIES
        FAIL_REGULAR_EXPRESSION "Vulkan validation\\] (WARN|ERROR);Validation requested but VK_LAYER_KHRONOS_validation not present;debug messenger setup failed;validation disabled;VUID-;VK_ERROR_DEVICE_LOST")

    # Phase 4b-T3.6: SSR Pass placeholder (compute, multi-texture + mat4 UBO).
    add_executable(TestVulkanSSRPass
        RHI/Core/TestVulkanSSRPass.cpp
        ${CMAKE_SOURCE_DIR}/EngineTest/Utils/ImageCompare.cpp
    )
    target_include_directories(TestVulkanSSRPass PRIVATE
        ${CMAKE_SOURCE_DIR}
        ${CMAKE_SOURCE_DIR}/Engine
        ${CMAKE_SOURCE_DIR}/Engine/Common
        ${CMAKE_SOURCE_DIR}/EngineTest
        ${CMAKE_SOURCE_DIR}/third_party/stb
    )
    target_link_libraries(TestVulkanSSRPass PRIVATE Engine)
    target_compile_definitions(TestVulkanSSRPass PRIVATE ENABLE_VULKAN=1)
    add_test(NAME TestVulkanSSRPass COMMAND TestVulkanSSRPass
        WORKING_DIRECTORY ${CMAKE_RUNTIME_OUTPUT_DIRECTORY})
    set_target_properties(TestVulkanSSRPass PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/Tests/UnitTests
    )
    # stale-test port: shared UnitTestAssetsCopy target replaces racy per-target POST_BUILD copy
    add_dependencies(TestVulkanSSRPass UnitTestAssetsCopy)

    # Phase 4b-T3.6: SSR Composite (Fresnel-weighted additive blend with SSR).
    add_executable(TestVulkanSSRComposite
        RHI/Core/TestVulkanSSRComposite.cpp
        ${CMAKE_SOURCE_DIR}/EngineTest/Utils/ImageCompare.cpp
    )
    target_include_directories(TestVulkanSSRComposite PRIVATE
        ${CMAKE_SOURCE_DIR}
        ${CMAKE_SOURCE_DIR}/Engine
        ${CMAKE_SOURCE_DIR}/Engine/Common
        ${CMAKE_SOURCE_DIR}/EngineTest
        ${CMAKE_SOURCE_DIR}/third_party/stb
    )
    target_link_libraries(TestVulkanSSRComposite PRIVATE Engine)
    target_compile_definitions(TestVulkanSSRComposite PRIVATE ENABLE_VULKAN=1)
    add_test(NAME TestVulkanSSRComposite COMMAND TestVulkanSSRComposite
        WORKING_DIRECTORY ${CMAKE_RUNTIME_OUTPUT_DIRECTORY})
    set_target_properties(TestVulkanSSRComposite PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/Tests/UnitTests
    )
    # stale-test port: shared UnitTestAssetsCopy target replaces racy per-target POST_BUILD copy
    add_dependencies(TestVulkanSSRComposite UnitTestAssetsCopy)

    # Phase 4b-T3.6: SSR Trace smoke test (HZB ray march; finite-output check).
    add_executable(TestVulkanSSRTrace
        RHI/Core/TestVulkanSSRTrace.cpp
        ${CMAKE_SOURCE_DIR}/EngineTest/Utils/ImageCompare.cpp
    )
    target_include_directories(TestVulkanSSRTrace PRIVATE
        ${CMAKE_SOURCE_DIR}
        ${CMAKE_SOURCE_DIR}/Engine
        ${CMAKE_SOURCE_DIR}/Engine/Common
        ${CMAKE_SOURCE_DIR}/EngineTest
        ${CMAKE_SOURCE_DIR}/third_party/stb
    )
    target_link_libraries(TestVulkanSSRTrace PRIVATE Engine)
    target_compile_definitions(TestVulkanSSRTrace PRIVATE ENABLE_VULKAN=1)
    add_test(NAME TestVulkanSSRTrace COMMAND TestVulkanSSRTrace
        WORKING_DIRECTORY ${CMAKE_RUNTIME_OUTPUT_DIRECTORY})
    set_target_properties(TestVulkanSSRTrace PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/Tests/UnitTests
    )
    # stale-test port: shared UnitTestAssetsCopy target replaces racy per-target POST_BUILD copy
    add_dependencies(TestVulkanSSRTrace UnitTestAssetsCopy)

    # Phase 4b-T3.7: ForwardPBR_Lite — ForwardLightBuffer (25808B) layout validation.
    add_executable(TestVulkanForwardPBR_Lite
        RHI/Core/TestVulkanForwardPBR_Lite.cpp
        ${CMAKE_SOURCE_DIR}/EngineTest/Utils/ImageCompare.cpp
    )
    target_include_directories(TestVulkanForwardPBR_Lite PRIVATE
        ${CMAKE_SOURCE_DIR}
        ${CMAKE_SOURCE_DIR}/Engine
        ${CMAKE_SOURCE_DIR}/Engine/Common
        ${CMAKE_SOURCE_DIR}/EngineTest
        ${CMAKE_SOURCE_DIR}/third_party/stb
    )
    target_link_libraries(TestVulkanForwardPBR_Lite PRIVATE Engine)
    target_compile_definitions(TestVulkanForwardPBR_Lite PRIVATE ENABLE_VULKAN=1)
    add_test(NAME TestVulkanForwardPBR_Lite COMMAND TestVulkanForwardPBR_Lite)
    set_target_properties(TestVulkanForwardPBR_Lite PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/Tests/UnitTests
    )
    # stale-test port: shared UnitTestAssetsCopy target replaces racy per-target POST_BUILD copy
    add_dependencies(TestVulkanForwardPBR_Lite UnitTestAssetsCopy)

    # Every Vulkan test that reads "Assets/Shaders/..." relative to CWD must run
    # in ${CMAKE_BINARY_DIR}/Tests/UnitTests where UnitTestAssetsCopy stages them.
    foreach(_vk_asset_test IN ITEMS
        TestVulkanVTPrimitives TestVulkanVTPrototype
        TestVulkanTriangle TestVulkanPushConstants TestVulkanDescriptorSet
        TestVulkanSimplePBR TestVulkanStress TestVulkanSwapChain
        TestVulkanFormatParity TestVulkanTextureUpdate TestVulkanLayeredRendering
        TestVulkanComputeBytesLarge TestVulkanSecondaryCommandBuffer
        TestVulkanDepthPrePass TestVulkanToneMap TestVulkanBloom
        TestVulkanForwardPBR_Lite)
        if(TEST "${_vk_asset_test}")
            set_tests_properties("${_vk_asset_test}" PROPERTIES
                WORKING_DIRECTORY "${CMAKE_BINARY_DIR}/Tests/UnitTests")
        endif()
    endforeach()
endif()

# Phase 4b-T2.0: ImageCompare utility (PNG save/load + Wang-Bovik SSIM).
# No GPU dependency — pure host code. Linked into a self-test binary now;
# T2.1 (TestGenerateMetalReference) and T2.4 (TestVulkanForwardRenderer)
# will include the same .cpp as a source so they don't need a shared library.
# VT M1: VTBaker + VTEX 容器测试(平台无关;需 BUILD_VTBAKE 的 astc-encoder)
if(BUILD_VTBAKE)
    add_executable(TestVTEXContainer
        Content/TestVTEXContainer.cpp
        ${CMAKE_SOURCE_DIR}/ContentTools/common/VTBaker.cpp
    )
    target_include_directories(TestVTEXContainer PRIVATE
        ${CMAKE_SOURCE_DIR}
        ${CMAKE_SOURCE_DIR}/Engine
        ${CMAKE_SOURCE_DIR}/ContentTools/common
        ${CMAKE_SOURCE_DIR}/third_party/stb
        ${CMAKE_SOURCE_DIR}/third_party/astc-encoder/Source
    )
    # R4：Windows 无系统 zlib——优先根 CMakeLists WIN32 段 FetchContent 的
    # zlibstatic（ALIAS primal_zlib_static），否则保持原 find_package(QUIET)+z
    # 回退（macOS/Linux 逐字不变）。
    if(WIN32 AND TARGET primal_zlib_static)
        target_link_libraries(TestVTEXContainer PRIVATE astcenc-native-static primal_zlib_static)
    else()
        find_package(ZLIB QUIET)
        if(ZLIB_FOUND)
            target_link_libraries(TestVTEXContainer PRIVATE astcenc-native-static ZLIB::ZLIB)
        else()
            target_link_libraries(TestVTEXContainer PRIVATE astcenc-native-static z)
        endif()
    endif()
    add_test(NAME TestVTEXContainer COMMAND TestVTEXContainer)
    set_target_properties(TestVTEXContainer PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/Tests/UnitTests
    )
endif()

if(NOT EMSCRIPTEN)
    # Real VT worker and queue on the CPU-backed RHI. No shader or baker dependency.
    add_executable(UnitVTStreamingQueue Graphics/TestVTStreamingQueue.cpp)
    target_include_directories(UnitVTStreamingQueue PRIVATE
        ${CMAKE_SOURCE_DIR} ${CMAKE_SOURCE_DIR}/Engine ${CMAKE_SOURCE_DIR}/Engine/Common)
    target_link_libraries(UnitVTStreamingQueue PRIVATE Engine)
    add_test(NAME UnitVTStreamingQueue COMMAND UnitVTStreamingQueue)
    set_tests_properties(UnitVTStreamingQueue PROPERTIES TIMEOUT 30)
endif()

# VT M2: SVT 运行时闭环(feedback 驱动流送 + 淘汰;需 Vulkan + astc/zlib)
if(BUILD_VTBAKE AND ENABLE_VULKAN)
    add_executable(TestVTSVTRuntime
        RHI/Core/TestVTSVTRuntime.cpp
        ${CMAKE_SOURCE_DIR}/ContentTools/common/VTBaker.cpp
        ${CMAKE_SOURCE_DIR}/Engine/Graphics/VirtualTexture/RuntimeVTVolume.cpp
    )
    target_include_directories(TestVTSVTRuntime PRIVATE
        ${CMAKE_SOURCE_DIR}
        ${CMAKE_SOURCE_DIR}/Engine
        ${CMAKE_SOURCE_DIR}/ContentTools/common
        ${CMAKE_SOURCE_DIR}/third_party/stb
        ${CMAKE_SOURCE_DIR}/third_party/astc-encoder/Source
    )
    # R4/R5：同上 TestVTEXContainer——Windows 走 FetchContent zlibstatic
    # （ALIAS primal_zlib_static），其余平台原样。
    if(WIN32 AND TARGET primal_zlib_static)
        target_link_libraries(TestVTSVTRuntime PRIVATE Engine astcenc-native-static primal_zlib_static)
    else()
        find_package(ZLIB QUIET)
        if(ZLIB_FOUND)
            target_link_libraries(TestVTSVTRuntime PRIVATE Engine astcenc-native-static ZLIB::ZLIB)
        else()
            target_link_libraries(TestVTSVTRuntime PRIVATE Engine astcenc-native-static z)
        endif()
    endif()
    target_compile_definitions(TestVTSVTRuntime PRIVATE ENABLE_VULKAN=1)
    add_test(NAME TestVTSVTRuntime COMMAND TestVTSVTRuntime)
    set_tests_properties(TestVTSVTRuntime PROPERTIES FAIL_REGULAR_EXPRESSION "VUID-;Vulkan validation.*ERROR")
    set_target_properties(TestVTSVTRuntime PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/Tests/UnitTests
    )
    # The VT runtime and its tests load Assets/Shaders relative to CTest's working directory.
    set(vt_test_spv)
    foreach(shader IN ITEMS VTSys_TestSample.comp VTSys_UpdatePageTable.comp VTSys_LayerSample.comp
            VTTest_GBufferFill.vert RVTCapture.vert RVTCapture.frag RVTCompress.comp RVTFinalize.comp GBufferVT.frag)
        set(source "${CMAKE_SOURCE_DIR}/EngineTest/assets/shaders/${shader}")
        if(shader STREQUAL "GBufferVT.frag")
            set(source "${CMAKE_SOURCE_DIR}/Engine/Graphics/Vulkan/shaders/Forward/${shader}")
        endif()
        set(spv "${CMAKE_CURRENT_BINARY_DIR}/Assets/Shaders/${shader}.spv")
        add_custom_command(OUTPUT "${spv}"
            COMMAND ${CMAKE_COMMAND} -E make_directory "${CMAKE_CURRENT_BINARY_DIR}/Assets/Shaders"
            COMMAND "${UNITTEST_GLSLANG}" -V "${source}" -o "${spv}"
            DEPENDS "${source}" VERBATIM)
        list(APPEND vt_test_spv "${spv}")
    endforeach()
    add_custom_target(VTSVTTestShaders DEPENDS ${vt_test_spv})
    add_dependencies(TestVTSVTRuntime VTSVTTestShaders)
endif()

add_executable(TestImageCompare
    RHI/Core/TestImageCompare.cpp
    ${CMAKE_SOURCE_DIR}/EngineTest/Utils/ImageCompare.cpp
)
target_include_directories(TestImageCompare PRIVATE
    ${CMAKE_SOURCE_DIR}
    ${CMAKE_SOURCE_DIR}/Engine
    ${CMAKE_SOURCE_DIR}/Engine/Common
    ${CMAKE_SOURCE_DIR}/EngineTest
    ${CMAKE_SOURCE_DIR}/third_party/stb
)
add_test(NAME TestImageCompare COMMAND TestImageCompare)
set_target_properties(TestImageCompare PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/Tests/UnitTests
)

# 创建RHI资源管理测试
add_executable(StandaloneRHI_Resource_Test RHI/Core/TestRHIResource.cpp)
# 不依赖任何Engine头文件或库，完全独立
add_test(NAME StandaloneRHI_Resource_Test COMMAND StandaloneRHI_Resource_Test)
set_target_properties(StandaloneRHI_Resource_Test PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/Tests/UnitTests
)
target_compile_definitions(StandaloneRHI_Resource_Test PRIVATE $<$<CONFIG:Debug>:DEBUG> $<$<CONFIG:Debug>:_DEBUG>)

# 创建RHI自适应内存池测试
add_executable(StandaloneRHI_AdaptiveMemoryPool_Test 
    RHI/Core/TestRHIAdaptiveMemoryPool.cpp
    ${CMAKE_SOURCE_DIR}/Engine/Graphics/RHI/Core/RHIAdaptiveMemoryPool.cpp
    ${CMAKE_SOURCE_DIR}/Engine/Graphics/RHI/Core/RHIMemoryPool.cpp
    ${CMAKE_SOURCE_DIR}/Engine/Graphics/RHI/Core/RHIGarbageCollector.cpp
)
# 不依赖任何Engine头文件或库，完全独立
add_test(NAME StandaloneRHI_AdaptiveMemoryPool_Test COMMAND StandaloneRHI_AdaptiveMemoryPool_Test)
set_target_properties(StandaloneRHI_AdaptiveMemoryPool_Test PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/Tests/UnitTests
)
target_include_directories(StandaloneRHI_AdaptiveMemoryPool_Test PRIVATE 
    ${CMAKE_SOURCE_DIR}
    ${CMAKE_SOURCE_DIR}/Engine
    ${CMAKE_SOURCE_DIR}/Engine/Common
)
target_compile_definitions(StandaloneRHI_AdaptiveMemoryPool_Test PRIVATE $<$<CONFIG:Debug>:DEBUG> $<$<CONFIG:Debug>:_DEBUG>)

# 创建哈希基准测试
add_executable(HashBenchmark RHI/Core/HashBenchmark.cpp)
# 不依赖任何Engine头文件或库，完全独立
add_test(NAME HashBenchmark COMMAND HashBenchmark)
set_target_properties(HashBenchmark PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/Tests/UnitTests
)

# 创建RHI批渲染提交测试
add_executable(StandaloneRHI_BatchRenderer_Test RHI/Core/TestRHIBatchRenderer.cpp)
# 添加Engine头文件包含路径
target_include_directories(StandaloneRHI_BatchRenderer_Test PRIVATE 
    ${CMAKE_SOURCE_DIR}
    ${CMAKE_SOURCE_DIR}/Engine
    ${CMAKE_SOURCE_DIR}/Engine/Common
)
# 链接Engine库以获取RHIBatchRenderer实现
target_link_libraries(StandaloneRHI_BatchRenderer_Test PRIVATE Engine)
add_test(NAME StandaloneRHI_BatchRenderer_Test COMMAND StandaloneRHI_BatchRenderer_Test)
set_target_properties(StandaloneRHI_BatchRenderer_Test PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/Tests/UnitTests
)
target_compile_definitions(StandaloneRHI_BatchRenderer_Test PRIVATE $<$<CONFIG:Debug>:DEBUG> $<$<CONFIG:Debug>:_DEBUG>)

# 创建RHI确定性预取测试
add_executable(StandaloneRHI_DeterministicPrefetch_Test RHI/Core/TestRHIDeterministicPrefetch.cpp)
# 添加Engine头文件包含路径
target_include_directories(StandaloneRHI_DeterministicPrefetch_Test PRIVATE 
    ${CMAKE_SOURCE_DIR}
    ${CMAKE_SOURCE_DIR}/Engine
    ${CMAKE_SOURCE_DIR}/Engine/Common
)
# 链接Engine库以获取RHIDeterministicPrefetch实现
target_link_libraries(StandaloneRHI_DeterministicPrefetch_Test PRIVATE Engine)
add_test(NAME StandaloneRHI_DeterministicPrefetch_Test COMMAND StandaloneRHI_DeterministicPrefetch_Test)
set_target_properties(StandaloneRHI_DeterministicPrefetch_Test PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/Tests/UnitTests
)
target_compile_definitions(StandaloneRHI_DeterministicPrefetch_Test PRIVATE $<$<CONFIG:Debug>:DEBUG> $<$<CONFIG:Debug>:_DEBUG>)

# 创建ShadowUtils测试
add_executable(StandaloneRHI_ShadowUtils_Test 
    Graphics/TestShadowUtils.cpp
    ${CMAKE_SOURCE_DIR}/Engine/Graphics/RHI/Utils/ShadowUtils.h
)
# 不依赖任何Engine头文件或库，完全独立
add_test(NAME StandaloneRHI_ShadowUtils_Test COMMAND StandaloneRHI_ShadowUtils_Test)
set_target_properties(StandaloneRHI_ShadowUtils_Test PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/Tests/UnitTests
)
target_include_directories(StandaloneRHI_ShadowUtils_Test PRIVATE 
    ${CMAKE_SOURCE_DIR}
    ${CMAKE_SOURCE_DIR}/Engine
    ${CMAKE_SOURCE_DIR}/Engine/Common
)
target_compile_definitions(StandaloneRHI_ShadowUtils_Test PRIVATE $<$<CONFIG:Debug>:DEBUG> $<$<CONFIG:Debug>:_DEBUG>)
# stale-test port: sources grew references (RenderView::SetViewMatrix, content::get_rhi_mesh_*)
# not covered by the hand-picked file list; link Engine for the remainder.
target_link_libraries(StandaloneRHI_ShadowUtils_Test PRIVATE Engine)

# 创建 Spherical Harmonics 测试
add_executable(TestSphericalHarmonics Graphics/TestSphericalHarmonics.cpp)
add_test(NAME TestSphericalHarmonics COMMAND TestSphericalHarmonics)
set_target_properties(TestSphericalHarmonics PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/Tests/UnitTests
)
target_include_directories(TestSphericalHarmonics PRIVATE
    ${CMAKE_SOURCE_DIR}
    ${CMAKE_SOURCE_DIR}/Engine
    ${CMAKE_SOURCE_DIR}/Engine/Common
)
target_compile_definitions(TestSphericalHarmonics PRIVATE $<$<CONFIG:Debug>:DEBUG> $<$<CONFIG:Debug>:_DEBUG>)

# DDGI scene-fit probe grid 推导（Docs/2026-09-18-ddgi-scene-fit-probe-grid-plan.md §6.1）
add_executable(TestDDGIFitGrid Graphics/TestDDGIFitGrid.cpp)
add_test(NAME UnitDDGIFitGrid COMMAND TestDDGIFitGrid)
set_target_properties(TestDDGIFitGrid PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/Tests/UnitTests
)
target_include_directories(TestDDGIFitGrid PRIVATE
    ${CMAKE_SOURCE_DIR}
    ${CMAKE_SOURCE_DIR}/Engine
    ${CMAKE_SOURCE_DIR}/Engine/Common
)
target_compile_definitions(TestDDGIFitGrid PRIVATE $<$<CONFIG:Debug>:DEBUG> $<$<CONFIG:Debug>:_DEBUG>)

if(CMAKE_CXX_COMPILER_ID MATCHES "Clang|GNU")
    target_compile_options(TestDDGIFitGrid PRIVATE -fno-fast-math)
endif()

add_executable(TestPlacementSdfDiscovery Graphics/TestPlacementSdfDiscovery.cpp)
add_test(NAME UnitPlacementSdfDiscovery COMMAND TestPlacementSdfDiscovery)
set_target_properties(TestPlacementSdfDiscovery PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/Tests/UnitTests
)
target_include_directories(TestPlacementSdfDiscovery PRIVATE ${CMAKE_SOURCE_DIR} ${CMAKE_SOURCE_DIR}/Engine ${CMAKE_SOURCE_DIR}/Engine/Common)

# 创建 PRT Baker 测试
add_executable(TestPRTBaker Graphics/TestPRTBaker.cpp)
target_include_directories(TestPRTBaker PRIVATE 
    ${CMAKE_SOURCE_DIR}
    ${CMAKE_SOURCE_DIR}/Engine
    ${CMAKE_SOURCE_DIR}/Engine/Common
)
target_link_libraries(TestPRTBaker PRIVATE Engine)
add_test(NAME TestPRTBaker COMMAND TestPRTBaker)
set_target_properties(TestPRTBaker PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/Tests/UnitTests
)
target_compile_definitions(TestPRTBaker PRIVATE $<$<CONFIG:Debug>:DEBUG> $<$<CONFIG:Debug>:_DEBUG>)

# 创建SamplingUtils测试
add_executable(StandaloneRHI_SamplingUtils_Test Graphics/TestSamplingUtils.cpp)
target_include_directories(StandaloneRHI_SamplingUtils_Test PRIVATE 
    ${CMAKE_SOURCE_DIR}
    ${CMAKE_SOURCE_DIR}/Engine
    ${CMAKE_SOURCE_DIR}/Engine/Common
    ${CMAKE_SOURCE_DIR}/EngineTest
)
target_link_libraries(StandaloneRHI_SamplingUtils_Test PRIVATE Engine)
add_test(NAME StandaloneRHI_SamplingUtils_Test COMMAND StandaloneRHI_SamplingUtils_Test)
set_target_properties(StandaloneRHI_SamplingUtils_Test PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/Tests/UnitTests
)
target_compile_definitions(StandaloneRHI_SamplingUtils_Test PRIVATE $<$<CONFIG:Debug>:DEBUG> $<$<CONFIG:Debug>:_DEBUG>)


# 创建Metal数学库测试
if(APPLE)
    add_executable(TestMetalMath Graphics/Metal/TestMetalMath.cpp)
    target_include_directories(TestMetalMath PRIVATE 
        ${CMAKE_SOURCE_DIR}
        ${CMAKE_SOURCE_DIR}/Engine
        ${CMAKE_SOURCE_DIR}/Engine/Common
        ${CMAKE_SOURCE_DIR}/OSAPI/MAC
    )
    # MetalMath是header-only的，不需要链接Metal框架，只需要Foundation等

    if(NOT PRIMAL_IOS)
        add_executable(TestMetalIBLCoverage RHI/Metal/TestMetalIBLCoverage.cpp)
        target_include_directories(TestMetalIBLCoverage PRIVATE
            ${CMAKE_SOURCE_DIR} ${CMAKE_SOURCE_DIR}/Engine ${CMAKE_SOURCE_DIR}/Engine/Common
            ${CMAKE_SOURCE_DIR}/OSAPI/MAC)
        target_link_libraries(TestMetalIBLCoverage PRIVATE Engine
            "-framework Foundation" "-framework Metal" "-framework MetalKit" "-framework QuartzCore")
        add_test(NAME TestMetalIBLCoverage COMMAND TestMetalIBLCoverage)
        # Use the production RHI shaders, without the test host's legacy shaders/ overrides.
        set_tests_properties(TestMetalIBLCoverage PROPERTIES WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}"
            ENVIRONMENT "MTL_DEBUG_LAYER=1;PRIMAL_METAL_VALIDATE=1" TIMEOUT 120 RUN_SERIAL TRUE)
    endif()

    # 创建Metal Pipeline测试
    add_executable(TestMetalPipeline Graphics/Metal/TestMetalPipeline.cpp)
    target_include_directories(TestMetalPipeline PRIVATE 
        ${CMAKE_SOURCE_DIR}
        ${CMAKE_SOURCE_DIR}/Engine
        ${CMAKE_SOURCE_DIR}/Engine/Common
        ${CMAKE_SOURCE_DIR}/OSAPI/MAC
    )
    # 链接 Engine 库 (包含 Metal RHI 实现)
    target_link_libraries(TestMetalPipeline PRIVATE Engine)
    add_test(NAME TestMetalPipeline COMMAND TestMetalPipeline)
    set_target_properties(TestMetalPipeline PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/Tests/UnitTests
    )

    target_link_libraries(TestMetalMath PRIVATE 
        "-framework Foundation"
        "-framework Metal"
        "-framework MetalKit"
        "-framework QuartzCore"
    )
    add_test(NAME TestMetalMath COMMAND TestMetalMath)
    set_target_properties(TestMetalMath PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/Tests/UnitTests
    )

    # 创建Metal设备测试
    add_executable(TestMetalDevice Graphics/Metal/TestMetalDevice.cpp)
    target_include_directories(TestMetalDevice PRIVATE 
        ${CMAKE_SOURCE_DIR}
        ${CMAKE_SOURCE_DIR}/Engine
        ${CMAKE_SOURCE_DIR}/Engine/Common
        ${CMAKE_SOURCE_DIR}/OSAPI/MAC
    )
    target_link_libraries(TestMetalDevice PRIVATE 
        Engine
        "-framework Foundation"
        "-framework Metal"
        "-framework MetalKit"
        "-framework QuartzCore"
    )
    add_test(NAME TestMetalDevice COMMAND TestMetalDevice)
    set_target_properties(TestMetalDevice PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/Tests/UnitTests
    )

    # 创建Metal资源测试
    add_executable(TestMetalResource Graphics/Metal/TestMetalResource.cpp)
    target_include_directories(TestMetalResource PRIVATE 
        ${CMAKE_SOURCE_DIR}
        ${CMAKE_SOURCE_DIR}/Engine
        ${CMAKE_SOURCE_DIR}/Engine/Common
        ${CMAKE_SOURCE_DIR}/OSAPI/MAC
    )
    target_link_libraries(TestMetalResource PRIVATE 
        Engine
        "-framework Foundation"
        "-framework Metal"
        "-framework MetalKit"
        "-framework QuartzCore"
    )
    add_test(NAME TestMetalResource COMMAND TestMetalResource)
    set_target_properties(TestMetalResource PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/Tests/UnitTests
    )

    # 创建Metal纹理测试
    add_executable(TestMetalTexture Graphics/Metal/TestMetalTexture.cpp)
    target_include_directories(TestMetalTexture PRIVATE
        ${CMAKE_SOURCE_DIR}
        ${CMAKE_SOURCE_DIR}/Engine
        ${CMAKE_SOURCE_DIR}/Engine/Common
        ${CMAKE_SOURCE_DIR}/OSAPI/MAC
    )
    target_link_libraries(TestMetalTexture PRIVATE
        Engine
        "-framework Foundation"
        "-framework Metal"
        "-framework MetalKit"
        "-framework QuartzCore"
    )
    add_test(NAME TestMetalTexture COMMAND TestMetalTexture)
    set_target_properties(TestMetalTexture PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/Tests/UnitTests
    )

    # DXGI→Metal 格式转换回归测试 (PNG 导入崩溃 bug)
    add_executable(TestMetalContentFormatConversion Graphics/Metal/TestMetalContentFormatConversion.cpp)
    target_include_directories(TestMetalContentFormatConversion PRIVATE
        ${CMAKE_SOURCE_DIR}
        ${CMAKE_SOURCE_DIR}/Engine
        ${CMAKE_SOURCE_DIR}/Engine/Common
        ${CMAKE_SOURCE_DIR}/OSAPI/MAC
    )
    target_link_libraries(TestMetalContentFormatConversion PRIVATE
        Engine
        "-framework Foundation"
        "-framework Metal"
        "-framework MetalKit"
        "-framework QuartzCore"
    )
    add_test(NAME TestMetalContentFormatConversion COMMAND TestMetalContentFormatConversion)
    set_target_properties(TestMetalContentFormatConversion PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/Tests/UnitTests
    )

    # 创建Metal命令缓冲区测试
    add_executable(TestMetalCommandBuffer Graphics/Metal/TestMetalCommandBuffer.cpp)
    target_include_directories(TestMetalCommandBuffer PRIVATE 
        ${CMAKE_SOURCE_DIR}
        ${CMAKE_SOURCE_DIR}/Engine
        ${CMAKE_SOURCE_DIR}/Engine/Common
        ${CMAKE_SOURCE_DIR}/OSAPI/MAC
    )
    target_link_libraries(TestMetalCommandBuffer PRIVATE 
        Engine
        "-framework Foundation"
        "-framework Metal"
        "-framework MetalKit"
        "-framework QuartzCore"
    )
    add_test(NAME TestMetalCommandBuffer COMMAND TestMetalCommandBuffer)
    set_target_properties(TestMetalCommandBuffer PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/Tests/UnitTests
    )

    # 创建Metal资源绑定测试
    add_executable(TestMetalResourceBinding Graphics/Metal/TestMetalResourceBinding.cpp)
    target_include_directories(TestMetalResourceBinding PRIVATE 
        ${CMAKE_SOURCE_DIR}
        ${CMAKE_SOURCE_DIR}/Engine
        ${CMAKE_SOURCE_DIR}/Engine/Common
        ${CMAKE_SOURCE_DIR}/OSAPI/MAC
    )
    target_link_libraries(TestMetalResourceBinding PRIVATE 
        Engine
        "-framework Foundation"
        "-framework Metal"
        "-framework MetalKit"
        "-framework QuartzCore"
    )
    add_test(NAME TestMetalResourceBinding COMMAND TestMetalResourceBinding)
    set_target_properties(TestMetalResourceBinding PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/Tests/UnitTests
    )

    # 创建Metal同步和查询测试
    add_executable(TestMetalSyncQuery Graphics/Metal/TestMetalSyncQuery.cpp)
    target_include_directories(TestMetalSyncQuery PRIVATE 
        ${CMAKE_SOURCE_DIR}
        ${CMAKE_SOURCE_DIR}/Engine
        ${CMAKE_SOURCE_DIR}/Engine/Common
        ${CMAKE_SOURCE_DIR}/OSAPI/MAC
    )
    target_link_libraries(TestMetalSyncQuery PRIVATE 
        Engine
        "-framework Foundation"
        "-framework Metal"
        "-framework MetalKit"
        "-framework QuartzCore"
    )
    add_test(NAME TestMetalSyncQuery COMMAND TestMetalSyncQuery)
    set_target_properties(TestMetalSyncQuery PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/Tests/UnitTests
    )

    # PR4 Spike: encoder-level memoryBarrier validation
    add_executable(TestMetalEncoderBarrierSpike Graphics/Metal/TestMetalEncoderBarrierSpike.cpp)
    target_include_directories(TestMetalEncoderBarrierSpike PRIVATE
        ${CMAKE_SOURCE_DIR}
        ${CMAKE_SOURCE_DIR}/Engine
        ${CMAKE_SOURCE_DIR}/Engine/Common
        ${CMAKE_SOURCE_DIR}/OSAPI/MAC
    )
    target_link_libraries(TestMetalEncoderBarrierSpike PRIVATE
        Engine
        "-framework Foundation"
        "-framework Metal"
        "-framework MetalKit"
        "-framework QuartzCore"
    )
    add_test(NAME TestMetalEncoderBarrierSpike COMMAND TestMetalEncoderBarrierSpike)
    set_target_properties(TestMetalEncoderBarrierSpike PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/Tests/UnitTests
    )

    # 创建Metal混合状态测试
    add_executable(TestMetalBlendState Graphics/Metal/TestMetalBlendState.cpp)
    target_include_directories(TestMetalBlendState PRIVATE 
        ${CMAKE_SOURCE_DIR}
        ${CMAKE_SOURCE_DIR}/Engine
        ${CMAKE_SOURCE_DIR}/Engine/Common
        ${CMAKE_SOURCE_DIR}/OSAPI/MAC
    )
    target_link_libraries(TestMetalBlendState PRIVATE 
        Engine
        "-framework Foundation"
        "-framework Metal"
        "-framework MetalKit"
        "-framework QuartzCore"
    )
    add_test(NAME TestMetalBlendState COMMAND TestMetalBlendState)
    set_target_properties(TestMetalBlendState PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/Tests/UnitTests
    )

    # 创建Metal交换链测试
    add_executable(TestMetalSwapChain Graphics/Metal/TestMetalSwapChain.cpp)
    target_include_directories(TestMetalSwapChain PRIVATE 
        ${CMAKE_SOURCE_DIR}
        ${CMAKE_SOURCE_DIR}/Engine
        ${CMAKE_SOURCE_DIR}/Engine/Common
        ${CMAKE_SOURCE_DIR}/OSAPI/MAC
    )
    target_link_libraries(TestMetalSwapChain PRIVATE 
        Engine
        "-framework Foundation"
        "-framework Metal"
        "-framework MetalKit"
        "-framework QuartzCore"
    )
    add_test(NAME TestMetalSwapChain COMMAND TestMetalSwapChain)
    set_target_properties(TestMetalSwapChain PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/Tests/UnitTests
    )

    # 创建Metal着色器和管线测试
    add_executable(TestMetalShaderPipeline Graphics/Metal/TestMetalShaderPipeline.cpp)
    target_include_directories(TestMetalShaderPipeline PRIVATE 
        ${CMAKE_SOURCE_DIR}
        ${CMAKE_SOURCE_DIR}/Engine
        ${CMAKE_SOURCE_DIR}/Engine/Common
        ${CMAKE_SOURCE_DIR}/OSAPI/MAC
    )
    target_link_libraries(TestMetalShaderPipeline PRIVATE 
        Engine
        "-framework Foundation"
        "-framework Metal"
        "-framework MetalKit"
        "-framework QuartzCore"
    )
    add_test(NAME TestMetalShaderPipeline COMMAND TestMetalShaderPipeline)
    set_target_properties(TestMetalShaderPipeline PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/Tests/UnitTests
    )

    # 创建 Metal Descriptor Set 测试
    add_executable(TestMetalDescriptorSet Graphics/Metal/TestMetalDescriptorSet.cpp)
    target_include_directories(TestMetalDescriptorSet PRIVATE
        ${CMAKE_SOURCE_DIR}
        ${CMAKE_SOURCE_DIR}/Engine
        ${CMAKE_SOURCE_DIR}/Engine/Common
        ${CMAKE_SOURCE_DIR}/OSAPI/MAC
    )
    target_link_libraries(TestMetalDescriptorSet PRIVATE
        Engine
        "-framework Foundation"
        "-framework Metal"
        "-framework MetalKit"
        "-framework QuartzCore"
    )
    add_test(NAME TestMetalDescriptorSet COMMAND TestMetalDescriptorSet)
    set_target_properties(TestMetalDescriptorSet PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/Tests/UnitTests
    )

    # Phase 4b-T2.1: Metal raw RHI PBR parity test.
    # Mirrors TestVulkanSimplePBR — renders sphere via embedded MSL SimplePBR shader
    # → 64×64 RGBA16F RT → readback → RGBA16F→RGBA8 tonemap → save sphere_metal.png.
    # Output PNG is the parity reference for the Vulkan SSIM check (target ≥ 0.95).
    add_executable(TestMetalSimplePBR
        Graphics/Metal/TestMetalSimplePBR.cpp
        ${CMAKE_SOURCE_DIR}/EngineTest/Utils/ImageCompare.cpp
    )
    target_include_directories(TestMetalSimplePBR PRIVATE
        ${CMAKE_SOURCE_DIR}
        ${CMAKE_SOURCE_DIR}/Engine
        ${CMAKE_SOURCE_DIR}/Engine/Common
        ${CMAKE_SOURCE_DIR}/EngineTest
        ${CMAKE_SOURCE_DIR}/OSAPI/MAC
        ${CMAKE_SOURCE_DIR}/third_party/stb
    )
    target_link_libraries(TestMetalSimplePBR PRIVATE
        Engine
        "-framework Foundation"
        "-framework Metal"
        "-framework MetalKit"
        "-framework QuartzCore"
    )
    add_test(NAME TestMetalSimplePBR COMMAND TestMetalSimplePBR)
    set_target_properties(TestMetalSimplePBR PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/Tests/UnitTests
    )

    # Phase 4b-T3.1: Metal reference generator for DepthPrePass parity.
    # Mirrors TestVulkanDepthPrePass — renders sphere via embedded MSL camera-depth
    # shader → 64×64 D32_FLOAT depth-only RT → readback → Depth32ToRGBA8 → save
    # Assets/ReferenceImages/P4b-T3/depth_sphere_metal.png.
    # Output PNG is the parity reference for TestVulkanDepthPrePass's SSIM check.
    add_executable(TestMetalDepthPrePass
        Graphics/Metal/TestMetalDepthPrePass.cpp
        ${CMAKE_SOURCE_DIR}/EngineTest/Utils/ImageCompare.cpp
    )
    target_include_directories(TestMetalDepthPrePass PRIVATE
        ${CMAKE_SOURCE_DIR}
        ${CMAKE_SOURCE_DIR}/Engine
        ${CMAKE_SOURCE_DIR}/Engine/Common
        ${CMAKE_SOURCE_DIR}/EngineTest
        ${CMAKE_SOURCE_DIR}/OSAPI/MAC
        ${CMAKE_SOURCE_DIR}/third_party/stb
    )
    target_link_libraries(TestMetalDepthPrePass PRIVATE
        Engine
        "-framework Foundation"
        "-framework Metal"
        "-framework MetalKit"
        "-framework QuartzCore"
    )
    add_test(NAME TestMetalDepthPrePass COMMAND TestMetalDepthPrePass)
    set_target_properties(TestMetalDepthPrePass PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/Tests/UnitTests
    )
    # stale-test port: shared UnitTestAssetsCopy target replaces racy per-target POST_BUILD copy
    add_dependencies(TestMetalDepthPrePass UnitTestAssetsCopy)

    # P4c: Metal-side reference frame generator for the F1-F7 cross-backend
    # SSIM acceptance (mirrors the Vulkan P4c tests' deterministic scenes).
    add_executable(TestMetalP4cReferences
        Graphics/Metal/TestMetalP4cReferences.cpp
        ${CMAKE_SOURCE_DIR}/EngineTest/Utils/ImageCompare.cpp
    )
    target_include_directories(TestMetalP4cReferences PRIVATE
        ${CMAKE_SOURCE_DIR}
        ${CMAKE_SOURCE_DIR}/Engine
        ${CMAKE_SOURCE_DIR}/Engine/Common
        ${CMAKE_SOURCE_DIR}/EngineTest
        ${CMAKE_SOURCE_DIR}/OSAPI/MAC
        ${CMAKE_SOURCE_DIR}/third_party/stb
    )
    target_link_libraries(TestMetalP4cReferences PRIVATE
        Engine
        "-framework Foundation"
        "-framework Metal"
        "-framework MetalKit"
        "-framework QuartzCore"
    )
    add_test(NAME TestMetalP4cReferences COMMAND TestMetalP4cReferences)
    set_target_properties(TestMetalP4cReferences PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/Tests/UnitTests
    )
    # stale-test port: shared UnitTestAssetsCopy target replaces racy per-target POST_BUILD copy
    add_dependencies(TestMetalP4cReferences UnitTestAssetsCopy)

    # VT M0: readback ring / R16_UINT texelFetch / UpdateTextureRegion / ASTC query (Metal)
    add_executable(TestMetalVTPrimitives Graphics/Metal/TestMetalVTPrimitives.cpp)
    target_include_directories(TestMetalVTPrimitives PRIVATE
        ${CMAKE_SOURCE_DIR}
        ${CMAKE_SOURCE_DIR}/Engine
        ${CMAKE_SOURCE_DIR}/Engine/Common
        ${CMAKE_SOURCE_DIR}/EngineTest
    )
    target_link_libraries(TestMetalVTPrimitives PRIVATE
        Engine
        "-framework Foundation"
        "-framework Metal"
        "-framework MetalKit"
        "-framework QuartzCore"
    )
    add_test(NAME TestMetalVTPrimitives COMMAND TestMetalVTPrimitives)
    set_target_properties(TestMetalVTPrimitives PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/Tests/UnitTests
    )
    add_dependencies(TestMetalVTPrimitives UnitTestAssetsCopy)

    # VT M0 原型 (Metal): 页表 + 物理 atlas + 两段式采样端到端
    add_executable(TestMetalVTPrototype Graphics/Metal/TestMetalVTPrototype.cpp)
    target_include_directories(TestMetalVTPrototype PRIVATE
        ${CMAKE_SOURCE_DIR}
        ${CMAKE_SOURCE_DIR}/Engine
        ${CMAKE_SOURCE_DIR}/Engine/Common
        ${CMAKE_SOURCE_DIR}/EngineTest
    )
    target_link_libraries(TestMetalVTPrototype PRIVATE
        Engine
        "-framework Foundation"
        "-framework Metal"
        "-framework MetalKit"
        "-framework QuartzCore"
    )
    add_test(NAME TestMetalVTPrototype COMMAND TestMetalVTPrototype)
    set_target_properties(TestMetalVTPrototype PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/Tests/UnitTests
    )
    add_dependencies(TestMetalVTPrototype UnitTestAssetsCopy)

    # P4c §4: ForwardRenderer integration frame-time twin (Metal side) for the
    # ±5% cross-backend performance gate.
    add_executable(TestMetalForwardRendererIntegration
        Graphics/Metal/TestMetalForwardRendererIntegration.cpp
    )
    target_include_directories(TestMetalForwardRendererIntegration PRIVATE
        ${CMAKE_SOURCE_DIR}
        ${CMAKE_SOURCE_DIR}/Engine
        ${CMAKE_SOURCE_DIR}/Engine/Common
        ${CMAKE_SOURCE_DIR}/EngineTest
        ${CMAKE_SOURCE_DIR}/OSAPI/MAC
    )
    target_link_libraries(TestMetalForwardRendererIntegration PRIVATE
        Engine
        "-framework Foundation"
        "-framework Metal"
        "-framework MetalKit"
        "-framework QuartzCore"
    )
    add_test(NAME TestMetalForwardRendererIntegration COMMAND TestMetalForwardRendererIntegration)
    set_target_properties(TestMetalForwardRendererIntegration PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/Tests/UnitTests
    )

    # T3.2: Metal reference generator for ShadowPass parity (4 cascade layers).
    add_executable(TestMetalShadowPass
        Graphics/Metal/TestMetalShadowPass.cpp
        ${CMAKE_SOURCE_DIR}/EngineTest/Utils/ImageCompare.cpp
    )
    target_include_directories(TestMetalShadowPass PRIVATE
        ${CMAKE_SOURCE_DIR}
        ${CMAKE_SOURCE_DIR}/Engine
        ${CMAKE_SOURCE_DIR}/Engine/Common
        ${CMAKE_SOURCE_DIR}/EngineTest
        ${CMAKE_SOURCE_DIR}/OSAPI/MAC
        ${CMAKE_SOURCE_DIR}/third_party/stb
    )
    target_link_libraries(TestMetalShadowPass PRIVATE
        Engine
        "-framework Foundation"
        "-framework Metal"
        "-framework MetalKit"
        "-framework QuartzCore"
    )
    add_test(NAME TestMetalShadowPass COMMAND TestMetalShadowPass)
    set_target_properties(TestMetalShadowPass PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/Tests/UnitTests
    )
    # stale-test port: shared UnitTestAssetsCopy target replaces racy per-target POST_BUILD copy
    add_dependencies(TestMetalShadowPass UnitTestAssetsCopy)

    # T3.4: Metal reference generator for ToneMap parity (ACES + gamma).
    add_executable(TestMetalToneMap
        Graphics/Metal/TestMetalToneMap.cpp
        ${CMAKE_SOURCE_DIR}/EngineTest/Utils/ImageCompare.cpp
    )
    target_include_directories(TestMetalToneMap PRIVATE
        ${CMAKE_SOURCE_DIR}
        ${CMAKE_SOURCE_DIR}/Engine
        ${CMAKE_SOURCE_DIR}/Engine/Common
        ${CMAKE_SOURCE_DIR}/EngineTest
        ${CMAKE_SOURCE_DIR}/OSAPI/MAC
        ${CMAKE_SOURCE_DIR}/third_party/stb
    )
    target_link_libraries(TestMetalToneMap PRIVATE
        Engine
        "-framework Foundation"
        "-framework Metal"
        "-framework MetalKit"
        "-framework QuartzCore"
    )
    add_test(NAME TestMetalToneMap COMMAND TestMetalToneMap)
    set_target_properties(TestMetalToneMap PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/Tests/UnitTests
    )
    # stale-test port: shared UnitTestAssetsCopy target replaces racy per-target POST_BUILD copy
    add_dependencies(TestMetalToneMap UnitTestAssetsCopy)

    # 创建Metal命令编码测试
    add_executable(TestMetalCommandEncoding Graphics/Metal/TestMetalCommandEncoding.cpp)
    target_include_directories(TestMetalCommandEncoding PRIVATE 
        ${CMAKE_SOURCE_DIR}
        ${CMAKE_SOURCE_DIR}/Engine
        ${CMAKE_SOURCE_DIR}/Engine/Common
        ${CMAKE_SOURCE_DIR}/OSAPI/MAC
    )
    target_link_libraries(TestMetalCommandEncoding PRIVATE Engine "-framework Foundation" "-framework Metal" "-framework MetalKit" "-framework QuartzCore")
    add_test(NAME TestMetalCommandEncoding COMMAND TestMetalCommandEncoding)
    set_target_properties(TestMetalCommandEncoding PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/Tests/UnitTests
    )
    target_compile_definitions(TestMetalCommandEncoding PRIVATE $<$<CONFIG:Debug>:DEBUG> $<$<CONFIG:Debug>:_DEBUG>)

    # 创建 Metal Shader 熱重载测试
    add_executable(TestMetalHotReload Graphics/Metal/TestMetalHotReload.cpp)
    target_include_directories(TestMetalHotReload PRIVATE
        ${CMAKE_SOURCE_DIR}
        ${CMAKE_SOURCE_DIR}/Engine
        ${CMAKE_SOURCE_DIR}/Engine/Common
        ${CMAKE_SOURCE_DIR}/OSAPI/MAC
    )
    target_link_libraries(TestMetalHotReload PRIVATE Engine "-framework Foundation" "-framework Metal" "-framework MetalKit" "-framework QuartzCore")
    add_test(NAME TestMetalHotReload COMMAND TestMetalHotReload)
    set_target_properties(TestMetalHotReload PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/Tests/UnitTests
    )
    target_compile_definitions(TestMetalHotReload PRIVATE $<$<CONFIG:Debug>:DEBUG> $<$<CONFIG:Debug>:_DEBUG>)

    # 创建 ShaderIR + MaterialGraphToIR 测试
    add_executable(TestShaderIR Graphics/TestShaderIR.cpp)
    target_include_directories(TestShaderIR PRIVATE
        ${CMAKE_SOURCE_DIR}
        ${CMAKE_SOURCE_DIR}/Engine
        ${CMAKE_SOURCE_DIR}/Engine/Common
    )
    target_link_libraries(TestShaderIR PRIVATE Engine "-framework Foundation" "-framework Metal" "-framework QuartzCore")
    add_test(NAME TestShaderIR COMMAND TestShaderIR)
    set_target_properties(TestShaderIR PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/Tests/UnitTests
    )
    target_compile_definitions(TestShaderIR PRIVATE $<$<CONFIG:Debug>:DEBUG> $<$<CONFIG:Debug>:_DEBUG>)

    # 创建 IBL Shader 测试
    add_executable(StandaloneGraphics_IBL_Test Graphics/TestIBLShaders.cpp)
    target_include_directories(StandaloneGraphics_IBL_Test PRIVATE 
        ${CMAKE_SOURCE_DIR}
        ${CMAKE_SOURCE_DIR}/Engine
        ${CMAKE_SOURCE_DIR}/Engine/Common
        ${CMAKE_SOURCE_DIR}/EngineTest/UnitTests
    )
    target_compile_definitions(StandaloneGraphics_IBL_Test PRIVATE $<$<CONFIG:Debug>:DEBUG> $<$<CONFIG:Debug>:_DEBUG> STANDALONE_TEST PROJECT_ROOT="${CMAKE_SOURCE_DIR}")
    add_test(NAME StandaloneGraphics_IBL_Test COMMAND StandaloneGraphics_IBL_Test)
    set_target_properties(StandaloneGraphics_IBL_Test PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/Tests/UnitTests
    )
    set_target_properties(StandaloneGraphics_IBL_Test PROPERTIES FOLDER "Tests/Graphics")

    # 创建Material测试
    add_executable(StandaloneGraphics_Material_Test 
        Graphics/TestMaterial.cpp
        ${CMAKE_SOURCE_DIR}/Engine/Graphics/Material.cpp
        ${CMAKE_SOURCE_DIR}/Engine/Graphics/MaterialInstance.cpp
        ${CMAKE_SOURCE_DIR}/Engine/Graphics/RHI/Core/RHIResource.cpp
        ${CMAKE_SOURCE_DIR}/Engine/Graphics/RHI/Core/RHIGarbageCollector.cpp
    )
    target_include_directories(StandaloneGraphics_Material_Test PRIVATE 
        ${CMAKE_SOURCE_DIR}
        ${CMAKE_SOURCE_DIR}/Engine
        ${CMAKE_SOURCE_DIR}/Engine/Common
        ${CMAKE_SOURCE_DIR}/EngineTest/UnitTests
    )
    target_compile_definitions(StandaloneGraphics_Material_Test PRIVATE $<$<CONFIG:Debug>:DEBUG> $<$<CONFIG:Debug>:_DEBUG> STANDALONE_TEST PROJECT_ROOT="${CMAKE_SOURCE_DIR}")
    add_test(NAME StandaloneGraphics_Material_Test COMMAND StandaloneGraphics_Material_Test)
    set_target_properties(StandaloneGraphics_Material_Test PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/Tests/UnitTests
    )
    set_target_properties(StandaloneGraphics_Material_Test PROPERTIES FOLDER "Tests/Graphics")

    # 创建 RHISceneSynchronizer 测试
    add_executable(TestRHISceneSynchronizer
        Graphics/TestRHISceneSynchronizer.cpp
        ${CMAKE_SOURCE_DIR}/Engine/Graphics/RHI/Systems/RHISceneSynchronizer.cpp
        ${CMAKE_SOURCE_DIR}/Engine/Graphics/RHI/Core/RHIEntityManager.cpp
        ${CMAKE_SOURCE_DIR}/Engine/Graphics/RHI/Components/RenderLayerComponent.cpp
        ${CMAKE_SOURCE_DIR}/Engine/Graphics/RHI/Components/MaterialComponent.cpp
    )
    target_include_directories(TestRHISceneSynchronizer PRIVATE
        ${CMAKE_SOURCE_DIR}
        ${CMAKE_SOURCE_DIR}/Engine
        ${CMAKE_SOURCE_DIR}/Engine/Common
        ${CMAKE_SOURCE_DIR}/EngineTest/UnitTests
    )
    target_link_libraries(TestRHISceneSynchronizer PRIVATE Engine)
    target_compile_definitions(TestRHISceneSynchronizer PRIVATE $<$<CONFIG:Debug>:DEBUG> $<$<CONFIG:Debug>:_DEBUG>)
    add_test(NAME TestRHISceneSynchronizer COMMAND TestRHISceneSynchronizer)
    set_target_properties(TestRHISceneSynchronizer PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/Tests/UnitTests
    )
    set_target_properties(TestRHISceneSynchronizer PROPERTIES FOLDER "Tests/Graphics")
    
    # 创建 Metal PRT 测试
    add_executable(TestMetalPRT Graphics/Metal/TestMetalPRT.cpp)
    target_include_directories(TestMetalPRT PRIVATE 
        ${CMAKE_SOURCE_DIR}
        ${CMAKE_SOURCE_DIR}/Engine
        ${CMAKE_SOURCE_DIR}/Engine/Common
        ${CMAKE_SOURCE_DIR}/OSAPI/MAC
    )
    target_link_libraries(TestMetalPRT PRIVATE 
        Engine
        "-framework Foundation"
        "-framework Metal"
        "-framework MetalKit"
        "-framework QuartzCore"
    )
    target_compile_definitions(TestMetalPRT PRIVATE 
        $<$<CONFIG:Debug>:DEBUG> 
        $<$<CONFIG:Debug>:_DEBUG> 
        PROJECT_ROOT="${CMAKE_SOURCE_DIR}"
    )
    add_test(NAME TestMetalPRT COMMAND TestMetalPRT)
    set_target_properties(TestMetalPRT PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/Tests/UnitTests
    )


    #### Nanite 单元测试 ####

    # 创建 Cluster Component 测试
    add_executable(TestClusterComponent Components/TestClusterComponent.cpp
        ${CMAKE_SOURCE_DIR}/Engine/Components/Cluster.cpp
    )
    target_include_directories(TestClusterComponent PRIVATE 
        ${CMAKE_SOURCE_DIR}
        ${CMAKE_SOURCE_DIR}/Engine
        ${CMAKE_SOURCE_DIR}/Engine/Common
        ${CMAKE_SOURCE_DIR}/OSAPI/MAC
    )
    target_link_libraries(TestClusterComponent PRIVATE 
        Engine
        "-framework Foundation"
        "-framework Metal"
        "-framework MetalKit"
        "-framework QuartzCore"
    )
    target_compile_definitions(TestClusterComponent PRIVATE 
        $<$<CONFIG:Debug>:DEBUG> 
        $<$<CONFIG:Debug>:_DEBUG> 
        PROJECT_ROOT="${CMAKE_SOURCE_DIR}"
    )
    add_test(NAME TestClusterComponent COMMAND TestClusterComponent)
    set_target_properties(TestClusterComponent PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/Tests/UnitTests
    )

    add_executable(UnitClusterSlotReuse Components/TestClusterSlotReuse.cpp)
    target_link_libraries(UnitClusterSlotReuse PRIVATE Engine)
    target_include_directories(UnitClusterSlotReuse PRIVATE
        ${CMAKE_SOURCE_DIR} ${CMAKE_SOURCE_DIR}/Engine ${CMAKE_SOURCE_DIR}/Engine/Common)
    add_test(NAME UnitClusterSlotReuse COMMAND UnitClusterSlotReuse)
endif()

# The snapshot and shader fixtures use CPU devices on both desktop hosts.
if(APPLE OR WIN32)
    add_executable(TestSceneSnapshot Graphics/TestSceneSnapshot.cpp)
    target_include_directories(TestSceneSnapshot PRIVATE
        ${CMAKE_SOURCE_DIR}
        ${CMAKE_SOURCE_DIR}/Engine
        ${CMAKE_SOURCE_DIR}/Engine/Common
    )
    target_link_libraries(TestSceneSnapshot PRIVATE Engine)
    if(APPLE)
        target_include_directories(TestSceneSnapshot PRIVATE ${CMAKE_SOURCE_DIR}/OSAPI/MAC)
        target_link_libraries(TestSceneSnapshot PRIVATE
            "-framework Foundation"
            "-framework Metal"
            "-framework MetalKit"
            "-framework QuartzCore"
        )
    endif()
    target_compile_definitions(TestSceneSnapshot PRIVATE 
        $<$<CONFIG:Debug>:DEBUG> 
        $<$<CONFIG:Debug>:_DEBUG> 
        PROJECT_ROOT="${CMAKE_SOURCE_DIR}"
    )
    add_test(NAME TestSceneSnapshot COMMAND TestSceneSnapshot)
    set_tests_properties(TestSceneSnapshot PROPERTIES ENVIRONMENT "PRIMAL_SHADER_ROOT=${CMAKE_SOURCE_DIR}")
    set_target_properties(TestSceneSnapshot PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/Tests/UnitTests
    )
endif()

# RHI GPU优化测试
add_executable(StandaloneRHI_GPUOptimizer_Test RHI/Core/TestRHIGPUOptimizer.cpp)
# 添加Engine头文件包含路径
target_include_directories(StandaloneRHI_GPUOptimizer_Test PRIVATE 
    ${CMAKE_SOURCE_DIR}
    ${CMAKE_SOURCE_DIR}/Engine
    ${CMAKE_SOURCE_DIR}/Engine/Common
    ${CMAKE_CURRENT_SOURCE_DIR}
)
# 链接Engine库以获取RHIGPUOptimizer实现
target_link_libraries(StandaloneRHI_GPUOptimizer_Test PRIVATE Engine)
add_test(NAME StandaloneRHI_GPUOptimizer_Test COMMAND StandaloneRHI_GPUOptimizer_Test)
set_target_properties(StandaloneRHI_GPUOptimizer_Test PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/Tests/UnitTests
)
target_compile_definitions(StandaloneRHI_GPUOptimizer_Test PRIVATE $<$<CONFIG:Debug>:DEBUG> $<$<CONFIG:Debug>:_DEBUG>)

# 创建RHI多线程命令生成器测试
add_executable(StandaloneRHI_MultiThreadedCommandGenerator_Test RHI/Core/TestRHIMultiThreadedCommandGenerator.cpp)
# 添加Engine头文件包含路径
target_include_directories(StandaloneRHI_MultiThreadedCommandGenerator_Test PRIVATE 
    ${CMAKE_SOURCE_DIR}
    ${CMAKE_SOURCE_DIR}/Engine
    ${CMAKE_SOURCE_DIR}/Engine/Common
    ${CMAKE_CURRENT_SOURCE_DIR}
)
# 链接Engine库以获取RHIMultiThreadedCommandGenerator实现
target_link_libraries(StandaloneRHI_MultiThreadedCommandGenerator_Test PRIVATE Engine)
# 添加pthread支持用于多线程测试
if(NOT WIN32)  # MSVC 没有 pthread.lib
    target_link_libraries(StandaloneRHI_MultiThreadedCommandGenerator_Test PRIVATE pthread)
endif()
add_test(NAME StandaloneRHI_MultiThreadedCommandGenerator_Test COMMAND StandaloneRHI_MultiThreadedCommandGenerator_Test)
set_target_properties(StandaloneRHI_MultiThreadedCommandGenerator_Test PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/Tests/UnitTests
)
target_compile_definitions(StandaloneRHI_MultiThreadedCommandGenerator_Test PRIVATE $<$<CONFIG:Debug>:DEBUG> $<$<CONFIG:Debug>:_DEBUG>)

# 创建RHI分配器测试
add_executable(StandaloneRHI_Allocator_Test RHI/Core/TestRHIAllocator.cpp)
# 添加Engine头文件包含路径
target_include_directories(StandaloneRHI_Allocator_Test PRIVATE 
    ${CMAKE_SOURCE_DIR}
    ${CMAKE_SOURCE_DIR}/Engine
    ${CMAKE_SOURCE_DIR}/Engine/Common
)
# 链接Engine库
if(NOT WIN32)
    target_link_libraries(StandaloneRHI_Allocator_Test PRIVATE pthread)
endif()
target_link_libraries(StandaloneRHI_Allocator_Test PRIVATE Engine)
add_test(NAME StandaloneRHI_Allocator_Test COMMAND StandaloneRHI_Allocator_Test)
set_target_properties(StandaloneRHI_Allocator_Test PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/Tests/UnitTests
)
target_compile_definitions(StandaloneRHI_Allocator_Test PRIVATE $<$<CONFIG:Debug>:DEBUG> $<$<CONFIG:Debug>:_DEBUG>)

# 创建RHI垃圾回收器测试
add_executable(StandaloneRHI_GarbageCollector_Test RHI/Core/TestRHIGarbageCollector.cpp)
# 添加Engine头文件包含路径
target_include_directories(StandaloneRHI_GarbageCollector_Test PRIVATE 
    ${CMAKE_SOURCE_DIR}
    ${CMAKE_SOURCE_DIR}/Engine
    ${CMAKE_SOURCE_DIR}/Engine/Common
)
# 链接Engine库
if(NOT WIN32)
    target_link_libraries(StandaloneRHI_GarbageCollector_Test PRIVATE pthread)
endif()
target_link_libraries(StandaloneRHI_GarbageCollector_Test PRIVATE Engine)
add_test(NAME StandaloneRHI_GarbageCollector_Test COMMAND StandaloneRHI_GarbageCollector_Test)
set_target_properties(StandaloneRHI_GarbageCollector_Test PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/Tests/UnitTests
)
target_compile_definitions(StandaloneRHI_GarbageCollector_Test PRIVATE $<$<CONFIG:Debug>:DEBUG> $<$<CONFIG:Debug>:_DEBUG>)


# 创建RHI命令队列测试
add_executable(StandaloneRHI_Queue_Test RHI/Core/TestRHIQueue.cpp)
# 不依赖任何Engine头文件或库，完全独立
add_test(NAME StandaloneRHI_Queue_Test COMMAND StandaloneRHI_Queue_Test)
set_target_properties(StandaloneRHI_Queue_Test PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/Tests/UnitTests
)
target_compile_definitions(StandaloneRHI_Queue_Test PRIVATE $<$<CONFIG:Debug>:DEBUG> $<$<CONFIG:Debug>:_DEBUG>)

# 创建RenderMesh测试
add_executable(StandaloneGraphics_RenderMesh_Test 
    Graphics/TestRenderMesh.cpp
    ${CMAKE_SOURCE_DIR}/Engine/Graphics/RenderMesh.cpp
    ${CMAKE_SOURCE_DIR}/Engine/Graphics/RHI/Core/RHIResource.cpp
    ${CMAKE_SOURCE_DIR}/Engine/Graphics/RHI/Core/RHIGarbageCollector.cpp
)
# stale-test port: RenderMesh::CreateFromAsset references content::get_rhi_mesh_asset
# (Engine/Content/ContentToEngine.cpp) which the hand-picked source list cannot provide.
target_link_libraries(StandaloneGraphics_RenderMesh_Test PRIVATE Engine)
target_include_directories(StandaloneGraphics_RenderMesh_Test PRIVATE 
    ${CMAKE_SOURCE_DIR}
    ${CMAKE_SOURCE_DIR}/Engine
    ${CMAKE_SOURCE_DIR}/Engine/Common
    ${CMAKE_SOURCE_DIR}/EngineTest/UnitTests
)
add_test(NAME StandaloneGraphics_RenderMesh_Test COMMAND StandaloneGraphics_RenderMesh_Test)
set_target_properties(StandaloneGraphics_RenderMesh_Test PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/Tests/UnitTests
)
target_compile_definitions(StandaloneGraphics_RenderMesh_Test PRIVATE $<$<CONFIG:Debug>:DEBUG> $<$<CONFIG:Debug>:_DEBUG>)
set_target_properties(StandaloneGraphics_RenderMesh_Test PROPERTIES FOLDER "Tests/Graphics")

# 创建 Pipeline Component 测试
add_executable(TestPipelineComponent Components/TestPipelineComponent.cpp)
target_include_directories(TestPipelineComponent PRIVATE 
    ${CMAKE_SOURCE_DIR}
    ${CMAKE_SOURCE_DIR}/Engine
    ${CMAKE_SOURCE_DIR}/Engine/Common
)
target_link_libraries(TestPipelineComponent PRIVATE Engine)
add_test(NAME TestPipelineComponent COMMAND TestPipelineComponent)
set_target_properties(TestPipelineComponent PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/Tests/UnitTests
)
target_compile_definitions(TestPipelineComponent PRIVATE $<$<CONFIG:Debug>:DEBUG> $<$<CONFIG:Debug>:_DEBUG>)

# 创建 CommandBuffer Component 测试
add_executable(TestCommandBufferComponent Components/TestCommandBufferComponent.cpp)
target_include_directories(TestCommandBufferComponent PRIVATE 
    ${CMAKE_SOURCE_DIR}
    ${CMAKE_SOURCE_DIR}/Engine
    ${CMAKE_SOURCE_DIR}/Engine/Common
)
target_link_libraries(TestCommandBufferComponent PRIVATE Engine)
add_test(NAME TestCommandBufferComponent COMMAND TestCommandBufferComponent)
set_target_properties(TestCommandBufferComponent PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/Tests/UnitTests
)
target_compile_definitions(TestCommandBufferComponent PRIVATE $<$<CONFIG:Debug>:DEBUG> $<$<CONFIG:Debug>:_DEBUG>)


# 创建RenderTexture测试
add_executable(StandaloneGraphics_RenderTexture_Test 
    Graphics/TestRenderTexture.cpp
    ${CMAKE_SOURCE_DIR}/Engine/Graphics/RenderTexture.cpp
    ${CMAKE_SOURCE_DIR}/Engine/Graphics/RHI/Core/RHICommand.cpp
    ${CMAKE_SOURCE_DIR}/Engine/Graphics/RHI/Core/RHIResource.cpp
    ${CMAKE_SOURCE_DIR}/Engine/Graphics/RHI/Core/RHIGarbageCollector.cpp
)
# 添加Engine头文件包含路径
target_include_directories(StandaloneGraphics_RenderTexture_Test PRIVATE 
    ${CMAKE_SOURCE_DIR}
    ${CMAKE_SOURCE_DIR}/Engine
    ${CMAKE_SOURCE_DIR}/Engine/Common
)
# 不链接Engine库，使用源码编译以确保符号可见
# target_link_libraries(StandaloneGraphics_RenderTexture_Test PRIVATE Engine)
add_test(NAME StandaloneGraphics_RenderTexture_Test COMMAND StandaloneGraphics_RenderTexture_Test)
set_target_properties(StandaloneGraphics_RenderTexture_Test PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/Tests/UnitTests
)
target_compile_definitions(StandaloneGraphics_RenderTexture_Test PRIVATE $<$<CONFIG:Debug>:DEBUG> $<$<CONFIG:Debug>:_DEBUG>)
set_target_properties(StandaloneGraphics_RenderTexture_Test PROPERTIES FOLDER "Tests/Graphics")

# 创建RenderProxy测试
add_executable(StandaloneGraphics_RenderProxy_Test 
    Graphics/TestRenderProxy.cpp
    ${CMAKE_SOURCE_DIR}/Engine/Graphics/RenderProxy.cpp
    ${CMAKE_SOURCE_DIR}/Engine/Graphics/RenderMesh.cpp
    ${CMAKE_SOURCE_DIR}/Engine/Graphics/RHI/Core/RHIResource.cpp
    ${CMAKE_SOURCE_DIR}/Engine/Graphics/RHI/Core/RHICommand.cpp
    ${CMAKE_SOURCE_DIR}/Engine/Graphics/RHI/Core/RHIDevice.cpp
)
target_include_directories(StandaloneGraphics_RenderProxy_Test PRIVATE 
    ${CMAKE_SOURCE_DIR}
    ${CMAKE_SOURCE_DIR}/Engine
    ${CMAKE_SOURCE_DIR}/Engine/Common
    ${CMAKE_SOURCE_DIR}/EngineTest/UnitTests
)
add_test(NAME StandaloneGraphics_RenderProxy_Test COMMAND StandaloneGraphics_RenderProxy_Test)
set_target_properties(StandaloneGraphics_RenderProxy_Test PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/Tests/UnitTests
)
target_compile_definitions(StandaloneGraphics_RenderProxy_Test PRIVATE $<$<CONFIG:Debug>:DEBUG> $<$<CONFIG:Debug>:_DEBUG>)
# stale-test port: sources grew references (RenderView::SetViewMatrix, content::get_rhi_mesh_*)
# not covered by the hand-picked file list; link Engine for the remainder.
target_link_libraries(StandaloneGraphics_RenderProxy_Test PRIVATE Engine)
set_target_properties(StandaloneGraphics_RenderProxy_Test PROPERTIES FOLDER "Tests/Graphics")

# 创建RenderScene测试
add_executable(StandaloneGraphics_RenderScene_Test 
    Graphics/TestRenderScene.cpp
    ${CMAKE_SOURCE_DIR}/Engine/Graphics/RenderScene.cpp
    ${CMAKE_SOURCE_DIR}/Engine/Graphics/RenderProxy.cpp
    ${CMAKE_SOURCE_DIR}/Engine/Graphics/RenderMesh.cpp
    ${CMAKE_SOURCE_DIR}/Engine/Graphics/RHI/Core/RHIResource.cpp
    ${CMAKE_SOURCE_DIR}/Engine/Graphics/RHI/Core/RHICommand.cpp
    ${CMAKE_SOURCE_DIR}/Engine/Graphics/RHI/Core/RHIDevice.cpp
)
target_include_directories(StandaloneGraphics_RenderScene_Test PRIVATE    ${CMAKE_SOURCE_DIR}
    ${CMAKE_SOURCE_DIR}/Engine
    ${CMAKE_SOURCE_DIR}/Engine/Common
    ${CMAKE_SOURCE_DIR}/EngineTest/UnitTests
)
add_test(NAME StandaloneGraphics_RenderScene_Test COMMAND StandaloneGraphics_RenderScene_Test)
set_target_properties(StandaloneGraphics_RenderScene_Test PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/Tests/UnitTests
)
target_compile_definitions(StandaloneGraphics_RenderScene_Test PRIVATE $<$<CONFIG:Debug>:DEBUG> $<$<CONFIG:Debug>:_DEBUG>)
# stale-test port: sources grew references (RenderView::SetViewMatrix, content::get_rhi_mesh_*)
# not covered by the hand-picked file list; link Engine for the remainder.
target_link_libraries(StandaloneGraphics_RenderScene_Test PRIVATE Engine)
set_target_properties(StandaloneGraphics_RenderScene_Test PROPERTIES FOLDER "Tests/Graphics")

# Create RenderScene Light Test
add_executable(StandaloneGraphics_RenderSceneLight_Test 
    Graphics/TestRenderSceneLight.cpp
    ${CMAKE_SOURCE_DIR}/Engine/Graphics/RenderScene.cpp
    ${CMAKE_SOURCE_DIR}/Engine/Graphics/RenderProxy.cpp
    ${CMAKE_SOURCE_DIR}/Engine/Graphics/RenderMesh.cpp
    ${CMAKE_SOURCE_DIR}/Engine/Graphics/RHI/Core/RHIResource.cpp
    ${CMAKE_SOURCE_DIR}/Engine/Graphics/RHI/Core/RHICommand.cpp
    ${CMAKE_SOURCE_DIR}/Engine/Graphics/RHI/Core/RHIDevice.cpp
)
target_include_directories(StandaloneGraphics_RenderSceneLight_Test PRIVATE 
    ${CMAKE_SOURCE_DIR}
    ${CMAKE_SOURCE_DIR}/Engine
    ${CMAKE_SOURCE_DIR}/Engine/Common
    ${CMAKE_SOURCE_DIR}/EngineTest/UnitTests
)
add_test(NAME StandaloneGraphics_RenderSceneLight_Test COMMAND StandaloneGraphics_RenderSceneLight_Test)
set_target_properties(StandaloneGraphics_RenderSceneLight_Test PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/Tests/UnitTests
)
target_compile_definitions(StandaloneGraphics_RenderSceneLight_Test PRIVATE $<$<CONFIG:Debug>:DEBUG> $<$<CONFIG:Debug>:_DEBUG>)
# stale-test port: sources grew references (RenderView::SetViewMatrix, content::get_rhi_mesh_*)
# not covered by the hand-picked file list; link Engine for the remainder.
target_link_libraries(StandaloneGraphics_RenderSceneLight_Test PRIVATE Engine)
set_target_properties(StandaloneGraphics_RenderSceneLight_Test PROPERTIES FOLDER "Tests/Graphics")

# 创建RenderView测试
add_executable(StandaloneGraphics_RenderView_Test 
    Graphics/TestRenderView.cpp
    ${CMAKE_SOURCE_DIR}/Engine/Graphics/RenderView.cpp
    ${CMAKE_SOURCE_DIR}/Engine/Graphics/RenderScene.cpp
    ${CMAKE_SOURCE_DIR}/Engine/Graphics/RenderProxy.cpp
    ${CMAKE_SOURCE_DIR}/Engine/Graphics/RenderMesh.cpp
    ${CMAKE_SOURCE_DIR}/Engine/Graphics/RHI/Core/RHIResource.cpp
    ${CMAKE_SOURCE_DIR}/Engine/Graphics/RHI/Core/RHICommand.cpp
    ${CMAKE_SOURCE_DIR}/Engine/Graphics/RHI/Core/RHIDevice.cpp
)
target_include_directories(StandaloneGraphics_RenderView_Test PRIVATE 
    ${CMAKE_SOURCE_DIR}
    ${CMAKE_SOURCE_DIR}/Engine
    ${CMAKE_SOURCE_DIR}/Engine/Common
    ${CMAKE_SOURCE_DIR}/EngineTest/UnitTests
)
add_test(NAME StandaloneGraphics_RenderView_Test COMMAND StandaloneGraphics_RenderView_Test)
set_target_properties(StandaloneGraphics_RenderView_Test PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/Tests/UnitTests
)
target_compile_definitions(StandaloneGraphics_RenderView_Test PRIVATE $<$<CONFIG:Debug>:DEBUG> $<$<CONFIG:Debug>:_DEBUG>)
# stale-test port: sources grew references (RenderView::SetViewMatrix, content::get_rhi_mesh_*)
# not covered by the hand-picked file list; link Engine for the remainder.
target_link_libraries(StandaloneGraphics_RenderView_Test PRIVATE Engine)
set_target_properties(StandaloneGraphics_RenderView_Test PROPERTIES FOLDER "Tests/Graphics")

# 创建RenderSystem测试
add_executable(StandaloneGraphics_RenderSystem_Test 
    Graphics/TestRenderSystem.cpp
    ${CMAKE_SOURCE_DIR}/Engine/Graphics/RHI/Systems/RenderSystem.cpp
    ${CMAKE_SOURCE_DIR}/Engine/Graphics/ForwardRenderer.cpp
    ${CMAKE_SOURCE_DIR}/Engine/Graphics/Passes/BlurPass.cpp
    ${CMAKE_SOURCE_DIR}/Engine/Graphics/RHI/Utils/ShadowUtils.cpp
    ${CMAKE_SOURCE_DIR}/Engine/Graphics/RenderView.cpp
    ${CMAKE_SOURCE_DIR}/Engine/Graphics/RenderScene.cpp
    ${CMAKE_SOURCE_DIR}/Engine/Graphics/RenderProxy.cpp
    ${CMAKE_SOURCE_DIR}/Engine/Graphics/RenderMesh.cpp
    ${CMAKE_SOURCE_DIR}/Engine/Graphics/Material.cpp
    ${CMAKE_SOURCE_DIR}/Engine/Graphics/MaterialInstance.cpp
    ${CMAKE_SOURCE_DIR}/Engine/Graphics/RHI/Core/RHIResource.cpp
    ${CMAKE_SOURCE_DIR}/Engine/Graphics/RHI/Core/RHIGarbageCollector.cpp
    ${CMAKE_SOURCE_DIR}/Engine/Graphics/RHI/Core/RHICommand.cpp
    ${CMAKE_SOURCE_DIR}/Engine/Graphics/RHI/Core/RHISwapChain.cpp
    ${CMAKE_SOURCE_DIR}/Engine/Graphics/RHI/Core/RHIDevice.cpp
)
# stale-test port: RenderSystem/ForwardRenderer grew references to ParticlePass/SSRPass/
# RenderGeometryDebug and content::get_rhi_mesh_* that the hand-picked source list
# cannot provide; link the Engine library for the remainder.
target_link_libraries(StandaloneGraphics_RenderSystem_Test PRIVATE Engine)
target_include_directories(StandaloneGraphics_RenderSystem_Test PRIVATE
    ${CMAKE_SOURCE_DIR}
    ${CMAKE_SOURCE_DIR}/Engine
    ${CMAKE_SOURCE_DIR}/Engine/Common
    ${CMAKE_SOURCE_DIR}/EngineTest/UnitTests
)
add_test(NAME StandaloneGraphics_RenderSystem_Test COMMAND StandaloneGraphics_RenderSystem_Test)
set_target_properties(StandaloneGraphics_RenderSystem_Test PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/Tests/UnitTests
)
target_compile_definitions(StandaloneGraphics_RenderSystem_Test PRIVATE $<$<CONFIG:Debug>:DEBUG> $<$<CONFIG:Debug>:_DEBUG>
    # R9: 测试 main 里锚定 PRIMAL_SHADER_ROOT（源码根绝对路径），解除
    # ShaderRegistry 源码树相对路径的 cwd 依赖（Windows build 树在源码
    # 树外时上溯解析不到 → ForwardRenderer/SSR init 失败）。
    PRIMAL_TEST_SHADER_ROOT="${CMAKE_SOURCE_DIR}")
set_target_properties(StandaloneGraphics_RenderSystem_Test PROPERTIES FOLDER "Tests/Graphics")


# 创建 RenderGraph 测试
add_executable(TestRenderGraph 
    Graphics/RenderGraph/TestRenderGraph.cpp
    ${CMAKE_SOURCE_DIR}/Engine/Graphics/RenderGraph/RenderGraph.cpp
    ${CMAKE_SOURCE_DIR}/Engine/Graphics/RenderGraph/RenderGraphBuilder.cpp
    ${CMAKE_SOURCE_DIR}/Engine/Graphics/RHI/Core/RHIResource.cpp
    ${CMAKE_SOURCE_DIR}/Engine/Graphics/RHI/Core/RHICommand.cpp
    ${CMAKE_SOURCE_DIR}/Engine/Graphics/RHI/Core/RHIDevice.cpp
    ${CMAKE_SOURCE_DIR}/Engine/Graphics/RHI/Core/RHIGarbageCollector.cpp
    ${CMAKE_SOURCE_DIR}/Engine/Graphics/RHI/Core/RHISwapChain.cpp
)
target_include_directories(TestRenderGraph PRIVATE 
    ${CMAKE_SOURCE_DIR}
    ${CMAKE_SOURCE_DIR}/Engine
    ${CMAKE_SOURCE_DIR}/Engine/Common
    ${CMAKE_SOURCE_DIR}/EngineTest/UnitTests
)
add_test(NAME TestRenderGraph COMMAND TestRenderGraph)
set_target_properties(TestRenderGraph PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/Tests/UnitTests
)
target_compile_definitions(TestRenderGraph PRIVATE $<$<CONFIG:Debug>:DEBUG> $<$<CONFIG:Debug>:_DEBUG>)
set_target_properties(TestRenderGraph PROPERTIES FOLDER "Tests/Graphics")


# 创建 RenderGraphDebug 测试
add_executable(TestRenderGraphDebug 
    Graphics/RenderGraph/TestRenderGraphDebug.cpp
    ${CMAKE_SOURCE_DIR}/Engine/Graphics/RenderGraph/RenderGraphDebug.cpp
    ${CMAKE_SOURCE_DIR}/Engine/Graphics/RenderGraph/RenderGraph.cpp
    ${CMAKE_SOURCE_DIR}/Engine/Graphics/RenderGraph/RenderGraphBuilder.cpp
    ${CMAKE_SOURCE_DIR}/Engine/Graphics/RHI/Core/RHIResource.cpp
    ${CMAKE_SOURCE_DIR}/Engine/Graphics/RHI/Core/RHICommand.cpp
    ${CMAKE_SOURCE_DIR}/Engine/Graphics/RHI/Core/RHIDevice.cpp
    ${CMAKE_SOURCE_DIR}/Engine/Graphics/RHI/Core/RHIGarbageCollector.cpp
    ${CMAKE_SOURCE_DIR}/Engine/Graphics/RHI/Core/RHISwapChain.cpp
    ${CMAKE_SOURCE_DIR}/Engine/Input/Input.cpp
)
target_include_directories(TestRenderGraphDebug PRIVATE 
    ${CMAKE_SOURCE_DIR}
    ${CMAKE_SOURCE_DIR}/Engine
    ${CMAKE_SOURCE_DIR}/Engine/Common
    ${CMAKE_SOURCE_DIR}/EngineTest/UnitTests
)
add_test(NAME TestRenderGraphDebug COMMAND TestRenderGraphDebug)
set_target_properties(TestRenderGraphDebug PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/Tests/UnitTests
)
target_compile_definitions(TestRenderGraphDebug PRIVATE
    $<$<CONFIG:Debug>:DEBUG> $<$<CONFIG:Debug>:_DEBUG>
    PROJECT_ROOT="${CMAKE_SOURCE_DIR}")
set_target_properties(TestRenderGraphDebug PROPERTIES FOLDER "Tests/Graphics")




# 设置moodycamel库路径
set(MOODYCAMEL_ROOT ${CMAKE_SOURCE_DIR}/third_party/moodycamel-ConcurrentQueue)
set(MOODYCAMEL_INCLUDE_DIRS ${MOODYCAMEL_ROOT})

# MPSC队列简化验证测试 (符合技术规范)
add_executable(MpscQueueSimpleTest MpscQueueSimpleTest.cpp)
# 包含头文件目录
target_include_directories(MpscQueueSimpleTest PRIVATE 
    ${MOODYCAMEL_INCLUDE_DIRS}
    ${CMAKE_SOURCE_DIR}
    ${CMAKE_SOURCE_DIR}/Engine
    ${CMAKE_SOURCE_DIR}/Engine/Common
)
# 设置编译定义
target_compile_definitions(MpscQueueSimpleTest PRIVATE 
    $<$<CONFIG:Debug>:DEBUG> 
    $<$<CONFIG:Debug>:_DEBUG>
)
set_target_properties(MpscQueueSimpleTest PROPERTIES
    CXX_STANDARD 20
    CXX_STANDARD_REQUIRED ON
    RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/Tests/UnitTests
)
# 添加pthread支持
if(NOT WIN32)  # MSVC 没有 pthread.lib
    target_link_libraries(MpscQueueSimpleTest PRIVATE pthread)
endif()
# 添加到测试集合
add_test(NAME MpscQueueSimpleTest COMMAND MpscQueueSimpleTest)

# ======================
# 创建测试集合目标
# ======================

# 创建 GPUBufferComponent 测试
add_executable(StandaloneRHI_GPUBufferComponent_Test 
    RHI/Components/TestGPUBufferComponent.cpp
    ${CMAKE_SOURCE_DIR}/Engine/Graphics/RHI/Core/RHIGarbageCollector.cpp
)
target_include_directories(StandaloneRHI_GPUBufferComponent_Test PRIVATE 
    ${CMAKE_SOURCE_DIR}
    ${CMAKE_SOURCE_DIR}/Engine
    ${CMAKE_SOURCE_DIR}/Engine/Common
)
add_test(NAME StandaloneRHI_GPUBufferComponent_Test COMMAND StandaloneRHI_GPUBufferComponent_Test)
set_target_properties(StandaloneRHI_GPUBufferComponent_Test PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/Tests/UnitTests
    FOLDER "Tests/RHI/Components"
)
target_compile_definitions(StandaloneRHI_GPUBufferComponent_Test PRIVATE $<$<CONFIG:Debug>:DEBUG> $<$<CONFIG:Debug>:_DEBUG>)


# 创建 TextureComponent 测试
add_executable(StandaloneRHI_TextureComponent_Test 
    RHI/Components/TestTextureComponent.cpp
    ${CMAKE_SOURCE_DIR}/Engine/Graphics/RHI/Components/TextureComponent.cpp
    ${CMAKE_SOURCE_DIR}/Engine/Graphics/RHI/Core/RHIGarbageCollector.cpp
)
target_include_directories(StandaloneRHI_TextureComponent_Test PRIVATE 
    ${CMAKE_SOURCE_DIR}
    ${CMAKE_SOURCE_DIR}/Engine
    ${CMAKE_SOURCE_DIR}/Engine/Common
)
add_test(NAME StandaloneRHI_TextureComponent_Test COMMAND StandaloneRHI_TextureComponent_Test)
set_target_properties(StandaloneRHI_TextureComponent_Test PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/Tests/UnitTests
    FOLDER "Tests/RHI/Components" 
)
target_compile_definitions(StandaloneRHI_TextureComponent_Test PRIVATE $<$<CONFIG:Debug>:DEBUG> $<$<CONFIG:Debug>:_DEBUG>)

# 创建 RenderLayerComponent 测试
add_executable(StandaloneRHI_RenderLayerComponent_Test 
    RHI/Components/TestRenderLayerComponent.cpp
    ${CMAKE_SOURCE_DIR}/Engine/Graphics/RHI/Components/RenderLayerComponent.cpp
    ${CMAKE_SOURCE_DIR}/Engine/Graphics/RHI/Core/RHIGarbageCollector.cpp
)
target_include_directories(StandaloneRHI_RenderLayerComponent_Test PRIVATE 
    ${CMAKE_SOURCE_DIR}
    ${CMAKE_SOURCE_DIR}/Engine
    ${CMAKE_SOURCE_DIR}/Engine/Common
)
add_test(NAME StandaloneRHI_RenderLayerComponent_Test COMMAND StandaloneRHI_RenderLayerComponent_Test)
set_target_properties(StandaloneRHI_RenderLayerComponent_Test PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/Tests/UnitTests
    FOLDER "Tests/RHI/Components"
)
target_compile_definitions(StandaloneRHI_RenderLayerComponent_Test PRIVATE $<$<CONFIG:Debug>:DEBUG> $<$<CONFIG:Debug>:_DEBUG>)

# 创建 MaterialComponent 测试
add_executable(StandaloneRHI_MaterialComponent_Test 
    RHI/Components/TestMaterialComponent.cpp
    ${CMAKE_SOURCE_DIR}/Engine/Graphics/RHI/Components/MaterialComponent.cpp
    ${CMAKE_SOURCE_DIR}/Engine/Graphics/Material.cpp
    ${CMAKE_SOURCE_DIR}/Engine/Graphics/MaterialInstance.cpp
    ${CMAKE_SOURCE_DIR}/Engine/Graphics/RHI/Core/RHIResource.cpp
    ${CMAKE_SOURCE_DIR}/Engine/Graphics/RHI/Core/RHIGarbageCollector.cpp
)
target_include_directories(StandaloneRHI_MaterialComponent_Test PRIVATE 
    ${CMAKE_SOURCE_DIR}
    ${CMAKE_SOURCE_DIR}/Engine
    ${CMAKE_SOURCE_DIR}/Engine/Common
    ${CMAKE_SOURCE_DIR}/EngineTest/UnitTests
)
add_test(NAME StandaloneRHI_MaterialComponent_Test COMMAND StandaloneRHI_MaterialComponent_Test)
set_target_properties(StandaloneRHI_MaterialComponent_Test PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/Tests/UnitTests
    FOLDER "Tests/RHI/Components"
)
target_compile_definitions(StandaloneRHI_MaterialComponent_Test PRIVATE $<$<CONFIG:Debug>:DEBUG> $<$<CONFIG:Debug>:_DEBUG>)

# 创建RHI时间戳测试（Apple-only：本体直接 new MetalDevice）
if(APPLE)
add_executable(StandaloneRHI_Timestamp_Test RHI/Core/TestRHITimestamp.cpp)
target_include_directories(StandaloneRHI_Timestamp_Test PRIVATE 
    ${CMAKE_SOURCE_DIR}
    ${CMAKE_SOURCE_DIR}/Engine
    ${CMAKE_SOURCE_DIR}/Engine/Common
    ${CMAKE_SOURCE_DIR}/OSAPI/MAC
)
target_link_libraries(StandaloneRHI_Timestamp_Test PRIVATE Engine "-framework Foundation" "-framework Metal" "-framework MetalKit" "-framework QuartzCore")
add_test(NAME StandaloneRHI_Timestamp_Test COMMAND StandaloneRHI_Timestamp_Test)
set_target_properties(StandaloneRHI_Timestamp_Test PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/Tests/UnitTests
)
target_compile_definitions(StandaloneRHI_Timestamp_Test PRIVATE $<$<CONFIG:Debug>:DEBUG> $<$<CONFIG:Debug>:_DEBUG>)
endif()

# 创建 RenderGraph Timestamp Integration 测试
# Apple-only：测试本体绑定 MetalDevice（CreateTestDevice 直接 new MetalDevice），
# Vulkan 时间戳覆盖在 TestVulkan* 套件
if(APPLE)
add_executable(TestRenderGraphTimestamp 
    Graphics/RenderGraph/TestRenderGraphTimestamp.cpp
    ${CMAKE_SOURCE_DIR}/Engine/Graphics/RenderGraph/RenderGraph.cpp
    ${CMAKE_SOURCE_DIR}/Engine/Graphics/RenderGraph/RenderGraphBuilder.cpp
    ${CMAKE_SOURCE_DIR}/Engine/Graphics/RHI/Core/RHIResource.cpp
    ${CMAKE_SOURCE_DIR}/Engine/Graphics/RHI/Core/RHICommand.cpp
    ${CMAKE_SOURCE_DIR}/Engine/Graphics/RHI/Core/RHIDevice.cpp
    ${CMAKE_SOURCE_DIR}/Engine/Graphics/RHI/Core/RHIGarbageCollector.cpp
    ${CMAKE_SOURCE_DIR}/Engine/Graphics/RHI/Core/RHISwapChain.cpp
)
target_include_directories(TestRenderGraphTimestamp PRIVATE 
    ${CMAKE_SOURCE_DIR}
    ${CMAKE_SOURCE_DIR}/Engine
    ${CMAKE_SOURCE_DIR}/Engine/Common
    ${CMAKE_SOURCE_DIR}/EngineTest/UnitTests
    ${CMAKE_SOURCE_DIR}/OSAPI/MAC
)
target_link_libraries(TestRenderGraphTimestamp PRIVATE 
    Engine 
    "-framework Foundation" 
    "-framework Metal" 
    "-framework MetalKit" 
    "-framework QuartzCore"
)
add_test(NAME TestRenderGraphTimestamp COMMAND TestRenderGraphTimestamp)
set_target_properties(TestRenderGraphTimestamp PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/Tests/UnitTests
)
target_compile_definitions(TestRenderGraphTimestamp PRIVATE $<$<CONFIG:Debug>:DEBUG> $<$<CONFIG:Debug>:_DEBUG>)
set_target_properties(TestRenderGraphTimestamp PROPERTIES FOLDER "Tests/Graphics")
endif()

# 创建RHI实体管理器测试
add_executable(RHI_EntityManager_Test 
    RHI/Core/TestRHIEntityManager.cpp
    ${CMAKE_SOURCE_DIR}/Engine/Graphics/RHI/Core/RHIEntityManager.cpp
    ${CMAKE_SOURCE_DIR}/Engine/Graphics/RHI/Components/RenderLayerComponent.cpp
    ${CMAKE_SOURCE_DIR}/Engine/Graphics/RHI/Components/MaterialComponent.cpp
    ${CMAKE_SOURCE_DIR}/Engine/Graphics/Material.cpp
    ${CMAKE_SOURCE_DIR}/Engine/Graphics/MaterialInstance.cpp
    ${CMAKE_SOURCE_DIR}/Engine/Graphics/RHI/Core/RHIResource.cpp
    ${CMAKE_SOURCE_DIR}/Engine/Graphics/RHI/Core/RHIGarbageCollector.cpp
)
target_include_directories(RHI_EntityManager_Test PRIVATE 
    ${CMAKE_SOURCE_DIR}
    ${CMAKE_SOURCE_DIR}/Engine
    ${CMAKE_SOURCE_DIR}/Engine/Common
    ${CMAKE_SOURCE_DIR}/EngineTest/UnitTests
)
# 链接Engine库 (或者不链接，只用源码，但如果依赖Engine其他部分可能需要链接)
# 这里尝试只包含源码，类似于其他测试
# 但如果RHIEntityManager依赖Engine的其他部分(如Memory)，可能需要链接Engine。
# 参考StandaloneRHI_MaterialComponent_Test，它没有链接Engine，只是包含了cpp文件。
# 但是 MaterialInstance.cpp 可能依赖其他东西。
# 让我们先试着像 MaterialComponent 测试那样包含 cpp 文件。
# 我需要包含所有相关的cpp文件。
# RHIEntityManager.cpp, RenderLayerComponent.cpp, MaterialComponent.cpp
# Material.cpp, MaterialInstance.cpp (because MaterialComponent uses them)
# RHIResource.cpp (Material uses handles)
# RHIGarbageCollector.cpp
add_test(NAME RHI_EntityManager_Test COMMAND RHI_EntityManager_Test)
set_target_properties(RHI_EntityManager_Test PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/Tests/UnitTests
    FOLDER "Tests/RHI/Core"
)
target_compile_definitions(RHI_EntityManager_Test PRIVATE $<$<CONFIG:Debug>:DEBUG> $<$<CONFIG:Debug>:_DEBUG>)

# 创建 RHI RenderSystem ECS Integration 测试
add_executable(TestRenderSystemECS 
    Graphics/TestRenderSystemECS.cpp
    ${CMAKE_SOURCE_DIR}/Engine/Graphics/RHI/Systems/RenderSystem.cpp
    ${CMAKE_SOURCE_DIR}/Engine/Graphics/RHI/Core/RHIEntityManager.cpp
    ${CMAKE_SOURCE_DIR}/Engine/Components/Pipeline.cpp
    ${CMAKE_SOURCE_DIR}/Engine/Graphics/RHI/Components/RenderLayerComponent.cpp
    ${CMAKE_SOURCE_DIR}/Engine/Graphics/RHI/Components/MaterialComponent.cpp
    ${CMAKE_SOURCE_DIR}/Engine/Graphics/ForwardRenderer.cpp
    ${CMAKE_SOURCE_DIR}/Engine/Graphics/Passes/BlurPass.cpp
    ${CMAKE_SOURCE_DIR}/Engine/Graphics/Passes/SSRPass.cpp
    ${CMAKE_SOURCE_DIR}/Engine/Graphics/RHI/Utils/ShadowUtils.cpp
    ${CMAKE_SOURCE_DIR}/Engine/Graphics/RenderView.cpp
    ${CMAKE_SOURCE_DIR}/Engine/Graphics/RenderScene.cpp
    ${CMAKE_SOURCE_DIR}/Engine/Graphics/RenderProxy.cpp
    ${CMAKE_SOURCE_DIR}/Engine/Graphics/RenderMesh.cpp
    ${CMAKE_SOURCE_DIR}/Engine/Graphics/Material.cpp
    ${CMAKE_SOURCE_DIR}/Engine/Graphics/MaterialInstance.cpp
    ${CMAKE_SOURCE_DIR}/Engine/Graphics/RHI/Core/RHIResource.cpp
    ${CMAKE_SOURCE_DIR}/Engine/Graphics/RHI/Core/RHIGarbageCollector.cpp
    ${CMAKE_SOURCE_DIR}/Engine/Graphics/RHI/Core/RHICommand.cpp
    ${CMAKE_SOURCE_DIR}/Engine/Graphics/RHI/Core/RHISwapChain.cpp
    ${CMAKE_SOURCE_DIR}/Engine/Graphics/RHI/Core/RHIDevice.cpp
)
# stale-test port: RenderSystem/ForwardRenderer grew references (ParticlePass,
# RenderGeometryDebug, SceneExtractionSystem, content::get_rhi_mesh_*) that the
# hand-picked source list cannot provide; link the Engine library for the remainder.
target_link_libraries(TestRenderSystemECS PRIVATE Engine)
target_include_directories(TestRenderSystemECS PRIVATE
    ${CMAKE_SOURCE_DIR}
    ${CMAKE_SOURCE_DIR}/Engine
    ${CMAKE_SOURCE_DIR}/Engine/Common
    ${CMAKE_SOURCE_DIR}/EngineTest/UnitTests
)
add_test(NAME TestRenderSystemECS COMMAND TestRenderSystemECS)
set_target_properties(TestRenderSystemECS PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/Tests/UnitTests
    FOLDER "Tests/Graphics"
)
target_compile_definitions(TestRenderSystemECS PRIVATE $<$<CONFIG:Debug>:DEBUG> $<$<CONFIG:Debug>:_DEBUG>
    PRIMAL_TEST_SHADER_ROOT="${CMAKE_SOURCE_DIR}")

## 创建一个宏来运行所有RHI测试
# Timestamp 测试仅 Apple 存在（Metal 绑定），聚合命令按平台条件注入
if(APPLE)
    set(TIMESTAMP_TEST_CMD COMMAND StandaloneRHI_Timestamp_Test)
else()
    set(TIMESTAMP_TEST_CMD "")
endif()
add_custom_target(RHI_All_Tests
    COMMAND StandaloneRHI_Test
    COMMAND StandaloneRHI_Device_Test
    COMMAND StandaloneRHI_Resource_Test
    COMMAND StandaloneRHI_AdaptiveMemoryPool_Test
    COMMAND StandaloneRHI_Queue_Test
    COMMAND StandaloneRHI_DeterministicPrefetch_Test
    COMMAND StandaloneRHI_GPUOptimizer_Test
    COMMAND StandaloneRHI_MultiThreadedCommandGenerator_Test
    COMMAND StandaloneRHI_Allocator_Test
    COMMAND StandaloneRHI_GarbageCollector_Test
    ${TIMESTAMP_TEST_CMD}
    COMMAND StandaloneRHI_GPUBufferComponent_Test
    COMMAND StandaloneRHI_RenderLayerComponent_Test
    COMMAND RHI_EntityManager_Test
    COMMAND TestRenderSystemECS
    COMMAND StandaloneGraphics_SceneDataAdapter_Test
    COMMAND StandaloneContent_MeshFormatRoundTrip_Test
    COMMAND MpscQueueSimpleTest
    COMMENT "Running all RHI tests"
)

# 为IDE创建文件夹结构
set_target_properties(StandaloneRHI_Test PROPERTIES FOLDER "Tests/RHI")
set_target_properties(StandaloneRHI_Device_Test PROPERTIES FOLDER "Tests/RHI")
set_target_properties(StandaloneRHI_Resource_Test PROPERTIES FOLDER "Tests/RHI")
set_target_properties(StandaloneRHI_Queue_Test PROPERTIES FOLDER "Tests/RHI")
set_target_properties(StandaloneRHI_AdaptiveMemoryPool_Test PROPERTIES FOLDER "Tests/RHI")
set_target_properties(StandaloneRHI_DeterministicPrefetch_Test PROPERTIES FOLDER "Tests/RHI")
set_target_properties(StandaloneRHI_GPUOptimizer_Test PROPERTIES FOLDER "Tests/RHI")
set_target_properties(StandaloneRHI_MultiThreadedCommandGenerator_Test PROPERTIES FOLDER "Tests/RHI")
set_target_properties(StandaloneRHI_Allocator_Test PROPERTIES FOLDER "Tests/RHI")
set_target_properties(StandaloneRHI_GarbageCollector_Test PROPERTIES FOLDER "Tests/RHI")
if(APPLE)
set_target_properties(StandaloneRHI_Timestamp_Test PROPERTIES FOLDER "Tests/RHI")
endif()
set_target_properties(StandaloneRHI_GPUBufferComponent_Test PROPERTIES FOLDER "Tests/RHI")
set_target_properties(MpscQueueSimpleTest PROPERTIES FOLDER "Tests/RHI")
set_target_properties(RHI_All_Tests PROPERTIES FOLDER "Tests/RHI")

# 输出构建信息
message(STATUS "RHI Unit Tests configured:")
message(STATUS "  - StandaloneRHI_Test: Type system tests")
message(STATUS "  - StandaloneRHI_Device_Test: Device management tests") 
message(STATUS "  - StandaloneRHI_Resource_Test: Resource management tests")
message(STATUS "  - StandaloneRHI_Queue_Test: Command queue tests")
message(STATUS "  - StandaloneRHI_DeterministicPrefetch_Test: Deterministic prefetch tests")
message(STATUS "  - StandaloneRHI_GPUOptimizer_Test: GPU optimizer tests")
message(STATUS "  - StandaloneRHI_MultiThreadedCommandGenerator_Test: Multi-threaded command generator tests")
message(STATUS "  - StandaloneRHI_Allocator_Test: RHI Allocator tests")
message(STATUS "  - StandaloneRHI_GarbageCollector_Test: RHI Garbage Collector tests")
message(STATUS "  - StandaloneRHI_GPUBufferComponent_Test: GPU Buffer Component tests")
message(STATUS "  - StandaloneRHI_RenderLayerComponent_Test: Render Layer Component tests")
message(STATUS "  - RHI_All_Tests: Run all RHI tests")

# 创建RealTime PRT测试
add_executable(TestRealTimePRT Graphics/TestRealTimePRT.cpp)
target_include_directories(TestRealTimePRT PRIVATE 
    ${CMAKE_SOURCE_DIR}
    ${CMAKE_SOURCE_DIR}/Engine
    ${CMAKE_SOURCE_DIR}/Engine/Common
    ${CMAKE_SOURCE_DIR}/EngineTest/UnitTests
)
add_test(NAME TestRealTimePRT COMMAND TestRealTimePRT)
set_target_properties(TestRealTimePRT PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/Tests/UnitTests
)
target_compile_definitions(TestRealTimePRT PRIVATE $<$<CONFIG:Debug>:DEBUG> $<$<CONFIG:Debug>:_DEBUG>)

# 创建 Light Probe 测试
add_executable(TestLightProbe 
    Graphics/TestLightProbe.cpp
    ${CMAKE_SOURCE_DIR}/Engine/Graphics/Lighting/LightProbeManager.cpp
)
target_include_directories(TestLightProbe PRIVATE 
    ${CMAKE_SOURCE_DIR}
    ${CMAKE_SOURCE_DIR}/Engine
    ${CMAKE_SOURCE_DIR}/Engine/Common
)
add_test(NAME TestLightProbe COMMAND TestLightProbe)
set_target_properties(TestLightProbe PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/Tests/UnitTests
)
target_compile_definitions(TestLightProbe PRIVATE $<$<CONFIG:Debug>:DEBUG> $<$<CONFIG:Debug>:_DEBUG>)

# 创建SceneDataAdapter测试
add_executable(StandaloneGraphics_SceneDataAdapter_Test 
    Graphics/TestSceneDataAdapter.cpp
    ${CMAKE_SOURCE_DIR}/Engine/Graphics/SceneDataAdapter.cpp
    ${CMAKE_SOURCE_DIR}/Engine/Graphics/RHI/Core/RHIResource.cpp
    ${CMAKE_SOURCE_DIR}/Engine/Graphics/RHI/Core/RHICommand.cpp
    ${CMAKE_SOURCE_DIR}/Engine/Graphics/RHI/Core/RHIDevice.cpp
)
target_include_directories(StandaloneGraphics_SceneDataAdapter_Test PRIVATE 
    ${CMAKE_SOURCE_DIR}
    ${CMAKE_SOURCE_DIR}/Engine
    ${CMAKE_SOURCE_DIR}/Engine/Common
    ${CMAKE_SOURCE_DIR}/EngineTest/UnitTests
)
target_link_libraries(StandaloneGraphics_SceneDataAdapter_Test PRIVATE Engine)
add_test(NAME StandaloneGraphics_SceneDataAdapter_Test COMMAND StandaloneGraphics_SceneDataAdapter_Test)
set_target_properties(StandaloneGraphics_SceneDataAdapter_Test PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/Tests/UnitTests
)
target_compile_definitions(StandaloneGraphics_SceneDataAdapter_Test PRIVATE $<$<CONFIG:Debug>:DEBUG> $<$<CONFIG:Debug>:_DEBUG>)

# ======================
# Content 模型格式回归测试
# ======================

# ContentTools pack_mesh_data / SceneBlobWriter 字节布局 ↔ content::create_resource
# 解析路径的端到端契约测试（meshlet 60B wire、子网格段跳过、SDF 三段尺寸）。
add_executable(StandaloneContent_MeshFormatRoundTrip_Test
    Content/TestContentMeshFormatRoundTrip.cpp
)
target_include_directories(StandaloneContent_MeshFormatRoundTrip_Test PRIVATE
    ${CMAKE_SOURCE_DIR}
    ${CMAKE_SOURCE_DIR}/Engine
    ${CMAKE_SOURCE_DIR}/Engine/Common
    ${CMAKE_SOURCE_DIR}/EngineTest/UnitTests
)
target_link_libraries(StandaloneContent_MeshFormatRoundTrip_Test PRIVATE Engine)
add_test(NAME StandaloneContent_MeshFormatRoundTrip_Test COMMAND StandaloneContent_MeshFormatRoundTrip_Test)
set_target_properties(StandaloneContent_MeshFormatRoundTrip_Test PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/Tests/UnitTests
    FOLDER "Tests/Content"
)

# ======================
# Particle System Tests
# ======================

# 创建粒子系统单元测试
add_executable(TestParticles 
    Particles/TestParticles.cpp
    ${CMAKE_SOURCE_DIR}/Engine/Particles/ParticlePool.cpp
    ${CMAKE_SOURCE_DIR}/Engine/Particles/ParticleSystem.cpp
    ${CMAKE_SOURCE_DIR}/Engine/Particles/ParticleEmitter.cpp
    ${CMAKE_SOURCE_DIR}/Engine/Particles/ParticleCPU.cpp
    ${CMAKE_SOURCE_DIR}/Engine/Particles/ParticleCompute.cpp
)
target_include_directories(TestParticles PRIVATE 
    ${CMAKE_SOURCE_DIR}
    ${CMAKE_SOURCE_DIR}/Engine
    ${CMAKE_SOURCE_DIR}/Engine/Common
    ${CMAKE_SOURCE_DIR}/EngineTest/UnitTests
)
if(NOT WIN32)
    target_link_libraries(TestParticles PRIVATE pthread)
endif()
target_link_libraries(TestParticles PRIVATE Engine)
add_test(NAME TestParticles COMMAND TestParticles)
set_target_properties(TestParticles PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/Tests/UnitTests
    FOLDER "Tests/Particles"
)
target_compile_definitions(TestParticles PRIVATE $<$<CONFIG:Debug>:DEBUG> $<$<CONFIG:Debug>:_DEBUG>)

message(STATUS "Particle System Tests configured:")
message(STATUS "  - TestParticles: Particle pool and emitter unit tests")

# ======================
# ParticleFX Framework Tests (N0 骨架 —— Docs/2026-09-12-particle-framework-architecture.md)
# ======================

add_executable(TestParticleFX
    ParticleFX/TestParticleFX.cpp
    ${CMAKE_SOURCE_DIR}/Engine/ParticleFX/core/AttributeStore.cpp
    ${CMAKE_SOURCE_DIR}/Engine/ParticleFX/core/EventBus.cpp
    ${CMAKE_SOURCE_DIR}/Engine/ParticleFX/core/PfxSystem.cpp
    ${CMAKE_SOURCE_DIR}/Engine/ParticleFX/core/PfxJson.cpp
    ${CMAKE_SOURCE_DIR}/Engine/ParticleFX/core/ModuleRegistry.cpp
    ${CMAKE_SOURCE_DIR}/Engine/ParticleFX/core/EmitterProgram.cpp
    ${CMAKE_SOURCE_DIR}/Engine/ParticleFX/modules/BuiltinModules.cpp
    ${CMAKE_SOURCE_DIR}/Engine/ParticleFX/modules/PhysicsCollisionModule.cpp
    ${CMAKE_SOURCE_DIR}/Engine/ParticleFX/interop/PhysicsBindings.cpp
    ${CMAKE_SOURCE_DIR}/Engine/ParticleFX/interop/LegacyPresetConvert.cpp
    ${CMAKE_SOURCE_DIR}/Engine/ParticleFX/render/Bridges.cpp
    ${CMAKE_SOURCE_DIR}/Engine/ParticleFX/interop/PhysicsQuery.cpp
    ${CMAKE_SOURCE_DIR}/Engine/ParticleFX/interop/RigidBodySpawner.cpp
    ${CMAKE_SOURCE_DIR}/Engine/ParticleFX/core/FieldSystem.cpp
    ${CMAKE_SOURCE_DIR}/Engine/ParticleFX/modules/FieldModules.cpp
    ${CMAKE_SOURCE_DIR}/Engine/ParticleFX/host/BudgetManager.cpp
    ${CMAKE_SOURCE_DIR}/Engine/ParticleFX/interop/GeometryCache.cpp
    ${CMAKE_SOURCE_DIR}/Engine/ParticleFX/interop/CacheConverters.cpp
    ${CMAKE_SOURCE_DIR}/Engine/ParticleFX/interop/EmissiveGI.cpp
    ${CMAKE_SOURCE_DIR}/Engine/ParticleFX/render/FieldDebugOverlay.cpp
)
target_include_directories(TestParticleFX PRIVATE
    ${CMAKE_SOURCE_DIR}
    ${CMAKE_SOURCE_DIR}/Engine
    ${CMAKE_SOURCE_DIR}/Engine/Common
    ${CMAKE_SOURCE_DIR}/EngineTest/UnitTests
)
if(NOT WIN32)
    target_link_libraries(TestParticleFX PRIVATE pthread)
endif()
target_link_libraries(TestParticleFX PRIVATE Engine)
add_test(NAME TestParticleFX COMMAND TestParticleFX)
set_target_properties(TestParticleFX PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/Tests/UnitTests
    FOLDER "Tests/Particles"
)
target_compile_definitions(TestParticleFX PRIVATE $<$<CONFIG:Debug>:DEBUG> $<$<CONFIG:Debug>:_DEBUG>)

# 创建RenderSystem集成测试
add_executable(TestRenderSystemIntegration Graphics/TestRenderSystemIntegration.cpp)
target_include_directories(TestRenderSystemIntegration PRIVATE 
    ${CMAKE_SOURCE_DIR}
    ${CMAKE_SOURCE_DIR}/Engine
    ${CMAKE_SOURCE_DIR}/Engine/Common
    ${CMAKE_SOURCE_DIR}/EngineTest/UnitTests
)
target_link_libraries(TestRenderSystemIntegration PRIVATE Engine)
add_test(NAME TestRenderSystemIntegration COMMAND TestRenderSystemIntegration)
set_target_properties(TestRenderSystemIntegration PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/Tests/UnitTests
)
target_compile_definitions(TestRenderSystemIntegration PRIVATE $<$<CONFIG:Debug>:DEBUG> $<$<CONFIG:Debug>:_DEBUG>
    PRIMAL_TEST_SHADER_ROOT="${CMAKE_SOURCE_DIR}")
set_target_properties(TestRenderSystemIntegration PROPERTIES FOLDER "Tests/Graphics")


# ==================================
# Job System Tests
# ==================================

add_executable(TestJobSystem
    TestJobSystem.cpp
    ${CMAKE_SOURCE_DIR}/Engine/JobSystem/WorkStealingQueue.cpp
    ${CMAKE_SOURCE_DIR}/Engine/JobSystem/JobScheduler.cpp
    ${CMAKE_SOURCE_DIR}/Engine/JobSystem/JobSystem.cpp
)
target_include_directories(TestJobSystem PRIVATE 
    ${CMAKE_SOURCE_DIR}
    ${CMAKE_SOURCE_DIR}/Engine
    ${CMAKE_SOURCE_DIR}/Engine/Common
    ${CMAKE_SOURCE_DIR}/EngineTest/UnitTests
)
add_test(NAME TestJobSystem COMMAND TestJobSystem)
set_tests_properties(TestJobSystem PROPERTIES TIMEOUT 90)
set_target_properties(TestJobSystem PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/Tests/UnitTests
)
target_compile_definitions(TestJobSystem PRIVATE $<$<CONFIG:Debug>:DEBUG> $<$<CONFIG:Debug>:_DEBUG>)
set_target_properties(TestJobSystem PROPERTIES FOLDER "Tests/JobSystem")

# JobSystem thread support
find_package(Threads REQUIRED)
target_link_libraries(TestJobSystem PRIVATE Threads::Threads)

# ==================================
# MaterialGraphAPI Tests
# ==================================

add_executable(TestMaterialGraphAPI TestMaterialGraphAPI.cpp)
target_include_directories(TestMaterialGraphAPI PRIVATE
    ${CMAKE_SOURCE_DIR}
    ${CMAKE_SOURCE_DIR}/Engine
    ${CMAKE_SOURCE_DIR}/Engine/Common
    ${CMAKE_SOURCE_DIR}/EngineTest/UnitTests
)
target_link_libraries(TestMaterialGraphAPI PRIVATE EngineDLL)
add_test(NAME TestMaterialGraphAPI COMMAND TestMaterialGraphAPI)
set_target_properties(TestMaterialGraphAPI PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/Tests/UnitTests
)
target_compile_definitions(TestMaterialGraphAPI PRIVATE $<$<CONFIG:Debug>:DEBUG> $<$<CONFIG:Debug>:_DEBUG>)
set_target_properties(TestMaterialGraphAPI PROPERTIES FOLDER "Tests/MaterialGraph")

# ==================================
# MaterialGraph Reflection Tests (P0.2+P0.3+P0.4)
# ==================================

add_executable(TestMaterialReflection Graphics/TestMaterialReflection.cpp)
target_include_directories(TestMaterialReflection PRIVATE
    ${CMAKE_SOURCE_DIR}
    ${CMAKE_SOURCE_DIR}/Engine
    ${CMAKE_SOURCE_DIR}/Engine/Common
    ${CMAKE_SOURCE_DIR}/EngineTest/UnitTests
)
target_link_libraries(TestMaterialReflection PRIVATE Engine)
add_test(NAME TestMaterialReflection COMMAND TestMaterialReflection)
set_target_properties(TestMaterialReflection PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/Tests/UnitTests
)
target_compile_definitions(TestMaterialReflection PRIVATE $<$<CONFIG:Debug>:DEBUG> $<$<CONFIG:Debug>:_DEBUG>)
set_target_properties(TestMaterialReflection PROPERTIES FOLDER "Tests/MaterialGraph")

# ==================================
# ParticleMaterialAPI Tests (P2.8)
# ==================================

add_executable(TestParticleMaterialAPI Graphics/TestParticleMaterialAPI.cpp)
target_include_directories(TestParticleMaterialAPI PRIVATE
    ${CMAKE_SOURCE_DIR}
    ${CMAKE_SOURCE_DIR}/Engine
    ${CMAKE_SOURCE_DIR}/Engine/Common
    ${CMAKE_SOURCE_DIR}/EngineTest/UnitTests
)
target_link_libraries(TestParticleMaterialAPI PRIVATE EngineDLL)
add_test(NAME TestParticleMaterialAPI COMMAND TestParticleMaterialAPI)
set_target_properties(TestParticleMaterialAPI PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/Tests/UnitTests
)
target_compile_definitions(TestParticleMaterialAPI PRIVATE $<$<CONFIG:Debug>:DEBUG> $<$<CONFIG:Debug>:_DEBUG>)
set_target_properties(TestParticleMaterialAPI PROPERTIES FOLDER "Tests/MaterialGraph")

# ==================================
# Material API Extended Tests (P1 Textures + P2.9 Batch)
# ==================================

add_executable(TestMaterialAPIExtended Graphics/TestMaterialAPIExtended.cpp)
target_include_directories(TestMaterialAPIExtended PRIVATE
    ${CMAKE_SOURCE_DIR}
    ${CMAKE_SOURCE_DIR}/Engine
    ${CMAKE_SOURCE_DIR}/Engine/Common
    ${CMAKE_SOURCE_DIR}/EngineTest/UnitTests
)
target_link_libraries(TestMaterialAPIExtended PRIVATE EngineDLL)
add_test(NAME TestMaterialAPIExtended COMMAND TestMaterialAPIExtended)
set_target_properties(TestMaterialAPIExtended PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/Tests/UnitTests
)
target_compile_definitions(TestMaterialAPIExtended PRIVATE $<$<CONFIG:Debug>:DEBUG> $<$<CONFIG:Debug>:_DEBUG>)
set_target_properties(TestMaterialAPIExtended PROPERTIES FOLDER "Tests/Material")

# ==================================
# ECS Light/Camera Component Tests
# ==================================

add_executable(TestLightComponent Components/TestLightComponent.cpp)
target_include_directories(TestLightComponent PRIVATE
    ${CMAKE_SOURCE_DIR}
    ${CMAKE_SOURCE_DIR}/Engine
    ${CMAKE_SOURCE_DIR}/Engine/Common
)
target_link_libraries(TestLightComponent PRIVATE Engine)
add_test(NAME TestLightComponent COMMAND TestLightComponent)
set_target_properties(TestLightComponent PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/Tests/UnitTests
)
target_compile_definitions(TestLightComponent PRIVATE $<$<CONFIG:Debug>:DEBUG> $<$<CONFIG:Debug>:_DEBUG>)
set_target_properties(TestLightComponent PROPERTIES FOLDER "Tests/Components")

add_executable(TestCameraComponent Components/TestCameraComponent.cpp)
target_include_directories(TestCameraComponent PRIVATE
    ${CMAKE_SOURCE_DIR}
    ${CMAKE_SOURCE_DIR}/Engine
    ${CMAKE_SOURCE_DIR}/Engine/Common
)
target_link_libraries(TestCameraComponent PRIVATE Engine)
add_test(NAME TestCameraComponent COMMAND TestCameraComponent)
set_target_properties(TestCameraComponent PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/Tests/UnitTests
)
target_compile_definitions(TestCameraComponent PRIVATE $<$<CONFIG:Debug>:DEBUG> $<$<CONFIG:Debug>:_DEBUG>)
set_target_properties(TestCameraComponent PROPERTIES FOLDER "Tests/Components")

# ==================================
# Phase 4.5: LightSyncSystem Integration Tests
# 验证 ECS Light + Transform → RenderScene::lights_ 闭环
# ==================================

add_executable(TestLightSyncSystem Components/TestLightSyncSystem.cpp)
target_include_directories(TestLightSyncSystem PRIVATE
    ${CMAKE_SOURCE_DIR}
    ${CMAKE_SOURCE_DIR}/Engine
    ${CMAKE_SOURCE_DIR}/Engine/Common
    ${CMAKE_SOURCE_DIR}/EngineTest/UnitTests
)
target_link_libraries(TestLightSyncSystem PRIVATE Engine)
add_test(NAME TestLightSyncSystem COMMAND TestLightSyncSystem)
set_target_properties(TestLightSyncSystem PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/Tests/UnitTests
)
target_compile_definitions(TestLightSyncSystem PRIVATE $<$<CONFIG:Debug>:DEBUG> $<$<CONFIG:Debug>:_DEBUG>)
set_target_properties(TestLightSyncSystem PROPERTIES FOLDER "Tests/Components")

add_executable(UnitWorldCascadeResidency Graphics/TestWorldCascadeResidency.cpp)
target_include_directories(UnitWorldCascadeResidency PRIVATE "${CMAKE_SOURCE_DIR}/Engine")
add_test(NAME UnitWorldCascadeResidency COMMAND UnitWorldCascadeResidency)


# ==================================
# Phase 3: CameraSyncSystem Integration Tests
# 验证 ECS Camera + Transform → RenderView 矩阵闭环
# ==================================

add_executable(TestCameraSyncSystem Components/TestCameraSyncSystem.cpp)
target_include_directories(TestCameraSyncSystem PRIVATE
    ${CMAKE_SOURCE_DIR}
    ${CMAKE_SOURCE_DIR}/Engine
    ${CMAKE_SOURCE_DIR}/Engine/Common
    ${CMAKE_SOURCE_DIR}/EngineTest/UnitTests
)
target_link_libraries(TestCameraSyncSystem PRIVATE Engine)
add_test(NAME TestCameraSyncSystem COMMAND TestCameraSyncSystem)
set_target_properties(TestCameraSyncSystem PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/Tests/UnitTests
)
target_compile_definitions(TestCameraSyncSystem PRIVATE $<$<CONFIG:Debug>:DEBUG> $<$<CONFIG:Debug>:_DEBUG>)
set_target_properties(TestCameraSyncSystem PROPERTIES FOLDER "Tests/Components")

# ==================================
# Script System Foundation Tests
# 主线程检查 + initialize/shutdown 基础回归
# ==================================

add_executable(TestScriptFoundation Script/TestScriptFoundation.cpp)
target_include_directories(TestScriptFoundation PRIVATE
    ${CMAKE_SOURCE_DIR}
    ${CMAKE_SOURCE_DIR}/Engine
    ${CMAKE_SOURCE_DIR}/Engine/Common
    ${CMAKE_SOURCE_DIR}/EngineTest/UnitTests
)
target_link_libraries(TestScriptFoundation PRIVATE Engine)
add_test(NAME TestScriptFoundation COMMAND TestScriptFoundation)
set_target_properties(TestScriptFoundation PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/Tests/UnitTests
)
target_compile_definitions(TestScriptFoundation PRIVATE $<$<CONFIG:Debug>:DEBUG> $<$<CONFIG:Debug>:_DEBUG>)
set_target_properties(TestScriptFoundation PROPERTIES FOLDER "Tests/Components")
# C++17 std::thread
find_package(Threads REQUIRED)
target_link_libraries(TestScriptFoundation PRIVATE Threads::Threads)

# ==================================
# Script System Lifecycle Tests (Phase 1 Task 2)
# fixed_update / late_update / destroy / on_reload hooks
# ==================================

add_executable(TestScriptLifecycle Script/TestScriptLifecycle.cpp)
target_include_directories(TestScriptLifecycle PRIVATE
    ${CMAKE_SOURCE_DIR}
    ${CMAKE_SOURCE_DIR}/Engine
    ${CMAKE_SOURCE_DIR}/Engine/Common
    ${CMAKE_SOURCE_DIR}/EngineTest/UnitTests
)
target_link_libraries(TestScriptLifecycle PRIVATE Engine)
add_test(NAME TestScriptLifecycle COMMAND TestScriptLifecycle)
set_target_properties(TestScriptLifecycle PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/Tests/UnitTests
)
target_compile_definitions(TestScriptLifecycle PRIVATE $<$<CONFIG:Debug>:DEBUG> $<$<CONFIG:Debug>:_DEBUG>)
set_target_properties(TestScriptLifecycle PROPERTIES FOLDER "Tests/Components")

# ==================================
# Script System Property Reflection Tests (Phase 1 Task 4)
# entity_script::reflect(property_reflector&) — property_collector visitor
# ==================================

add_executable(TestScriptReflection Script/TestScriptReflection.cpp)
target_include_directories(TestScriptReflection PRIVATE
    ${CMAKE_SOURCE_DIR}
    ${CMAKE_SOURCE_DIR}/Engine
    ${CMAKE_SOURCE_DIR}/Engine/Common
    ${CMAKE_SOURCE_DIR}/EngineTest/UnitTests
)
target_link_libraries(TestScriptReflection PRIVATE Engine)
add_test(NAME TestScriptReflection COMMAND TestScriptReflection)
set_target_properties(TestScriptReflection PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/Tests/UnitTests
)
target_compile_definitions(TestScriptReflection PRIVATE $<$<CONFIG:Debug>:DEBUG> $<$<CONFIG:Debug>:_DEBUG>)
set_target_properties(TestScriptReflection PROPERTIES FOLDER "Tests/Components")

# ==================================
# Script System Event Bus Tests (Phase 1 Task 5)
# script_event_bus — type-erased subscribe/emit with FIFO queue,
# re-emit isolation (depth cap 8), deferred subscribe/unsubscribe
# ==================================

add_executable(TestScriptEventBus Script/TestScriptEventBus.cpp)
target_include_directories(TestScriptEventBus PRIVATE
    ${CMAKE_SOURCE_DIR}
    ${CMAKE_SOURCE_DIR}/Engine
    ${CMAKE_SOURCE_DIR}/Engine/Common
    ${CMAKE_SOURCE_DIR}/EngineTest/UnitTests
)
target_link_libraries(TestScriptEventBus PRIVATE Engine)
add_test(NAME TestScriptEventBus COMMAND TestScriptEventBus)
set_target_properties(TestScriptEventBus PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/Tests/UnitTests
)
target_compile_definitions(TestScriptEventBus PRIVATE $<$<CONFIG:Debug>:DEBUG> $<$<CONFIG:Debug>:_DEBUG>)
set_target_properties(TestScriptEventBus PROPERTIES FOLDER "Tests/Components")
# Test uses typeid (RTTI) and std::function lambdas with captures that may throw
# on allocation failure; mirror Script.cpp per-file -fexceptions to be safe.
if(NOT MSVC)
    set_source_files_properties(
        "${CMAKE_CURRENT_SOURCE_DIR}/Script/TestScriptEventBus.cpp"
        PROPERTIES COMPILE_OPTIONS "-fexceptions"
    )
endif()

# ==================================
# Script System External C ABI Tests (Phase 1 Task 6)
# script_register_external / script_create_external — C ABI adapter,
# external_script lifecycle dispatch, C visitor reflect round-trip
# ==================================

add_executable(TestScriptExternal Script/TestScriptExternal.cpp)
target_include_directories(TestScriptExternal PRIVATE
    ${CMAKE_SOURCE_DIR}
    ${CMAKE_SOURCE_DIR}/Engine
    ${CMAKE_SOURCE_DIR}/Engine/Common
    ${CMAKE_SOURCE_DIR}/EngineTest/UnitTests
)
target_link_libraries(TestScriptExternal PRIVATE Engine)
add_test(NAME TestScriptExternal COMMAND TestScriptExternal)
set_target_properties(TestScriptExternal PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/Tests/UnitTests
)
target_compile_definitions(TestScriptExternal PRIVATE $<$<CONFIG:Debug>:DEBUG> $<$<CONFIG:Debug>:_DEBUG>)
set_target_properties(TestScriptExternal PROPERTIES FOLDER "Tests/Components")
# Mirror Script.cpp per-file -fexceptions: test verifies that thrown exceptions
# from external callbacks are caught + logged (future test addition).
if(NOT MSVC)
    set_source_files_properties(
        "${CMAKE_CURRENT_SOURCE_DIR}/Script/TestScriptExternal.cpp"
        PROPERTIES COMPILE_OPTIONS "-fexceptions"
    )
endif()

# ==================================
# Script System Hot Reload Tests (Phase 1 Task 7)
# external_script deferred reload: instance replacement, dedup,
# reload + remove same-frame precedence
# ==================================

add_executable(TestScriptReload Script/TestScriptReload.cpp)
target_include_directories(TestScriptReload PRIVATE
    ${CMAKE_SOURCE_DIR}
    ${CMAKE_SOURCE_DIR}/Engine
    ${CMAKE_SOURCE_DIR}/Engine/Common
    ${CMAKE_SOURCE_DIR}/EngineTest/UnitTests
)
target_link_libraries(TestScriptReload PRIVATE Engine)
add_test(NAME TestScriptReload COMMAND TestScriptReload)
set_target_properties(TestScriptReload PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/Tests/UnitTests
)
target_compile_definitions(TestScriptReload PRIVATE $<$<CONFIG:Debug>:DEBUG> $<$<CONFIG:Debug>:_DEBUG>)
set_target_properties(TestScriptReload PROPERTIES FOLDER "Tests/Components")
# Mirror Script.cpp per-file -fexceptions: reload dispatch wraps each hook
# in try/catch; test may exercise exception paths in future.
if(NOT MSVC)
    set_source_files_properties(
        "${CMAKE_CURRENT_SOURCE_DIR}/Script/TestScriptReload.cpp"
        PROPERTIES COMPILE_OPTIONS "-fexceptions"
    )
endif()

# ==================================
# Script System Event Bus External Tests (Phase 2b.2)
# script_event_subscribe/emit/unsubscribe/unsubscribe_all — string-keyed
# C ABI channel, opaque payload + deleter, parallel to templated bus
# ==================================

add_executable(TestScriptEventBusExternal Script/TestScriptEventBusExternal.cpp)
target_include_directories(TestScriptEventBusExternal PRIVATE
    ${CMAKE_SOURCE_DIR}
    ${CMAKE_SOURCE_DIR}/Engine
    ${CMAKE_SOURCE_DIR}/Engine/Common
    ${CMAKE_SOURCE_DIR}/EngineTest/UnitTests
)
target_link_libraries(TestScriptEventBusExternal PRIVATE Engine)
add_test(NAME TestScriptEventBusExternal COMMAND TestScriptEventBusExternal)
set_target_properties(TestScriptEventBusExternal PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/Tests/UnitTests
)
target_compile_definitions(TestScriptEventBusExternal PRIVATE $<$<CONFIG:Debug>:DEBUG> $<$<CONFIG:Debug>:_DEBUG>)
set_target_properties(TestScriptEventBusExternal PROPERTIES FOLDER "Tests/Components")
# Mirror TestScriptEventBus.cpp per-file -fexceptions: tests verify that
# exceptions from handlers / deleters behave correctly.
if(NOT MSVC)
    set_source_files_properties(
        "${CMAKE_CURRENT_SOURCE_DIR}/Script/TestScriptEventBusExternal.cpp"
        PROPERTIES COMPILE_OPTIONS "-fexceptions"
    )
endif()

# ==================================
# Script System Post-Main-Thread MPSC Tests (Phase 1 Task 8)
# post_to_main_thread — lock-free MPSC queue for cross-thread callback submission
# ==================================

add_executable(TestScriptPostMainThread Script/TestScriptPostMainThread.cpp)
target_include_directories(TestScriptPostMainThread PRIVATE
    ${CMAKE_SOURCE_DIR}
    ${CMAKE_SOURCE_DIR}/Engine
    ${CMAKE_SOURCE_DIR}/Engine/Common
    ${CMAKE_SOURCE_DIR}/EngineTest/UnitTests
)
target_link_libraries(TestScriptPostMainThread PRIVATE Engine)
add_test(NAME TestScriptPostMainThread COMMAND TestScriptPostMainThread)
set_target_properties(TestScriptPostMainThread PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/Tests/UnitTests
)
target_compile_definitions(TestScriptPostMainThread PRIVATE $<$<CONFIG:Debug>:DEBUG> $<$<CONFIG:Debug>:_DEBUG>)
set_target_properties(TestScriptPostMainThread PROPERTIES FOLDER "Tests/Components")
# MPSC tests spawn std::thread — need Threads::Threads.
find_package(Threads REQUIRED)
target_link_libraries(TestScriptPostMainThread PRIVATE Threads::Threads)
# Mirror Script.cpp per-file -fexceptions: drain wraps each callback in
# try/catch; test may exercise exception paths in future.
if(NOT MSVC)
    set_source_files_properties(
        "${CMAKE_CURRENT_SOURCE_DIR}/Script/TestScriptPostMainThread.cpp"
        PROPERTIES COMPILE_OPTIONS "-fexceptions"
    )
endif()

# ==================================
# Phase 1 Task 9: Self-Test Backend (Pure C Integration Validation)
# Proves the C ABI in ScriptExternal.h can drive the script subsystem
# end-to-end from a pure-C source file (the same pattern Lua/Python/C#/mods
# will use). The .c file is compiled by the C compiler (CMake picks the
# compiler based on the .c extension), NOT the C++ frontend.
# ==================================

add_executable(TestScriptSelfTestBackend
    ${CMAKE_SOURCE_DIR}/EngineTest/IntegrationTests/ScriptSelfTestBackend.c
    ${CMAKE_SOURCE_DIR}/EngineTest/IntegrationTests/ScriptSelfTestBackendCpp.cpp
)
target_include_directories(TestScriptSelfTestBackend PRIVATE
    ${CMAKE_SOURCE_DIR}
    ${CMAKE_SOURCE_DIR}/Engine
    ${CMAKE_SOURCE_DIR}/Engine/Common
    ${CMAKE_SOURCE_DIR}/EngineTest/UnitTests
)
target_link_libraries(TestScriptSelfTestBackend PRIVATE Engine)
add_test(NAME TestScriptSelfTestBackend COMMAND TestScriptSelfTestBackend)
set_target_properties(TestScriptSelfTestBackend PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/Tests/UnitTests
)
target_compile_definitions(TestScriptSelfTestBackend PRIVATE $<$<CONFIG:Debug>:DEBUG> $<$<CONFIG:Debug>:_DEBUG>)
set_target_properties(TestScriptSelfTestBackend PROPERTIES FOLDER "Tests/Components")
# Mirror Script.cpp per-file -fexceptions: the C++ driver's lambdas may
# allocate, and the adapter wraps each hook in try/catch.
if(NOT MSVC)
    set_source_files_properties(
        "${CMAKE_SOURCE_DIR}/EngineTest/IntegrationTests/ScriptSelfTestBackendCpp.cpp"
        PROPERTIES COMPILE_OPTIONS "-fexceptions"
    )
endif()
# Explicitly enable C99 for the .c file (Apple Clang defaults to gnu17 but
# this makes the intent visible and matches the // comment style we use).
set_source_files_properties(
    "${CMAKE_SOURCE_DIR}/EngineTest/IntegrationTests/ScriptSelfTestBackend.c"
    PROPERTIES LANGUAGE C
)

# ==================================
# Phase 5: DebugDrawQueue Tests
# EngineDLL → Engine queue → ForwardSceneRenderer drain 的数据通道
# ==================================

add_executable(TestDebugDrawQueue Graphics/TestDebugDrawQueue.cpp)
target_include_directories(TestDebugDrawQueue PRIVATE
    ${CMAKE_SOURCE_DIR}
    ${CMAKE_SOURCE_DIR}/Engine
    ${CMAKE_SOURCE_DIR}/Engine/Common
    ${CMAKE_SOURCE_DIR}/EngineTest/UnitTests
)
if(NOT WIN32)
    target_link_libraries(TestDebugDrawQueue PRIVATE pthread)
endif()
target_link_libraries(TestDebugDrawQueue PRIVATE Engine)
add_test(NAME TestDebugDrawQueue COMMAND TestDebugDrawQueue)
set_target_properties(TestDebugDrawQueue PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/Tests/UnitTests
)
target_compile_definitions(TestDebugDrawQueue PRIVATE $<$<CONFIG:Debug>:DEBUG> $<$<CONFIG:Debug>:_DEBUG>)
set_target_properties(TestDebugDrawQueue PROPERTIES FOLDER "Tests/Graphics")

# ==================================
# WFC (Wave Function Collapse) Tests
# Phase A.1 foundation: WaveGrid Initialize/CellAt/Size
# ==================================

add_executable(TestWaveGrid Graphics/WFC/TestWaveGrid.cpp)
target_include_directories(TestWaveGrid PRIVATE
    ${CMAKE_SOURCE_DIR}
    ${CMAKE_SOURCE_DIR}/Engine
    ${CMAKE_SOURCE_DIR}/Engine/Common
    ${CMAKE_SOURCE_DIR}/EngineTest/UnitTests
)
target_link_libraries(TestWaveGrid PRIVATE Engine)
add_test(NAME TestWaveGrid COMMAND TestWaveGrid)
set_target_properties(TestWaveGrid PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/Tests/UnitTests
)
target_compile_definitions(TestWaveGrid PRIVATE $<$<CONFIG:Debug>:DEBUG> $<$<CONFIG:Debug>:_DEBUG>)
set_target_properties(TestWaveGrid PROPERTIES FOLDER "Tests/Graphics/WFC")

add_executable(TestTileAdjacency Graphics/WFC/TestTileAdjacency.cpp)
target_include_directories(TestTileAdjacency PRIVATE
    ${CMAKE_SOURCE_DIR}
    ${CMAKE_SOURCE_DIR}/Engine
    ${CMAKE_SOURCE_DIR}/Engine/Common
    ${CMAKE_SOURCE_DIR}/EngineTest/UnitTests
)
target_link_libraries(TestTileAdjacency PRIVATE Engine)
add_test(NAME TestTileAdjacency COMMAND TestTileAdjacency)
set_target_properties(TestTileAdjacency PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/Tests/UnitTests
)
target_compile_definitions(TestTileAdjacency PRIVATE $<$<CONFIG:Debug>:DEBUG> $<$<CONFIG:Debug>:_DEBUG>)
set_target_properties(TestTileAdjacency PROPERTIES FOLDER "Tests/Graphics/WFC")

add_executable(TestWFCConfig Graphics/WFC/TestWFCConfig.cpp)
target_include_directories(TestWFCConfig PRIVATE
    ${CMAKE_SOURCE_DIR}
    ${CMAKE_SOURCE_DIR}/Engine
    ${CMAKE_SOURCE_DIR}/Engine/Common
    ${CMAKE_SOURCE_DIR}/EngineTest/UnitTests
)
target_link_libraries(TestWFCConfig PRIVATE Engine)
add_test(NAME TestWFCConfig COMMAND TestWFCConfig)
set_target_properties(TestWFCConfig PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/Tests/UnitTests
)
target_compile_definitions(TestWFCConfig PRIVATE $<$<CONFIG:Debug>:DEBUG> $<$<CONFIG:Debug>:_DEBUG>)
set_target_properties(TestWFCConfig PROPERTIES FOLDER "Tests/Graphics/WFC")

add_executable(TestAutoSocketClassifier Graphics/WFC/TestAutoSocketClassifier.cpp)
target_include_directories(TestAutoSocketClassifier PRIVATE
    ${CMAKE_SOURCE_DIR}
    ${CMAKE_SOURCE_DIR}/Engine
    ${CMAKE_SOURCE_DIR}/Engine/Common
    ${CMAKE_SOURCE_DIR}/EngineTest/UnitTests
)
target_link_libraries(TestAutoSocketClassifier PRIVATE Engine)
add_test(NAME TestAutoSocketClassifier COMMAND TestAutoSocketClassifier)
set_target_properties(TestAutoSocketClassifier PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/Tests/UnitTests
)
target_compile_definitions(TestAutoSocketClassifier PRIVATE $<$<CONFIG:Debug>:DEBUG> $<$<CONFIG:Debug>:_DEBUG>)
set_target_properties(TestAutoSocketClassifier PROPERTIES FOLDER "Tests/Graphics/WFC")

add_executable(TestProceduralRoomPack Graphics/WFC/TestProceduralRoomPack.cpp)
target_include_directories(TestProceduralRoomPack PRIVATE
    ${CMAKE_SOURCE_DIR}
    ${CMAKE_SOURCE_DIR}/Engine
    ${CMAKE_SOURCE_DIR}/Engine/Common
    ${CMAKE_SOURCE_DIR}/EngineTest/UnitTests
)
target_link_libraries(TestProceduralRoomPack PRIVATE Engine)
add_test(NAME TestProceduralRoomPack COMMAND TestProceduralRoomPack)
set_target_properties(TestProceduralRoomPack PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/Tests/UnitTests
)
target_compile_definitions(TestProceduralRoomPack PRIVATE $<$<CONFIG:Debug>:DEBUG> $<$<CONFIG:Debug>:_DEBUG>)
set_target_properties(TestProceduralRoomPack PROPERTIES FOLDER "Tests/Graphics/WFC")

add_executable(TestTileAdjacencyBuild Graphics/WFC/TestTileAdjacencyBuild.cpp)
target_include_directories(TestTileAdjacencyBuild PRIVATE
    ${CMAKE_SOURCE_DIR}
    ${CMAKE_SOURCE_DIR}/Engine
    ${CMAKE_SOURCE_DIR}/Engine/Common
    ${CMAKE_SOURCE_DIR}/EngineTest/UnitTests
)
target_link_libraries(TestTileAdjacencyBuild PRIVATE Engine)
add_test(NAME TestTileAdjacencyBuild COMMAND TestTileAdjacencyBuild)
set_target_properties(TestTileAdjacencyBuild PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/Tests/UnitTests
)
target_compile_definitions(TestTileAdjacencyBuild PRIVATE $<$<CONFIG:Debug>:DEBUG> $<$<CONFIG:Debug>:_DEBUG>)
set_target_properties(TestTileAdjacencyBuild PROPERTIES FOLDER "Tests/Graphics/WFC")

add_executable(TestConflictSeedMemory Graphics/WFC/TestConflictSeedMemory.cpp)
target_include_directories(TestConflictSeedMemory PRIVATE
    ${CMAKE_SOURCE_DIR}
    ${CMAKE_SOURCE_DIR}/Engine
    ${CMAKE_SOURCE_DIR}/Engine/Common
    ${CMAKE_SOURCE_DIR}/EngineTest/UnitTests
)
target_link_libraries(TestConflictSeedMemory PRIVATE Engine)
add_test(NAME TestConflictSeedMemory COMMAND TestConflictSeedMemory)
set_target_properties(TestConflictSeedMemory PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/Tests/UnitTests
)
target_compile_definitions(TestConflictSeedMemory PRIVATE $<$<CONFIG:Debug>:DEBUG> $<$<CONFIG:Debug>:_DEBUG>)
set_target_properties(TestConflictSeedMemory PROPERTIES FOLDER "Tests/Graphics/WFC")

add_executable(TestWFCSolveBudget Graphics/WFC/TestWFCSolveBudget.cpp)
target_include_directories(TestWFCSolveBudget PRIVATE
    ${CMAKE_SOURCE_DIR}
    ${CMAKE_SOURCE_DIR}/Engine
    ${CMAKE_SOURCE_DIR}/Engine/Common
    ${CMAKE_SOURCE_DIR}/EngineTest/UnitTests
)
target_link_libraries(TestWFCSolveBudget PRIVATE Engine)
add_test(NAME TestWFCSolveBudget COMMAND TestWFCSolveBudget)
set_target_properties(TestWFCSolveBudget PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/Tests/UnitTests
)
target_compile_definitions(TestWFCSolveBudget PRIVATE $<$<CONFIG:Debug>:DEBUG> $<$<CONFIG:Debug>:_DEBUG>)
set_target_properties(TestWFCSolveBudget PROPERTIES FOLDER "Tests/Graphics/WFC")

add_executable(TestWFCStepBuffer Graphics/WFC/TestWFCStepBuffer.cpp)
target_include_directories(TestWFCStepBuffer PRIVATE
    ${CMAKE_SOURCE_DIR}
    ${CMAKE_SOURCE_DIR}/Engine
    ${CMAKE_SOURCE_DIR}/Engine/Common
    ${CMAKE_SOURCE_DIR}/EngineTest/UnitTests
)
target_link_libraries(TestWFCStepBuffer PRIVATE Engine)
add_test(NAME TestWFCStepBuffer COMMAND TestWFCStepBuffer)
set_target_properties(TestWFCStepBuffer PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/Tests/UnitTests
)
target_compile_definitions(TestWFCStepBuffer PRIVATE $<$<CONFIG:Debug>:DEBUG> $<$<CONFIG:Debug>:_DEBUG>)
set_target_properties(TestWFCStepBuffer PROPERTIES FOLDER "Tests/Graphics/WFC")

add_executable(TestWFCRandom Graphics/WFC/TestWFCRandom.cpp)
target_include_directories(TestWFCRandom PRIVATE
    ${CMAKE_SOURCE_DIR}
    ${CMAKE_SOURCE_DIR}/Engine
    ${CMAKE_SOURCE_DIR}/Engine/Common
    ${CMAKE_SOURCE_DIR}/EngineTest/UnitTests
)
target_link_libraries(TestWFCRandom PRIVATE Engine)
add_test(NAME TestWFCRandom COMMAND TestWFCRandom)
set_target_properties(TestWFCRandom PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/Tests/UnitTests
)
target_compile_definitions(TestWFCRandom PRIVATE $<$<CONFIG:Debug>:DEBUG> $<$<CONFIG:Debug>:_DEBUG>)
set_target_properties(TestWFCRandom PROPERTIES FOLDER "Tests/Graphics/WFC")

add_executable(TestWFCObserver Graphics/WFC/TestWFCObserver.cpp)
target_include_directories(TestWFCObserver PRIVATE
    ${CMAKE_SOURCE_DIR}
    ${CMAKE_SOURCE_DIR}/Engine
    ${CMAKE_SOURCE_DIR}/Engine/Common
    ${CMAKE_SOURCE_DIR}/EngineTest/UnitTests
)
target_link_libraries(TestWFCObserver PRIVATE Engine)
add_test(NAME TestWFCObserver COMMAND TestWFCObserver)
set_target_properties(TestWFCObserver PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/Tests/UnitTests
)
target_compile_definitions(TestWFCObserver PRIVATE $<$<CONFIG:Debug>:DEBUG> $<$<CONFIG:Debug>:_DEBUG>)
set_target_properties(TestWFCObserver PROPERTIES FOLDER "Tests/Graphics/WFC")

add_executable(TestWFCDistanceObserver Graphics/WFC/TestWFCDistanceObserver.cpp)
target_include_directories(TestWFCDistanceObserver PRIVATE
    ${CMAKE_SOURCE_DIR}
    ${CMAKE_SOURCE_DIR}/Engine
    ${CMAKE_SOURCE_DIR}/Engine/Common
    ${CMAKE_SOURCE_DIR}/EngineTest/UnitTests
)
target_link_libraries(TestWFCDistanceObserver PRIVATE Engine)
add_test(NAME TestWFCDistanceObserver COMMAND TestWFCDistanceObserver)
set_target_properties(TestWFCDistanceObserver PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/Tests/UnitTests
)
target_compile_definitions(TestWFCDistanceObserver PRIVATE $<$<CONFIG:Debug>:DEBUG> $<$<CONFIG:Debug>:_DEBUG>)
set_target_properties(TestWFCDistanceObserver PROPERTIES FOLDER "Tests/Graphics/WFC")

add_executable(TestWFCPropagator Graphics/WFC/TestWFCPropagator.cpp)
target_include_directories(TestWFCPropagator PRIVATE
    ${CMAKE_SOURCE_DIR}
    ${CMAKE_SOURCE_DIR}/Engine
    ${CMAKE_SOURCE_DIR}/Engine/Common
    ${CMAKE_SOURCE_DIR}/EngineTest/UnitTests
)
target_link_libraries(TestWFCPropagator PRIVATE Engine)
add_test(NAME TestWFCPropagator COMMAND TestWFCPropagator)
set_target_properties(TestWFCPropagator PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/Tests/UnitTests
)
target_compile_definitions(TestWFCPropagator PRIVATE $<$<CONFIG:Debug>:DEBUG> $<$<CONFIG:Debug>:_DEBUG>)
set_target_properties(TestWFCPropagator PROPERTIES FOLDER "Tests/Graphics/WFC")

add_executable(TestRestartPolicy Graphics/WFC/TestRestartPolicy.cpp)
target_include_directories(TestRestartPolicy PRIVATE
    ${CMAKE_SOURCE_DIR}
    ${CMAKE_SOURCE_DIR}/Engine
    ${CMAKE_SOURCE_DIR}/Engine/Common
    ${CMAKE_SOURCE_DIR}/EngineTest/UnitTests
)
target_link_libraries(TestRestartPolicy PRIVATE Engine)
add_test(NAME TestRestartPolicy COMMAND TestRestartPolicy)
set_target_properties(TestRestartPolicy PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/Tests/UnitTests
)
target_compile_definitions(TestRestartPolicy PRIVATE $<$<CONFIG:Debug>:DEBUG> $<$<CONFIG:Debug>:_DEBUG>)
set_target_properties(TestRestartPolicy PROPERTIES FOLDER "Tests/Graphics/WFC")

add_executable(TestWFCTileRegistry Graphics/WFC/TestWFCTileRegistry.cpp)
target_include_directories(TestWFCTileRegistry PRIVATE
    ${CMAKE_SOURCE_DIR}
    ${CMAKE_SOURCE_DIR}/Engine
    ${CMAKE_SOURCE_DIR}/Engine/Common
    ${CMAKE_SOURCE_DIR}/EngineTest/UnitTests
)
target_link_libraries(TestWFCTileRegistry PRIVATE Engine)
add_test(NAME TestWFCTileRegistry COMMAND TestWFCTileRegistry)
set_target_properties(TestWFCTileRegistry PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/Tests/UnitTests
)
target_compile_definitions(TestWFCTileRegistry PRIVATE $<$<CONFIG:Debug>:DEBUG> $<$<CONFIG:Debug>:_DEBUG>)
set_target_properties(TestWFCTileRegistry PROPERTIES FOLDER "Tests/Graphics/WFC")

add_executable(TestWFCSolver Graphics/WFC/TestWFCSolver.cpp)
target_include_directories(TestWFCSolver PRIVATE
    ${CMAKE_SOURCE_DIR}
    ${CMAKE_SOURCE_DIR}/Engine
    ${CMAKE_SOURCE_DIR}/Engine/Common
    ${CMAKE_SOURCE_DIR}/EngineTest/UnitTests
)
target_link_libraries(TestWFCSolver PRIVATE Engine)
add_test(NAME TestWFCSolver COMMAND TestWFCSolver)
set_target_properties(TestWFCSolver PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/Tests/UnitTests
)
target_compile_definitions(TestWFCSolver PRIVATE $<$<CONFIG:Debug>:DEBUG> $<$<CONFIG:Debug>:_DEBUG>)
set_target_properties(TestWFCSolver PROPERTIES FOLDER "Tests/Graphics/WFC")

add_executable(TestWFCCategory
    Graphics/WFC/TestWFCCategory.cpp)
target_include_directories(TestWFCCategory PRIVATE
    ${CMAKE_SOURCE_DIR}
    ${CMAKE_SOURCE_DIR}/Engine
    ${CMAKE_SOURCE_DIR}/Engine/Common
    ${CMAKE_SOURCE_DIR}/EngineTest/UnitTests)
target_link_libraries(TestWFCCategory PRIVATE Engine)
add_test(NAME TestWFCCategory COMMAND TestWFCCategory)
set_target_properties(TestWFCCategory PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/Tests/UnitTests
    FOLDER "EngineTest/UnitTests")
target_compile_definitions(TestWFCCategory PRIVATE $<$<CONFIG:Debug>:DEBUG> $<$<CONFIG:Debug>:_DEBUG>)

add_executable(TestWFCTileLayout
    Graphics/WFC/TestWFCTileLayout.cpp)
target_include_directories(TestWFCTileLayout PRIVATE
    ${CMAKE_SOURCE_DIR}
    ${CMAKE_SOURCE_DIR}/Engine
    ${CMAKE_SOURCE_DIR}/Engine/Common
    ${CMAKE_SOURCE_DIR}/EngineTest/UnitTests)
target_link_libraries(TestWFCTileLayout PRIVATE Engine)
add_test(NAME TestWFCTileLayout COMMAND TestWFCTileLayout)
set_target_properties(TestWFCTileLayout PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/Tests/UnitTests
    FOLDER "EngineTest/UnitTests")
target_compile_definitions(TestWFCTileLayout PRIVATE $<$<CONFIG:Debug>:DEBUG> $<$<CONFIG:Debug>:_DEBUG>)

add_executable(TestWFCTileRegistryPacking
    Graphics/WFC/TestWFCTileRegistryPacking.cpp)
target_include_directories(TestWFCTileRegistryPacking PRIVATE
    ${CMAKE_SOURCE_DIR}
    ${CMAKE_SOURCE_DIR}/Engine
    ${CMAKE_SOURCE_DIR}/Engine/Common
    ${CMAKE_SOURCE_DIR}/EngineTest/UnitTests
)
target_link_libraries(TestWFCTileRegistryPacking PRIVATE Engine)
add_test(NAME TestWFCTileRegistryPacking COMMAND TestWFCTileRegistryPacking)
set_target_properties(TestWFCTileRegistryPacking PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/Tests/UnitTests
    FOLDER "EngineTest/UnitTests")
target_compile_definitions(TestWFCTileRegistryPacking PRIVATE $<$<CONFIG:Debug>:DEBUG> $<$<CONFIG:Debug>:_DEBUG>)

add_executable(TestWFCTileCatalog
    Graphics/WFC/TestWFCTileCatalog.cpp)
target_include_directories(TestWFCTileCatalog PRIVATE
    ${CMAKE_SOURCE_DIR}
    ${CMAKE_SOURCE_DIR}/Engine
    ${CMAKE_SOURCE_DIR}/Engine/Common
    ${CMAKE_SOURCE_DIR}/EngineTest/UnitTests
)
target_link_libraries(TestWFCTileCatalog PRIVATE Engine)
add_test(NAME TestWFCTileCatalog COMMAND TestWFCTileCatalog)
set_target_properties(TestWFCTileCatalog PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/Tests/UnitTests
    FOLDER "EngineTest/UnitTests")
target_compile_definitions(TestWFCTileCatalog PRIVATE $<$<CONFIG:Debug>:DEBUG> $<$<CONFIG:Debug>:_DEBUG>)

add_executable(TestParametricTileNode
    Graphics/WFC/TestParametricTileNode.cpp)
target_include_directories(TestParametricTileNode PRIVATE
    ${CMAKE_SOURCE_DIR}
    ${CMAKE_SOURCE_DIR}/Engine
    ${CMAKE_SOURCE_DIR}/Engine/Common
    ${CMAKE_SOURCE_DIR}/EngineTest/UnitTests
)
target_link_libraries(TestParametricTileNode PRIVATE Engine)
add_test(NAME TestParametricTileNode COMMAND TestParametricTileNode)
set_target_properties(TestParametricTileNode PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/Tests/UnitTests
    FOLDER "EngineTest/UnitTests")
target_compile_definitions(TestParametricTileNode PRIVATE $<$<CONFIG:Debug>:DEBUG> $<$<CONFIG:Debug>:_DEBUG>)

add_executable(TestWFCOutput
    Graphics/WFC/TestWFCOutput.cpp)
target_include_directories(TestWFCOutput PRIVATE
    ${CMAKE_SOURCE_DIR}
    ${CMAKE_SOURCE_DIR}/Engine
    ${CMAKE_SOURCE_DIR}/Engine/Common
    ${CMAKE_SOURCE_DIR}/EngineTest/UnitTests
)
target_link_libraries(TestWFCOutput PRIVATE Engine)
add_test(NAME TestWFCOutput COMMAND TestWFCOutput)
set_target_properties(TestWFCOutput PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/Tests/UnitTests
    FOLDER "EngineTest/UnitTests")
target_compile_definitions(TestWFCOutput PRIVATE $<$<CONFIG:Debug>:DEBUG> $<$<CONFIG:Debug>:_DEBUG>)

# WFC Phase B.1 Task 5: TestWFCCornerMeshes — corner_in/out generator sanity
add_executable(TestWFCCornerMeshes
    Graphics/WFC/TestWFCCornerMeshes.cpp)
target_include_directories(TestWFCCornerMeshes PRIVATE
    ${CMAKE_SOURCE_DIR}
    ${CMAKE_SOURCE_DIR}/Engine
    ${CMAKE_SOURCE_DIR}/Engine/Common
    ${CMAKE_SOURCE_DIR}/EngineTest/UnitTests
)
target_link_libraries(TestWFCCornerMeshes PRIVATE Engine)
add_test(NAME TestWFCCornerMeshes COMMAND TestWFCCornerMeshes)
set_target_properties(TestWFCCornerMeshes PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/Tests/UnitTests
    FOLDER "EngineTest/UnitTests")
target_compile_definitions(TestWFCCornerMeshes PRIVATE $<$<CONFIG:Debug>:DEBUG> $<$<CONFIG:Debug>:_DEBUG>)

# WFC Phase C.1 Task 6: TestWFCRuinsMaterialPalette — ruins palette sanity
add_executable(TestWFCRuinsMaterialPalette
    Graphics/WFC/TestWFCRuinsMaterialPalette.cpp)
target_include_directories(TestWFCRuinsMaterialPalette PRIVATE
    ${CMAKE_SOURCE_DIR}
    ${CMAKE_SOURCE_DIR}/Engine
    ${CMAKE_SOURCE_DIR}/Engine/Common
    ${CMAKE_SOURCE_DIR}/EngineTest/UnitTests
)
target_link_libraries(TestWFCRuinsMaterialPalette PRIVATE Engine)
add_test(NAME TestWFCRuinsMaterialPalette COMMAND TestWFCRuinsMaterialPalette)
set_target_properties(TestWFCRuinsMaterialPalette PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/Tests/UnitTests
    FOLDER "EngineTest/UnitTests")
target_compile_definitions(TestWFCRuinsMaterialPalette PRIVATE $<$<CONFIG:Debug>:DEBUG> $<$<CONFIG:Debug>:_DEBUG>)

# WFC Phase C.1 Task 7: TestWFCProceduralMeshesRuins — RegisterProceduralMesh signature
add_executable(TestWFCProceduralMeshesRuins
    Graphics/WFC/TestWFCProceduralMeshesRuins.cpp)
target_include_directories(TestWFCProceduralMeshesRuins PRIVATE
    ${CMAKE_SOURCE_DIR}
    ${CMAKE_SOURCE_DIR}/Engine
    ${CMAKE_SOURCE_DIR}/Engine/Common
    ${CMAKE_SOURCE_DIR}/EngineTest/UnitTests
)
target_link_libraries(TestWFCProceduralMeshesRuins PRIVATE Engine)
add_test(NAME TestWFCProceduralMeshesRuins COMMAND TestWFCProceduralMeshesRuins)
set_target_properties(TestWFCProceduralMeshesRuins PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/Tests/UnitTests
    FOLDER "EngineTest/UnitTests")
target_compile_definitions(TestWFCProceduralMeshesRuins PRIVATE $<$<CONFIG:Debug>:DEBUG> $<$<CONFIG:Debug>:_DEBUG>)

# WFC Phase B.2 Task 1: TestWFCStreamDrain — DrainStream unit tests
add_executable(TestWFCStreamDrain
    Graphics/WFC/TestWFCStreamDrain.cpp)
target_include_directories(TestWFCStreamDrain PRIVATE
    ${CMAKE_SOURCE_DIR}
    ${CMAKE_SOURCE_DIR}/Engine
    ${CMAKE_SOURCE_DIR}/Engine/Common
    ${CMAKE_SOURCE_DIR}/EngineTest/UnitTests
)
target_link_libraries(TestWFCStreamDrain PRIVATE Engine)
add_test(NAME TestWFCStreamDrain COMMAND TestWFCStreamDrain)
set_target_properties(TestWFCStreamDrain PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/Tests/UnitTests
    FOLDER "EngineTest/UnitTests")
target_compile_definitions(TestWFCStreamDrain PRIVATE $<$<CONFIG:Debug>:DEBUG> $<$<CONFIG:Debug>:_DEBUG>)

# WFC Phase C.1 Task 13: TestWFCSocketOps — GetFaceCorners + QuantizeTo2Bit helpers
add_executable(TestWFCSocketOps
    Graphics/WFC/TestWFCSocketOps.cpp)
target_include_directories(TestWFCSocketOps PRIVATE
    ${CMAKE_SOURCE_DIR}
    ${CMAKE_SOURCE_DIR}/Engine
    ${CMAKE_SOURCE_DIR}/Engine/Common
    ${CMAKE_SOURCE_DIR}/EngineTest/UnitTests
)
target_link_libraries(TestWFCSocketOps PRIVATE Engine)
add_test(NAME TestWFCSocketOps COMMAND TestWFCSocketOps)
set_target_properties(TestWFCSocketOps PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/Tests/UnitTests
    FOLDER "EngineTest/UnitTests")
target_compile_definitions(TestWFCSocketOps PRIVATE $<$<CONFIG:Debug>:DEBUG> $<$<CONFIG:Debug>:_DEBUG>)

# WFC Phase C.1 Mixed Task 1: TestWFCCandidateLayout — u64[4] mask layout + MaxTiles bump
# NOTE: Header-only canary — verifies WFCTypes/WFCTileRegistry constexpr layout
# (kMaskWords, MaxTiles, BitForTileVariant). No Engine link needed because the
# test never constructs a WFCTileRegistry instance. Tasks 2-3 do not need to
# revisit this entry; the bypass is intentional and permanent for this file.
add_executable(TestWFCCandidateLayout
    Graphics/WFC/TestWFCCandidateLayout.cpp)
target_include_directories(TestWFCCandidateLayout PRIVATE
    ${CMAKE_SOURCE_DIR}
    ${CMAKE_SOURCE_DIR}/Engine
    ${CMAKE_SOURCE_DIR}/Engine/Common
    ${CMAKE_SOURCE_DIR}/EngineTest/UnitTests
)
add_test(NAME TestWFCCandidateLayout COMMAND TestWFCCandidateLayout)
set_target_properties(TestWFCCandidateLayout PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/Tests/UnitTests
    FOLDER "EngineTest/UnitTests")
target_compile_definitions(TestWFCCandidateLayout PRIVATE $<$<CONFIG:Debug>:DEBUG> $<$<CONFIG:Debug>:_DEBUG>)


# Pure CPU validation of the cache metadata consumed by SPGI shaders.
add_executable(TestScreenProbeCacheValidation TestScreenProbeCacheValidation.cpp)
target_include_directories(TestScreenProbeCacheValidation PRIVATE
    ${CMAKE_SOURCE_DIR} ${CMAKE_SOURCE_DIR}/Engine ${CMAKE_SOURCE_DIR}/Engine/Common)
target_link_libraries(TestScreenProbeCacheValidation PRIVATE Engine)
add_test(NAME UnitScreenProbeCacheValidation COMMAND TestScreenProbeCacheValidation)

# Exercise SPGI validation with the same fast-math assumption as Engine, even in Debug.
if(CMAKE_CXX_COMPILER_ID MATCHES "Clang|GNU")
    target_compile_options(TestScreenProbeCacheValidation PRIVATE -O2 -ffast-math)
endif()

# Packed scene fields follow variable-length strings; catch unaligned typed loads.
if(CMAKE_CXX_COMPILER_ID MATCHES "Clang|GNU")
    target_compile_options(StandaloneGraphics_SceneDataAdapter_Test PRIVATE
        -fsanitize=alignment -fno-sanitize-recover=alignment)
    target_link_options(StandaloneGraphics_SceneDataAdapter_Test PRIVATE -fsanitize=alignment)
endif()

# === Engine/Simulation L0：固定步长累加器 / 碰撞层矩阵 / 确定性哈希（Jolt，无 GPU）===
add_executable(TestPhysicsSimulation TestPhysicsSimulation.cpp)
target_include_directories(TestPhysicsSimulation PRIVATE
    ${CMAKE_SOURCE_DIR} ${CMAKE_SOURCE_DIR}/Engine ${CMAKE_SOURCE_DIR}/Engine/Common)
target_link_libraries(TestPhysicsSimulation PRIVATE Engine)
add_test(NAME UnitPhysicsSimulation COMMAND TestPhysicsSimulation)

# === M2-D 组件闭环：Collider/RigidBody 组件 → 物理物化 → owner 回写 ===
add_executable(TestPhysicsComponents TestPhysicsComponents.cpp)
target_include_directories(TestPhysicsComponents PRIVATE
    ${CMAKE_SOURCE_DIR} ${CMAKE_SOURCE_DIR}/Engine ${CMAKE_SOURCE_DIR}/Engine/Common)
target_link_libraries(TestPhysicsComponents PRIVATE Engine)
add_test(NAME UnitPhysicsComponents COMMAND TestPhysicsComponents)

# === M4：接触事件 + 凸包/三角网碰撞体 ===
add_executable(TestPhysicsM4 TestPhysicsM4.cpp)
target_include_directories(TestPhysicsM4 PRIVATE
    ${CMAKE_SOURCE_DIR} ${CMAKE_SOURCE_DIR}/Engine ${CMAKE_SOURCE_DIR}/Engine/Common)
target_link_libraries(TestPhysicsM4 PRIVATE Engine)
add_test(NAME UnitPhysicsM4 COMMAND TestPhysicsM4)

# SCS1 v2 reader contracts; independent of Engine and GPU.
add_executable(UnitSCSurfacePages Graphics/TestSCSurfacePages.cpp
    ${CMAKE_SOURCE_DIR}/Engine/Graphics/Lumen/SurfaceCache/SurfaceStaticPages.cpp)
target_include_directories(UnitSCSurfacePages PRIVATE ${CMAKE_SOURCE_DIR} ${CMAKE_SOURCE_DIR}/Engine ${CMAKE_SOURCE_DIR}/Engine/Common)
if(CMAKE_CXX_COMPILER_ID MATCHES "Clang|GNU")
    target_compile_options(UnitSCSurfacePages PRIVATE -O2 -ffast-math)
endif()
add_test(NAME UnitSCSurfacePages COMMAND UnitSCSurfacePages)

# Scale-independent face normal import contract (matches ContentTools fast math).
add_executable(UnitTriangleNormal Graphics/TestTriangleNormal.cpp)
target_include_directories(UnitTriangleNormal PRIVATE ${CMAKE_SOURCE_DIR})
target_compile_features(UnitTriangleNormal PRIVATE cxx_std_17)
if(CMAKE_CXX_COMPILER_ID MATCHES "Clang|GNU")
    target_compile_options(UnitTriangleNormal PRIVATE -O2 -ffast-math)
endif()
add_test(NAME UnitTriangleNormal COMMAND UnitTriangleNormal)

add_executable(UnitWorldSunBounds Graphics/TestWorldSunBounds.cpp
    ${CMAKE_SOURCE_DIR}/Engine/Graphics/Scene/WorldSunBounds.cpp
    ${CMAKE_SOURCE_DIR}/Engine/Graphics/Utilities/GeometryFirstHit.cpp
    ${CMAKE_SOURCE_DIR}/Engine/Graphics/Utilities/BVH.cpp)
target_include_directories(UnitWorldSunBounds PRIVATE ${CMAKE_SOURCE_DIR} ${CMAKE_SOURCE_DIR}/Engine ${CMAKE_SOURCE_DIR}/Engine/Common)
add_test(NAME UnitWorldSunBounds COMMAND UnitWorldSunBounds)

add_executable(UnitWorldPrimitiveUV Graphics/TestWorldPrimitiveUV.cpp)
target_include_directories(UnitWorldPrimitiveUV PRIVATE ${CMAKE_SOURCE_DIR} ${CMAKE_SOURCE_DIR}/Engine ${CMAKE_SOURCE_DIR}/Engine/Common)
add_test(NAME UnitWorldPrimitiveUV COMMAND UnitWorldPrimitiveUV)

foreach(shadow_test IN ITEMS WorldShadowPolicy WorldShadowCull)
    add_executable(Unit${shadow_test} Graphics/Test${shadow_test}.cpp)
    target_include_directories(Unit${shadow_test} PRIVATE ${CMAKE_SOURCE_DIR} ${CMAKE_SOURCE_DIR}/Engine ${CMAKE_SOURCE_DIR}/Engine/Common)
    add_test(NAME Unit${shadow_test} COMMAND Unit${shadow_test})
endforeach()

add_executable(UnitGeometryFirstHit Graphics/TestGeometryFirstHit.cpp
    ${CMAKE_SOURCE_DIR}/Engine/Graphics/Utilities/GeometryFirstHit.cpp
    ${CMAKE_SOURCE_DIR}/Engine/Graphics/Utilities/GeometryBVHStore.cpp
    ${CMAKE_SOURCE_DIR}/Engine/Graphics/Utilities/BVH.cpp)
target_include_directories(UnitGeometryFirstHit PRIVATE ${CMAKE_SOURCE_DIR} ${CMAKE_SOURCE_DIR}/Engine ${CMAKE_SOURCE_DIR}/Engine/Common)
if(CMAKE_CXX_COMPILER_ID MATCHES "Clang|GNU")
    target_compile_options(UnitGeometryFirstHit PRIVATE -O2 -ffast-math)
endif()
add_test(NAME UnitGeometryFirstHit COMMAND UnitGeometryFirstHit)

add_executable(UnitDawnDeformedGeometry Graphics/TestDawnDeformedGeometry.cpp
    ${CMAKE_SOURCE_DIR}/Engine/Graphics/Utilities/GeometryFirstHit.cpp
    ${CMAKE_SOURCE_DIR}/Engine/Graphics/Utilities/BVH.cpp)
target_include_directories(UnitDawnDeformedGeometry PRIVATE ${CMAKE_SOURCE_DIR} ${CMAKE_SOURCE_DIR}/Engine ${CMAKE_SOURCE_DIR}/Engine/Common)
target_compile_features(UnitDawnDeformedGeometry PRIVATE cxx_std_20)
add_test(NAME UnitDawnDeformedGeometry COMMAND UnitDawnDeformedGeometry)

# Independent SAH structure, scene publication, and measurement provenance.
foreach(sah_test IN ITEMS BinnedSAH SAHWitness InterleavedHistory)
    add_executable(UnitExperimental${sah_test}
        ${CMAKE_SOURCE_DIR}/Tools/ExperimentalBVH/${sah_test}Test.cpp)
    target_include_directories(UnitExperimental${sah_test} PRIVATE ${CMAKE_SOURCE_DIR})
    target_compile_features(UnitExperimental${sah_test} PRIVATE cxx_std_20)
    if(CMAKE_CXX_COMPILER_ID MATCHES "Clang|GNU")
        target_compile_options(UnitExperimental${sah_test} PRIVATE -UNDEBUG)
    endif()
    add_test(NAME UnitExperimental${sah_test} COMMAND UnitExperimental${sah_test})
endforeach()

# These two reference tests explicitly check NaN and signed zero.
if(CMAKE_CXX_COMPILER_ID MATCHES "Clang|GNU" AND NOT MSVC)
    target_compile_options(UnitD3D12MathDirectX PRIVATE -fno-fast-math)
    target_compile_options(UnitExperimentalBinnedSAH PRIVATE -fno-fast-math)
endif()

# Sparse particle density: no GPU dependency; dense analytic interpolation oracle.
add_executable(UnitSparseParticleVolume TestSparseParticleVolume.cpp
    ${CMAKE_SOURCE_DIR}/Engine/Graphics/Volume/SparseParticleVolume.cpp)
target_include_directories(UnitSparseParticleVolume PRIVATE ${CMAKE_SOURCE_DIR}/Engine)
if(CMAKE_CXX_COMPILER_ID MATCHES "Clang|GNU")
    target_compile_options(UnitSparseParticleVolume PRIVATE -O2 -ffast-math)
endif()
add_test(NAME UnitSparseParticleVolume COMMAND UnitSparseParticleVolume)

# Stable DDGI analytic-history wire values and production/diagnostic precedence.
add_executable(UnitDDGIAnalyticHistoryPolicy Graphics/TestDDGIAnalyticHistoryPolicy.cpp)
target_include_directories(UnitDDGIAnalyticHistoryPolicy PRIVATE ${CMAKE_SOURCE_DIR})
add_test(NAME UnitDDGIAnalyticHistoryPolicy COMMAND UnitDDGIAnalyticHistoryPolicy)

# Mode-7 regression owns private generated shaders. It must never consume or
# overwrite the historical Assets copy or a stale production SPV artifact.
if(ENABLE_VULKAN)
    find_program(DDGI_MEASURED_GLSLANG NAMES glslangValidator REQUIRED)
    set(DDGI_MEASURED_SHADER_DIR ${CMAKE_BINARY_DIR}/Tests/UnitTests/MeasuredVisibilityShaders)
    set(DDGI_MEASURED_LUMEN_DIR ${CMAKE_SOURCE_DIR}/Engine/Graphics/Vulkan/shaders/Lumen)
    set(DDGI_MEASURED_SAMPLER_SPV ${DDGI_MEASURED_SHADER_DIR}/DDGIMeasuredSampling.comp.spv)
    set(DDGI_RELOCATION_SPV ${DDGI_MEASURED_SHADER_DIR}/DDGIProbeRelocation.comp.spv)
    set(DDGI_MEASURED_DEPTH_SPV ${DDGI_MEASURED_SHADER_DIR}/DDGIUpdateDepth.comp.spv)
    add_custom_command(OUTPUT ${DDGI_MEASURED_SAMPLER_SPV} ${DDGI_MEASURED_DEPTH_SPV} ${DDGI_RELOCATION_SPV}
        COMMAND ${CMAKE_COMMAND} -E make_directory ${DDGI_MEASURED_SHADER_DIR}
        COMMAND ${DDGI_MEASURED_GLSLANG} -V -I${DDGI_MEASURED_LUMEN_DIR}
            ${CMAKE_SOURCE_DIR}/EngineTest/shaders/Vulkan/DDGIMeasuredSampling.comp
            -o ${DDGI_MEASURED_SAMPLER_SPV}
        COMMAND ${DDGI_MEASURED_GLSLANG} -V -I${DDGI_MEASURED_LUMEN_DIR}
            -Dddgi_update_depth=main --source-entrypoint main -e ddgi_update_depth
            ${DDGI_MEASURED_LUMEN_DIR}/DDGIUpdateDepth.comp
            -o ${DDGI_MEASURED_DEPTH_SPV}
        COMMAND ${DDGI_MEASURED_GLSLANG} -V -I${DDGI_MEASURED_LUMEN_DIR}
            ${CMAKE_SOURCE_DIR}/EngineTest/shaders/Vulkan/DDGIProbeRelocation.comp
            -o ${DDGI_RELOCATION_SPV}
        DEPENDS ${CMAKE_SOURCE_DIR}/EngineTest/shaders/Vulkan/DDGIMeasuredSampling.comp
            ${CMAKE_SOURCE_DIR}/EngineTest/shaders/Vulkan/DDGIProbeRelocation.comp
            ${DDGI_MEASURED_LUMEN_DIR}/ShaderLib/ProbeRelocation.glsl
            ${DDGI_MEASURED_LUMEN_DIR}/DDGIUpdateDepth.comp
            ${DDGI_MEASURED_LUMEN_DIR}/ShaderLib/ProbeSampleLib.glsl
        VERBATIM)
    add_custom_target(DDGIMeasuredVisibilityShaders
        DEPENDS ${DDGI_MEASURED_SAMPLER_SPV} ${DDGI_MEASURED_DEPTH_SPV} ${DDGI_RELOCATION_SPV})
    add_executable(TestVulkanDDGIMeasuredSampling RHI/Core/TestVulkanDDGIMeasuredSampling.cpp)
    target_include_directories(TestVulkanDDGIMeasuredSampling PRIVATE
        ${CMAKE_SOURCE_DIR} ${CMAKE_SOURCE_DIR}/Engine ${CMAKE_SOURCE_DIR}/Engine/Common)
    target_link_libraries(TestVulkanDDGIMeasuredSampling PRIVATE Engine)
    target_compile_definitions(TestVulkanDDGIMeasuredSampling PRIVATE ENABLE_VULKAN=1
        DDGI_RELOCATION_SPV="${DDGI_RELOCATION_SPV}"
        DDGI_MEASURED_SAMPLER_SPV="${DDGI_MEASURED_SAMPLER_SPV}"
        DDGI_MEASURED_DEPTH_SPV="${DDGI_MEASURED_DEPTH_SPV}")
    if(CMAKE_CXX_COMPILER_ID MATCHES "Clang|GNU")
        target_compile_options(TestVulkanDDGIMeasuredSampling PRIVATE -fno-fast-math)
    endif()
    set_target_properties(TestVulkanDDGIMeasuredSampling PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/Tests/UnitTests)
    add_dependencies(TestVulkanDDGIMeasuredSampling DDGIMeasuredVisibilityShaders)
    add_test(NAME TestVulkanDDGIMeasuredSampling COMMAND TestVulkanDDGIMeasuredSampling)
endif()

# Timestamp nonblocking experiment: direct production RHI and native availability oracle.
if(ENABLE_VULKAN)
    add_executable(TestVulkanPassTimestampAudit RHI/Core/TestVulkanPassTimestampAudit.cpp)
    target_include_directories(TestVulkanPassTimestampAudit PRIVATE ${CMAKE_SOURCE_DIR} ${CMAKE_SOURCE_DIR}/Engine ${CMAKE_SOURCE_DIR}/Engine/Common)
    target_link_libraries(TestVulkanPassTimestampAudit PRIVATE Engine)
    target_compile_definitions(TestVulkanPassTimestampAudit PRIVATE ENABLE_VULKAN=1)
    set_target_properties(TestVulkanPassTimestampAudit PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/Tests/UnitTests)
    add_test(NAME TestVulkanPassTimestampAudit COMMAND TestVulkanPassTimestampAudit)
    add_executable(TestVulkanTimestampNonblocking RHI/Core/TestVulkanTimestampNonblocking.cpp)
    target_include_directories(TestVulkanTimestampNonblocking PRIVATE ${CMAKE_SOURCE_DIR} ${CMAKE_SOURCE_DIR}/Engine ${CMAKE_SOURCE_DIR}/Engine/Common)
    target_link_libraries(TestVulkanTimestampNonblocking PRIVATE Engine)
    target_compile_definitions(TestVulkanTimestampNonblocking PRIVATE ENABLE_VULKAN=1)
    set_target_properties(TestVulkanTimestampNonblocking PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/Tests/UnitTests)
    add_test(NAME TestVulkanTimestampNonblocking COMMAND TestVulkanTimestampNonblocking)
endif()

# Production environment visibility GPU contract, isolated from copied Assets.
if(ENABLE_VULKAN)
    find_program(ENV_VIS_TEST_GLSLANG NAMES glslangValidator REQUIRED)
    set(ENV_VIS_TEST_DIR ${CMAKE_BINARY_DIR}/Tests/UnitTests/EnvironmentVisibilityShaders)
    set(ENV_VIS_TEST_LUMEN ${CMAKE_SOURCE_DIR}/Engine/Graphics/Vulkan/shaders/Lumen)
    set(ENV_VIS_TEST_TRACE ${ENV_VIS_TEST_DIR}/EnvironmentVisibility_trace.comp.spv)
    set(ENV_VIS_TEST_RESOLVE ${ENV_VIS_TEST_DIR}/EnvironmentVisibility_resolve.comp.spv)
    add_custom_command(OUTPUT ${ENV_VIS_TEST_TRACE} ${ENV_VIS_TEST_RESOLVE}
        COMMAND ${CMAKE_COMMAND} -E make_directory ${ENV_VIS_TEST_DIR}
        COMMAND ${ENV_VIS_TEST_GLSLANG} -V -I${ENV_VIS_TEST_LUMEN}
            ${ENV_VIS_TEST_LUMEN}/EnvironmentVisibility.comp -o ${ENV_VIS_TEST_TRACE}
        COMMAND ${ENV_VIS_TEST_GLSLANG} -V -I${ENV_VIS_TEST_LUMEN} -DENV_VIS_RESOLVE=1
            ${ENV_VIS_TEST_LUMEN}/EnvironmentVisibility.comp -o ${ENV_VIS_TEST_RESOLVE}
        DEPENDS ${ENV_VIS_TEST_LUMEN}/EnvironmentVisibility.comp ${ENV_VIS_TEST_LUMEN}/OpaqueSegment.glsl
            ${ENV_VIS_TEST_LUMEN}/GeometryFirstHit.glsl
        VERBATIM)
    add_custom_target(EnvironmentVisibilityTestShaders DEPENDS ${ENV_VIS_TEST_TRACE} ${ENV_VIS_TEST_RESOLVE})
    add_executable(TestVulkanEnvironmentVisibility RHI/Core/TestVulkanEnvironmentVisibility.cpp)
    target_include_directories(TestVulkanEnvironmentVisibility PRIVATE
        ${CMAKE_SOURCE_DIR} ${CMAKE_SOURCE_DIR}/Engine ${CMAKE_SOURCE_DIR}/Engine/Common)
    target_link_libraries(TestVulkanEnvironmentVisibility PRIVATE Engine)
    target_compile_definitions(TestVulkanEnvironmentVisibility PRIVATE ENABLE_VULKAN=1
        ENV_VIS_TEST_TRACE_SPV="${ENV_VIS_TEST_TRACE}"
        ENV_VIS_TEST_RESOLVE_SPV="${ENV_VIS_TEST_RESOLVE}")
    if(CMAKE_CXX_COMPILER_ID MATCHES "Clang|GNU")
        target_compile_options(TestVulkanEnvironmentVisibility PRIVATE -fno-fast-math)
    endif()
    set_target_properties(TestVulkanEnvironmentVisibility PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/Tests/UnitTests)
    add_dependencies(TestVulkanEnvironmentVisibility EnvironmentVisibilityTestShaders)
    add_test(NAME TestVulkanEnvironmentVisibility COMMAND TestVulkanEnvironmentVisibility)
endif()

if(ENABLE_VULKAN)
    add_executable(TestVulkanTangentFrame RHI/Core/TestVulkanTangentFrame.cpp)
    target_include_directories(TestVulkanTangentFrame PRIVATE
        ${CMAKE_SOURCE_DIR} ${CMAKE_SOURCE_DIR}/Engine ${CMAKE_SOURCE_DIR}/Engine/Common)
    target_link_libraries(TestVulkanTangentFrame PRIVATE Engine)
    target_compile_definitions(TestVulkanTangentFrame PRIVATE ENABLE_VULKAN=1)
    if(CMAKE_CXX_COMPILER_ID MATCHES "Clang|GNU")
        target_compile_options(TestVulkanTangentFrame PRIVATE -fno-fast-math)
    endif()
    set_target_properties(TestVulkanTangentFrame PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/Tests/UnitTests)
    set(TANGENT_FRAME_SHADER_DIR ${CMAKE_SOURCE_DIR}/Engine/Graphics/Vulkan/shaders/Nanite)
    add_test(NAME TestVulkanTangentFrameCanonical COMMAND TestVulkanTangentFrame
        --vs ${TANGENT_FRAME_SHADER_DIR}/GPUDrivenDrawTangentFrame.spv
        --fs ${TANGENT_FRAME_SHADER_DIR}/GPUDrivenDrawTangentFrame.spv
        --variant tangent-z-hand-clamp)
    add_test(NAME TestVulkanTangentFrameAlbedoMips COMMAND TestVulkanTangentFrame
        --vs ${TANGENT_FRAME_SHADER_DIR}/GPUDrivenDrawTangentFrame.spv
        --fs ${TANGENT_FRAME_SHADER_DIR}/GPUDrivenDrawTangentFrameAlbedoMips.frag.spv
        --variant tangent-z-hand-clamp)
    set_tests_properties(TestVulkanTangentFrameCanonical TestVulkanTangentFrameAlbedoMips
        PROPERTIES PASS_REGULAR_EXPRESSION "PASS=11 XFAIL=0"
        FAIL_REGULAR_EXPRESSION "VUID-;TANGENT_FRAME\\] ERROR;Vulkan validation\\] ERROR")
endif()

# Isolated actual-production irradiance cold-start old/new GPU contract.
if(ENABLE_VULKAN)
    find_program(DDGI_HISTORY_GLSLANG NAMES glslangValidator REQUIRED)
    set(DDGI_HISTORY_DIR ${CMAKE_BINARY_DIR}/Tests/UnitTests/IrradianceHistoryShaders)
    set(DDGI_HISTORY_LUMEN ${CMAKE_SOURCE_DIR}/Engine/Graphics/Vulkan/shaders/Lumen)
    set(DDGI_HISTORY_NEW_SPV ${DDGI_HISTORY_DIR}/DDGIUpdateIrradiance_new.comp.spv)
    set(DDGI_HISTORY_OLD_SPV ${DDGI_HISTORY_DIR}/DDGIUpdateIrradiance_before.comp.spv)
    add_custom_command(OUTPUT ${DDGI_HISTORY_NEW_SPV} ${DDGI_HISTORY_OLD_SPV}
        COMMAND ${CMAKE_COMMAND} -E make_directory ${DDGI_HISTORY_DIR}
        COMMAND ${CMAKE_COMMAND} -DCOMPILER=${DDGI_HISTORY_GLSLANG}
            -DINCLUDE_DIR=${DDGI_HISTORY_LUMEN} -DSOURCE=${DDGI_HISTORY_LUMEN}/DDGIUpdateIrradiance.comp
            -DOUTPUT=${DDGI_HISTORY_NEW_SPV} -P ${CMAKE_SOURCE_DIR}/EngineTest/shaders/Vulkan/CompileDDGIIrradianceHistory.cmake
        COMMAND ${CMAKE_COMMAND} -DCOMPILER=${DDGI_HISTORY_GLSLANG}
            -DINCLUDE_DIR=${DDGI_HISTORY_LUMEN} -DSOURCE=${CMAKE_SOURCE_DIR}/EngineTest/shaders/Vulkan/DDGIIrradianceHistoryBefore.comp
            -DOUTPUT=${DDGI_HISTORY_OLD_SPV} -P ${CMAKE_SOURCE_DIR}/EngineTest/shaders/Vulkan/CompileDDGIIrradianceHistory.cmake
        DEPENDS ${DDGI_HISTORY_LUMEN}/DDGIUpdateIrradiance.comp
            ${CMAKE_SOURCE_DIR}/EngineTest/shaders/Vulkan/DDGIIrradianceHistoryBefore.comp
            ${CMAKE_SOURCE_DIR}/EngineTest/shaders/Vulkan/CompileDDGIIrradianceHistory.cmake
            ${DDGI_HISTORY_LUMEN}/ShaderLib/ProbeSampleLib.glsl VERBATIM)
    add_custom_target(DDGIIrradianceHistoryShaders DEPENDS ${DDGI_HISTORY_NEW_SPV} ${DDGI_HISTORY_OLD_SPV})
    add_executable(TestVulkanDDGIIrradianceHistory RHI/Core/TestVulkanDDGIIrradianceHistory.cpp)
    target_include_directories(TestVulkanDDGIIrradianceHistory PRIVATE
        ${CMAKE_SOURCE_DIR} ${CMAKE_SOURCE_DIR}/Engine ${CMAKE_SOURCE_DIR}/Engine/Common)
    target_link_libraries(TestVulkanDDGIIrradianceHistory PRIVATE Engine)
    target_compile_definitions(TestVulkanDDGIIrradianceHistory PRIVATE ENABLE_VULKAN=1
        DDGI_HISTORY_NEW_SPV="${DDGI_HISTORY_NEW_SPV}" DDGI_HISTORY_OLD_SPV="${DDGI_HISTORY_OLD_SPV}"
        DDGI_FAR_DEPTH_SPV="${DDGI_MEASURED_DEPTH_SPV}")
    if(CMAKE_CXX_COMPILER_ID MATCHES "Clang|GNU")
        target_compile_options(TestVulkanDDGIIrradianceHistory PRIVATE -fno-fast-math)
    endif()
    set_target_properties(TestVulkanDDGIIrradianceHistory PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/Tests/UnitTests)
    add_dependencies(TestVulkanDDGIIrradianceHistory DDGIIrradianceHistoryShaders DDGIMeasuredVisibilityShaders)
    add_test(NAME TestVulkanDDGIIrradianceHistory COMMAND TestVulkanDDGIIrradianceHistory)
endif()

# Actual production gather: baseline vs geometry-required mode-7 consumer.
# Private outputs never overwrite production SPV or historical test Assets.
if(ENABLE_VULKAN)
    find_program(GG_CONNECTION_GLSLANG NAMES glslangValidator REQUIRED)
    set(GG_CONNECTION_LUMEN ${CMAKE_SOURCE_DIR}/Engine/Graphics/Vulkan/shaders/Lumen)
    set(GG_CONNECTION_DIR ${CMAKE_BINARY_DIR}/Tests/UnitTests/GatherConnectionShaders)
    set(GG_CONNECTION_BASE_SPV ${GG_CONNECTION_DIR}/gather-base.comp.spv)
    set(GG_CONNECTION_GEOMETRY_SPV ${GG_CONNECTION_DIR}/gather-geometry.comp.spv)
    file(GLOB GG_CONNECTION_HEADERS CONFIGURE_DEPENDS
        ${GG_CONNECTION_LUMEN}/*.glsl ${GG_CONNECTION_LUMEN}/ShaderLib/*.glsl)
    add_custom_command(OUTPUT ${GG_CONNECTION_BASE_SPV} ${GG_CONNECTION_GEOMETRY_SPV}
        COMMAND ${CMAKE_COMMAND} -E make_directory ${GG_CONNECTION_DIR}
        COMMAND ${GG_CONNECTION_GLSLANG} -V -I${GG_CONNECTION_LUMEN}
            -Dddgi_gi_gather=main --source-entrypoint main -e ddgi_gi_gather
            ${GG_CONNECTION_LUMEN}/DDGIGIGather.comp -o ${GG_CONNECTION_BASE_SPV}
        COMMAND ${GG_CONNECTION_GLSLANG} -V -I${GG_CONNECTION_LUMEN}
            -DDDGI_GEOMETRY_CONNECTIONS=1 -Dddgi_gi_gather=main --source-entrypoint main -e ddgi_gi_gather
            ${GG_CONNECTION_LUMEN}/DDGIGIGather.comp -o ${GG_CONNECTION_GEOMETRY_SPV}
        DEPENDS ${GG_CONNECTION_LUMEN}/DDGIGIGather.comp ${GG_CONNECTION_HEADERS} VERBATIM)
    add_custom_target(GatherConnectionTestShaders DEPENDS ${GG_CONNECTION_BASE_SPV} ${GG_CONNECTION_GEOMETRY_SPV})
    add_executable(TestVulkanDDGIGatherConnections RHI/Core/TestVulkanDDGIGatherConnections.cpp)
    target_include_directories(TestVulkanDDGIGatherConnections PRIVATE
        ${CMAKE_SOURCE_DIR} ${CMAKE_SOURCE_DIR}/Engine ${CMAKE_SOURCE_DIR}/Engine/Common)
    target_link_libraries(TestVulkanDDGIGatherConnections PRIVATE Engine)
    target_compile_definitions(TestVulkanDDGIGatherConnections PRIVATE ENABLE_VULKAN=1
        GG_CONNECTION_BASE_SPV="${GG_CONNECTION_BASE_SPV}"
        GG_CONNECTION_GEOMETRY_SPV="${GG_CONNECTION_GEOMETRY_SPV}")
    if(CMAKE_CXX_COMPILER_ID MATCHES "Clang|GNU")
        target_compile_options(TestVulkanDDGIGatherConnections PRIVATE -fno-fast-math)
    endif()
    set_target_properties(TestVulkanDDGIGatherConnections PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/Tests/UnitTests)
    add_dependencies(TestVulkanDDGIGatherConnections GatherConnectionTestShaders)
    add_test(NAME TestVulkanDDGIGatherConnections COMMAND TestVulkanDDGIGatherConnections)
    # Exercise the actual production geometry-replace gather, privately built.
    set(GG_REPLACE_SPV ${GG_CONNECTION_DIR}/gather-replace.comp.spv)
    add_custom_command(OUTPUT ${GG_REPLACE_SPV}
        COMMAND ${CMAKE_COMMAND} -E make_directory ${GG_CONNECTION_DIR}
        COMMAND ${GG_CONNECTION_GLSLANG} -V -I${GG_CONNECTION_LUMEN}
            -DDDGI_GEOMETRY_CONNECTIONS=1 -DDDGI_GEOMETRY_REPLACE=1
            -Dddgi_gi_gather=main --source-entrypoint main -e ddgi_gi_gather
            ${GG_CONNECTION_LUMEN}/DDGIGIGather.comp -o ${GG_REPLACE_SPV}
        DEPENDS ${GG_CONNECTION_LUMEN}/DDGIGIGather.comp ${GG_CONNECTION_HEADERS} VERBATIM)
    add_custom_target(GatherGeometryReplaceTestShaders DEPENDS ${GG_REPLACE_SPV})
    add_executable(TestVulkanDDGIGatherGeometryReplace RHI/Core/TestVulkanDDGIGatherGeometryReplace.cpp)
    target_include_directories(TestVulkanDDGIGatherGeometryReplace PRIVATE
        ${CMAKE_SOURCE_DIR} ${CMAKE_SOURCE_DIR}/Engine ${CMAKE_SOURCE_DIR}/Engine/Common)
    target_link_libraries(TestVulkanDDGIGatherGeometryReplace PRIVATE Engine)
    target_compile_definitions(TestVulkanDDGIGatherGeometryReplace PRIVATE ENABLE_VULKAN=1
        GG_CONNECTION_BASE_SPV="${GG_CONNECTION_GEOMETRY_SPV}"
        GG_CONNECTION_GEOMETRY_SPV="${GG_REPLACE_SPV}")
    if(CMAKE_CXX_COMPILER_ID MATCHES "Clang|GNU")
        target_compile_options(TestVulkanDDGIGatherGeometryReplace PRIVATE -fno-fast-math)
    endif()
    set_target_properties(TestVulkanDDGIGatherGeometryReplace PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/Tests/UnitTests)
    add_dependencies(TestVulkanDDGIGatherGeometryReplace GatherConnectionTestShaders GatherGeometryReplaceTestShaders)
    add_test(NAME TestVulkanDDGIGatherGeometryReplace COMMAND TestVulkanDDGIGatherGeometryReplace)
    # Compare closest replacement against any-hit on the same actual GPU inputs.
    set(GG_ANYHIT_SPV ${GG_CONNECTION_DIR}/gather-anyhit.comp.spv)
    add_custom_command(OUTPUT ${GG_ANYHIT_SPV}
        COMMAND ${CMAKE_COMMAND} -E make_directory ${GG_CONNECTION_DIR}
        COMMAND ${GG_CONNECTION_GLSLANG} -V -I${GG_CONNECTION_LUMEN}
            -DDDGI_GEOMETRY_CONNECTIONS=1 -DDDGI_GEOMETRY_REPLACE=1 -DDDGI_GEOMETRY_ANY_HIT=1
            -Dddgi_gi_gather=main --source-entrypoint main -e ddgi_gi_gather
            ${GG_CONNECTION_LUMEN}/DDGIGIGather.comp -o ${GG_ANYHIT_SPV}
        DEPENDS ${GG_CONNECTION_LUMEN}/DDGIGIGather.comp ${GG_CONNECTION_HEADERS} VERBATIM)
    add_custom_target(GatherGeometryAnyHitTestShaders DEPENDS ${GG_ANYHIT_SPV})
    add_executable(TestVulkanDDGIGatherGeometryAnyHit RHI/Core/TestVulkanDDGIGatherGeometryReplace.cpp)
    target_include_directories(TestVulkanDDGIGatherGeometryAnyHit PRIVATE
        ${CMAKE_SOURCE_DIR} ${CMAKE_SOURCE_DIR}/Engine ${CMAKE_SOURCE_DIR}/Engine/Common)
    target_link_libraries(TestVulkanDDGIGatherGeometryAnyHit PRIVATE Engine)
    target_compile_definitions(TestVulkanDDGIGatherGeometryAnyHit PRIVATE ENABLE_VULKAN=1
        GG_CONNECTION_EQUIVALENCE=1 GG_CONNECTION_BASE_SPV="${GG_REPLACE_SPV}"
        GG_CONNECTION_GEOMETRY_SPV="${GG_ANYHIT_SPV}")
    if(CMAKE_CXX_COMPILER_ID MATCHES "Clang|GNU")
        target_compile_options(TestVulkanDDGIGatherGeometryAnyHit PRIVATE -fno-fast-math)
    endif()
    set_target_properties(TestVulkanDDGIGatherGeometryAnyHit PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/Tests/UnitTests)
    add_dependencies(TestVulkanDDGIGatherGeometryAnyHit GatherGeometryReplaceTestShaders GatherGeometryAnyHitTestShaders)
    add_test(NAME TestVulkanDDGIGatherGeometryAnyHit COMMAND TestVulkanDDGIGatherGeometryAnyHit)
    add_executable(TestVulkanDDGIGatherGeometryUpper RHI/Core/TestVulkanDDGIGatherGeometryReplace.cpp)
    target_include_directories(TestVulkanDDGIGatherGeometryUpper PRIVATE
        ${CMAKE_SOURCE_DIR} ${CMAKE_SOURCE_DIR}/Engine ${CMAKE_SOURCE_DIR}/Engine/Common)
    target_link_libraries(TestVulkanDDGIGatherGeometryUpper PRIVATE Engine)
    target_compile_definitions(TestVulkanDDGIGatherGeometryUpper PRIVATE ENABLE_VULKAN=1
        GG_CONNECTION_EQUIVALENCE=1 GG_CONNECTION_UPPER_TEST=1
        GG_CONNECTION_BASE_SPV="${GG_ANYHIT_SPV}" GG_CONNECTION_GEOMETRY_SPV="${GG_ANYHIT_SPV}")
    if(CMAKE_CXX_COMPILER_ID MATCHES "Clang|GNU")
        target_compile_options(TestVulkanDDGIGatherGeometryUpper PRIVATE -fno-fast-math)
    endif()
    set_target_properties(TestVulkanDDGIGatherGeometryUpper PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/Tests/UnitTests)
    add_dependencies(TestVulkanDDGIGatherGeometryUpper GatherGeometryAnyHitTestShaders)
    add_test(NAME TestVulkanDDGIGatherGeometryUpper COMMAND TestVulkanDDGIGatherGeometryUpper)
    # Query-kernel equivalence uses exactly the same scene and buffers in both dispatches.
    set(GG_QUERY_KERNEL_SPV ${GG_CONNECTION_DIR}/gather-query-kernel.comp.spv)
    add_custom_command(OUTPUT ${GG_QUERY_KERNEL_SPV}
        COMMAND ${CMAKE_COMMAND} -E make_directory ${GG_CONNECTION_DIR}
        COMMAND ${GG_CONNECTION_GLSLANG} -V -I${GG_CONNECTION_LUMEN}
            -DDDGI_GEOMETRY_CONNECTIONS=1 -DDDGI_GEOMETRY_REPLACE=1 -DDDGI_GEOMETRY_ANY_HIT=1 -DDDGI_GEOMETRY_QUERY_KERNEL=1
            -Dddgi_gi_gather=main --source-entrypoint main -e ddgi_gi_gather
            ${GG_CONNECTION_LUMEN}/DDGIGIGather.comp -o ${GG_QUERY_KERNEL_SPV}
        DEPENDS ${GG_CONNECTION_LUMEN}/DDGIGIGather.comp ${GG_CONNECTION_HEADERS} VERBATIM)
    add_custom_target(GatherQueryKernelTestShaders DEPENDS ${GG_QUERY_KERNEL_SPV})
    foreach(query_target IN ITEMS TestVulkanDDGIGatherGeometryQueryKernel TestVulkanDDGIGatherGeometryQueryKernelUpper)
        add_executable(${query_target} RHI/Core/TestVulkanDDGIGatherGeometryReplace.cpp)
        target_include_directories(${query_target} PRIVATE ${CMAKE_SOURCE_DIR} ${CMAKE_SOURCE_DIR}/Engine ${CMAKE_SOURCE_DIR}/Engine/Common)
        target_link_libraries(${query_target} PRIVATE Engine)
        target_compile_definitions(${query_target} PRIVATE ENABLE_VULKAN=1 GG_CONNECTION_EQUIVALENCE=1 GG_CONNECTION_QUERY_KERNEL_TEST=1
            GG_CONNECTION_BASE_SPV="${GG_ANYHIT_SPV}" GG_CONNECTION_GEOMETRY_SPV="${GG_QUERY_KERNEL_SPV}")
        if(query_target STREQUAL "TestVulkanDDGIGatherGeometryQueryKernelUpper")
            target_compile_definitions(${query_target} PRIVATE GG_CONNECTION_UPPER_TEST=1)
        endif()
        if(CMAKE_CXX_COMPILER_ID MATCHES "Clang|GNU")
            target_compile_options(${query_target} PRIVATE -fno-fast-math)
        endif()
        set_target_properties(${query_target} PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/Tests/UnitTests)
        add_dependencies(${query_target} GatherGeometryAnyHitTestShaders GatherQueryKernelTestShaders)
        add_test(NAME ${query_target} COMMAND ${query_target})
    endforeach()
    # Generate test modules in this build tree. The runtime modules under
    # GG_CONNECTION_LUMEN are tracked inputs and may be open during a build.
    find_package(Python3 COMPONENTS Interpreter REQUIRED)
    set(GG_INSTANCE_LUMEN ${GG_CONNECTION_DIR}/Engine/Graphics/Vulkan/shaders/Lumen)
    set(GG_INSTANCE_CACHE_SPV ${GG_INSTANCE_LUMEN}/DDGIGIGather_instance_cache.comp.spv)
    set(GG_INSTANCE_PRODUCER_SPV ${GG_INSTANCE_LUMEN}/DDGIInstanceNormalProduce.comp.spv)
    set(GG_INSTANCE_VERIFY_SPV ${GG_INSTANCE_LUMEN}/DDGIInstanceNormalVerify.comp.spv)
    set(GG_INSTANCE_SPVS ${GG_INSTANCE_CACHE_SPV} ${GG_INSTANCE_PRODUCER_SPV} ${GG_INSTANCE_VERIFY_SPV})
    add_custom_command(OUTPUT ${GG_INSTANCE_SPVS}
        COMMAND ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/scripts/build_ddgi_instance_cache_spv.py
            --output-dir ${GG_INSTANCE_LUMEN}
        DEPENDS ${CMAKE_SOURCE_DIR}/scripts/build_ddgi_instance_cache_spv.py
            ${GG_CONNECTION_LUMEN}/DDGIInstanceNormalProduce.comp ${GG_CONNECTION_LUMEN}/DDGIInstanceNormalVerify.comp
            ${GG_CONNECTION_LUMEN}/DDGIGIGather.comp ${GG_CONNECTION_HEADERS} VERBATIM)
    add_custom_target(GatherInstanceCacheTestShaders DEPENDS ${GG_INSTANCE_SPVS})
    add_executable(TestVulkanDDGIInstanceNormalCache RHI/Core/TestVulkanDDGIGatherGeometryReplace.cpp)
    target_include_directories(TestVulkanDDGIInstanceNormalCache PRIVATE ${CMAKE_SOURCE_DIR} ${CMAKE_SOURCE_DIR}/Engine ${CMAKE_SOURCE_DIR}/Engine/Common)
    target_link_libraries(TestVulkanDDGIInstanceNormalCache PRIVATE Engine)
    target_compile_definitions(TestVulkanDDGIInstanceNormalCache PRIVATE ENABLE_VULKAN=1 GG_CONNECTION_EQUIVALENCE=1 GG_CONNECTION_QUERY_KERNEL_TEST=1 GG_INSTANCE_CACHE_TEST=1
        GG_CONNECTION_BASE_SPV="${GG_QUERY_KERNEL_SPV}" GG_CONNECTION_GEOMETRY_SPV="${GG_INSTANCE_CACHE_SPV}"
        GG_INSTANCE_PRODUCER_SPV="${GG_INSTANCE_PRODUCER_SPV}" GG_INSTANCE_VERIFY_SPV="${GG_INSTANCE_VERIFY_SPV}")
    if(CMAKE_CXX_COMPILER_ID MATCHES "Clang|GNU")
        target_compile_options(TestVulkanDDGIInstanceNormalCache PRIVATE -fno-fast-math)
    endif()
    set_target_properties(TestVulkanDDGIInstanceNormalCache PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/Tests/UnitTests)
    add_dependencies(TestVulkanDDGIInstanceNormalCache GatherQueryKernelTestShaders GatherInstanceCacheTestShaders)
    add_test(NAME TestVulkanDDGIInstanceNormalCache COMMAND TestVulkanDDGIInstanceNormalCache)
    # The host cache also loads these modules through ShaderRegistry.
    set_tests_properties(TestVulkanDDGIInstanceNormalCache PROPERTIES
        ENVIRONMENT "PRIMAL_SHADER_ROOT=${GG_CONNECTION_DIR}")
    set(GG_BOUNDS_FIRST_SPV ${GG_CONNECTION_DIR}/gather-bounds-first.comp.spv)
    add_custom_command(OUTPUT ${GG_BOUNDS_FIRST_SPV}
        COMMAND ${CMAKE_COMMAND} -E make_directory ${GG_CONNECTION_DIR}
        COMMAND ${GG_CONNECTION_GLSLANG} -V -I${GG_CONNECTION_LUMEN}
            -DDDGI_GEOMETRY_CONNECTIONS=1 -DDDGI_GEOMETRY_REPLACE=1 -DDDGI_GEOMETRY_ANY_HIT=1 -DDDGI_GEOMETRY_QUERY_KERNEL=1 -DDDGI_GEOMETRY_BOUNDS_FIRST=1
            -Dddgi_gi_gather=main --source-entrypoint main -e ddgi_gi_gather
            ${GG_CONNECTION_LUMEN}/DDGIGIGather.comp -o ${GG_BOUNDS_FIRST_SPV}
        DEPENDS ${GG_CONNECTION_LUMEN}/DDGIGIGather.comp ${GG_CONNECTION_HEADERS} VERBATIM)
    add_custom_target(GatherBoundsFirstTestShaders DEPENDS ${GG_BOUNDS_FIRST_SPV})
    add_executable(TestVulkanDDGIGatherBoundsFirst RHI/Core/TestVulkanDDGIGatherGeometryReplace.cpp)
    target_include_directories(TestVulkanDDGIGatherBoundsFirst PRIVATE ${CMAKE_SOURCE_DIR} ${CMAKE_SOURCE_DIR}/Engine ${CMAKE_SOURCE_DIR}/Engine/Common)
    target_link_libraries(TestVulkanDDGIGatherBoundsFirst PRIVATE Engine)
    target_compile_definitions(TestVulkanDDGIGatherBoundsFirst PRIVATE ENABLE_VULKAN=1 GG_CONNECTION_EQUIVALENCE=1 GG_CONNECTION_QUERY_KERNEL_TEST=1 GG_BOUNDS_FIRST_TEST=1
        GG_CONNECTION_BASE_SPV="${GG_QUERY_KERNEL_SPV}" GG_CONNECTION_GEOMETRY_SPV="${GG_BOUNDS_FIRST_SPV}")
    if(CMAKE_CXX_COMPILER_ID MATCHES "Clang|GNU")
        target_compile_options(TestVulkanDDGIGatherBoundsFirst PRIVATE -fno-fast-math)
    endif()
    set_target_properties(TestVulkanDDGIGatherBoundsFirst PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/Tests/UnitTests)
    add_dependencies(TestVulkanDDGIGatherBoundsFirst GatherQueryKernelTestShaders GatherBoundsFirstTestShaders)
    add_test(NAME TestVulkanDDGIGatherBoundsFirst COMMAND TestVulkanDDGIGatherBoundsFirst)
    add_executable(TestComputeWorkgroupExperiment RHI/Core/TestComputeWorkgroupExperiment.cpp)
    target_include_directories(TestComputeWorkgroupExperiment PRIVATE ${CMAKE_SOURCE_DIR}/Engine)
    set_target_properties(TestComputeWorkgroupExperiment PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/Tests/UnitTests)
    add_test(NAME TestComputeWorkgroupExperiment COMMAND TestComputeWorkgroupExperiment)
    foreach(wg_size IN ITEMS 64 32)
        set(wg_target TestVulkanDDGIGatherCacheless${wg_size})
        if(wg_size EQUAL 32)
            set(wg_local_y 4)
        else()
            set(wg_local_y 8)
        endif()
        add_executable(${wg_target} RHI/Core/TestVulkanDDGIGatherGeometryReplace.cpp)
        target_include_directories(${wg_target} PRIVATE ${CMAKE_SOURCE_DIR} ${CMAKE_SOURCE_DIR}/Engine ${CMAKE_SOURCE_DIR}/Engine/Common)
        target_link_libraries(${wg_target} PRIVATE Engine)
        target_compile_definitions(${wg_target} PRIVATE ENABLE_VULKAN=1 GG_CONNECTION_EQUIVALENCE=1 GG_CONNECTION_QUERY_KERNEL_TEST=1 GG_CACHELESS_TEST=1 GG_CACHELESS_LOCAL_Y=${wg_local_y}
            GG_CONNECTION_BASE_SPV="${GG_QUERY_KERNEL_SPV}" GG_CONNECTION_GEOMETRY_SPV="${GG_CONNECTION_LUMEN}/DDGIGIGather_geometry_cacheless${wg_size}.comp.spv")
        if(CMAKE_CXX_COMPILER_ID MATCHES "Clang|GNU")
            target_compile_options(${wg_target} PRIVATE -fno-fast-math)
        endif()
        set_target_properties(${wg_target} PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/Tests/UnitTests)
        add_dependencies(${wg_target} GatherQueryKernelTestShaders)
        add_test(NAME ${wg_target} COMMAND ${wg_target})
    endforeach()
    add_executable(TestVulkanEnvironmentVisibilityWG32 RHI/Core/TestVulkanEnvironmentVisibility.cpp)
    target_include_directories(TestVulkanEnvironmentVisibilityWG32 PRIVATE ${CMAKE_SOURCE_DIR} ${CMAKE_SOURCE_DIR}/Engine ${CMAKE_SOURCE_DIR}/Engine/Common)
    target_link_libraries(TestVulkanEnvironmentVisibilityWG32 PRIVATE Engine)
    target_compile_definitions(TestVulkanEnvironmentVisibilityWG32 PRIVATE ENABLE_VULKAN=1 ENV_VIS_WG32_TEST=1
        ENV_VIS_TEST_TRACE_SPV="${ENV_VIS_TEST_TRACE}" ENV_VIS_TEST_RESOLVE_SPV="${ENV_VIS_TEST_RESOLVE}"
        ENV_VIS_WG32_SPV="${GG_CONNECTION_LUMEN}/EnvironmentVisibility_trace_wg32.comp.spv")
    if(CMAKE_CXX_COMPILER_ID MATCHES "Clang|GNU")
        target_compile_options(TestVulkanEnvironmentVisibilityWG32 PRIVATE -fno-fast-math)
    endif()
    set_target_properties(TestVulkanEnvironmentVisibilityWG32 PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/Tests/UnitTests)
    add_dependencies(TestVulkanEnvironmentVisibilityWG32 EnvironmentVisibilityTestShaders)
    add_test(NAME TestVulkanEnvironmentVisibilityWG32 COMMAND TestVulkanEnvironmentVisibilityWG32)
    add_executable(TestVulkanDDGIGatherEqualBox RHI/Core/TestVulkanDDGIGatherGeometryReplace.cpp)
    target_include_directories(TestVulkanDDGIGatherEqualBox PRIVATE ${CMAKE_SOURCE_DIR} ${CMAKE_SOURCE_DIR}/Engine ${CMAKE_SOURCE_DIR}/Engine/Common)
    target_link_libraries(TestVulkanDDGIGatherEqualBox PRIVATE Engine)
    target_compile_definitions(TestVulkanDDGIGatherEqualBox PRIVATE ENABLE_VULKAN=1 GG_CONNECTION_EQUIVALENCE=1 GG_CONNECTION_QUERY_KERNEL_TEST=1 GG_EQUAL_BOX_TEST=1
        GG_CONNECTION_BASE_SPV="${GG_QUERY_KERNEL_SPV}" GG_CONNECTION_GEOMETRY_SPV="${GG_CONNECTION_LUMEN}/DDGIGIGather_geometry_equal_box.comp.spv")
    if(CMAKE_CXX_COMPILER_ID MATCHES "Clang|GNU")
        target_compile_options(TestVulkanDDGIGatherEqualBox PRIVATE -fno-fast-math)
    endif()
    set_target_properties(TestVulkanDDGIGatherEqualBox PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/Tests/UnitTests)
    add_dependencies(TestVulkanDDGIGatherEqualBox GatherQueryKernelTestShaders)
    add_test(NAME TestVulkanDDGIGatherEqualBox COMMAND TestVulkanDDGIGatherEqualBox)
    set(DDGI_EQUAL_REPLAY_SRC ${CMAKE_SOURCE_DIR}/EngineTest/shaders/Vulkan/DDGIEqualBoxReplay.comp)
    set(DDGI_EQUAL_REPLAY_REF ${GG_CONNECTION_DIR}/equal-box-replay-reference.spv)
    set(DDGI_EQUAL_REPLAY_CAND ${GG_CONNECTION_DIR}/equal-box-replay-candidate.spv)
    add_custom_command(OUTPUT ${DDGI_EQUAL_REPLAY_REF} ${DDGI_EQUAL_REPLAY_CAND}
        COMMAND ${CMAKE_COMMAND} -E make_directory ${GG_CONNECTION_DIR}
        COMMAND ${GG_CONNECTION_GLSLANG} -V -I${GG_CONNECTION_LUMEN} ${DDGI_EQUAL_REPLAY_SRC} -o ${DDGI_EQUAL_REPLAY_REF}
        COMMAND ${GG_CONNECTION_GLSLANG} -V -I${GG_CONNECTION_LUMEN} -DDDGI_GEOMETRY_EQUAL_BOX=1 ${DDGI_EQUAL_REPLAY_SRC} -o ${DDGI_EQUAL_REPLAY_CAND}
        DEPENDS ${DDGI_EQUAL_REPLAY_SRC} ${GG_CONNECTION_LUMEN}/GeometryFirstHit.glsl VERBATIM)
    add_custom_target(DDGIEqualBoxReplayShaders DEPENDS ${DDGI_EQUAL_REPLAY_REF} ${DDGI_EQUAL_REPLAY_CAND})
    add_executable(TestVulkanDDGIEqualBoxReplay RHI/Core/TestVulkanDDGIEqualBoxReplay.cpp)
    target_include_directories(TestVulkanDDGIEqualBoxReplay PRIVATE ${CMAKE_SOURCE_DIR} ${CMAKE_SOURCE_DIR}/Engine ${CMAKE_SOURCE_DIR}/Engine/Common)
    target_link_libraries(TestVulkanDDGIEqualBoxReplay PRIVATE Engine)
    target_compile_definitions(TestVulkanDDGIEqualBoxReplay PRIVATE ENABLE_VULKAN=1
        REPLAY_REFERENCE_SPV="${DDGI_EQUAL_REPLAY_REF}" REPLAY_CANDIDATE_SPV="${DDGI_EQUAL_REPLAY_CAND}")
    if(CMAKE_CXX_COMPILER_ID MATCHES "Clang|GNU")
        target_compile_options(TestVulkanDDGIEqualBoxReplay PRIVATE -fno-fast-math)
    endif()
    set_target_properties(TestVulkanDDGIEqualBoxReplay PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/Tests/UnitTests)
    # Explicit fixture: requires the local archived 9344-record capture and PBVH.
    add_dependencies(TestVulkanDDGIEqualBoxReplay DDGIEqualBoxReplayShaders)
    add_executable(TestVulkanDDGIGatherInstancePayload RHI/Core/TestVulkanDDGIGatherGeometryReplace.cpp)
    target_include_directories(TestVulkanDDGIGatherInstancePayload PRIVATE ${CMAKE_SOURCE_DIR} ${CMAKE_SOURCE_DIR}/Engine ${CMAKE_SOURCE_DIR}/Engine/Common)
    target_link_libraries(TestVulkanDDGIGatherInstancePayload PRIVATE Engine)
    target_compile_definitions(TestVulkanDDGIGatherInstancePayload PRIVATE ENABLE_VULKAN=1 GG_CONNECTION_EQUIVALENCE=1 GG_CONNECTION_QUERY_KERNEL_TEST=1 GG_INSTANCE_PAYLOAD_TEST=1
        GG_CONNECTION_BASE_SPV="${GG_QUERY_KERNEL_SPV}" GG_CONNECTION_GEOMETRY_SPV="${GG_CONNECTION_LUMEN}/DDGIGIGather_geometry_instance_payload.comp.spv")
    if(CMAKE_CXX_COMPILER_ID MATCHES "Clang|GNU")
        target_compile_options(TestVulkanDDGIGatherInstancePayload PRIVATE -fno-fast-math)
    endif()
    set_target_properties(TestVulkanDDGIGatherInstancePayload PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/Tests/UnitTests)
    add_dependencies(TestVulkanDDGIGatherInstancePayload GatherQueryKernelTestShaders)
    add_test(NAME TestVulkanDDGIGatherInstancePayload COMMAND TestVulkanDDGIGatherInstancePayload)
    set(DDGI_PAYLOAD_REPLAY_SRC ${CMAKE_SOURCE_DIR}/EngineTest/shaders/Vulkan/DDGIInstancePayloadReplay.comp)
    set(DDGI_PAYLOAD_REPLAY_REF ${GG_CONNECTION_DIR}/instance-payload-replay-reference.spv)
    set(DDGI_PAYLOAD_REPLAY_CAND ${GG_CONNECTION_DIR}/instance-payload-replay-candidate.spv)
    add_custom_command(OUTPUT ${DDGI_PAYLOAD_REPLAY_REF} ${DDGI_PAYLOAD_REPLAY_CAND}
        COMMAND ${CMAKE_COMMAND} -E make_directory ${GG_CONNECTION_DIR}
        COMMAND ${GG_CONNECTION_GLSLANG} -V -I${GG_CONNECTION_LUMEN} ${DDGI_PAYLOAD_REPLAY_SRC} -o ${DDGI_PAYLOAD_REPLAY_REF}
        COMMAND ${GG_CONNECTION_GLSLANG} -V -I${GG_CONNECTION_LUMEN} -DDDGI_INSTANCE_PAYLOAD_CACHE=1 ${DDGI_PAYLOAD_REPLAY_SRC} -o ${DDGI_PAYLOAD_REPLAY_CAND}
        DEPENDS ${DDGI_PAYLOAD_REPLAY_SRC} ${GG_CONNECTION_LUMEN}/GeometryFirstHit.glsl VERBATIM)
    add_custom_target(DDGIInstancePayloadReplayShaders DEPENDS ${DDGI_PAYLOAD_REPLAY_REF} ${DDGI_PAYLOAD_REPLAY_CAND})
    add_executable(TestVulkanDDGIInstancePayloadReplay RHI/Core/TestVulkanDDGIInstancePayloadReplay.cpp)
    target_include_directories(TestVulkanDDGIInstancePayloadReplay PRIVATE ${CMAKE_SOURCE_DIR} ${CMAKE_SOURCE_DIR}/Engine ${CMAKE_SOURCE_DIR}/Engine/Common)
    target_link_libraries(TestVulkanDDGIInstancePayloadReplay PRIVATE Engine)
    target_compile_definitions(TestVulkanDDGIInstancePayloadReplay PRIVATE ENABLE_VULKAN=1 REPLAY_REFERENCE_SPV="${DDGI_PAYLOAD_REPLAY_REF}" REPLAY_CANDIDATE_SPV="${DDGI_PAYLOAD_REPLAY_CAND}")
    if(CMAKE_CXX_COMPILER_ID MATCHES "Clang|GNU")
        target_compile_options(TestVulkanDDGIInstancePayloadReplay PRIVATE -fno-fast-math)
    endif()
    set_target_properties(TestVulkanDDGIInstancePayloadReplay PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/Tests/UnitTests)
    add_dependencies(TestVulkanDDGIInstancePayloadReplay DDGIInstancePayloadReplayShaders)
    # Explicit fixture: requires local archived 9344-ray inputs and PBVH.
    set(ENV_PAIR_AUDIT_SRC ${CMAKE_SOURCE_DIR}/EngineTest/shaders/Vulkan/EnvironmentVisibilityPairAudit.comp)
    set(ENV_PAIR_AUDIT_REF_SRC ${CMAKE_SOURCE_DIR}/EngineTest/shaders/Vulkan/EnvironmentVisibilityPairAuditReference.comp)
    set(ENV_PAIR_AUDIT_REF ${GG_CONNECTION_DIR}/env-pair-audit-reference.spv)
    set(ENV_PAIR_AUDIT_CAND ${GG_CONNECTION_DIR}/env-pair-audit-candidate.spv)
    add_custom_command(OUTPUT ${ENV_PAIR_AUDIT_REF} ${ENV_PAIR_AUDIT_CAND}
        COMMAND ${CMAKE_COMMAND} -E make_directory ${GG_CONNECTION_DIR}
        COMMAND ${GG_CONNECTION_GLSLANG} -V -I${GG_CONNECTION_LUMEN} ${ENV_PAIR_AUDIT_REF_SRC} -o ${ENV_PAIR_AUDIT_REF}
        COMMAND ${GG_CONNECTION_GLSLANG} -V -I${GG_CONNECTION_LUMEN} -DENV_VIS_PAIR=1 ${ENV_PAIR_AUDIT_SRC} -o ${ENV_PAIR_AUDIT_CAND}
        DEPENDS ${ENV_PAIR_AUDIT_SRC} ${ENV_PAIR_AUDIT_REF_SRC} ${GG_CONNECTION_LUMEN}/EnvironmentVisibilityPair.glsl ${GG_CONNECTION_LUMEN}/GeometryFirstHit.glsl VERBATIM)
    add_custom_target(EnvironmentPairAuditShaders DEPENDS ${ENV_PAIR_AUDIT_REF} ${ENV_PAIR_AUDIT_CAND})
    add_executable(TestVulkanEnvironmentPairAudit RHI/Core/TestVulkanEnvironmentPairAudit.cpp)
    target_include_directories(TestVulkanEnvironmentPairAudit PRIVATE ${CMAKE_SOURCE_DIR} ${CMAKE_SOURCE_DIR}/Engine ${CMAKE_SOURCE_DIR}/Engine/Common)
    target_link_libraries(TestVulkanEnvironmentPairAudit PRIVATE Engine)
    target_compile_definitions(TestVulkanEnvironmentPairAudit PRIVATE ENABLE_VULKAN=1 ENV_PAIR_AUDIT_REF_SPV="${ENV_PAIR_AUDIT_REF}" ENV_PAIR_AUDIT_CAND_SPV="${ENV_PAIR_AUDIT_CAND}"
        ENV_PAIR_AUDIT_OLD_REF_SPV="${CMAKE_SOURCE_DIR}/Docs/reports/primal-environment-pair-direction-20261102/starting-modules/env-pair-audit-reference.spv"
        ENV_VIS_TEST_TRACE_SPV="${ENV_VIS_TEST_LUMEN}/EnvironmentVisibility_trace.comp.spv" ENV_VIS_TEST_RESOLVE_SPV="${ENV_VIS_TEST_LUMEN}/EnvironmentVisibility_resolve.comp.spv")
    if(CMAKE_CXX_COMPILER_ID MATCHES "Clang|GNU")
        target_compile_options(TestVulkanEnvironmentPairAudit PRIVATE -fno-fast-math)
    endif()
    set_target_properties(TestVulkanEnvironmentPairAudit PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/Tests/UnitTests)
    add_dependencies(TestVulkanEnvironmentPairAudit EnvironmentPairAuditShaders)
    # Explicit diagnostic target: requires readonly archived data.
    add_executable(TestVulkanEnvironmentVisibilityPair RHI/Core/TestVulkanEnvironmentVisibility.cpp)
    target_include_directories(TestVulkanEnvironmentVisibilityPair PRIVATE ${CMAKE_SOURCE_DIR} ${CMAKE_SOURCE_DIR}/Engine ${CMAKE_SOURCE_DIR}/Engine/Common)
    target_link_libraries(TestVulkanEnvironmentVisibilityPair PRIVATE Engine)
    target_compile_definitions(TestVulkanEnvironmentVisibilityPair PRIVATE ENABLE_VULKAN=1 ENV_VIS_PAIR_TEST=1
        ENV_VIS_TEST_TRACE_SPV="${ENV_VIS_TEST_TRACE}" ENV_VIS_TEST_RESOLVE_SPV="${ENV_VIS_TEST_RESOLVE}"
        ENV_VIS_PAIR_SPV="${GG_CONNECTION_LUMEN}/EnvironmentVisibility_trace_pair.comp.spv")
    if(CMAKE_CXX_COMPILER_ID MATCHES "Clang|GNU")
        target_compile_options(TestVulkanEnvironmentVisibilityPair PRIVATE -fno-fast-math)
    endif()
    set_target_properties(TestVulkanEnvironmentVisibilityPair PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/Tests/UnitTests)
    add_dependencies(TestVulkanEnvironmentVisibilityPair EnvironmentVisibilityTestShaders)
    add_test(NAME TestVulkanEnvironmentVisibilityPair COMMAND TestVulkanEnvironmentVisibilityPair)
    add_executable(TestVulkanDDGIGatherPair RHI/Core/TestVulkanDDGIGatherGeometryReplace.cpp)
    target_include_directories(TestVulkanDDGIGatherPair PRIVATE ${CMAKE_SOURCE_DIR} ${CMAKE_SOURCE_DIR}/Engine ${CMAKE_SOURCE_DIR}/Engine/Common)
    target_link_libraries(TestVulkanDDGIGatherPair PRIVATE Engine)
    target_compile_definitions(TestVulkanDDGIGatherPair PRIVATE ENABLE_VULKAN=1 GG_CONNECTION_EQUIVALENCE=1 GG_CONNECTION_QUERY_KERNEL_TEST=1 GG_PAIR_TEST=1
        GG_CONNECTION_BASE_SPV="${GG_QUERY_KERNEL_SPV}" GG_CONNECTION_GEOMETRY_SPV="${GG_CONNECTION_LUMEN}/DDGIGIGather_geometry_pair.comp.spv")
    if(CMAKE_CXX_COMPILER_ID MATCHES "Clang|GNU")
        target_compile_options(TestVulkanDDGIGatherPair PRIVATE -fno-fast-math)
    endif()
    set_target_properties(TestVulkanDDGIGatherPair PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/Tests/UnitTests)
    add_dependencies(TestVulkanDDGIGatherPair GatherQueryKernelTestShaders)
    add_test(NAME TestVulkanDDGIGatherPair COMMAND TestVulkanDDGIGatherPair)
    add_executable(TestVulkanEnvironmentArchivedReplay RHI/Core/TestVulkanEnvironmentArchivedReplay.cpp)
    target_include_directories(TestVulkanEnvironmentArchivedReplay PRIVATE ${CMAKE_SOURCE_DIR} ${CMAKE_SOURCE_DIR}/Engine ${CMAKE_SOURCE_DIR}/Engine/Common)
    target_link_libraries(TestVulkanEnvironmentArchivedReplay PRIVATE Engine)
    target_compile_definitions(TestVulkanEnvironmentArchivedReplay PRIVATE ENABLE_VULKAN=1
        ENV_VIS_TEST_TRACE_SPV="${ENV_VIS_TEST_LUMEN}/EnvironmentVisibility_trace.comp.spv" ENV_VIS_TEST_RESOLVE_SPV="${ENV_VIS_TEST_LUMEN}/EnvironmentVisibility_resolve.comp.spv")
    if(CMAKE_CXX_COMPILER_ID MATCHES "Clang|GNU")
        target_compile_options(TestVulkanEnvironmentArchivedReplay PRIVATE -fno-fast-math)
    endif()
    set_target_properties(TestVulkanEnvironmentArchivedReplay PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/Tests/UnitTests)
    # Explicit target only: original archived native239 inputs are required.
    # Diagnostic only: requires local archived endpoint/CSV/PBVH records;
    # no general CTest registration and no use in production timing.
    set(DDGI_PAIR_SRC ${CMAKE_SOURCE_DIR}/EngineTest/shaders/Vulkan/DDGICrossRayPairReplay.comp)
    set(DDGI_PAIR_REF ${GG_CONNECTION_DIR}/cross-ray-pair-reference.spv)
    set(DDGI_PAIR_CAND ${GG_CONNECTION_DIR}/cross-ray-pair-candidate.spv)
    set(DDGI_PAIR_FORCED ${GG_CONNECTION_DIR}/cross-ray-pair-forced.spv)
    add_custom_command(OUTPUT ${DDGI_PAIR_REF} ${DDGI_PAIR_CAND} ${DDGI_PAIR_FORCED}
        COMMAND ${CMAKE_COMMAND} -E make_directory ${GG_CONNECTION_DIR}
        COMMAND ${GG_CONNECTION_GLSLANG} -V -I${CMAKE_SOURCE_DIR}/EngineTest/shaders/Vulkan -I${GG_CONNECTION_LUMEN} ${DDGI_PAIR_SRC} -o ${DDGI_PAIR_REF}
        COMMAND ${GG_CONNECTION_GLSLANG} -V -I${CMAKE_SOURCE_DIR}/EngineTest/shaders/Vulkan -I${GG_CONNECTION_LUMEN} -DDDGI_PAIR_CANDIDATE=1 ${DDGI_PAIR_SRC} -o ${DDGI_PAIR_CAND}
        COMMAND ${GG_CONNECTION_GLSLANG} -V -I${CMAKE_SOURCE_DIR}/EngineTest/shaders/Vulkan -I${GG_CONNECTION_LUMEN} -DDDGI_PAIR_CANDIDATE=1 -DDDGI_PAIR_PHYSICAL_LIMIT=1 ${DDGI_PAIR_SRC} -o ${DDGI_PAIR_FORCED}
        DEPENDS ${DDGI_PAIR_SRC} ${CMAKE_SOURCE_DIR}/EngineTest/shaders/Vulkan/GeometryFirstHitPairReplayReference.glsl ${GG_CONNECTION_LUMEN}/GeometryFirstHitPair.glsl VERBATIM)
    add_custom_target(DDGICrossRayPairReplayShaders DEPENDS ${DDGI_PAIR_REF} ${DDGI_PAIR_CAND} ${DDGI_PAIR_FORCED})
    add_executable(TestVulkanDDGICrossRayPairReplay RHI/Core/TestVulkanDDGICrossRayPairReplay.cpp)
    target_include_directories(TestVulkanDDGICrossRayPairReplay PRIVATE ${CMAKE_SOURCE_DIR} ${CMAKE_SOURCE_DIR}/Engine ${CMAKE_SOURCE_DIR}/Engine/Common)
    target_link_libraries(TestVulkanDDGICrossRayPairReplay PRIVATE Engine)
    target_compile_definitions(TestVulkanDDGICrossRayPairReplay PRIVATE ENABLE_VULKAN=1 REPLAY_REFERENCE_SPV="${DDGI_PAIR_REF}" REPLAY_CANDIDATE_SPV="${DDGI_PAIR_CAND}")
    if(CMAKE_CXX_COMPILER_ID MATCHES "Clang|GNU")
        target_compile_options(TestVulkanDDGICrossRayPairReplay PRIVATE -fno-fast-math)
    endif()
    set_target_properties(TestVulkanDDGICrossRayPairReplay PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/Tests/UnitTests)
    add_dependencies(TestVulkanDDGICrossRayPairReplay DDGICrossRayPairReplayShaders)
    add_executable(TestVulkanDDGICrossRayPairSynthetic RHI/Core/TestVulkanDDGICrossRayPairReplay.cpp)
    target_include_directories(TestVulkanDDGICrossRayPairSynthetic PRIVATE ${CMAKE_SOURCE_DIR} ${CMAKE_SOURCE_DIR}/Engine ${CMAKE_SOURCE_DIR}/Engine/Common)
    target_link_libraries(TestVulkanDDGICrossRayPairSynthetic PRIVATE Engine)
    target_compile_definitions(TestVulkanDDGICrossRayPairSynthetic PRIVATE ENABLE_VULKAN=1 PAIR_SYNTHETIC=1 REPLAY_REFERENCE_SPV="${DDGI_PAIR_REF}" REPLAY_CANDIDATE_SPV="${DDGI_PAIR_CAND}")
    if(CMAKE_CXX_COMPILER_ID MATCHES "Clang|GNU")
        target_compile_options(TestVulkanDDGICrossRayPairSynthetic PRIVATE -fno-fast-math)
    endif()
    set_target_properties(TestVulkanDDGICrossRayPairSynthetic PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/Tests/UnitTests)
    add_dependencies(TestVulkanDDGICrossRayPairSynthetic DDGICrossRayPairReplayShaders)
    add_test(NAME TestVulkanDDGICrossRayPairSynthetic COMMAND TestVulkanDDGICrossRayPairSynthetic)
    add_executable(TestVulkanDDGICrossRayPairOverflowReplay RHI/Core/TestVulkanDDGICrossRayPairReplay.cpp)
    target_include_directories(TestVulkanDDGICrossRayPairOverflowReplay PRIVATE ${CMAKE_SOURCE_DIR} ${CMAKE_SOURCE_DIR}/Engine ${CMAKE_SOURCE_DIR}/Engine/Common)
    target_link_libraries(TestVulkanDDGICrossRayPairOverflowReplay PRIVATE Engine)
    target_compile_definitions(TestVulkanDDGICrossRayPairOverflowReplay PRIVATE ENABLE_VULKAN=1 PAIR_FORCE_OVERFLOW=1 REPLAY_REFERENCE_SPV="${DDGI_PAIR_REF}" REPLAY_CANDIDATE_SPV="${DDGI_PAIR_FORCED}")
    if(CMAKE_CXX_COMPILER_ID MATCHES "Clang|GNU")
        target_compile_options(TestVulkanDDGICrossRayPairOverflowReplay PRIVATE -fno-fast-math)
    endif()
    set_target_properties(TestVulkanDDGICrossRayPairOverflowReplay PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/Tests/UnitTests)
    add_dependencies(TestVulkanDDGICrossRayPairOverflowReplay DDGICrossRayPairReplayShaders)

    set(GG_TRAVERSAL_SPV ${GG_CONNECTION_DIR}/gather-traversal-audit.comp.spv)
    add_custom_command(OUTPUT ${GG_TRAVERSAL_SPV}
        COMMAND ${CMAKE_COMMAND} -E make_directory ${GG_CONNECTION_DIR}
        COMMAND ${GG_CONNECTION_GLSLANG} -V -I${GG_CONNECTION_LUMEN}
            -DDDGI_GEOMETRY_CONNECTIONS -DDDGI_GEOMETRY_REPLACE -DDDGI_GEOMETRY_ANY_HIT -DDDGI_TRAVERSAL_AUDIT
            -Dddgi_gi_gather=main --source-entrypoint main -e ddgi_gi_gather
            ${GG_CONNECTION_LUMEN}/DDGIGIGather.comp -o ${GG_TRAVERSAL_SPV}
        DEPENDS ${GG_CONNECTION_LUMEN}/DDGIGIGather.comp ${GG_CONNECTION_HEADERS} VERBATIM)
    add_custom_target(GatherTraversalAuditTestShaders DEPENDS ${GG_TRAVERSAL_SPV})
    add_executable(TestVulkanDDGITraversalAudit RHI/Core/TestVulkanDDGIGatherGeometryReplace.cpp)
    target_include_directories(TestVulkanDDGITraversalAudit PRIVATE
        ${CMAKE_SOURCE_DIR} ${CMAKE_SOURCE_DIR}/Engine ${CMAKE_SOURCE_DIR}/Engine/Common)
    target_link_libraries(TestVulkanDDGITraversalAudit PRIVATE Engine)
    target_compile_definitions(TestVulkanDDGITraversalAudit PRIVATE ENABLE_VULKAN=1
        GG_CONNECTION_EQUIVALENCE=1 GG_CONNECTION_UPPER_TEST=1 GG_CONNECTION_TRAVERSAL_TEST=1
        GG_CONNECTION_BASE_SPV="${GG_ANYHIT_SPV}" GG_CONNECTION_GEOMETRY_SPV="${GG_TRAVERSAL_SPV}")
    if(CMAKE_CXX_COMPILER_ID MATCHES "Clang|GNU")
        target_compile_options(TestVulkanDDGITraversalAudit PRIVATE -fno-fast-math)
    endif()
    set_target_properties(TestVulkanDDGITraversalAudit PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/Tests/UnitTests)
    add_dependencies(TestVulkanDDGITraversalAudit GatherGeometryAnyHitTestShaders GatherTraversalAuditTestShaders)
    add_test(NAME TestVulkanDDGITraversalAudit COMMAND TestVulkanDDGITraversalAudit)
    set(ANALYTIC_LIGHT_VISIBILITY_SPV ${GG_CONNECTION_DIR}/analytic-light-visibility.comp.spv)
    set(ANALYTIC_LIGHT_VISIBILITY_TEST ${CMAKE_SOURCE_DIR}/EngineTest/shaders/Vulkan/AnalyticLightVisibility.comp)
    add_custom_command(OUTPUT ${ANALYTIC_LIGHT_VISIBILITY_SPV}
        COMMAND ${CMAKE_COMMAND} -E make_directory ${GG_CONNECTION_DIR}
        COMMAND ${GG_CONNECTION_GLSLANG} -V -I${GG_CONNECTION_LUMEN}
            ${ANALYTIC_LIGHT_VISIBILITY_TEST} -o ${ANALYTIC_LIGHT_VISIBILITY_SPV}
        DEPENDS ${ANALYTIC_LIGHT_VISIBILITY_TEST} ${GG_CONNECTION_LUMEN}/AnalyticLightVisibility.glsl
            ${GG_CONNECTION_LUMEN}/OpaqueSegment.glsl ${GG_CONNECTION_LUMEN}/GeometryFirstHit.glsl VERBATIM)
    set(ANALYTIC_LIGHT_PHOTOMETRY_SPV ${GG_CONNECTION_DIR}/analytic-light-photometry.comp.spv)
    set(ANALYTIC_LIGHT_PHOTOMETRY_TEST ${CMAKE_SOURCE_DIR}/EngineTest/shaders/Vulkan/AnalyticLightPhotometry.comp)
    add_custom_command(OUTPUT ${ANALYTIC_LIGHT_PHOTOMETRY_SPV}
        COMMAND ${CMAKE_COMMAND} -E make_directory ${GG_CONNECTION_DIR}
        COMMAND ${GG_CONNECTION_GLSLANG} -V -I${GG_CONNECTION_LUMEN}
            ${ANALYTIC_LIGHT_PHOTOMETRY_TEST} -o ${ANALYTIC_LIGHT_PHOTOMETRY_SPV}
        DEPENDS ${ANALYTIC_LIGHT_PHOTOMETRY_TEST} ${GG_CONNECTION_LUMEN}/WorldLights.glsl
            ${GG_CONNECTION_LUMEN}/AnalyticLightVisibility.glsl ${GG_CONNECTION_LUMEN}/OpaqueSegment.glsl
            ${GG_CONNECTION_LUMEN}/GeometryFirstHit.glsl VERBATIM)
    add_executable(TestVulkanAnalyticLightVisibility RHI/Core/TestVulkanAnalyticLightVisibility.cpp
        ${ANALYTIC_LIGHT_VISIBILITY_SPV} ${ANALYTIC_LIGHT_PHOTOMETRY_SPV})
    target_include_directories(TestVulkanAnalyticLightVisibility PRIVATE
        ${CMAKE_SOURCE_DIR} ${CMAKE_SOURCE_DIR}/Engine ${CMAKE_SOURCE_DIR}/Engine/Common)
    target_link_libraries(TestVulkanAnalyticLightVisibility PRIVATE Engine)
    target_compile_definitions(TestVulkanAnalyticLightVisibility PRIVATE ENABLE_VULKAN=1
        ANALYTIC_LIGHT_VISIBILITY_SPV="${ANALYTIC_LIGHT_VISIBILITY_SPV}"
        ANALYTIC_LIGHT_PHOTOMETRY_SPV="${ANALYTIC_LIGHT_PHOTOMETRY_SPV}")
    # Run the same production HLSL decoder on a Vulkan device when DXC is
    # available. Native D3D12 always runs it from the shared shader catalog.
    if(DEFINED ENV{D3D12_DXC} AND EXISTS "$ENV{D3D12_DXC}")
        set(PRIMAL_SUN_PROBE_DXC "$ENV{D3D12_DXC}")
    else()
        find_program(PRIMAL_SUN_PROBE_DXC NAMES dxc)
    endif()
    if(PRIMAL_SUN_PROBE_DXC)
        set(SUN_BOUNDS_SHADER_DIR ${CMAKE_SOURCE_DIR}/Engine/Graphics/RHI/Platforms/D3D12/Shaders)
        set(SUN_BOUNDS_PROBE ${SUN_BOUNDS_SHADER_DIR}/Tests/WorldSunBounds.comp.hlsl)
        set(SUN_BOUNDS_SPV ${GG_CONNECTION_DIR}/world-sun-bounds-hlsl.comp.spv)
        add_custom_command(OUTPUT ${SUN_BOUNDS_SPV}
            COMMAND ${CMAKE_COMMAND} -E make_directory ${GG_CONNECTION_DIR}
            COMMAND ${PRIMAL_SUN_PROBE_DXC} -spirv -fspv-target-env=vulkan1.1 -HV 2021
                -T cs_6_0 -E main -Fo ${SUN_BOUNDS_SPV} ${SUN_BOUNDS_PROBE}
            DEPENDS ${SUN_BOUNDS_PROBE} ${SUN_BOUNDS_SHADER_DIR}/Lumen/WorldLightsCommon.hlsli
                ${SUN_BOUNDS_SHADER_DIR}/Lumen/RawBufferDimensions.hlsli
                ${SUN_BOUNDS_SHADER_DIR}/Nanite/WorldSurfaceMaterial.hlsli VERBATIM)
        target_sources(TestVulkanAnalyticLightVisibility PRIVATE ${SUN_BOUNDS_SPV})
        target_compile_definitions(TestVulkanAnalyticLightVisibility PRIVATE
            WORLD_SUN_BOUNDS_HLSL_SPV="${SUN_BOUNDS_SPV}")
    endif()
    set_target_properties(TestVulkanAnalyticLightVisibility PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/Tests/UnitTests)
    add_test(NAME TestVulkanAnalyticLightVisibility COMMAND TestVulkanAnalyticLightVisibility)

    set(GEOMETRY_BOX_TEST_SPV ${GG_CONNECTION_DIR}/geometry-box-test.comp.spv)
    add_custom_command(OUTPUT ${GEOMETRY_BOX_TEST_SPV}
        COMMAND ${CMAKE_COMMAND} -E make_directory ${GG_CONNECTION_DIR}
        COMMAND ${GG_CONNECTION_GLSLANG} -V -I${GG_CONNECTION_LUMEN}
            -Dgeometry_box_test=main --source-entrypoint main -e geometry_box_test
            ${CMAKE_SOURCE_DIR}/EngineTest/shaders/Vulkan/GeometryBoxContainment.comp -o ${GEOMETRY_BOX_TEST_SPV}
        DEPENDS ${CMAKE_SOURCE_DIR}/EngineTest/shaders/Vulkan/GeometryBoxContainment.comp
            ${GG_CONNECTION_LUMEN}/GeometryFirstHit.glsl VERBATIM)
    add_custom_target(GeometryBoxContainmentShaders DEPENDS ${GEOMETRY_BOX_TEST_SPV})
    add_executable(TestVulkanGeometryBoxContainment RHI/Core/TestVulkanGeometryBoxContainment.cpp)
    target_include_directories(TestVulkanGeometryBoxContainment PRIVATE
        ${CMAKE_SOURCE_DIR} ${CMAKE_SOURCE_DIR}/Engine ${CMAKE_SOURCE_DIR}/Engine/Common)
    target_link_libraries(TestVulkanGeometryBoxContainment PRIVATE Engine)
    target_compile_definitions(TestVulkanGeometryBoxContainment PRIVATE ENABLE_VULKAN=1
        GEOMETRY_BOX_TEST_SPV="${GEOMETRY_BOX_TEST_SPV}")
    if(CMAKE_CXX_COMPILER_ID MATCHES "Clang|GNU")
        target_compile_options(TestVulkanGeometryBoxContainment PRIVATE -fno-fast-math)
    endif()
    set_target_properties(TestVulkanGeometryBoxContainment PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/Tests/UnitTests)
    add_dependencies(TestVulkanGeometryBoxContainment GeometryBoxContainmentShaders)
    add_test(NAME TestVulkanGeometryBoxContainment COMMAND TestVulkanGeometryBoxContainment)
    set(GEOMETRY_BOX_BOUNDS_SPV ${GG_CONNECTION_DIR}/geometry-box-bounds-first.comp.spv)
    add_custom_command(OUTPUT ${GEOMETRY_BOX_BOUNDS_SPV}
        COMMAND ${CMAKE_COMMAND} -E make_directory ${GG_CONNECTION_DIR}
        COMMAND ${GG_CONNECTION_GLSLANG} -V -I${GG_CONNECTION_LUMEN} -DDDGI_GEOMETRY_BOUNDS_FIRST=1
            -Dgeometry_box_test=main --source-entrypoint main -e geometry_box_test
            ${CMAKE_SOURCE_DIR}/EngineTest/shaders/Vulkan/GeometryBoxContainment.comp -o ${GEOMETRY_BOX_BOUNDS_SPV}
        DEPENDS ${CMAKE_SOURCE_DIR}/EngineTest/shaders/Vulkan/GeometryBoxContainment.comp ${GG_CONNECTION_LUMEN}/GeometryFirstHit.glsl VERBATIM)
    add_custom_target(GeometryBoxBoundsFirstShaders DEPENDS ${GEOMETRY_BOX_BOUNDS_SPV})
    add_executable(TestVulkanGeometryBoxBoundsFirst RHI/Core/TestVulkanGeometryBoxContainment.cpp)
    target_include_directories(TestVulkanGeometryBoxBoundsFirst PRIVATE ${CMAKE_SOURCE_DIR} ${CMAKE_SOURCE_DIR}/Engine ${CMAKE_SOURCE_DIR}/Engine/Common)
    target_link_libraries(TestVulkanGeometryBoxBoundsFirst PRIVATE Engine)
    target_compile_definitions(TestVulkanGeometryBoxBoundsFirst PRIVATE ENABLE_VULKAN=1 GEOMETRY_BOX_TEST_SPV="${GEOMETRY_BOX_BOUNDS_SPV}")
    if(CMAKE_CXX_COMPILER_ID MATCHES "Clang|GNU")
        target_compile_options(TestVulkanGeometryBoxBoundsFirst PRIVATE -fno-fast-math)
    endif()
    set_target_properties(TestVulkanGeometryBoxBoundsFirst PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/Tests/UnitTests)
    add_dependencies(TestVulkanGeometryBoxBoundsFirst GeometryBoxBoundsFirstShaders)
    add_test(NAME TestVulkanGeometryBoxBoundsFirst COMMAND TestVulkanGeometryBoxBoundsFirst)
    set(GG_COMPACT_SPV ${GG_CONNECTION_DIR}/gather-compact.comp.spv)
    add_custom_command(OUTPUT ${GG_COMPACT_SPV}
        COMMAND ${CMAKE_COMMAND} -E make_directory ${GG_CONNECTION_DIR}
        COMMAND ${GG_CONNECTION_GLSLANG} -V -I${GG_CONNECTION_LUMEN}
            -DDDGI_GEOMETRY_CONNECTIONS=1 -DDDGI_GEOMETRY_REPLACE=1
            -DDDGI_GEOMETRY_ANY_HIT=1 -DDDGI_GEOMETRY_COMPACT_STACKS=1
            -Dddgi_gi_gather=main --source-entrypoint main -e ddgi_gi_gather
            ${GG_CONNECTION_LUMEN}/DDGIGIGather.comp -o ${GG_COMPACT_SPV}
        DEPENDS ${GG_CONNECTION_LUMEN}/DDGIGIGather.comp ${GG_CONNECTION_HEADERS} VERBATIM)
    add_custom_target(GatherGeometryCompactTestShaders DEPENDS ${GG_COMPACT_SPV})
    add_executable(TestVulkanDDGIGatherGeometryCompact RHI/Core/TestVulkanDDGIGatherGeometryReplace.cpp)
    target_include_directories(TestVulkanDDGIGatherGeometryCompact PRIVATE
        ${CMAKE_SOURCE_DIR} ${CMAKE_SOURCE_DIR}/Engine ${CMAKE_SOURCE_DIR}/Engine/Common)
    target_link_libraries(TestVulkanDDGIGatherGeometryCompact PRIVATE Engine)
    target_compile_definitions(TestVulkanDDGIGatherGeometryCompact PRIVATE ENABLE_VULKAN=1
        GG_CONNECTION_EQUIVALENCE=1 GG_CONNECTION_COMPACT_TEST=1
        GG_CONNECTION_BASE_SPV="${GG_ANYHIT_SPV}" GG_CONNECTION_GEOMETRY_SPV="${GG_COMPACT_SPV}")
    if(CMAKE_CXX_COMPILER_ID MATCHES "Clang|GNU")
        target_compile_options(TestVulkanDDGIGatherGeometryCompact PRIVATE -fno-fast-math)
    endif()
    set_target_properties(TestVulkanDDGIGatherGeometryCompact PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/Tests/UnitTests)
    add_dependencies(TestVulkanDDGIGatherGeometryCompact GatherGeometryAnyHitTestShaders GatherGeometryCompactTestShaders)
    add_test(NAME TestVulkanDDGIGatherGeometryCompact COMMAND TestVulkanDDGIGatherGeometryCompact)
    set(GG_PACKED_SPV ${GG_CONNECTION_DIR}/gather-packed.comp.spv)
    add_custom_command(OUTPUT ${GG_PACKED_SPV}
        COMMAND ${CMAKE_COMMAND} -E make_directory ${GG_CONNECTION_DIR}
        COMMAND ${GG_CONNECTION_GLSLANG} -V -I${GG_CONNECTION_LUMEN}
            -DDDGI_GEOMETRY_CONNECTIONS=1 -DDDGI_GEOMETRY_REPLACE=1
            -DDDGI_GEOMETRY_ANY_HIT=1 -DDDGI_GEOMETRY_COMPACT_STACKS=1
            -DDDGI_GEOMETRY_COMPACT_PACKED=1
            -Dddgi_gi_gather=main --source-entrypoint main -e ddgi_gi_gather
            ${GG_CONNECTION_LUMEN}/DDGIGIGather.comp -o ${GG_PACKED_SPV}
        DEPENDS ${GG_CONNECTION_LUMEN}/DDGIGIGather.comp ${GG_CONNECTION_HEADERS} VERBATIM)
    add_custom_target(GatherGeometryPackedTestShaders DEPENDS ${GG_PACKED_SPV})
    add_executable(TestVulkanDDGIGatherGeometryPacked RHI/Core/TestVulkanDDGIGatherGeometryReplace.cpp)
    target_include_directories(TestVulkanDDGIGatherGeometryPacked PRIVATE
        ${CMAKE_SOURCE_DIR} ${CMAKE_SOURCE_DIR}/Engine ${CMAKE_SOURCE_DIR}/Engine/Common)
    target_link_libraries(TestVulkanDDGIGatherGeometryPacked PRIVATE Engine)
    target_compile_definitions(TestVulkanDDGIGatherGeometryPacked PRIVATE ENABLE_VULKAN=1
        GG_CONNECTION_EQUIVALENCE=1 GG_CONNECTION_COMPACT_TEST=1
        GG_CONNECTION_BASE_SPV="${GG_ANYHIT_SPV}" GG_CONNECTION_GEOMETRY_SPV="${GG_PACKED_SPV}")
    if(CMAKE_CXX_COMPILER_ID MATCHES "Clang|GNU")
        target_compile_options(TestVulkanDDGIGatherGeometryPacked PRIVATE -fno-fast-math)
    endif()
    set_target_properties(TestVulkanDDGIGatherGeometryPacked PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/Tests/UnitTests)
    add_dependencies(TestVulkanDDGIGatherGeometryPacked GatherGeometryAnyHitTestShaders GatherGeometryPackedTestShaders)
    add_test(NAME TestVulkanDDGIGatherGeometryPacked COMMAND TestVulkanDDGIGatherGeometryPacked)
endif()

# Opt-in Vulkan albedo array mip correctness; no shared shader/asset rebuild.
if(ENABLE_VULKAN)
    add_executable(TestVulkanAlbedoMipmaps RHI/Core/TestVulkanAlbedoMipmaps.cpp)
    target_include_directories(TestVulkanAlbedoMipmaps PRIVATE
        ${CMAKE_SOURCE_DIR} ${CMAKE_SOURCE_DIR}/Engine ${CMAKE_SOURCE_DIR}/Engine/Common)
    target_link_libraries(TestVulkanAlbedoMipmaps PRIVATE Engine)
    target_compile_definitions(TestVulkanAlbedoMipmaps PRIVATE ENABLE_VULKAN=1)
    if(CMAKE_CXX_COMPILER_ID MATCHES "Clang|GNU")
        target_compile_options(TestVulkanAlbedoMipmaps PRIVATE -fno-fast-math)
    endif()
    set_target_properties(TestVulkanAlbedoMipmaps PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/Tests/UnitTests)
    add_test(NAME TestVulkanAlbedoMipmaps COMMAND TestVulkanAlbedoMipmaps)
endif()

# Actual production TAA execution CB/history identity/jitter contract, private fixture.
if(ENABLE_VULKAN)
    add_executable(TestVulkanTAAJitterContract RHI/Core/TestVulkanTAAJitterContract.cpp)
    target_include_directories(TestVulkanTAAJitterContract PRIVATE
        ${CMAKE_SOURCE_DIR} ${CMAKE_SOURCE_DIR}/Engine ${CMAKE_SOURCE_DIR}/Engine/Common ${CMAKE_SOURCE_DIR}/EngineTest)
    target_link_libraries(TestVulkanTAAJitterContract PRIVATE Engine)
    target_compile_definitions(TestVulkanTAAJitterContract PRIVATE ENABLE_VULKAN=1)
    if(CMAKE_CXX_COMPILER_ID MATCHES "Clang|GNU")
        target_compile_options(TestVulkanTAAJitterContract PRIVATE -fno-fast-math)
    endif()
    set_target_properties(TestVulkanTAAJitterContract PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/Tests/UnitTests)
    add_test(NAME TestVulkanTAAJitterContract COMMAND TestVulkanTAAJitterContract)
    add_dependencies(TestVulkanTAAJitterContract VulkanShadersCopy)
endif()

# Explicit far update transaction / bootstrap / bounded coverage policy.
add_executable(UnitDDGIFarUpdatePolicy Graphics/TestDDGIFarUpdatePolicy.cpp)
target_include_directories(UnitDDGIFarUpdatePolicy PRIVATE ${CMAKE_SOURCE_DIR})
add_test(NAME UnitDDGIFarUpdatePolicy COMMAND UnitDDGIFarUpdatePolicy)

# Fenced DDGI variance ticket is pure CPU; no engine or GPU required.
add_executable(UnitDDGIVarianceFence Graphics/TestDDGIVarianceFence.cpp)
target_include_directories(UnitDDGIVarianceFence PRIVATE ${CMAKE_SOURCE_DIR}/Engine ${CMAKE_SOURCE_DIR}/Engine/Common)
add_test(NAME UnitDDGIVarianceFence COMMAND UnitDDGIVarianceFence)

# DDGI priority ordering must be a total order: equal scores selected the same
# probes on MSVC and libc++ (2026-11-25 f350 schedule divergence). Pure CPU.
add_executable(UnitDDGIProbePriority Graphics/TestDDGIProbePriority.cpp)
target_include_directories(UnitDDGIProbePriority PRIVATE ${CMAKE_SOURCE_DIR}/Engine ${CMAKE_SOURCE_DIR}/Engine/Common)
add_test(NAME UnitDDGIProbePriority COMMAND UnitDDGIProbePriority)

add_executable(UnitGIAdaptiveGovernor Graphics/TestGIAdaptiveGovernor.cpp)
target_include_directories(UnitGIAdaptiveGovernor PRIVATE ${CMAKE_SOURCE_DIR}/Engine ${CMAKE_SOURCE_DIR}/Engine/Common)
add_test(NAME UnitGIAdaptiveGovernor COMMAND UnitGIAdaptiveGovernor)

add_executable(UnitVulkanPassTimestampTicket Graphics/TestVulkanPassTimestampTicket.cpp)
target_include_directories(UnitVulkanPassTimestampTicket PRIVATE ${CMAKE_SOURCE_DIR}/Engine)
add_test(NAME UnitVulkanPassTimestampTicket COMMAND UnitVulkanPassTimestampTicket)

# Explicit isolated Environment pair virtual/physical-stack boundary test.
if(ENABLE_VULKAN)
    find_program(ENV_BOUNDARY_GLSLANG glslangValidator REQUIRED)
    set(ENV_BOUNDARY_LUMEN ${CMAKE_SOURCE_DIR}/Engine/Graphics/Vulkan/shaders/Lumen)
    set(ENV_BOUNDARY_SOURCE ${CMAKE_SOURCE_DIR}/EngineTest/shaders/Vulkan/EnvironmentPairBoundary.comp)
    set(ENV_BOUNDARY_DIR ${CMAKE_BINARY_DIR}/Tests/UnitTests/EnvironmentPairBoundaryShaders)
    set(ENV_BOUNDARY_REFERENCE ${ENV_BOUNDARY_DIR}/reference.spv)
    set(ENV_BOUNDARY_PAIR ${ENV_BOUNDARY_DIR}/pair.spv)
    set(ENV_BOUNDARY_SMALL ${ENV_BOUNDARY_DIR}/physical1.spv)
    add_custom_command(OUTPUT ${ENV_BOUNDARY_REFERENCE} ${ENV_BOUNDARY_PAIR} ${ENV_BOUNDARY_SMALL}
        COMMAND ${CMAKE_COMMAND} -E make_directory ${ENV_BOUNDARY_DIR}
        COMMAND ${ENV_BOUNDARY_GLSLANG} -V -I${ENV_BOUNDARY_LUMEN} ${ENV_BOUNDARY_SOURCE} -o ${ENV_BOUNDARY_REFERENCE}
        COMMAND ${ENV_BOUNDARY_GLSLANG} -V -I${ENV_BOUNDARY_LUMEN} -DENV_BOUNDARY_PAIR=1 ${ENV_BOUNDARY_SOURCE} -o ${ENV_BOUNDARY_PAIR}
        COMMAND ${ENV_BOUNDARY_GLSLANG} -V -I${ENV_BOUNDARY_LUMEN} -DENV_BOUNDARY_PAIR=1 -DENV_PAIR_PHYSICAL_LIMIT=1 ${ENV_BOUNDARY_SOURCE} -o ${ENV_BOUNDARY_SMALL}
        DEPENDS ${ENV_BOUNDARY_SOURCE} ${ENV_BOUNDARY_LUMEN}/EnvironmentVisibilityPair.glsl ${ENV_BOUNDARY_LUMEN}/GeometryFirstHit.glsl VERBATIM)
    add_custom_target(EnvironmentPairBoundaryShaders DEPENDS ${ENV_BOUNDARY_REFERENCE} ${ENV_BOUNDARY_PAIR} ${ENV_BOUNDARY_SMALL})
    add_executable(TestVulkanEnvironmentPairBoundary RHI/Core/TestVulkanEnvironmentPairBoundary.cpp)
    target_include_directories(TestVulkanEnvironmentPairBoundary PRIVATE ${CMAKE_SOURCE_DIR} ${CMAKE_SOURCE_DIR}/Engine ${CMAKE_SOURCE_DIR}/Engine/Common)
    target_link_libraries(TestVulkanEnvironmentPairBoundary PRIVATE Engine)
    target_compile_definitions(TestVulkanEnvironmentPairBoundary PRIVATE ENABLE_VULKAN=1 ENV_BOUNDARY_REFERENCE_SPV="${ENV_BOUNDARY_REFERENCE}" ENV_BOUNDARY_PAIR_SPV="${ENV_BOUNDARY_PAIR}" ENV_BOUNDARY_SMALL_SPV="${ENV_BOUNDARY_SMALL}")
    if(CMAKE_CXX_COMPILER_ID MATCHES "Clang|GNU")
        target_compile_options(TestVulkanEnvironmentPairBoundary PRIVATE -fno-fast-math)
    endif()
    set_target_properties(TestVulkanEnvironmentPairBoundary PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/Tests/UnitTests)
    add_dependencies(TestVulkanEnvironmentPairBoundary EnvironmentPairBoundaryShaders)
endif()

# Explicit archived-input B/C ablation fixtures; no production shader overwritten.
if(ENABLE_VULKAN)
    find_program(ENV_COST_GLSLANG glslangValidator REQUIRED)
    set(ENV_COST_LUMEN ${CMAKE_SOURCE_DIR}/Engine/Graphics/Vulkan/shaders/Lumen)
    set(ENV_COST_SRC ${CMAKE_SOURCE_DIR}/EngineTest/shaders/Vulkan/EnvironmentVisibilityCostAudit.comp)
    set(ENV_COST_DIR ${CMAKE_BINARY_DIR}/Tests/UnitTests/EnvironmentCostShaders)
    foreach(arm B C)
        set(ENV_COST_AUDIT_${arm} ${ENV_COST_DIR}/audit-${arm}.spv)
        add_custom_command(OUTPUT ${ENV_COST_AUDIT_${arm}}
            COMMAND ${CMAKE_COMMAND} -E make_directory ${ENV_COST_DIR}
            COMMAND ${ENV_COST_GLSLANG} -V -I${ENV_COST_LUMEN} -DENV_VIS_PAIR=1 -DENV_COST_${arm}=1 ${ENV_COST_SRC} -o ${ENV_COST_AUDIT_${arm}}
            DEPENDS ${ENV_COST_SRC} ${ENV_COST_LUMEN}/GeometryFirstHit.glsl ${ENV_COST_LUMEN}/EnvironmentVisibilityPair.glsl VERBATIM)
        add_custom_target(EnvironmentCostAudit${arm}Shader DEPENDS ${ENV_COST_AUDIT_${arm}})
        add_executable(TestVulkanEnvironmentCostAudit${arm} RHI/Core/TestVulkanEnvironmentCostAudit.cpp)
        target_include_directories(TestVulkanEnvironmentCostAudit${arm} PRIVATE ${CMAKE_SOURCE_DIR} ${CMAKE_SOURCE_DIR}/Engine ${CMAKE_SOURCE_DIR}/Engine/Common)
        target_link_libraries(TestVulkanEnvironmentCostAudit${arm} PRIVATE Engine)
        target_compile_definitions(TestVulkanEnvironmentCostAudit${arm} PRIVATE ENABLE_VULKAN=1 ENV_COST_AUDIT_SPV="${ENV_COST_AUDIT_${arm}}"
          ENV_PAIR_AUDIT_OLD_REF_SPV="${CMAKE_SOURCE_DIR}/Docs/reports/primal-environment-pair-direction-20261102/starting-modules/env-pair-audit-reference.spv"
          ENV_PAIR_AUDIT_REF_SPV="${GG_CONNECTION_DIR}/env-pair-audit-reference.spv" ENV_VIS_TEST_TRACE_SPV="${ENV_VIS_TEST_TRACE}" ENV_VIS_TEST_RESOLVE_SPV="${ENV_VIS_TEST_RESOLVE}")
        if(CMAKE_CXX_COMPILER_ID MATCHES "Clang|GNU")
            target_compile_options(TestVulkanEnvironmentCostAudit${arm} PRIVATE -fno-fast-math)
        endif()
        set_target_properties(TestVulkanEnvironmentCostAudit${arm} PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/Tests/UnitTests)
        add_dependencies(TestVulkanEnvironmentCostAudit${arm} EnvironmentCostAudit${arm}Shader)
    endforeach()
endif()

if(ENABLE_VULKAN)
    add_executable(TestVulkanEnvironmentCostTiming RHI/Core/TestVulkanEnvironmentCostTiming.cpp)
    target_include_directories(TestVulkanEnvironmentCostTiming PRIVATE ${CMAKE_SOURCE_DIR} ${CMAKE_SOURCE_DIR}/Engine ${CMAKE_SOURCE_DIR}/Engine/Common)
    target_link_libraries(TestVulkanEnvironmentCostTiming PRIVATE Engine)
    target_compile_definitions(TestVulkanEnvironmentCostTiming PRIVATE ENABLE_VULKAN=1 ENV_VIS_TEST_TRACE_SPV="${ENV_VIS_TEST_TRACE}" ENV_VIS_TEST_RESOLVE_SPV="${ENV_VIS_TEST_RESOLVE}"
        ENV_COST_PROD_B="${CMAKE_SOURCE_DIR}/Docs/reports/primal-environment-pair-cost-20261102/prod-B.spv"
        ENV_COST_PROD_C="${CMAKE_SOURCE_DIR}/Docs/reports/primal-environment-pair-cost-20261102/prod-C.spv"
        ENV_COST_PROD_D="${ENV_COST_LUMEN}/EnvironmentVisibility_trace_pair.comp.spv")
    if(CMAKE_CXX_COMPILER_ID MATCHES "Clang|GNU")
        target_compile_options(TestVulkanEnvironmentCostTiming PRIVATE -fno-fast-math)
    endif()
    set_target_properties(TestVulkanEnvironmentCostTiming PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/Tests/UnitTests)
endif()

if(ENABLE_VULKAN)
    set(ENV_COST_E_PROD ${CMAKE_SOURCE_DIR}/Docs/reports/primal-environment-pair-cost-20261102/prod-E.spv)
    set(ENV_COST_E_AUDIT ${CMAKE_BINARY_DIR}/Tests/UnitTests/EnvironmentCostShaders/audit-E.spv)
    add_custom_command(OUTPUT ${ENV_COST_E_AUDIT}
        COMMAND ${CMAKE_COMMAND} -E make_directory ${ENV_COST_DIR}
        COMMAND ${ENV_COST_GLSLANG} -V -I${ENV_COST_LUMEN} -DENV_VIS_PAIR=1 -DENV_COST_E=1 ${ENV_COST_SRC} -o ${ENV_COST_E_AUDIT}
        DEPENDS ${ENV_COST_SRC} ${ENV_COST_LUMEN}/GeometryFirstHit.glsl ${ENV_COST_LUMEN}/EnvironmentVisibilityPair.glsl VERBATIM)
    add_custom_target(EnvironmentCostAuditEShader DEPENDS ${ENV_COST_E_AUDIT})
    add_executable(TestVulkanEnvironmentCostAuditE RHI/Core/TestVulkanEnvironmentCostAudit.cpp)
    target_include_directories(TestVulkanEnvironmentCostAuditE PRIVATE ${CMAKE_SOURCE_DIR} ${CMAKE_SOURCE_DIR}/Engine ${CMAKE_SOURCE_DIR}/Engine/Common)
    target_link_libraries(TestVulkanEnvironmentCostAuditE PRIVATE Engine)
    target_compile_definitions(TestVulkanEnvironmentCostAuditE PRIVATE ENABLE_VULKAN=1 ENV_COST_REQUIRE_PAIR=1 ENV_COST_AUDIT_SPV="${ENV_COST_E_AUDIT}"
        ENV_PAIR_AUDIT_OLD_REF_SPV="${CMAKE_SOURCE_DIR}/Docs/reports/primal-environment-pair-direction-20261102/starting-modules/env-pair-audit-reference.spv"
        ENV_PAIR_AUDIT_REF_SPV="${GG_CONNECTION_DIR}/env-pair-audit-reference.spv" ENV_VIS_TEST_TRACE_SPV="${ENV_VIS_TEST_TRACE}" ENV_VIS_TEST_RESOLVE_SPV="${ENV_VIS_TEST_RESOLVE}")
    add_dependencies(TestVulkanEnvironmentCostAuditE EnvironmentCostAuditEShader)
    add_executable(TestVulkanEnvironmentCostImagesE RHI/Core/TestVulkanEnvironmentVisibility.cpp)
    target_include_directories(TestVulkanEnvironmentCostImagesE PRIVATE ${CMAKE_SOURCE_DIR} ${CMAKE_SOURCE_DIR}/Engine ${CMAKE_SOURCE_DIR}/Engine/Common)
    target_link_libraries(TestVulkanEnvironmentCostImagesE PRIVATE Engine)
    target_compile_definitions(TestVulkanEnvironmentCostImagesE PRIVATE ENABLE_VULKAN=1 ENV_VIS_PAIR_TEST=1 ENV_VIS_TEST_TRACE_SPV="${ENV_VIS_TEST_TRACE}" ENV_VIS_TEST_RESOLVE_SPV="${ENV_VIS_TEST_RESOLVE}" ENV_VIS_PAIR_SPV="${ENV_COST_E_PROD}")
    add_dependencies(TestVulkanEnvironmentCostImagesE EnvironmentVisibilityTestShaders)
    add_executable(TestVulkanEnvironmentCostTimingE RHI/Core/TestVulkanEnvironmentCostTimingE.cpp)
    target_include_directories(TestVulkanEnvironmentCostTimingE PRIVATE ${CMAKE_SOURCE_DIR} ${CMAKE_SOURCE_DIR}/Engine ${CMAKE_SOURCE_DIR}/Engine/Common)
    target_link_libraries(TestVulkanEnvironmentCostTimingE PRIVATE Engine)
    target_compile_definitions(TestVulkanEnvironmentCostTimingE PRIVATE ENABLE_VULKAN=1 ENV_VIS_TEST_TRACE_SPV="${ENV_VIS_TEST_TRACE}" ENV_VIS_TEST_RESOLVE_SPV="${ENV_VIS_TEST_RESOLVE}"
        ENV_COST_PROD_B="${CMAKE_SOURCE_DIR}/Docs/reports/primal-environment-pair-cost-20261102/prod-B.spv" ENV_COST_PROD_C="${CMAKE_SOURCE_DIR}/Docs/reports/primal-environment-pair-cost-20261102/prod-C.spv" ENV_COST_PROD_D="${ENV_COST_LUMEN}/EnvironmentVisibility_trace_pair.comp.spv" ENV_COST_PROD_E="${ENV_COST_E_PROD}")
    foreach(target TestVulkanEnvironmentCostAuditE TestVulkanEnvironmentCostImagesE TestVulkanEnvironmentCostTimingE)
        if(CMAKE_CXX_COMPILER_ID MATCHES "Clang|GNU")
            target_compile_options(${target} PRIVATE -fno-fast-math)
        endif()
        set_target_properties(${target} PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/Tests/UnitTests)
    endforeach()
endif()

if(ENABLE_VULKAN)
    set(ENV_COST_F_PROD ${CMAKE_SOURCE_DIR}/Docs/reports/primal-environment-pair-cost-20261102/prod-F.spv)
    set(ENV_COST_F_AUDIT ${CMAKE_BINARY_DIR}/Tests/UnitTests/EnvironmentCostShaders/audit-F.spv)
    set(ENV_COST_F_AUDIT_SRC ${CMAKE_SOURCE_DIR}/EngineTest/shaders/Vulkan/EnvironmentVisibilityCostAuditF.comp)
    set(ENV_COST_F_HELPER ${CMAKE_SOURCE_DIR}/EngineTest/shaders/Vulkan/EnvironmentVisibilityPairF.glsl)
    add_custom_command(OUTPUT ${ENV_COST_F_AUDIT}
        COMMAND ${CMAKE_COMMAND} -E make_directory ${ENV_COST_DIR}
        COMMAND ${ENV_COST_GLSLANG} -V -I${CMAKE_SOURCE_DIR}/EngineTest/shaders/Vulkan -I${ENV_COST_LUMEN} -DENV_VIS_PAIR=1 -DENV_COST_E=1 ${ENV_COST_F_AUDIT_SRC} -o ${ENV_COST_F_AUDIT}
        DEPENDS ${ENV_COST_F_AUDIT_SRC} ${ENV_COST_F_HELPER} ${ENV_COST_LUMEN}/GeometryFirstHit.glsl VERBATIM)
    add_custom_target(EnvironmentCostAuditFShader DEPENDS ${ENV_COST_F_AUDIT})
    add_executable(TestVulkanEnvironmentCostAuditF RHI/Core/TestVulkanEnvironmentCostAudit.cpp)
    target_include_directories(TestVulkanEnvironmentCostAuditF PRIVATE ${CMAKE_SOURCE_DIR} ${CMAKE_SOURCE_DIR}/Engine ${CMAKE_SOURCE_DIR}/Engine/Common)
    target_link_libraries(TestVulkanEnvironmentCostAuditF PRIVATE Engine)
    target_compile_definitions(TestVulkanEnvironmentCostAuditF PRIVATE ENABLE_VULKAN=1 ENV_COST_REQUIRE_PAIR=1 ENV_COST_AUDIT_SPV="${ENV_COST_F_AUDIT}"
        ENV_PAIR_AUDIT_OLD_REF_SPV="${CMAKE_SOURCE_DIR}/Docs/reports/primal-environment-pair-direction-20261102/starting-modules/env-pair-audit-reference.spv"
        ENV_PAIR_AUDIT_REF_SPV="${GG_CONNECTION_DIR}/env-pair-audit-reference.spv" ENV_VIS_TEST_TRACE_SPV="${ENV_VIS_TEST_TRACE}" ENV_VIS_TEST_RESOLVE_SPV="${ENV_VIS_TEST_RESOLVE}")
    add_dependencies(TestVulkanEnvironmentCostAuditF EnvironmentCostAuditFShader)
    add_executable(TestVulkanEnvironmentCostImagesF RHI/Core/TestVulkanEnvironmentVisibility.cpp)
    target_include_directories(TestVulkanEnvironmentCostImagesF PRIVATE ${CMAKE_SOURCE_DIR} ${CMAKE_SOURCE_DIR}/Engine ${CMAKE_SOURCE_DIR}/Engine/Common)
    target_link_libraries(TestVulkanEnvironmentCostImagesF PRIVATE Engine)
    target_compile_definitions(TestVulkanEnvironmentCostImagesF PRIVATE ENABLE_VULKAN=1 ENV_VIS_PAIR_TEST=1 ENV_VIS_TEST_TRACE_SPV="${ENV_VIS_TEST_TRACE}" ENV_VIS_TEST_RESOLVE_SPV="${ENV_VIS_TEST_RESOLVE}" ENV_VIS_PAIR_SPV="${ENV_COST_F_PROD}")
    add_dependencies(TestVulkanEnvironmentCostImagesF EnvironmentVisibilityTestShaders)
    add_executable(TestVulkanEnvironmentCostTimingF RHI/Core/TestVulkanEnvironmentCostTimingF.cpp)
    target_include_directories(TestVulkanEnvironmentCostTimingF PRIVATE ${CMAKE_SOURCE_DIR} ${CMAKE_SOURCE_DIR}/Engine ${CMAKE_SOURCE_DIR}/Engine/Common)
    target_link_libraries(TestVulkanEnvironmentCostTimingF PRIVATE Engine)
    target_compile_definitions(TestVulkanEnvironmentCostTimingF PRIVATE ENABLE_VULKAN=1 ENV_VIS_TEST_TRACE_SPV="${ENV_VIS_TEST_TRACE}" ENV_VIS_TEST_RESOLVE_SPV="${ENV_VIS_TEST_RESOLVE}"
        ENV_COST_PROD_D="${ENV_COST_LUMEN}/EnvironmentVisibility_trace_pair.comp.spv" ENV_COST_PROD_E="${ENV_COST_E_PROD}" ENV_COST_PROD_F="${ENV_COST_F_PROD}")
    foreach(target TestVulkanEnvironmentCostAuditF TestVulkanEnvironmentCostImagesF TestVulkanEnvironmentCostTimingF)
        if(CMAKE_CXX_COMPILER_ID MATCHES "Clang|GNU")
            target_compile_options(${target} PRIVATE -fno-fast-math)
        endif()
        set_target_properties(${target} PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/Tests/UnitTests)
    endforeach()
endif()

# Explicit GPU-source Environment rays and CPU TLAS leaf coverage screening.
if(ENABLE_VULKAN)
    add_executable(TestVulkanEnvironmentRealQueryCapture RHI/Core/TestVulkanEnvironmentRealQueryCapture.cpp)
    target_include_directories(TestVulkanEnvironmentRealQueryCapture PRIVATE ${CMAKE_SOURCE_DIR} ${CMAKE_SOURCE_DIR}/Engine ${CMAKE_SOURCE_DIR}/Engine/Common)
    target_link_libraries(TestVulkanEnvironmentRealQueryCapture PRIVATE Engine)
    target_compile_definitions(TestVulkanEnvironmentRealQueryCapture PRIVATE ENABLE_VULKAN=1
        ENV_PAIR_AUDIT_OLD_REF_SPV="${CMAKE_SOURCE_DIR}/Docs/reports/primal-environment-pair-direction-20261102/starting-modules/env-pair-audit-reference.spv"
        ENV_PAIR_AUDIT_REF_SPV="${GG_CONNECTION_DIR}/env-pair-audit-reference.spv" ENV_PAIR_AUDIT_CAND_SPV="${GG_CONNECTION_DIR}/env-pair-audit-candidate.spv"
        ENV_VIS_TEST_TRACE_SPV="${ENV_VIS_TEST_TRACE}" ENV_VIS_TEST_RESOLVE_SPV="${ENV_VIS_TEST_RESOLVE}")
    add_executable(TestEnvironmentLeafCoverage RHI/Core/TestEnvironmentLeafCoverage.cpp)
    target_include_directories(TestEnvironmentLeafCoverage PRIVATE ${CMAKE_SOURCE_DIR} ${CMAKE_SOURCE_DIR}/Engine ${CMAKE_SOURCE_DIR}/Engine/Common)
    target_link_libraries(TestEnvironmentLeafCoverage PRIVATE Engine)
    foreach(target TestVulkanEnvironmentRealQueryCapture TestEnvironmentLeafCoverage)
        if(CMAKE_CXX_COMPILER_ID MATCHES "Clang|GNU")
            target_compile_options(${target} PRIVATE -fno-fast-math)
        endif()
        set_target_properties(${target} PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/Tests/UnitTests)
    endforeach()
endif()

# Standalone per-leaf-oracle proposal experiment; source geometry is private replay.
if(ENABLE_VULKAN)
    set(ENV_LEAF_FIELD_DIR ${CMAKE_SOURCE_DIR}/Docs/reports/primal-environment-sdf-hybrid-20261102)
    add_executable(TestVulkanEnvironmentLeafField RHI/Core/TestVulkanEnvironmentLeafField.cpp)
    target_include_directories(TestVulkanEnvironmentLeafField PRIVATE ${CMAKE_SOURCE_DIR} ${CMAKE_SOURCE_DIR}/Engine ${CMAKE_SOURCE_DIR}/Engine/Common)
    target_link_libraries(TestVulkanEnvironmentLeafField PRIVATE Engine)
    target_compile_definitions(TestVulkanEnvironmentLeafField PRIVATE ENABLE_VULKAN=1 ENV_FIELD_AUDIT_SPV="${ENV_LEAF_FIELD_DIR}/leaf-field-audit.spv"
      ENV_PAIR_AUDIT_OLD_REF_SPV="${CMAKE_SOURCE_DIR}/Docs/reports/primal-environment-pair-direction-20261102/starting-modules/env-pair-audit-reference.spv" ENV_PAIR_AUDIT_REF_SPV="${GG_CONNECTION_DIR}/env-pair-audit-reference.spv"
      ENV_VIS_TEST_TRACE_SPV="${ENV_VIS_TEST_TRACE}" ENV_VIS_TEST_RESOLVE_SPV="${ENV_VIS_TEST_RESOLVE}")
    add_executable(TestVulkanEnvironmentLeafFieldTiming RHI/Core/TestVulkanEnvironmentLeafFieldTiming.cpp)
    target_include_directories(TestVulkanEnvironmentLeafFieldTiming PRIVATE ${CMAKE_SOURCE_DIR} ${CMAKE_SOURCE_DIR}/Engine ${CMAKE_SOURCE_DIR}/Engine/Common)
    target_link_libraries(TestVulkanEnvironmentLeafFieldTiming PRIVATE Engine)
    target_compile_definitions(TestVulkanEnvironmentLeafFieldTiming PRIVATE ENABLE_VULKAN=1 ENV_FIELD_PROD_SPV="${ENV_LEAF_FIELD_DIR}/leaf-field-production.spv" ENV_VIS_TEST_TRACE_SPV="${ENV_VIS_TEST_TRACE}" ENV_VIS_TEST_RESOLVE_SPV="${ENV_VIS_TEST_RESOLVE}")
    foreach(target TestVulkanEnvironmentLeafField TestVulkanEnvironmentLeafFieldTiming)
        if(CMAKE_CXX_COMPILER_ID MATCHES "Clang|GNU")
            target_compile_options(${target} PRIVATE -fno-fast-math)
        endif()
        set_target_properties(${target} PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/Tests/UnitTests)
    endforeach()
endif()

# Sidecar negative controls use the identical frozen audit shader and PBVH.
if(ENABLE_VULKAN)
    foreach(mode ForceProposal InvalidIndex)
        add_executable(TestVulkanEnvironmentLeafField${mode} RHI/Core/TestVulkanEnvironmentLeafField.cpp)
        target_include_directories(TestVulkanEnvironmentLeafField${mode} PRIVATE ${CMAKE_SOURCE_DIR} ${CMAKE_SOURCE_DIR}/Engine ${CMAKE_SOURCE_DIR}/Engine/Common)
        target_link_libraries(TestVulkanEnvironmentLeafField${mode} PRIVATE Engine)
        target_compile_definitions(TestVulkanEnvironmentLeafField${mode} PRIVATE ENABLE_VULKAN=1 ENV_FIELD_AUDIT_SPV="${ENV_LEAF_FIELD_DIR}/leaf-field-audit.spv"
          ENV_PAIR_AUDIT_OLD_REF_SPV="${CMAKE_SOURCE_DIR}/Docs/reports/primal-environment-pair-direction-20261102/starting-modules/env-pair-audit-reference.spv" ENV_PAIR_AUDIT_REF_SPV="${GG_CONNECTION_DIR}/env-pair-audit-reference.spv"
          ENV_VIS_TEST_TRACE_SPV="${ENV_VIS_TEST_TRACE}" ENV_VIS_TEST_RESOLVE_SPV="${ENV_VIS_TEST_RESOLVE}")
        if(mode STREQUAL "ForceProposal")
            target_compile_definitions(TestVulkanEnvironmentLeafField${mode} PRIVATE ENV_FIELD_FORCE_PROPOSAL=1)
        else()
            target_compile_definitions(TestVulkanEnvironmentLeafField${mode} PRIVATE ENV_FIELD_INVALID_INDEX=1)
        endif()
        if(CMAKE_CXX_COMPILER_ID MATCHES "Clang|GNU")
            target_compile_options(TestVulkanEnvironmentLeafField${mode} PRIVATE -fno-fast-math)
        endif()
        set_target_properties(TestVulkanEnvironmentLeafField${mode} PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/Tests/UnitTests)
    endforeach()
endif()

# Fixed-asset CPU certificate; explicit test target requires local Sponza cache.
if(ENABLE_VULKAN)
    add_executable(TestEnvironmentHybridCertificate RHI/Core/TestEnvironmentHybridCertificate.cpp)
    target_include_directories(TestEnvironmentHybridCertificate PRIVATE ${CMAKE_SOURCE_DIR} ${CMAKE_SOURCE_DIR}/Engine ${CMAKE_SOURCE_DIR}/Engine/Common)
    target_link_libraries(TestEnvironmentHybridCertificate PRIVATE Engine)
    if(CMAKE_CXX_COMPILER_ID MATCHES "Clang|GNU")
        target_compile_options(TestEnvironmentHybridCertificate PRIVATE -fno-fast-math)
    endif()
    set_target_properties(TestEnvironmentHybridCertificate PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/Tests/UnitTests)
endif()

# R9: Agility runtime DLL staging for every exe in this directory (per-exe
# $<TARGET_FILE_DIR> follows the multi-config per-config subdirectory that
# hard-coded roots missed; no-op on non-Windows trees). Defined in
# Engine/CMakeLists.txt which configures before this directory.
get_directory_property(PRIMAL_UNIT_TEST_TARGETS BUILDSYSTEM_TARGETS)
foreach(_primal_ut ${PRIMAL_UNIT_TEST_TARGETS})
    primal_stage_d3d12_agility(${_primal_ut})
endforeach()
# Regression for the former same-name prism::graphics::InstanceData ODR
# collision (96-byte forward payload vs 192-byte scene snapshot payload).
add_executable(TestInstanceDataODR
    Graphics/TestInstanceDataODR.cpp
    Graphics/InstanceDataODRForwardFirst.cpp
    Graphics/InstanceDataODRSnapshotFirst.cpp
)
target_include_directories(TestInstanceDataODR PRIVATE ${CMAKE_SOURCE_DIR} ${CMAKE_SOURCE_DIR}/Engine)
add_test(NAME UnitInstanceDataODR COMMAND TestInstanceDataODR)
set_target_properties(TestInstanceDataODR PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/Tests/UnitTests
)

# Native Dawn host selection is CPU-only; no GPU or Engine linkage required.
add_executable(UnitDawnProbeSchedule Graphics/TestDawnProbeSchedule.cpp)
target_include_directories(UnitDawnProbeSchedule PRIVATE ${CMAKE_SOURCE_DIR})
if(CMAKE_CXX_COMPILER_ID MATCHES "Clang|GNU")
    target_compile_options(UnitDawnProbeSchedule PRIVATE -fno-fast-math)
endif()
add_test(NAME UnitDawnProbeSchedule COMMAND UnitDawnProbeSchedule)

add_executable(UnitPlayerVisualWorkBudget ${CMAKE_SOURCE_DIR}/Testing/PlayerBudget/TestVisualWorkBudget.cpp)
target_include_directories(UnitPlayerVisualWorkBudget PRIVATE ${CMAKE_SOURCE_DIR})
add_test(NAME UnitPlayerVisualWorkBudget COMMAND UnitPlayerVisualWorkBudget)

add_executable(UnitPlayerInputStep ${CMAKE_SOURCE_DIR}/Testing/PlayerBudget/TestPlayerInputStep.cpp)
target_include_directories(UnitPlayerInputStep PRIVATE ${CMAKE_SOURCE_DIR})
add_test(NAME UnitPlayerInputStep COMMAND UnitPlayerInputStep)

set(fluid_tests Gas Liquid LiquidSurfaceMesh SmokeVolume Ocean OceanMesh OceanWaveMesh DamBreak WaterFountain CoupledWaterSphere DropImpact)
if(NOT DISABLE_PARTICLE_SYSTEM)
    list(APPEND fluid_tests Cache Session PointPlayback)
endif()
foreach(domain IN LISTS fluid_tests)
    add_executable(TestFluid${domain} Fluid/Test${domain}.cpp)
    target_include_directories(TestFluid${domain} PRIVATE ${CMAKE_SOURCE_DIR} ${CMAKE_SOURCE_DIR}/Engine ${CMAKE_SOURCE_DIR}/Engine/Common)
    target_link_libraries(TestFluid${domain} PRIVATE Engine)
    # These tests send NaN and infinity through the public solver interfaces.
    if(MSVC)
        target_compile_options(TestFluid${domain} PRIVATE /fp:precise)
    else()
        target_compile_options(TestFluid${domain} PRIVATE -fno-fast-math -ffp-contract=off)
    endif()
    add_test(NAME UnitFluid${domain} COMMAND TestFluid${domain})
endforeach()

if(NOT DISABLE_PARTICLE_SYSTEM)
    add_executable(TestRuntimeClockPhysicsFluid Fluid/TestRuntimeClockPhysicsFluid.cpp)
    target_include_directories(TestRuntimeClockPhysicsFluid PRIVATE ${CMAKE_SOURCE_DIR} ${CMAKE_SOURCE_DIR}/Engine ${CMAKE_SOURCE_DIR}/Engine/Common)
    target_link_libraries(TestRuntimeClockPhysicsFluid PRIVATE Engine)
    add_test(NAME UnitRuntimeClockPhysicsFluid COMMAND TestRuntimeClockPhysicsFluid)
endif()

add_executable(UnitTransformHierarchy Components/TestTransformHierarchy.cpp)
target_include_directories(UnitTransformHierarchy PRIVATE ${CMAKE_SOURCE_DIR}/Engine ${CMAKE_SOURCE_DIR}/Engine/Common)
target_link_libraries(UnitTransformHierarchy PRIVATE Engine)
add_test(NAME UnitTransformHierarchy COMMAND UnitTransformHierarchy)

add_executable(UnitHierarchyPhysics ${CMAKE_SOURCE_DIR}/Testing/RuntimeClockS1/TestHierarchyPhysics.cpp)
target_include_directories(UnitHierarchyPhysics PRIVATE ${CMAKE_SOURCE_DIR}/Engine ${CMAKE_SOURCE_DIR}/Engine/Common)
target_link_libraries(UnitHierarchyPhysics PRIVATE Engine)
add_test(NAME UnitHierarchyPhysics COMMAND UnitHierarchyPhysics)

if(APPLE AND NOT IOS)
    add_executable(TestMetalAnalyticLightVisibility RHI/Core/TestMetalAnalyticLightVisibility.cpp)
    target_include_directories(TestMetalAnalyticLightVisibility PRIVATE
        ${CMAKE_SOURCE_DIR} ${CMAKE_SOURCE_DIR}/Engine ${CMAKE_SOURCE_DIR}/Engine/Common)
    target_link_libraries(TestMetalAnalyticLightVisibility PRIVATE Engine)
    target_compile_definitions(TestMetalAnalyticLightVisibility PRIVATE
        METAL_ANALYTIC_LIGHT_TEST_MSL="${CMAKE_SOURCE_DIR}/EngineTest/shaders/Metal/AnalyticLightVisibility.metal"
        METAL_SHADER_ROOT="${CMAKE_SOURCE_DIR}/Engine/Graphics/Metal/shaders")
    set_target_properties(TestMetalAnalyticLightVisibility PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/Tests/UnitTests)
    add_test(NAME TestMetalAnalyticLightVisibility COMMAND TestMetalAnalyticLightVisibility)
endif()

if(WIN32 AND ENABLE_D3D12)
    add_executable(TestD3D12AnalyticLightVisibility RHI/Core/TestD3D12AnalyticLightVisibility.cpp)
    target_include_directories(TestD3D12AnalyticLightVisibility PRIVATE
        ${CMAKE_SOURCE_DIR} ${CMAKE_SOURCE_DIR}/Engine ${CMAKE_SOURCE_DIR}/Engine/Common)
    target_link_libraries(TestD3D12AnalyticLightVisibility PRIVATE Engine)
    target_compile_definitions(TestD3D12AnalyticLightVisibility PRIVATE
        ENABLE_D3D12=1
        D3D12_SHADER_ROOT="${CMAKE_SOURCE_DIR}/EngineTest/shaders/d3d12")
    set_target_properties(TestD3D12AnalyticLightVisibility PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/Tests/UnitTests)
    if(COMMAND primal_stage_d3d12_agility)
        primal_stage_d3d12_agility(TestD3D12AnalyticLightVisibility)
    endif()
    add_test(NAME TestD3D12AnalyticLightVisibility COMMAND TestD3D12AnalyticLightVisibility)
    add_test(NAME TestD3D12RecordingUpload COMMAND TestD3D12AnalyticLightVisibility --upload-only)
    set_tests_properties(TestD3D12RecordingUpload PROPERTIES
        ENVIRONMENT "PRIMAL_D3D12_VALIDATION=1;PRIMAL_D3D12_ERROR_LOG=1;PRIMAL_D3D12_WARP=0"
        FAIL_REGULAR_EXPRESSION "D3D12:validation[^\n]*severity=(ERROR|CORRUPTION);DXGI_ERROR_DEVICE_;ID3D12InfoQueue unavailable")
endif()

# ---- runtime-ui S1: Engine/UI Headless（布局/命中/文档/诊断）----
set(UI_RUNTIME_SOURCES
    ${CMAKE_SOURCE_DIR}/Engine/UI/UiDocument.cpp
    ${CMAKE_SOURCE_DIR}/Engine/UI/UiLayoutEngine.cpp
    ${CMAKE_SOURCE_DIR}/Engine/UI/UiFontAtlas.cpp
    ${CMAKE_SOURCE_DIR}/Engine/UI/UiDrawList.cpp
    ${CMAKE_SOURCE_DIR}/Engine/UI/UiInput.cpp
    ${CMAKE_SOURCE_DIR}/Engine/UI/UiRuntime.cpp
    ${CMAKE_SOURCE_DIR}/Engine/UI/UiSoftwareRaster.cpp
    ${CMAKE_SOURCE_DIR}/Engine/UI/UiImageStore.cpp
    ${CMAKE_SOURCE_DIR}/Engine/UI/UiEvaluator.cpp
    ${CMAKE_SOURCE_DIR}/Engine/UI/UiWorldAnchor.cpp
    ${CMAKE_SOURCE_DIR}/Engine/UI/UiTheme.cpp
    ${CMAKE_SOURCE_DIR}/Engine/UI/UiComponent.cpp
)
add_executable(UnitTestUiRuntime
    UI/TestUiRuntime.cpp
    ${UI_RUNTIME_SOURCES}
)
target_include_directories(UnitTestUiRuntime PRIVATE
    ${CMAKE_SOURCE_DIR}
    ${CMAKE_SOURCE_DIR}/Engine
    ${CMAKE_SOURCE_DIR}/third_party/stb)
add_test(NAME UnitTestUiRuntime COMMAND UnitTestUiRuntime
    "${CMAKE_SOURCE_DIR}/Testing/RuntimeUI/fixtures/hud_s1.pui.json")
set_target_properties(UnitTestUiRuntime PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/Tests/UnitTests)

# ---- runtime-ui S2: 绑定求值 / 脏标 / 事件 ----
add_executable(UnitTestUiEvaluator
    UI/TestUiEvaluator.cpp
    ${UI_RUNTIME_SOURCES}
)
target_include_directories(UnitTestUiEvaluator PRIVATE
    ${CMAKE_SOURCE_DIR}
    ${CMAKE_SOURCE_DIR}/Engine
    ${CMAKE_SOURCE_DIR}/third_party/stb)
add_test(NAME UnitTestUiEvaluator COMMAND UnitTestUiEvaluator)
set_target_properties(UnitTestUiEvaluator PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/Tests/UnitTests)

add_executable(UnitTestUiWorldAnchor
    UI/TestUiWorldAnchor.cpp
    ${UI_RUNTIME_SOURCES}
)
target_include_directories(UnitTestUiWorldAnchor PRIVATE
    ${CMAKE_SOURCE_DIR}
    ${CMAKE_SOURCE_DIR}/Engine
    ${CMAKE_SOURCE_DIR}/third_party/stb)
add_test(NAME UnitTestUiWorldAnchor COMMAND UnitTestUiWorldAnchor)
set_target_properties(UnitTestUiWorldAnchor PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/Tests/UnitTests)

# ---- runtime-ui S2: 焦点 / TextInput / 手柄预留 ----
add_executable(UnitTestUiFocus
    UI/TestUiFocus.cpp
    ${UI_RUNTIME_SOURCES}
)
target_include_directories(UnitTestUiFocus PRIVATE
    ${CMAKE_SOURCE_DIR}
    ${CMAKE_SOURCE_DIR}/Engine
    ${CMAKE_SOURCE_DIR}/third_party/stb)
add_test(NAME UnitTestUiFocus COMMAND UnitTestUiFocus)
set_target_properties(UnitTestUiFocus PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/Tests/UnitTests)

# ---- runtime-ui S3: 主题 / 可复用组件 ----
add_executable(UnitTestUiTheme
    UI/TestUiTheme.cpp
    ${UI_RUNTIME_SOURCES}
)
target_include_directories(UnitTestUiTheme PRIVATE
    ${CMAKE_SOURCE_DIR}
    ${CMAKE_SOURCE_DIR}/Engine
    ${CMAKE_SOURCE_DIR}/third_party/stb)
add_test(NAME UnitTestUiTheme COMMAND UnitTestUiTheme)
set_tests_properties(UnitTestUiTheme PROPERTIES WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}")
set_target_properties(UnitTestUiTheme PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/Tests/UnitTests)

# ---- runtime-ui: Image / NineSlice 切图采样 ----
add_executable(UnitTestUiImageSampling
    UI/TestUiImageSampling.cpp
    ${UI_RUNTIME_SOURCES}
)
target_include_directories(UnitTestUiImageSampling PRIVATE
    ${CMAKE_SOURCE_DIR}
    ${CMAKE_SOURCE_DIR}/Engine
    ${CMAKE_SOURCE_DIR}/third_party/stb)
add_test(NAME UnitTestUiImageSampling COMMAND UnitTestUiImageSampling)
set_target_properties(UnitTestUiImageSampling PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/Tests/UnitTests)

# ---- runtime-ui S1: PlayerWindowHost 契约（Headless；可选 --native）----
set(PWH_TEST_SOURCES
    Platform/TestPlayerWindowHost.cpp
    ${CMAKE_SOURCE_DIR}/Engine/Platform/PlayerWindowHost.cpp
)
if(WIN32)
    list(APPEND PWH_TEST_SOURCES ${CMAKE_SOURCE_DIR}/Engine/Platform/PlayerWindowHostWin32.cpp)
elseif(APPLE AND NOT IOS)
    list(APPEND PWH_TEST_SOURCES ${CMAKE_SOURCE_DIR}/Engine/Platform/PlayerWindowHostAppKit.mm)
elseif(UNIX AND NOT APPLE)
    list(APPEND PWH_TEST_SOURCES ${CMAKE_SOURCE_DIR}/Engine/Platform/PlayerWindowHostLinux.cpp)
endif()
add_executable(UnitTestPlayerWindowHost ${PWH_TEST_SOURCES})
target_include_directories(UnitTestPlayerWindowHost PRIVATE
    ${CMAKE_SOURCE_DIR} ${CMAKE_SOURCE_DIR}/Engine)
if(WIN32)
    target_link_libraries(UnitTestPlayerWindowHost PRIVATE user32 gdi32 imm32)
elseif(APPLE AND NOT IOS)
    set_source_files_properties(
        ${CMAKE_SOURCE_DIR}/Engine/Platform/PlayerWindowHostAppKit.mm
        PROPERTIES LANGUAGE CXX COMPILE_FLAGS "-x objective-c++ -fobjc-arc")
    target_link_libraries(UnitTestPlayerWindowHost PRIVATE
        "-framework Cocoa" "-framework AppKit" "-framework Foundation")
elseif(UNIX AND NOT APPLE)
    find_package(X11 REQUIRED)
    target_link_libraries(UnitTestPlayerWindowHost PRIVATE ${X11_LIBRARIES} ${CMAKE_DL_LIBS})
endif()
add_test(NAME UnitTestPlayerWindowHost COMMAND UnitTestPlayerWindowHost)
set_target_properties(UnitTestPlayerWindowHost PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/Tests/UnitTests)

# The resource manager fixture uses a mock RHI device.
add_executable(TestNaniteResourceManager Nanite/TestNaniteResourceManager.cpp)
target_include_directories(TestNaniteResourceManager PRIVATE ${CMAKE_SOURCE_DIR})
target_link_libraries(TestNaniteResourceManager PRIVATE Engine)
add_test(NAME TestNaniteResourceManager COMMAND TestNaniteResourceManager)

# ---- character-animation S1: 动画运行时（FK/CPU 蒙皮/注册表/组件）----
add_executable(UnitTestAnimationRuntime
    Animation/TestAnimationRuntime.cpp
)
target_link_libraries(UnitTestAnimationRuntime PRIVATE Engine)
add_test(NAME UnitTestAnimationRuntime COMMAND UnitTestAnimationRuntime)

# One GPU parity fixture, with a separate CTest for every configured backend.
if((APPLE AND NOT IOS) OR ENABLE_VULKAN OR ENABLE_D3D12 OR (ENABLE_WEBGPU AND TARGET webgpu_dawn))
    add_executable(UnitTestMetalAnimationSkinning Animation/TestMetalAnimationSkinning.cpp)
    target_include_directories(UnitTestMetalAnimationSkinning PRIVATE
        ${CMAKE_SOURCE_DIR} ${CMAKE_SOURCE_DIR}/Engine ${CMAKE_SOURCE_DIR}/Engine/Common)
    target_link_libraries(UnitTestMetalAnimationSkinning PRIVATE Engine)
    set_target_properties(UnitTestMetalAnimationSkinning PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/Tests/UnitTests)
    if(APPLE AND NOT IOS)
        add_test(NAME UnitTestMetalAnimationSkinning COMMAND UnitTestMetalAnimationSkinning metal)
    endif()
    if(ENABLE_VULKAN)
        add_test(NAME UnitTestVulkanAnimationSkinning COMMAND UnitTestMetalAnimationSkinning vulkan)
    endif()
    if(ENABLE_D3D12)
        add_test(NAME UnitTestD3D12AnimationSkinning COMMAND UnitTestMetalAnimationSkinning d3d12)
        primal_stage_d3d12_agility(UnitTestMetalAnimationSkinning)
    endif()
    if(ENABLE_WEBGPU AND TARGET webgpu_dawn AND NOT EMSCRIPTEN)
        add_test(NAME UnitTestDawnAnimationSkinning COMMAND UnitTestMetalAnimationSkinning dawn)
    endif()
endif()

# ---- character-animation S2: IK（源未入库时跳过，避免 runtime-ui CI configure 失败）----
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/Animation/TestIK.cpp")
    add_executable(UnitTestIK Animation/TestIK.cpp)
    target_link_libraries(UnitTestIK PRIVATE Engine)
    add_test(NAME UnitTestIK COMMAND UnitTestIK)
endif()

# ---- character-animation S3-T3.1: .panim.json 分层 / Crossfade / 事件 ----
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/Animation/TestAnimLayer.cpp")
    add_executable(UnitTestAnimLayer Animation/TestAnimLayer.cpp)
    target_link_libraries(UnitTestAnimLayer PRIVATE Engine)
    add_test(NAME UnitTestAnimLayer COMMAND UnitTestAnimLayer)
endif()

# ---- character-animation S3-T3.3: 烘焙 glTF 导出 + 重导入对账（跨平台纯函数）----
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/Animation/TestAnimGltf.cpp")
    add_executable(UnitTestAnimGltf Animation/TestAnimGltf.cpp)
    target_link_libraries(UnitTestAnimGltf PRIVATE Engine)
    add_test(NAME UnitTestAnimGltf COMMAND UnitTestAnimGltf)
endif()

# ---- character-animation S4-B4.3: 烘焙姿态运动学自检（穿地 / 限位 / 抽搐；跨平台纯函数）----
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/Animation/TestAnimKinematics.cpp")
    add_executable(UnitTestAnimKinematics Animation/TestAnimKinematics.cpp)
    target_link_libraries(UnitTestAnimKinematics PRIVATE Engine)
    add_test(NAME UnitTestAnimKinematics COMMAND UnitTestAnimKinematics)

    add_executable(UnitTestAnimWorldResume Animation/TestAnimWorldResume.cpp)
    target_link_libraries(UnitTestAnimWorldResume PRIVATE Engine)
    add_test(NAME UnitTestAnimWorldResume COMMAND UnitTestAnimWorldResume)
endif()

# ---- P0 跨后端基线：帧时采集故障注入、D3D12 时间戳中立核、Metal 真机 encoder 计时 ----
add_executable(UnitRHIFrameTelemetry RHI/TestRHIFrameTelemetry.cpp)
target_include_directories(UnitRHIFrameTelemetry PRIVATE
    ${CMAKE_SOURCE_DIR} ${CMAKE_SOURCE_DIR}/Engine ${CMAKE_SOURCE_DIR}/Engine/Common)
target_link_libraries(UnitRHIFrameTelemetry PRIVATE Engine)
add_test(NAME UnitRHIFrameTelemetry COMMAND UnitRHIFrameTelemetry)
set_target_properties(UnitRHIFrameTelemetry PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/Tests/UnitTests)

add_executable(UnitD3D12TimestampLogic RHI/D3D12/TestD3D12TimestampLogic.cpp)
target_include_directories(UnitD3D12TimestampLogic PRIVATE
    ${CMAKE_SOURCE_DIR} ${CMAKE_SOURCE_DIR}/Engine ${CMAKE_SOURCE_DIR}/Engine/Common)
target_link_libraries(UnitD3D12TimestampLogic PRIVATE Engine)
add_test(NAME UnitD3D12TimestampLogic COMMAND UnitD3D12TimestampLogic)
set_target_properties(UnitD3D12TimestampLogic PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/Tests/UnitTests)

add_executable(UnitDawnDeviceLimits RHI/Dawn/TestDawnDeviceLimits.cpp)
target_include_directories(UnitDawnDeviceLimits PRIVATE
    ${CMAKE_SOURCE_DIR} ${CMAKE_SOURCE_DIR}/Engine ${CMAKE_SOURCE_DIR}/Engine/Common)
add_test(NAME UnitDawnDeviceLimits COMMAND UnitDawnDeviceLimits)
set_target_properties(UnitDawnDeviceLimits PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/Tests/UnitTests)

if(APPLE AND NOT IOS)
    add_executable(UnitMetalEncoderTimingGpu Graphics/Metal/TestMetalEncoderTiming.cpp)
    target_include_directories(UnitMetalEncoderTimingGpu PRIVATE
        ${CMAKE_SOURCE_DIR} ${CMAKE_SOURCE_DIR}/Engine ${CMAKE_SOURCE_DIR}/Engine/Common)
    target_link_libraries(UnitMetalEncoderTimingGpu PRIVATE
        Engine "-framework Metal" "-framework MetalKit" "-framework Foundation")
    add_test(NAME UnitMetalEncoderTimingGpu COMMAND UnitMetalEncoderTimingGpu)
    set_target_properties(UnitMetalEncoderTimingGpu PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/Tests/UnitTests)
endif()

if(WIN32 AND ENABLE_D3D12)
    add_executable(UnitD3D12TimestampGpu RHI/D3D12/TestD3D12TimestampGpu.cpp)
    target_include_directories(UnitD3D12TimestampGpu PRIVATE
        ${CMAKE_SOURCE_DIR}
        ${CMAKE_SOURCE_DIR}/Engine
        ${CMAKE_SOURCE_DIR}/Engine/Common
        "${CMAKE_SOURCE_DIR}/third_party/D3D12MemAlloc/include")
    target_compile_definitions(UnitD3D12TimestampGpu PRIVATE ENABLE_D3D12=1)
    target_link_libraries(UnitD3D12TimestampGpu PRIVATE Engine d3d12 dxgi)
    add_test(NAME UnitD3D12TimestampGpu COMMAND UnitD3D12TimestampGpu)
    set_target_properties(UnitD3D12TimestampGpu PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/Tests/UnitTests)
endif()

if(ENABLE_VULKAN)
    find_package(Vulkan QUIET)
    if(Vulkan_FOUND AND EXISTS "${CMAKE_SOURCE_DIR}/Tools/RenderBaseline/vulkan_lavapipe_offscreen_smoke.cpp")
        add_executable(UnitVulkanOffscreenSmoke ${CMAKE_SOURCE_DIR}/Tools/RenderBaseline/vulkan_lavapipe_offscreen_smoke.cpp)
        target_link_libraries(UnitVulkanOffscreenSmoke PRIVATE Vulkan::Vulkan)
        add_test(NAME UnitVulkanOffscreenSmoke COMMAND UnitVulkanOffscreenSmoke --prefer-hardware)
        set_target_properties(UnitVulkanOffscreenSmoke PROPERTIES
            RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/Tests/UnitTests)
    endif()
endif()

# GPU regression for the optional P1 stable compaction candidate. The test
# compiles the candidate WGSL to a private SPIR-V module (or reads the candidate
# Metal source) and invokes both production entrypoints through the platform
# RHI. CTest labels let GPU runners select the backend explicitly.
if(ENABLE_VULKAN OR (APPLE AND NOT IOS))
    add_executable(TestStableClusterCompaction RHI/Core/TestStableClusterCompaction.cpp)
    target_include_directories(TestStableClusterCompaction PRIVATE
        ${CMAKE_SOURCE_DIR} ${CMAKE_SOURCE_DIR}/Engine ${CMAKE_SOURCE_DIR}/Engine/Common)
    target_link_libraries(TestStableClusterCompaction PRIVATE Engine)
    set_target_properties(TestStableClusterCompaction PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/Tests/UnitTests)

    if(ENABLE_VULKAN)
        set(STABLE_COMPACTION_TEST_SPV
            "${CMAKE_CURRENT_BINARY_DIR}/StableClusterCompaction/GPUCullingPipeline.spv")
        set(STABLE_COMPACTION_WGSL
            "${CMAKE_SOURCE_DIR}/Engine/Graphics/Dawn/shaders/Nanite/GPUCullingPipeline.wgsl")
        set(compile_culling "${CMAKE_SOURCE_DIR}/scripts/compile_culling_spv.py")
        add_custom_command(OUTPUT "${STABLE_COMPACTION_TEST_SPV}"
            COMMAND ${CMAKE_COMMAND} -E make_directory
                    "${CMAKE_CURRENT_BINARY_DIR}/StableClusterCompaction"
            COMMAND "${Python3_EXECUTABLE}" "${compile_culling}" "${PRIMAL_NAGA}"
                    "${STABLE_COMPACTION_WGSL}" "${STABLE_COMPACTION_TEST_SPV}"
            DEPENDS "${compile_culling}" "${STABLE_COMPACTION_WGSL}"
            VERBATIM)
        add_custom_target(StableClusterCompactionShader DEPENDS "${STABLE_COMPACTION_TEST_SPV}")
        add_dependencies(TestStableClusterCompaction StableClusterCompactionShader)
        target_compile_definitions(TestStableClusterCompaction PRIVATE
            ENABLE_VULKAN=1
            STABLE_COMPACTION_VULKAN_SPV="${STABLE_COMPACTION_TEST_SPV}")
        add_test(NAME TestStableClusterCompactionVulkan
            COMMAND TestStableClusterCompaction vulkan)
        add_test(NAME TestClusterExpansionVulkan
            COMMAND TestStableClusterCompaction vulkan expand)
        add_test(NAME TestStageB1CullingVulkan COMMAND TestStableClusterCompaction vulkan b1)
        set_tests_properties(TestStableClusterCompactionVulkan TestClusterExpansionVulkan TestStageB1CullingVulkan PROPERTIES
            RUN_SERIAL TRUE
            WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}"
            LABELS "gpu;vulkan;stable-compaction")
    endif()

    if(APPLE AND NOT IOS)
        target_link_libraries(TestStableClusterCompaction PRIVATE
            "-framework Metal" "-framework Foundation")
        target_compile_definitions(TestStableClusterCompaction PRIVATE
            STABLE_COMPACTION_METAL_SOURCE="${CMAKE_SOURCE_DIR}/EngineTest/shaders/GPUCullingPipeline.metal")
        add_test(NAME TestStableClusterCompactionMetal
            COMMAND TestStableClusterCompaction metal)
        add_test(NAME TestClusterExpansionMetal
            COMMAND TestStableClusterCompaction metal expand)
        add_test(NAME TestStageB1CullingMetal COMMAND TestStableClusterCompaction metal b1)
        set_tests_properties(TestStableClusterCompactionMetal TestClusterExpansionMetal TestStageB1CullingMetal PROPERTIES
            RUN_SERIAL TRUE
            WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}"
            LABELS "gpu;metal;stable-compaction")
    endif()
endif()

# GPU exact-oracle regression for runtime ClusterGroup DAG + 4-way BVH traversal
if((ENABLE_VULKAN OR (APPLE AND NOT IOS)) AND TARGET contenttools_cluster_dag AND TARGET ContentTools)
    add_executable(TestClusterDagGpu RHI/Core/TestClusterDagGpu.cpp)
    target_include_directories(TestClusterDagGpu PRIVATE
        ${CMAKE_SOURCE_DIR} ${CMAKE_SOURCE_DIR}/Engine ${CMAKE_SOURCE_DIR}/Engine/Common
        ${CMAKE_SOURCE_DIR}/ContentTools)
    target_link_libraries(TestClusterDagGpu PRIVATE Engine contenttools_cluster_dag ContentTools)
    set_target_properties(TestClusterDagGpu PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/Tests/UnitTests)

    if(ENABLE_VULKAN)
        set(CLUSTER_DAG_TEST_SPV
            "${CMAKE_CURRENT_BINARY_DIR}/ClusterDagGpu/ClusterDagTraversal.spv")
        set(CLUSTER_DAG_WGSL
            "${CMAKE_SOURCE_DIR}/Engine/Graphics/Dawn/shaders/Nanite/ClusterDagTraversal.wgsl")
        add_custom_command(OUTPUT "${CLUSTER_DAG_TEST_SPV}"
            COMMAND ${CMAKE_COMMAND} -E make_directory
                    "${CMAKE_CURRENT_BINARY_DIR}/ClusterDagGpu"
            COMMAND "${Python3_EXECUTABLE}" "${compile_wgsl}" "${PRIMAL_NAGA}"
                    "${CLUSTER_DAG_WGSL}" "${CLUSTER_DAG_TEST_SPV}"
            DEPENDS "${compile_wgsl}" "${CLUSTER_DAG_WGSL}"
            VERBATIM)
        add_custom_target(ClusterDagTraversalShader DEPENDS "${CLUSTER_DAG_TEST_SPV}")
        add_dependencies(TestClusterDagGpu ClusterDagTraversalShader)
        target_compile_definitions(TestClusterDagGpu PRIVATE
            ENABLE_VULKAN=1
            CLUSTER_DAG_VULKAN_SPV="${CLUSTER_DAG_TEST_SPV}")
        add_test(NAME TestClusterDagGpuVulkan COMMAND TestClusterDagGpu vulkan)
        set_tests_properties(TestClusterDagGpuVulkan PROPERTIES
            RUN_SERIAL TRUE
            WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}"
            LABELS "gpu;vulkan;cluster-dag")
    endif()

    if(APPLE AND NOT IOS)
        # FBX SDK is linked as @executable_path/libfbxsdk.dylib by ContentTools.
        target_link_libraries(TestClusterDagGpu PRIVATE
            "-framework Metal" "-framework Foundation")
        target_compile_definitions(TestClusterDagGpu PRIVATE
            CLUSTER_DAG_METAL_SOURCE="${CMAKE_SOURCE_DIR}/EngineTest/shaders/ClusterDagTraversal.metal")
        add_test(NAME TestClusterDagGpuMetal COMMAND TestClusterDagGpu metal)
        set_tests_properties(TestClusterDagGpuMetal PROPERTIES
            RUN_SERIAL TRUE
            WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}"
            LABELS "gpu;metal;cluster-dag")
        set_property(TEST TestClusterDagGpuMetal PROPERTY ENVIRONMENT
            "DYLD_LIBRARY_PATH=$<TARGET_FILE_DIR:ContentTools>:$ENV{DYLD_LIBRARY_PATH}")
        if(ENABLE_VULKAN)
            set_property(TEST TestClusterDagGpuVulkan PROPERTY ENVIRONMENT
                "DYLD_LIBRARY_PATH=$<TARGET_FILE_DIR:ContentTools>:$ENV{DYLD_LIBRARY_PATH}")
        endif()
    endif()
endif()
