cmake_minimum_required(VERSION 3.20)
project(StaticClusterDag LANGUAGES CXX)
get_filename_component(REPO "${CMAKE_CURRENT_SOURCE_DIR}/../.." ABSOLUTE)
set(MESHOPT_INSTALL OFF)
add_subdirectory("${REPO}/third_party/meshoptimizer" meshoptimizer)
add_executable(StaticClusterDag
    main.cpp
    "${REPO}/ContentTools/modules/cluster_dag/ClusterDag.cpp"
    "${REPO}/ContentTools/modules/cluster_dag/ClusterDagBvh.cpp"
)
target_compile_features(StaticClusterDag PRIVATE cxx_std_20)
target_include_directories(StaticClusterDag PRIVATE
    "${REPO}" "${REPO}/Engine" "${REPO}/Engine/Common" "${REPO}/ContentTools")
target_link_libraries(StaticClusterDag PRIVATE meshoptimizer)

include(CTest)
if(BUILD_TESTING)
    find_package(Python3 COMPONENTS Interpreter REQUIRED)
    add_executable(CheckStaticDagFile check_load.cpp "${REPO}/Engine/Graphics/Nanite/StaticDagFile.cpp")
    target_compile_features(CheckStaticDagFile PRIVATE cxx_std_20)
    target_include_directories(CheckStaticDagFile PRIVATE "${REPO}" "${REPO}/Engine" "${REPO}/Engine/Common")
    add_test(NAME UnitStaticClusterDag
        COMMAND "${Python3_EXECUTABLE}" -B "${CMAKE_CURRENT_SOURCE_DIR}/check.py" $<TARGET_FILE:StaticClusterDag>
                $<TARGET_FILE:CheckStaticDagFile>)
endif()
