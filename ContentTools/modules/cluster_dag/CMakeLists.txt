# Offline ClusterGroup DAG + 4-way BVH module (meshoptimizer v1.0).

add_library(contenttools_cluster_dag STATIC
    ClusterDag.h
    ClusterDag.cpp
    ClusterDagBvh.cpp
)

target_include_directories(contenttools_cluster_dag PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/../..
    ${CMAKE_SOURCE_DIR}/Engine
    ${CMAKE_SOURCE_DIR}/Engine/Common
    ${CMAKE_SOURCE_DIR}/third_party/meshoptimizer/src
)

target_compile_options(contenttools_cluster_dag PRIVATE
    $<$<NOT:$<CXX_COMPILER_ID:MSVC>>:
    -Wno-deprecated-declarations
    -Wno-unused-parameter
    -Wno-unused-variable
    >
)
