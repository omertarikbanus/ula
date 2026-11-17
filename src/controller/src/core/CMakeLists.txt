set(PROJECT_ROOT ${CMAKE_CURRENT_LIST_DIR}/../..)
get_filename_component(THIRD_PARTY_DIR "${PROJECT_ROOT}/../../third-party" ABSOLUTE)

file(GLOB_RECURSE CONTROL_SRC CONFIGURE_DEPENDS
    ${PROJECT_ROOT}/src/core/*.cc
    ${PROJECT_ROOT}/src/modules/*.cc
    ${PROJECT_ROOT}/src/estimators/*.cc
    ${PROJECT_ROOT}/src/parameters/*.cc
    ${PROJECT_ROOT}/src/dynamics/*.cc
    ${PROJECT_ROOT}/src/dynamics/*.cpp
    ${PROJECT_ROOT}/src/controllers/*.cpp
    ${PROJECT_ROOT}/src/input/*.cpp
    ${PROJECT_ROOT}/src/utilities/*.cpp
)

set(GOLDFARB_SRC
    ${THIRD_PARTY_DIR}/Goldfarb_Optimizer/Array.cc
    ${THIRD_PARTY_DIR}/Goldfarb_Optimizer/QuadProg++.cc
)
add_library(goldfarb_optimizer STATIC ${GOLDFARB_SRC})
target_include_directories(goldfarb_optimizer PUBLIC
    ${THIRD_PARTY_DIR}
    ${EIGEN3_INCLUDE_DIRS})

set(JCQP_SRC
    ${THIRD_PARTY_DIR}/JCQP/QpProblem.cpp
    ${THIRD_PARTY_DIR}/JCQP/ProblemGenerator.cpp
    ${THIRD_PARTY_DIR}/JCQP/eigenvalues.cpp
    ${THIRD_PARTY_DIR}/JCQP/CholeskyDenseSolver.cpp
    ${THIRD_PARTY_DIR}/JCQP/CholeskySparseSolver.cpp
    ${THIRD_PARTY_DIR}/JCQP/SparseMatrixMath.cpp
    ${THIRD_PARTY_DIR}/JCQP/amd/src/amd_1.c
    ${THIRD_PARTY_DIR}/JCQP/amd/src/amd_2.c
    ${THIRD_PARTY_DIR}/JCQP/amd/src/amd_aat.c
    ${THIRD_PARTY_DIR}/JCQP/amd/src/amd_control.c
    ${THIRD_PARTY_DIR}/JCQP/amd/src/amd_defaults.c
    ${THIRD_PARTY_DIR}/JCQP/amd/src/amd_info.c
    ${THIRD_PARTY_DIR}/JCQP/amd/src/amd_order.c
    ${THIRD_PARTY_DIR}/JCQP/amd/src/amd_post_tree.c
    ${THIRD_PARTY_DIR}/JCQP/amd/src/amd_postorder.c
    ${THIRD_PARTY_DIR}/JCQP/amd/src/amd_preprocess.c
    ${THIRD_PARTY_DIR}/JCQP/amd/src/amd_valid.c
    ${THIRD_PARTY_DIR}/JCQP/amd/src/SuiteSparse_config.c
)
add_library(jcqp STATIC ${JCQP_SRC})
target_include_directories(jcqp PUBLIC
    ${THIRD_PARTY_DIR}/JCQP
    ${THIRD_PARTY_DIR}/JCQP/amd/include)
target_link_libraries(jcqp PUBLIC pthread)

file(GLOB QPOASES_SRC ${THIRD_PARTY_DIR}/qpOASES/src/*.cpp)
add_library(qpoases STATIC ${QPOASES_SRC})
target_include_directories(qpoases PUBLIC ${THIRD_PARTY_DIR}/qpOASES/include)
target_compile_definitions(qpoases PUBLIC __NO_COPYRIGHT__)

set(OSQP_SRC
    ${THIRD_PARTY_DIR}/osqp/src/auxil.c
    ${THIRD_PARTY_DIR}/osqp/src/cs.c
    ${THIRD_PARTY_DIR}/osqp/src/ctrlc.c
    ${THIRD_PARTY_DIR}/osqp/src/kkt.c
    ${THIRD_PARTY_DIR}/osqp/src/lin_alg.c
    ${THIRD_PARTY_DIR}/osqp/src/lin_sys.c
    ${THIRD_PARTY_DIR}/osqp/src/osqp.c
    ${THIRD_PARTY_DIR}/osqp/src/polish.c
    ${THIRD_PARTY_DIR}/osqp/src/proj.c
    ${THIRD_PARTY_DIR}/osqp/src/scaling.c
    ${THIRD_PARTY_DIR}/osqp/src/util.c
    ${THIRD_PARTY_DIR}/osqp/lin_sys/lib_handler.c
    ${THIRD_PARTY_DIR}/osqp/lin_sys/direct/qdldl/qdldl_interface.c
    ${THIRD_PARTY_DIR}/osqp/lin_sys/direct/qdldl/qdldl_sources/src/qdldl.c
    ${THIRD_PARTY_DIR}/osqp/lin_sys/direct/qdldl/amd/src/amd_1.c
    ${THIRD_PARTY_DIR}/osqp/lin_sys/direct/qdldl/amd/src/amd_2.c
    ${THIRD_PARTY_DIR}/osqp/lin_sys/direct/qdldl/amd/src/amd_aat.c
    ${THIRD_PARTY_DIR}/osqp/lin_sys/direct/qdldl/amd/src/amd_control.c
    ${THIRD_PARTY_DIR}/osqp/lin_sys/direct/qdldl/amd/src/amd_defaults.c
    ${THIRD_PARTY_DIR}/osqp/lin_sys/direct/qdldl/amd/src/amd_info.c
    ${THIRD_PARTY_DIR}/osqp/lin_sys/direct/qdldl/amd/src/amd_order.c
    ${THIRD_PARTY_DIR}/osqp/lin_sys/direct/qdldl/amd/src/amd_post_tree.c
    ${THIRD_PARTY_DIR}/osqp/lin_sys/direct/qdldl/amd/src/amd_postorder.c
    ${THIRD_PARTY_DIR}/osqp/lin_sys/direct/qdldl/amd/src/amd_preprocess.c
    ${THIRD_PARTY_DIR}/osqp/lin_sys/direct/qdldl/amd/src/amd_valid.c
    ${THIRD_PARTY_DIR}/osqp/lin_sys/direct/qdldl/amd/src/SuiteSparse_config.c
)
add_library(osqp STATIC ${OSQP_SRC})
target_include_directories(osqp PUBLIC
    ${THIRD_PARTY_DIR}/osqp/include
    ${THIRD_PARTY_DIR}/osqp/lin_sys
    ${THIRD_PARTY_DIR}/osqp/lin_sys/direct/qdldl
    ${THIRD_PARTY_DIR}/osqp/lin_sys/direct/qdldl/qdldl_sources/include
    ${THIRD_PARTY_DIR}/osqp/lin_sys/direct/qdldl/amd/include)
target_link_libraries(osqp PUBLIC m)
if(UNIX AND NOT APPLE)
  target_link_libraries(osqp PUBLIC dl rt)
endif()

add_library(quadruped STATIC ${CONTROL_SRC})

if(NOT TARGET tinyxml2::tinyxml2)
  find_package(tinyxml2 CONFIG REQUIRED)
endif()

target_include_directories(quadruped PUBLIC
    ${PROJECT_ROOT}/include
    ${THIRD_PARTY_DIR}
    ${THIRD_PARTY_DIR}/qpOASES/include
    ${THIRD_PARTY_DIR}/JCQP
    ${THIRD_PARTY_DIR}/JCQP/amd/include
    ${THIRD_PARTY_DIR}/osqp/include
    ${THIRD_PARTY_DIR}/osqp/lin_sys
    ${THIRD_PARTY_DIR}/osqp/lin_sys/direct/qdldl
    ${THIRD_PARTY_DIR}/osqp/lin_sys/direct/qdldl/qdldl_sources/include
    ${THIRD_PARTY_DIR}/osqp/lin_sys/direct/qdldl/amd/include)

target_link_libraries(quadruped PUBLIC
    goldfarb_optimizer
    jcqp
    qpoases
    osqp
    tinyxml2::tinyxml2
    pthread
)

# RLPipelineRuntime.cc includes <mujoco/mujoco.h>. When simulation support is
# compiled, link the MuJoCo target (set up by src/hardware/mujocohw, added
# before this subdirectory) so quadruped inherits MuJoCo's include directories.
if(COMPILE_SIMULATION)
  # A system MuJoCo is found by src/hardware/mujocohw as a directory-scoped
  # IMPORTED target, so it is not visible here. Re-find it in this directory;
  # a source-built MuJoCo defines a real (globally visible) target and the
  # checks below pick that up instead.
  if(NOT TARGET mujoco::mujoco AND NOT TARGET mujoco)
    find_package(mujoco QUIET)
  endif()
  if(TARGET mujoco::mujoco)
    target_link_libraries(quadruped PUBLIC mujoco::mujoco)
  elseif(TARGET mujoco)
    target_link_libraries(quadruped PUBLIC mujoco)
  else()
    message(FATAL_ERROR "MuJoCo target not found for quadruped (expected `mujoco` or `mujoco::mujoco`).")
  endif()
endif()

install(TARGETS quadruped)
