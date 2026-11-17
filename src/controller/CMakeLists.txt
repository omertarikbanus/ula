cmake_minimum_required(VERSION 3.15)
project(quadcontrol)

option(DEBUG_ASAN "Enable ASAN debug option" OFF)
option(COMPILE_ROBOT "Enable compilation of robot code" ON)
option(COMPILE_SIMULATION "Enable compilation of simulation code" ON)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
add_definitions(-DEIGEN_DONT_VECTORIZE)
if(CMAKE_INSTALL_PREFIX_INITIALIZED_TO_DEFAULT)
  set(CMAKE_INSTALL_PREFIX ${CMAKE_CURRENT_SOURCE_DIR} CACHE PATH "install prefix" FORCE)
endif()

if ( "$ENV{RTROBOT_DIR}" STREQUAL "")
  message( FATAL_ERROR "Please set RTROBOT_DIR environment variable.")
else ()
  set(RTROBOT_DIR "$ENV{RTROBOT_DIR}")
endif()
# Out-of-tree rtrobot build dir (the rtrobot submodule is never written to).
if("$ENV{RTROBOT_BUILD_DIR}" STREQUAL "")
  set(RTROBOT_BUILD_DIR "${RTROBOT_DIR}/build")
else()
  set(RTROBOT_BUILD_DIR "$ENV{RTROBOT_BUILD_DIR}")
endif()
# Configure compilation flags
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} ${AUXFLAGS} -g -Wall -D_LINUX_ ")
set(CMAKE_EXE_LINKER_FLAGS "${CMAKE_EXE_LINKER_FLAGS} ${AUXFLAGS}")

include(CTest)

# Use proper include and link directories instead of injecting into compile flags
include_directories(${RTROBOT_DIR}/include)

# Locate rtrobot libraries even if they have not been installed into ${RTROBOT_DIR}/lib yet.
set(_rtrobot_candidate_dirs
    ${RTROBOT_BUILD_DIR}/src/rtcore
    ${RTROBOT_BUILD_DIR}/src/rtclient
    ${RTROBOT_DIR}/lib
    ${RTROBOT_DIR}/lib64
    ${RTROBOT_DIR}/build/lib
    ${RTROBOT_DIR}/build/src/rtcore
    ${RTROBOT_DIR}/build/src/rtclient
    ${RTROBOT_DIR}/out/build/src/rtcore
    ${RTROBOT_DIR}/out/build/src/rtclient
    ${RTROBOT_DIR}/out/build/noasan/src/rtcore
    ${RTROBOT_DIR}/out/build/noasan/src/rtclient
    ${RTROBOT_DIR}/out/install/lib
    ${RTROBOT_DIR}/out/install/lib64
)

set(RTROBOT_LIB_SEARCH_DIRS "")
foreach(_cand_dir IN LISTS _rtrobot_candidate_dirs)
  if(EXISTS "${_cand_dir}")
    list(APPEND RTROBOT_LIB_SEARCH_DIRS "${_cand_dir}")
  endif()
endforeach()
unset(_cand_dir)
unset(_rtrobot_candidate_dirs)

find_library(RTCORE_LIB NAMES rtcore HINTS ${RTROBOT_LIB_SEARCH_DIRS})
if(NOT RTCORE_LIB)
  message(FATAL_ERROR "Could not locate librtcore. Build/install rtrobot and ensure RTROBOT_DIR points to its root.")
endif()

find_library(RTCLIENT_LIB NAMES rtclient HINTS ${RTROBOT_LIB_SEARCH_DIRS})
if(NOT RTCLIENT_LIB)
  message(FATAL_ERROR "Could not locate librtclient. Build/install rtrobot and ensure RTROBOT_DIR points to its root.")
endif()

if(NOT TARGET rtcore)
  add_library(rtcore STATIC IMPORTED GLOBAL)
  set_target_properties(rtcore PROPERTIES
    IMPORTED_LOCATION "${RTCORE_LIB}"
    INTERFACE_INCLUDE_DIRECTORIES "${RTROBOT_DIR}/include"
  )
endif()

if(NOT TARGET rtclient)
  add_library(rtclient STATIC IMPORTED GLOBAL)
  set_target_properties(rtclient PROPERTIES
    IMPORTED_LOCATION "${RTCLIENT_LIB}"
    INTERFACE_INCLUDE_DIRECTORIES "${RTROBOT_DIR}/include"
  )
endif()

if(${DEBUG_ASAN})
  message("Forcing DEBUG compilation for ASAN")
  set(CMAKE_BUILD_TYPE Debug CACHE STRING "Set to debug" FORCE)
  set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -fsanitize=address")
else()
  message("Configuring WITHOUT ASAN")
  # Default to Release for fast simulation
  if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
    set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -O3")
  endif()
endif()

# Find Eigen3 for kinematics calculations
find_package(PkgConfig REQUIRED)
pkg_check_modules(EIGEN3 REQUIRED eigen3)
include_directories(${EIGEN3_INCLUDE_DIRS})

include_directories(${${CMAKE_PROJECT_NAME}_SOURCE_DIR}/include)

# Ubuntu 22.04 (dev container) ships libtinyxml2-dev without a CMake config file:
# provide tinyxml2::tinyxml2 via pkg-config and make later find_package(tinyxml2) a no-op.
find_package(tinyxml2 CONFIG QUIET)
if(NOT TARGET tinyxml2::tinyxml2)
  pkg_check_modules(TINYXML2 REQUIRED IMPORTED_TARGET GLOBAL tinyxml2)
  add_library(tinyxml2::tinyxml2 INTERFACE IMPORTED GLOBAL)
  target_link_libraries(tinyxml2::tinyxml2 INTERFACE PkgConfig::TINYXML2)
endif()

# Vendored libs live in the monorepo's top-level third-party/ (src/controller/../../third-party).
get_filename_component(THIRD_PARTY_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../../third-party" ABSOLUTE)

if (${COMPILE_ROBOT})
  add_subdirectory(src/hardware/robothw)
endif()

if (${COMPILE_SIMULATION})
  add_subdirectory(src/hardware/mujocohw)
endif()

add_subdirectory(src/core)
add_subdirectory(src/tests)

add_subdirectory(src/supervisor)
