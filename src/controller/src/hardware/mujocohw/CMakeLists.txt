set(SOURCES SimHW.cc MdlSimDriver.cc SimMotorHW.cc SimIMUHW.cc SimClockHW.cc )

add_library(mujocohw STATIC ${SOURCES})
# MdlSimDriver reads MdlConvexMPC's gait contact state to place the force
# onset, and that header pulls in the sparse MPC's JCQP includes.
target_include_directories(mujocohw PRIVATE ${THIRD_PARTY_DIR})
install(TARGETS mujocohw)

# Mujoco related section ==========================================================

message("Enabling MUJOCO simulation support")
if(NOT TARGET tinyxml2::tinyxml2)
  find_package(tinyxml2 CONFIG REQUIRED)
endif()
set(CMAKE_POLICY_DEFAULT_CMP0069 NEW) # INTERPROCEDURAL_OPTIMIZATION is enforced when enabled.
set(CMAKE_POLICY_DEFAULT_CMP0072 NEW) # Default to GLVND if available.

enable_language(C)
enable_language(CXX)
set(SAMPLE_STANDALONE ON)
list(APPEND CMAKE_MODULE_PATH "${PROJECT_SOURCE_DIR}/cmake")
# Prefer system GLFW and shared linkage for better compatibility with remote desktops.
set(MUJOCO_SAMPLES_USE_SYSTEM_GLFW ON CACHE BOOL "Use installed GLFW version." FORCE)
set(MUJOCO_EXTRAS_STATIC_GLFW OFF CACHE BOOL "Link MuJoCo against GLFW statically." FORCE)
if(UNIX AND NOT APPLE AND EXISTS "/usr/lib/x86_64-linux-gnu/cmake/glfw3/glfw3Config.cmake")
  # Help FindOrFetch locate distro-installed GLFW on Debian/Ubuntu multiarch paths.
  set(glfw3_DIR "/usr/lib/x86_64-linux-gnu/cmake/glfw3" CACHE PATH "Path to glfw3Config.cmake" FORCE)
endif()
include(SampleOptions)
include(SampleDependencies)

# no-unused is to prevent Eigen's compilation errors due to the no-unused warning combined with AVX
set(MUJOCO_SAMPLE_COMPILE_OPTIONS "${AVX_COMPILE_OPTIONS}" "${EXTRA_COMPILE_OPTIONS}" -Wno-unused)
set(MUJOCO_SAMPLE_LINK_OPTIONS "${EXTRA_LINK_OPTIONS}")
set(MUJOCO_LINK_TARGET "")
if(TARGET mujoco::mujoco)
  set(MUJOCO_LINK_TARGET mujoco::mujoco)
elseif(TARGET mujoco)
  set(MUJOCO_LINK_TARGET mujoco)
else()
  message(FATAL_ERROR "MuJoCo target not found (expected `mujoco` or `mujoco::mujoco`).")
endif()

target_compile_options(mujocohw PUBLIC ${MUJOCO_SAMPLE_COMPILE_OPTIONS}) 
target_link_libraries(mujocohw ${MUJOCO_LINK_TARGET} glfw Threads::Threads tinyxml2::tinyxml2)
target_link_options(mujocohw PRIVATE ${MUJOCO_SAMPLE_LINK_OPTIONS})

# Ensure locally-built GLFW shared library is available in the local install prefix.
if(TARGET glfw)
  get_target_property(GLFW_IS_IMPORTED glfw IMPORTED)
  if(NOT GLFW_IS_IMPORTED)
    install(TARGETS glfw DESTINATION lib)
  endif()
endif()

option(MUJOCO_ENABLE_OSMESA "Enable OSMesa offscreen backend support in simulation" OFF)
if(MUJOCO_ENABLE_OSMESA)
  find_library(OSMESA_LIBRARY NAMES OSMesa)
  if (OSMESA_LIBRARY)
    # Do not link libOSMesa: a load-time dependency exports OSMesaGetProcAddress
    # into the global symbol namespace, and MuJoCo's mjGladLoadGL picks that over
    # glXGetProcAddressARB, breaking windowed rendering. MdlSimDriver dlopens the
    # library instead, only when it actually renders offscreen.
    target_compile_definitions(mujocohw PRIVATE MDL_SIM_OSMESA=1)
    target_link_libraries(mujocohw ${CMAKE_DL_LIBS})
  endif()
endif()

# Ensure the MuJoCo shared library is available in the local install prefix.
install(FILES $<TARGET_FILE:${MUJOCO_LINK_TARGET}> DESTINATION lib)
