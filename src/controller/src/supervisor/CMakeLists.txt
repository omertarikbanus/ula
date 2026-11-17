set(SOURCES main.cc Supervisor.cc SupervisorStates.cc)

if(${COMPILE_ROBOT})
  set(ROBOTEXE robot)
  add_executable(${ROBOTEXE} ${SOURCES})
  target_link_libraries(${ROBOTEXE} robothw quadruped rtcore rtclient)
  set_target_properties(${ROBOTEXE} PROPERTIES
    INSTALL_RPATH_USE_LINK_PATH FALSE
  )
  install(TARGETS ${ROBOTEXE})
  file(GLOB binscript LIST_DIRECTORIES false ${CMAKE_CURRENT_SOURCE_DIR}/robot.sh)
  install(FILES ${binscript} DESTINATION bin PERMISSIONS OWNER_EXECUTE OWNER_READ GROUP_EXECUTE GROUP_READ)

endif()

if(${COMPILE_SIMULATION})
  set(SIMEXE simulation)
  add_executable(${SIMEXE} ${SOURCES})
  # Force local resolution of tinyxml2 symbols before mujoco's exported ones
  # by using whole-archive for quadruped and excluding mujoco's tinyxml2
  if(APPLE)
    # Use force_load on macOS to include all objects from the static library.
    target_link_options(${SIMEXE} PRIVATE "-Wl,-force_load,$<TARGET_FILE:quadruped>")
    target_link_libraries(${SIMEXE} quadruped mujocohw rtcore rtclient)
  else()
    target_link_libraries(${SIMEXE}
      -Wl,--whole-archive quadruped -Wl,--no-whole-archive
      mujocohw rtcore rtclient)
  endif()
  set_target_properties(${SIMEXE} PROPERTIES
    BUILD_RPATH "/usr/local/lib;${CMAKE_BINARY_DIR}/lib;\$ORIGIN/../lib"
    INSTALL_RPATH "/usr/local/lib;\$ORIGIN/../lib"
    INSTALL_RPATH_USE_LINK_PATH FALSE
  )

  install(TARGETS ${SIMEXE})
  file(GLOB binscript LIST_DIRECTORIES false ${CMAKE_CURRENT_SOURCE_DIR}/sim.sh)
  install(FILES ${binscript} DESTINATION bin PERMISSIONS OWNER_EXECUTE OWNER_READ GROUP_EXECUTE GROUP_READ)

endif()
