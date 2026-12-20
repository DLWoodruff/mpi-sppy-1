###############################################################################
# mpi-sppy: MPI-based Stochastic Programming in PYthon
#
# Copyright (c) 2024, Lawrence Livermore National Security, LLC, Alliance for
# Sustainable Energy, LLC, The Regents of the University of California, et al.
# All rights reserved. Please see the files COPYRIGHT.md and LICENSE.md for
# full copyright and license information.
###############################################################################
# The pass dispatcher: its library, which knows no solver, and the
# mpisppy_dispatch Python module.
find_package(Threads REQUIRED)

add_library(dispatch_core STATIC dispatcher.cpp)
target_include_directories(dispatch_core PUBLIC ${PROJECT_SOURCE_DIR})
target_link_libraries(dispatch_core PUBLIC MPI::MPI_CXX Threads::Threads)

find_package(Python3 REQUIRED COMPONENTS Interpreter Development)
find_package(pybind11 REQUIRED)
pybind11_add_module(mpisppy_dispatch python/dispatch_bindings.cpp)
target_link_libraries(mpisppy_dispatch PRIVATE dispatch_core)

# As for aphfw_cpp (aphfw/python/CMakeLists.txt).
if(SKBUILD)
    set_target_properties(mpisppy_dispatch PROPERTIES INSTALL_RPATH_USE_LINK_PATH ON)
    install(TARGETS mpisppy_dispatch LIBRARY DESTINATION .)
endif()

if(APHFW_BUILD_TESTS)
    add_subdirectory(tests)
endif()
