# Lab Y4: built twice, once with the SDK outside BitBake and once by a recipe that devtool writes.
cmake_minimum_required(VERSION 3.16)
project(gwcalc VERSION 1.0 LANGUAGES C)

include(GNUInstallDirs)
find_package(ZLIB REQUIRED)

add_executable(gwcalc gwcalc.c)
target_link_libraries(gwcalc PRIVATE ZLIB::ZLIB)
install(TARGETS gwcalc RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})
