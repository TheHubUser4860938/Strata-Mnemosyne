cmake_minimum_required(VERSION 3.24)

# Do not read or package the user's expert history. Bind a pre-verified
# digest to this particular executable; a launch needs a disposable copy.
if(TRIO)
  set(output "${CMAKE_CURRENT_BINARY_DIR}/native-trio.json")
else()
  set(output "${CMAKE_CURRENT_BINARY_DIR}/native-carry.json")
endif()
file(REMOVE "${output}")
set(seed "$ENV{NC_PROFILE_SEED_SHA256}")
string(LENGTH "${seed}" length)
if(NOT length EQUAL 64 OR NOT seed MATCHES "^[0-9a-f]+$")
  message(FATAL_ERROR "Set NC_PROFILE_SEED_SHA256 to the verified lowercase expert seed SHA-256")
endif()
file(SHA256 "${ENGINE}" image)
configure_file("${CMAKE_CURRENT_LIST_DIR}/native-carry.json.in" "${output}" @ONLY)
