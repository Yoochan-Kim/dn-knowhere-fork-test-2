set(FETCHCONTENT_UPDATES_DISCONNECTED FALSE)
include(FetchContent)

if(GIT_BRANCH STREQUAL "main")
  set(DEFAULT_GIT_TAG "main")
else()
  set(DEFAULT_GIT_TAG "dev")
endif()

# This CMake fetches the Vdpu-related repository via `FetchContent` and builds the library.
# As Knowhere does not reference FAISS's CMake during its build, fetching and building are required.

find_package(glog REQUIRED)
find_package(gflags REQUIRED)

set(VDPU_DRIVER_GIT_REPO "https://github.com/dn-inc/vdpu-driver.git" CACHE STRING "Git repo for vdpu_driver")
set(VDPU_DRIVER_GIT_TAG "${DEFAULT_GIT_TAG}" CACHE STRING "Git tag or SHA for vdpu_driver")

set(RT_UTILS_GIT_REPO "https://github.com/dn-inc/rt-utils.git" CACHE STRING "Git repo for rt_utils")
set(RT_UTILS_GIT_TAG "${DEFAULT_GIT_TAG}" CACHE STRING "Git tag or SHA for rt_utils")

message(STATUS "Using vdpu_driver from: ${VDPU_DRIVER_GIT_REPO}@${VDPU_DRIVER_GIT_TAG}")
message(STATUS "Using rt_utils from: ${RT_UTILS_GIT_REPO}@${RT_UTILS_GIT_TAG}")

set(VDPU_DRIVER_BUILD_TESTS OFF CACHE BOOL "Disable testing for vdpu_driver" FORCE)
set(VDPU_MOCKUP ${VDPU_USE_MOCKUP})
set(RT_UTILS_BUILD_TESTS OFF CACHE BOOL "Disable testing for rt_utils" FORCE)

FetchContent_Declare(
  rt_utils
  GIT_REPOSITORY ${RT_UTILS_GIT_REPO}
  GIT_TAG ${RT_UTILS_GIT_TAG}
  DOWNLOAD_EXTRACT_TIMESTAMP TRUE)

FetchContent_Declare(
  vdpu_driver
  GIT_REPOSITORY ${VDPU_DRIVER_GIT_REPO}
  GIT_TAG ${VDPU_DRIVER_GIT_TAG}
  DOWNLOAD_EXTRACT_TIMESTAMP TRUE)

FetchContent_MakeAvailable(rt_utils vdpu_driver)

include_directories(
  ${vdpu_driver_SOURCE_DIR}
  ${vdpu_driver_SOURCE_DIR}/include
  ${rt_utils_SOURCE_DIR}
  ${rt_utils_SOURCE_DIR}/include
)

knowhere_file_glob(
  GLOB VDPU_SRCS
  thirdparty/faiss/faiss/vdpu/*.cpp
  thirdparty/faiss/faiss/vdpu/impl/*.cpp)

# Create a separate library with VDPU sources
# NOTE(yoochan.kim): Created the library to avoid modifying libfaiss.cmake.
add_library(vdpu_faiss STATIC ${VDPU_SRCS})

# Set include directories and link settings required for the VDPU library
target_include_directories(vdpu_faiss PRIVATE
  ${vdpu_driver_SOURCE_DIR}
  ${vdpu_driver_SOURCE_DIR}/include
  ${rt_utils_SOURCE_DIR}
  ${rt_utils_SOURCE_DIR}/include
  ${Boost_INCLUDE_DIRS}
  thirdparty/faiss
  include
  src
)

if(VDPU_USE_MOCKUP)
  message(STATUS "VDPU_MOCKUP is enabled. Mockup VDPU will be used.")
  add_compile_definitions(VDPU_MOCKUP)
endif()

target_compile_definitions(vdpu_faiss PRIVATE FINTEGER=int)
target_compile_options(vdpu_faiss PRIVATE -msse4.2 -mpopcnt)

if(TARGET vdpu)
  target_link_libraries(vdpu_faiss PRIVATE vdpu rt_utils glog::glog ${GFLAGS_LIBRARIES} Boost::boost)
  message(STATUS "VDPU target found, created vdpu_faiss library")
else()
  message(FATAL_ERROR "vdpu_driver target not found for linking")
endif()
