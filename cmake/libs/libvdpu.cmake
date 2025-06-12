set(FETCHCONTENT_UPDATES_DISCONNECTED FALSE)
include(FetchContent)

if(GIT_BRANCH STREQUAL "main")
  set(DEFAULT_GIT_TAG "main")
else()
  set(DEFAULT_GIT_TAG "dev")
endif()

find_package(glog REQUIRED)
find_package(gflags REQUIRED)

set(VDPU_DRIVER_GIT_REPO "git@github.com:dnload/vdpu_driver.git" CACHE STRING "Git repo for vdpu_driver")
set(VDPU_DRIVER_GIT_TAG "${DEFAULT_GIT_TAG}" CACHE STRING "Git tag or SHA for vdpu_driver")

set(RT_UTILS_GIT_REPO "git@github.com:dnload/rt_utils.git" CACHE STRING "Git repo for rt_utils")
set(RT_UTILS_GIT_TAG "${DEFAULT_GIT_TAG}" CACHE STRING "Git tag or SHA for rt_utils")

message(STATUS "Using vdpu_driver from: ${VDPU_DRIVER_GIT_REPO}@${VDPU_DRIVER_GIT_TAG}")
message(STATUS "Using rt_utils from: ${RT_UTILS_GIT_REPO}@${RT_UTILS_GIT_TAG}")

set(VDPU_DRIVER_BUILD_TESTS OFF CACHE BOOL "Disable testing for vdpu_driver" FORCE)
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

# VDPU 소스들로 별도 라이브러리 생성
add_library(vdpu_faiss STATIC ${VDPU_SRCS})

# VDPU 라이브러리에 필요한 헤더 경로와 링크 설정
target_include_directories(vdpu_faiss PRIVATE
  ${vdpu_driver_SOURCE_DIR}
  ${vdpu_driver_SOURCE_DIR}/include
  ${rt_utils_SOURCE_DIR}
  ${rt_utils_SOURCE_DIR}/include
  thirdparty/faiss
  include
  src
)

# When you don't want to use mockup,
# target_compile_definitions(vdpu_faiss PRIVATE FINTEGER=int)
# When you want to use mockup,
target_compile_definitions(vdpu_faiss PRIVATE VDPU_MOCKUP FINTEGER=int)

target_compile_options(vdpu_faiss PRIVATE -msse4.2 -mpopcnt)

if(TARGET vdpu)
  target_link_libraries(vdpu_faiss PRIVATE vdpu rt_utils glog::glog ${GFLAGS_LIBRARIES})
  message(STATUS "VDPU target found, created vdpu_faiss library")
else()
  message(FATAL_ERROR "vdpu_driver target not found for linking")
endif()
