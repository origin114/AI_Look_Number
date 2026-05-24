cmake_minimum_required(VERSION 3.10)
project(MNIST_CNN)

set(CMAKE_CXX_STANDARD 14)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# 查找 Eigen3
find_package(Eigen3 3.3 REQUIRED NO_MODULE)

include_directories(${CMAKE_SOURCE_DIR}/include)

add_executable(mnist_cnn
    src/main.cpp
    src/mnist_loader.cpp
    src/layers.cpp
    src/network.cpp
    src/image_utils.cpp
)

target_link_libraries(mnist_cnn Eigen3::Eigen)

# Windows 链接 winsock2 用于 ntohl
if(WIN32)
    target_link_libraries(mnist_cnn ws2_32)
endif()
