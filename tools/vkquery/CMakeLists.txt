cmake_minimum_required(VERSION 3.16)
project(vkquery LANGUAGES CXX)

find_package(Vulkan REQUIRED)

add_executable(vkquery vkquery.cpp)
target_link_libraries(vkquery PRIVATE Vulkan::Vulkan)
target_compile_features(vkquery PRIVATE cxx_std_17)
