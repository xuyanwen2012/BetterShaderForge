cmake_minimum_required(VERSION 3.16)
project(shader_bench LANGUAGES CXX)

find_package(Vulkan REQUIRED)

add_executable(shader_bench shader_bench.cpp)
target_link_libraries(shader_bench PRIVATE Vulkan::Vulkan)
target_compile_features(shader_bench PRIVATE cxx_std_17)
