cmake_minimum_required(VERSION 3.18)
project(RayTracingEngine LANGUAGES CXX CUDA)

# Set C++ standard
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Find required packages
find_package(OpenGL REQUIRED)
find_package(GLFW3 REQUIRED)
find_package(GLEW REQUIRED)
find_package(glm REQUIRED)

# CUDA settings
enable_language(CUDA)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_ARCHITECTURES 75 86 89) # Adjust based on your GPU

# Include directories
include_directories(${OPENGL_INCLUDE_DIRS})
include_directories(${GLFW_INCLUDE_DIRS})
include_directories(${GLEW_INCLUDE_DIRS})

# Source files
set(SOURCES
    main.cpp
    raytracing_kernel.cu
)

# Create executable
add_executable(${PROJECT_NAME} ${SOURCES})

# Set CUDA properties
set_target_properties(${PROJECT_NAME} PROPERTIES 
    CUDA_RUNTIME_LIBRARY Shared
    CUDA_ARCHITECTURES "75;86;89"
)

# Link libraries
target_link_libraries(${PROJECT_NAME} 
    ${OPENGL_LIBRARIES}
    glfw
    GLEW::GLEW
    ${CUDA_LIBRARIES}
    cudart
)

# Compiler flags
target_compile_options(${PROJECT_NAME} PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:
        -gencode arch=compute_75,code=sm_75
        -gencode arch=compute_86,code=sm_86
        -gencode arch=compute_89,code=sm_89
        --use_fast_math
    >
)

# Include GLM
target_link_libraries(${PROJECT_NAME} glm::glm)

# Platform-specific settings
if(WIN32)
    # Windows-specific settings
    target_link_libraries(${PROJECT_NAME} opengl32)
elseif(UNIX AND NOT APPLE)
    # Linux-specific settings
    target_link_libraries(${PROJECT_NAME} GL X11 pthread dl)
endif()

# Set runtime output directory
set_target_properties(${PROJECT_NAME} PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin
)