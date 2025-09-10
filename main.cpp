#include <GL/glew.h>
#include <GLFW/glfw3.h>
#include <cuda_runtime.h>
#include <cuda_gl_interop.h>
#include <glm/glm.hpp>
#include <glm/gtc/matrix_transform.hpp>
#include <iostream>
#include <vector>
#include <string>
#include <fstream>
#include <chrono>

// CUDA kernel declarations
extern "C" {
    void launch_raytracing_kernel(float* output_buffer, int width, int height, 
                                 float3 camera_pos, float3 camera_dir, 
                                 float* sphere_data, int num_spheres,
                                 float time);
}

class RayTracingEngine {
private:
    GLFWwindow* window;
    GLuint texture_id, pbo_id;
    struct cudaGraphicsResource* cuda_pbo_resource;
    
    int window_width = 1024;
    int window_height = 768;
    
    // Scene data
    std::vector<float> sphere_data; // x, y, z, radius, r, g, b for each sphere
    glm::vec3 camera_pos = glm::vec3(0, 0, 5);
    glm::vec3 camera_dir = glm::vec3(0, 0, -1);
    
    // Performance tracking
    std::chrono::high_resolution_clock::time_point start_time;
    int frame_count = 0;
    
public:
    bool Initialize() {
        // Initialize GLFW
        if (!glfwInit()) {
            std::cerr << "Failed to initialize GLFW" << std::endl;
            return false;
        }
        
        // Create window
        glfwWindowHint(GLFW_CONTEXT_VERSION_MAJOR, 3);
        glfwWindowHint(GLFW_CONTEXT_VERSION_MINOR, 3);
        window = glfwCreateWindow(window_width, window_height, 
                                 "CUDA-OpenGL Ray Tracing Engine", NULL, NULL);
        
        if (!window) {
            std::cerr << "Failed to create GLFW window" << std::endl;
            glfwTerminate();
            return false;
        }
        
        glfwMakeContextCurrent(window);
        glfwSetWindowUserPointer(window, this);
        glfwSetKeyCallback(window, KeyCallback);
        
        // Initialize GLEW
        if (glewInit() != GLEW_OK) {
            std::cerr << "Failed to initialize GLEW" << std::endl;
            return false;
        }
        
        // Initialize CUDA
        cudaError_t cuda_status = cudaSetDevice(0);
        if (cuda_status != cudaSuccess) {
            std::cerr << "Failed to set CUDA device" << std::endl;
            return false;
        }
        
        // Setup OpenGL-CUDA interop
        SetupInterop();
        
        // Initialize scene
        InitializeScene();
        
        start_time = std::chrono::high_resolution_clock::now();
        
        std::cout << "Ray Tracing Engine initialized successfully!" << std::endl;
        std::cout << "Controls:" << std::endl;
        std::cout << "W/A/S/D - Move camera" << std::endl;
        std::cout << "Mouse - Look around" << std::endl;
        std::cout << "ESC - Exit" << std::endl;
        
        return true;
    }
    
    void SetupInterop() {
        // Create pixel buffer object
        glGenBuffers(1, &pbo_id);
        glBindBuffer(GL_PIXEL_UNPACK_BUFFER, pbo_id);
        glBufferData(GL_PIXEL_UNPACK_BUFFER, 
                    window_width * window_height * 4 * sizeof(float), 
                    NULL, GL_DYNAMIC_DRAW);
        glBindBuffer(GL_PIXEL_UNPACK_BUFFER, 0);
        
        // Register PBO with CUDA
        cudaGraphicsGLRegisterBuffer(&cuda_pbo_resource, pbo_id, 
                                   cudaGraphicsMapFlagsWriteDiscard);
        
        // Create texture
        glGenTextures(1, &texture_id);
        glBindTexture(GL_TEXTURE_2D, texture_id);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
        glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA32F, window_width, window_height, 
                    0, GL_RGBA, GL_FLOAT, NULL);
        glBindTexture(GL_TEXTURE_2D, 0);
    }
    
    void InitializeScene() {
        // Add some spheres to the scene
        // Format: x, y, z, radius, r, g, b
        
        // Red sphere
        sphere_data.insert(sphere_data.end(), {-2.0f, 0.0f, -5.0f, 1.0f, 1.0f, 0.2f, 0.2f});
        
        // Green sphere  
        sphere_data.insert(sphere_data.end(), {0.0f, 0.0f, -3.0f, 0.8f, 0.2f, 1.0f, 0.2f});
        
        // Blue sphere
        sphere_data.insert(sphere_data.end(), {2.0f, 0.0f, -4.0f, 1.2f, 0.2f, 0.2f, 1.0f});
        
        // Mirror sphere (reflective)
        sphere_data.insert(sphere_data.end(), {0.0f, -2.0f, -3.0f, 0.5f, 0.9f, 0.9f, 0.9f});
        
        // Ground plane (large sphere)
        sphere_data.insert(sphere_data.end(), {0.0f, -1000.0f, -5.0f, 999.0f, 0.5f, 0.5f, 0.5f});
    }
    
    void UpdateCamera() {
        static double last_x = window_width / 2.0;
        static double last_y = window_height / 2.0;
        static bool first_mouse = true;
        static float yaw = -90.0f;
        static float pitch = 0.0f;
        
        // Mouse input
        double x_pos, y_pos;
        glfwGetCursorPos(window, &x_pos, &y_pos);
        
        if (first_mouse) {
            last_x = x_pos;
            last_y = y_pos;
            first_mouse = false;
        }
        
        float x_offset = x_pos - last_x;
        float y_offset = last_y - y_pos; // Reversed since y-coordinates go from bottom to top
        last_x = x_pos;
        last_y = y_pos;
        
        float sensitivity = 0.1f;
        x_offset *= sensitivity;
        y_offset *= sensitivity;
        
        yaw += x_offset;
        pitch += y_offset;
        
        // Constrain pitch
        if (pitch > 89.0f) pitch = 89.0f;
        if (pitch < -89.0f) pitch = -89.0f;
        
        // Calculate direction vector
        glm::vec3 front;
        front.x = cos(glm::radians(yaw)) * cos(glm::radians(pitch));
        front.y = sin(glm::radians(pitch));
        front.z = sin(glm::radians(yaw)) * cos(glm::radians(pitch));
        camera_dir = glm::normalize(front);
        
        // Keyboard input
        float camera_speed = 0.05f;
        if (glfwGetKey(window, GLFW_KEY_W) == GLFW_PRESS)
            camera_pos += camera_speed * camera_dir;
        if (glfwGetKey(window, GLFW_KEY_S) == GLFW_PRESS)
            camera_pos -= camera_speed * camera_dir;
        if (glfwGetKey(window, GLFW_KEY_A) == GLFW_PRESS)
            camera_pos -= glm::normalize(glm::cross(camera_dir, glm::vec3(0, 1, 0))) * camera_speed;
        if (glfwGetKey(window, GLFW_KEY_D) == GLFW_PRESS)
            camera_pos += glm::normalize(glm::cross(camera_dir, glm::vec3(0, 1, 0))) * camera_speed;
    }
    
    void Render() {
        // Get current time for animation
        auto current_time = std::chrono::high_resolution_clock::now();
        float time = std::chrono::duration<float>(current_time - start_time).count();
        
        // Map CUDA resource
        float* cuda_buffer;
        size_t num_bytes;
        
        cudaGraphicsMapResources(1, &cuda_pbo_resource, 0);
        cudaGraphicsResourceGetMappedPointer((void**)&cuda_buffer, &num_bytes, cuda_pbo_resource);
        
        // Launch CUDA ray tracing kernel
        float3 cam_pos = make_float3(camera_pos.x, camera_pos.y, camera_pos.z);
        float3 cam_dir = make_float3(camera_dir.x, camera_dir.y, camera_dir.z);
        
        launch_raytracing_kernel(cuda_buffer, window_width, window_height,
                               cam_pos, cam_dir, sphere_data.data(), 
                               sphere_data.size() / 7, time);
        
        // Synchronize CUDA
        cudaDeviceSynchronize();
        cudaGraphicsUnmapResources(1, &cuda_pbo_resource, 0);
        
        // Copy PBO to texture
        glBindBuffer(GL_PIXEL_UNPACK_BUFFER, pbo_id);
        glBindTexture(GL_TEXTURE_2D, texture_id);
        glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, window_width, window_height,
                       GL_RGBA, GL_FLOAT, 0);
        
        // Render full-screen quad
        glClear(GL_COLOR_BUFFER_BIT);
        glEnable(GL_TEXTURE_2D);
        glBindTexture(GL_TEXTURE_2D, texture_id);
        
        glBegin(GL_QUADS);
        glTexCoord2f(0, 0); glVertex2f(-1, -1);
        glTexCoord2f(1, 0); glVertex2f(1, -1);
        glTexCoord2f(1, 1); glVertex2f(1, 1);
        glTexCoord2f(0, 1); glVertex2f(-1, 1);
        glEnd();
        
        glBindTexture(GL_TEXTURE_2D, 0);
        glBindBuffer(GL_PIXEL_UNPACK_BUFFER, 0);
        
        glfwSwapBuffers(window);
        
        // Update FPS
        frame_count++;
        if (frame_count % 60 == 0) {
            auto now = std::chrono::high_resolution_clock::now();
            float fps = 60.0f / std::chrono::duration<float>(now - start_time).count() * frame_count;
            std::cout << "FPS: " << fps << std::endl;
            start_time = now;
            frame_count = 0;
        }
    }
    
    void Run() {
        while (!glfwWindowShouldClose(window)) {
            glfwPollEvents();
            UpdateCamera();
            Render();
        }
    }
    
    void Cleanup() {
        if (cuda_pbo_resource) {
            cudaGraphicsUnregisterResource(cuda_pbo_resource);
        }
        
        glDeleteBuffers(1, &pbo_id);
        glDeleteTextures(1, &texture_id);
        
        glfwTerminate();
    }
    
    static void KeyCallback(GLFWwindow* window, int key, int scancode, int action, int mods) {
        if (key == GLFW_KEY_ESCAPE && action == GLFW_PRESS) {
            glfwSetWindowShouldClose(window, GLFW_TRUE);
        }
    }
};

int main() {
    RayTracingEngine engine;
    
    if (!engine.Initialize()) {
        std::cerr << "Failed to initialize ray tracing engine" << std::endl;
        return -1;
    }
    
    engine.Run();
    engine.Cleanup();
    
    return 0;
}