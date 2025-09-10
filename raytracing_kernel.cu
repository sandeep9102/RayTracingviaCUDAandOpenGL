#include <cuda_runtime.h>
#include <device_launch_parameters.h>
#include <math.h>

#define MAX_DEPTH 5
#define EPSILON 0.001f
#define PI 3.14159265359f

struct Ray {
    float3 origin;
    float3 direction;
};

struct Sphere {
    float3 center;
    float radius;
    float3 color;
    float reflectivity;
};

struct HitInfo {
    bool hit;
    float distance;
    float3 point;
    float3 normal;
    float3 color;
    float reflectivity;
};

__device__ float3 make_float3_safe(float x, float y, float z) {
    float3 result;
    result.x = x;
    result.y = y;
    result.z = z;
    return result;
}

__device__ float3 operator+(const float3& a, const float3& b) {
    return make_float3_safe(a.x + b.x, a.y + b.y, a.z + b.z);
}

__device__ float3 operator-(const float3& a, const float3& b) {
    return make_float3_safe(a.x - b.x, a.y - b.y, a.z - b.z);
}

__device__ float3 operator*(const float3& a, float b) {
    return make_float3_safe(a.x * b, a.y * b, a.z * b);
}

__device__ float3 operator*(const float3& a, const float3& b) {
    return make_float3_safe(a.x * b.x, a.y * b.y, a.z * b.z);
}

__device__ float dot(const float3& a, const float3& b) {
    return a.x * b.x + a.y * b.y + a.z * b.z;
}

__device__ float length(const float3& v) {
    return sqrtf(dot(v, v));
}

__device__ float3 normalize(const float3& v) {
    float len = length(v);
    if (len > 0.0f) {
        return v * (1.0f / len);
    }
    return make_float3_safe(0, 0, 0);
}

__device__ float3 reflect(const float3& incident, const float3& normal) {
    return incident - normal * (2.0f * dot(incident, normal));
}

__device__ HitInfo intersect_sphere(const Ray& ray, const Sphere& sphere) {
    HitInfo hit;
    hit.hit = false;
    
    float3 oc = ray.origin - sphere.center;
    float a = dot(ray.direction, ray.direction);
    float b = 2.0f * dot(oc, ray.direction);
    float c = dot(oc, oc) - sphere.radius * sphere.radius;
    
    float discriminant = b * b - 4 * a * c;
    
    if (discriminant >= 0) {
        float sqrt_discriminant = sqrtf(discriminant);
        float t1 = (-b - sqrt_discriminant) / (2.0f * a);
        float t2 = (-b + sqrt_discriminant) / (2.0f * a);
        
        float t = (t1 > EPSILON) ? t1 : ((t2 > EPSILON) ? t2 : -1.0f);
        
        if (t > EPSILON) {
            hit.hit = true;
            hit.distance = t;
            hit.point = ray.origin + ray.direction * t;
            hit.normal = normalize(hit.point - sphere.center);
            hit.color = sphere.color;
            hit.reflectivity = sphere.reflectivity;
        }
    }
    
    return hit;
}

__device__ HitInfo trace_scene(const Ray& ray, const Sphere* spheres, int num_spheres) {
    HitInfo closest_hit;
    closest_hit.hit = false;
    closest_hit.distance = FLT_MAX;
    
    for (int i = 0; i < num_spheres; i++) {
        HitInfo hit = intersect_sphere(ray, spheres[i]);
        
        if (hit.hit && hit.distance < closest_hit.distance) {
            closest_hit = hit;
        }
    }
    
    return closest_hit;
}

__device__ float3 trace_ray(Ray ray, const Sphere* spheres, int num_spheres, int depth = 0) {
    if (depth >= MAX_DEPTH) {
        return make_float3_safe(0, 0, 0); // Black
    }
    
    HitInfo hit = trace_scene(ray, spheres, num_spheres);
    
    if (!hit.hit) {
        // Sky gradient
        float t = 0.5f * (ray.direction.y + 1.0f);
        float3 sky_color = make_float3_safe(0.5f, 0.7f, 1.0f) * t + make_float3_safe(1.0f, 1.0f, 1.0f) * (1.0f - t);
        return sky_color * 0.3f; // Dim sky
    }
    
    // Basic lighting
    float3 light_dir = normalize(make_float3_safe(1, 1, 1));
    float3 light_color = make_float3_safe(1, 1, 1);
    
    // Ambient
    float3 ambient = hit.color * 0.1f;
    
    // Diffuse
    float diff = fmaxf(0.0f, dot(hit.normal, light_dir));
    float3 diffuse = hit.color * light_color * diff * 0.7f;
    
    // Reflection
    float3 reflection_color = make_float3_safe(0, 0, 0);
    if (hit.reflectivity > 0.0f && depth < MAX_DEPTH) {
        float3 reflect_dir = reflect(ray.direction, hit.normal);
        Ray reflect_ray;
        reflect_ray.origin = hit.point + hit.normal * EPSILON;
        reflect_ray.direction = normalize(reflect_dir);
        
        reflection_color = trace_ray(reflect_ray, spheres, num_spheres, depth + 1) * hit.reflectivity;
    }
    
    return ambient + diffuse + reflection_color;
}

__global__ void raytracing_kernel(float* output, int width, int height, 
                                 float3 camera_pos, float3 camera_dir,
                                 float* sphere_data, int num_spheres,
                                 float time) {
    
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    
    if (x >= width || y >= height) return;
    
    // Convert sphere data to Sphere structures
    Sphere spheres[10]; // Max 10 spheres
    int actual_spheres = min(num_spheres, 10);
    
    for (int i = 0; i < actual_spheres; i++) {
        int idx = i * 7;
        spheres[i].center = make_float3_safe(sphere_data[idx], sphere_data[idx+1], sphere_data[idx+2]);
        spheres[i].radius = sphere_data[idx+3];
        spheres[i].color = make_float3_safe(sphere_data[idx+4], sphere_data[idx+5], sphere_data[idx+6]);
        
        // Set reflectivity based on color brightness
        float brightness = (spheres[i].color.x + spheres[i].color.y + spheres[i].color.z) / 3.0f;
        spheres[i].reflectivity = (brightness > 0.8f) ? 0.8f : 0.1f;
    }
    
    // Add some animation to first sphere
    if (actual_spheres > 0) {
        spheres[0].center.x += sinf(time) * 0.5f;
        spheres[0].center.y += cosf(time * 0.7f) * 0.3f;
    }
    
    // Calculate ray direction
    float aspect_ratio = (float)width / (float)height;
    float fov = 45.0f * PI / 180.0f;
    
    float pixel_x = (2.0f * x / width - 1.0f) * aspect_ratio * tanf(fov * 0.5f);
    float pixel_y = (1.0f - 2.0f * y / height) * tanf(fov * 0.5f);
    
    // Simple camera (assuming looking down -Z axis)
    float3 right = normalize(make_float3_safe(1, 0, 0));
    float3 up = normalize(make_float3_safe(0, 1, 0));
    
    Ray ray;
    ray.origin = camera_pos;
    ray.direction = normalize(camera_dir + right * pixel_x + up * pixel_y);
    
    // Trace ray
    float3 color = trace_ray(ray, spheres, actual_spheres);
    
    // Gamma correction
    color.x = sqrtf(color.x);
    color.y = sqrtf(color.y);
    color.z = sqrtf(color.z);
    
    // Clamp color
    color.x = fminf(1.0f, fmaxf(0.0f, color.x));
    color.y = fminf(1.0f, fmaxf(0.0f, color.y));
    color.z = fminf(1.0f, fmaxf(0.0f, color.z));
    
    // Write to output buffer (RGBA format)
    int pixel_idx = (y * width + x) * 4;
    output[pixel_idx + 0] = color.x;     // R
    output[pixel_idx + 1] = color.y;     // G
    output[pixel_idx + 2] = color.z;     // B
    output[pixel_idx + 3] = 1.0f;        // A
}

extern "C" {
    void launch_raytracing_kernel(float* output_buffer, int width, int height,
                                 float3 camera_pos, float3 camera_dir,
                                 float* sphere_data, int num_spheres,
                                 float time) {
        
        dim3 block_size(16, 16);
        dim3 grid_size((width + block_size.x - 1) / block_size.x,
                      (height + block_size.y - 1) / block_size.y);
        
        raytracing_kernel<<<grid_size, block_size>>>(
            output_buffer, width, height, camera_pos, camera_dir,
            sphere_data, num_spheres, time);
        
        cudaError_t error = cudaGetLastError();
        if (error != cudaSuccess) {
            printf("CUDA kernel launch error: %s\n", cudaGetErrorString(error));
        }
    }
}