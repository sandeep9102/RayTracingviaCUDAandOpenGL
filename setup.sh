#!/bin/bash

echo "Setting up CUDA-OpenGL Ray Tracing Engine..."

# Check if CUDA is installed
if ! command -v nvcc &> /dev/null; then
    echo "❌ CUDA not found! Please install CUDA Toolkit first."
    echo "Download from: https://developer.nvidia.com/cuda-toolkit"
    exit 1
fi

echo "✅ CUDA found: $(nvcc --version | grep -oP 'release \K[0-9.]+')"

# Function to install packages on different systems
install_dependencies() {
    if [[ "$OSTYPE" == "linux-gnu"* ]]; then
        echo "Installing dependencies for Linux..."
        
        # Ubuntu/Debian
        if command -v apt &> /dev/null; then
            sudo apt update
            sudo apt install -y \
                build-essential \
                cmake \
                libglfw3-dev \
                libglew-dev \
                libglm-dev \
                pkg-config
                
        # CentOS/RHEL/Fedora
        elif command -v yum &> /dev/null; then
            sudo yum groupinstall -y "Development Tools"
            sudo yum install -y cmake glfw-devel glew-devel glm-devel
            
        elif command -v dnf &> /dev/null; then
            sudo dnf groupinstall -y "Development Tools"
            sudo dnf install -y cmake glfw-devel glew-devel glm-devel
        else
            echo "❌ Unsupported Linux distribution. Please install manually:"
            echo "   - CMake 3.18+"
            echo "   - GLFW3"
            echo "   - GLEW"
            echo "   - GLM"
            exit 1
        fi
        
    elif [[ "$OSTYPE" == "msys" ]] || [[ "$OSTYPE" == "win32" ]]; then
        echo "For Windows, please ensure you have:"
        echo "   - Visual Studio 2019/2022 with C++ tools"
        echo "   - CMake 3.18+"
        echo "   - vcpkg for package management (recommended)"
        echo ""
        echo "Install dependencies with vcpkg:"
        echo "   vcpkg install glfw3 glew glm"
        
    elif [[ "$OSTYPE" == "darwin"* ]]; then
        echo "Installing dependencies for macOS..."
        if command -v brew &> /dev/null; then
            brew install cmake glfw glew glm
        else
            echo "❌ Homebrew not found. Please install Homebrew first:"
            echo "   /bin/bash -c \"\$(curl -fsSL https://raw.githubusercontent.com/Homebrew/install/HEAD/install.sh)\""
            exit 1
        fi
    else
        echo "❌ Unsupported operating system: $OSTYPE"
        exit 1
    fi
}

# Check GPU compatibility
check_gpu() {
    echo "Checking GPU compatibility..."
    
    if command -v nvidia-smi &> /dev/null; then
        GPU_INFO=$(nvidia-smi --query-gpu=name,compute_cap --format=csv,noheader,nounits)
        echo "✅ NVIDIA GPU detected: $GPU_INFO"
        
        # Extract compute capability
        COMPUTE_CAP=$(echo $GPU_INFO | grep -oP '\d+\.\d+' | head -1)
        COMPUTE_MAJOR=$(echo $COMPUTE_CAP | cut -d. -f1)
        COMPUTE_MINOR=$(echo $COMPUTE_CAP | cut -d. -f2)
        
        if (( COMPUTE_MAJOR >= 7 )) || (( COMPUTE_MAJOR == 6 && COMPUTE_MINOR >= 1 )); then
            echo "✅ GPU is compatible (Compute Capability: $COMPUTE_CAP)"
        else
            echo "⚠️  GPU has older compute capability ($COMPUTE_CAP). May have reduced performance."
        fi
    else
        echo "⚠️  nvidia-smi not found. Please ensure NVIDIA drivers are installed."
    fi
}

# Create project structure
setup_project() {
    echo "Creating project structure..."
    
    mkdir -p build
    mkdir -p src
    
    # Check if source files exist, if not create them
    if [[ ! -f "main.cpp" ]]; then
        echo "⚠️  Source files not found in current directory."
        echo "Please ensure you have:"
        echo "   - main.cpp"
        echo "   - raytracing_kernel.cu"
        echo "   - CMakeLists.txt"
        echo ""
        echo "You can download them from the project repository or copy from the artifacts."
        exit 1
    fi
    
    echo "✅ Project structure ready"
}

# Build the project
build_project() {
    echo "Building the project..."
    
    cd build
    
    # Configure with CMake
    if ! cmake .. -DCMAKE_BUILD_TYPE=Release; then
        echo "❌ CMake configuration failed!"
        echo "Please check error messages above and ensure all dependencies are installed."
        exit 1
    fi
    
    # Build
    if ! make -j$(nproc 2>/dev/null || echo 4); then
        echo "❌ Build failed!"
        echo "Please check error messages above."
        exit 1
    fi
    
    cd ..
    echo "✅ Build completed successfully!"
    echo "Executable created at: build/bin/RayTracingEngine"
}

# Main setup process
main() {
    echo "🚀 CUDA-OpenGL Ray Tracing Engine Setup"
    echo "========================================"
    
    check_gpu
    install_dependencies
    setup_project
    build_project
    
    echo ""
    echo "🎉 Setup completed successfully!"
    echo ""
    echo "To run the application:"
    echo "   cd build/bin"
    echo "   ./RayTracingEngine"
    echo ""
    echo "Controls:"
    echo "   W/A/S/D - Move camera"
    echo "   Mouse - Look around"
    echo "   ESC - Exit"
    echo ""
    echo "If you encounter any issues, check:"
    echo "   1. NVIDIA drivers are up to date"
    echo "   2. CUDA toolkit is properly installed"
    echo "   3. All dependencies are installed"
    echo "   4. Your GPU supports the required compute capability"
}

# Run main function
main "$@"