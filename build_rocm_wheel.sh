#!/bin/bash

# Build script for MinkowskiEngine ROCm wheel
# This creates a .whl file that can be installed as a standard Python dependency

set -e  # Exit on any error

# Configuration - Matching your mmdetection3d environment
# Uses ROCm 7.1.1 + Python 3.10 + PyTorch 2.9.1 (same as your mmdetection3d setup)
DOCKERFILE="docker/Dockerfile.rocm"
IMAGE_NAME="minkowskiengine-rocm-builder"
OUTPUT_DIR="./dist"

# Extract versions from Dockerfile base image
BASE_IMAGE=$(grep "^FROM " "$DOCKERFILE" | head -1 | sed 's/FROM //')
ROCM_VERSION=${ROCM_VERSION:-$(echo "$BASE_IMAGE" | grep -o 'rocm[0-9.]*' | sed 's/rocm//')}
PYTORCH_VERSION=${PYTORCH_VERSION:-$(echo "$BASE_IMAGE" | grep -o 'pytorch_release_[0-9.]*' | sed 's/pytorch_release_//')}

echo "Building MinkowskiEngine ROCm wheel..."
echo "ROCm Version: ${ROCM_VERSION:-7.1.1}"
echo "PyTorch Version: ${PYTORCH_VERSION:-2.9.1}"
echo ""

# Create output directory
mkdir -p "$OUTPUT_DIR"

# Build Docker image
echo "Step 1: Building Docker image..."
docker build \
    -f "$DOCKERFILE" \
    -t "$IMAGE_NAME" \
    .

echo "Step 2: Building and testing MinkowskiEngine inside container..."

# Run container to build and test the wheel (everything happens inside container)
echo "Running container for build and test..."
if docker run --rm \
    -v "$(pwd):/workspace" \
    -v "$(pwd)/$OUTPUT_DIR:/output" \
    "$IMAGE_NAME" \
    bash -c "
        echo 'Building wheel...' && \
        cd /workspace && \
        python setup.py bdist_wheel --force_rocm --rocm_home=/opt/rocm --blas=openblas --blas_include_dirs=/opt/rocm/include --blas_library_dirs=/opt/rocm/lib && \
        echo 'Installing wheel...' && \
        pip install MinkowskiEngine/dist/minkowskiengine-*.whl && \
        echo 'Running tests...' && \
        python -m pytest tests/python/test_extensions.py -v && \
        python -m pytest tests/python/test_wheel_functionality.py -v && \
        echo 'Copying wheel...' && \
        cp MinkowskiEngine/dist/*.whl /output/ && \
        echo 'Success!'
    "; then

    # Check if wheel was created
    if ls "$OUTPUT_DIR"/*.whl 1> /dev/null 2>&1; then
        WHEEL_FILE=$(ls "$OUTPUT_DIR"/*.whl | head -1)
        echo ""
        echo "✅ Success! ROCm wheel built and tested:"
        echo "   $WHEEL_FILE"
        echo ""
        echo "The wheel has been:"
        echo "  ✅ Built with ROCm support"
        echo "  ✅ Installed in the container"
        echo "  ✅ Tested for basic functionality"
        echo "  ✅ Tested for GPU operations (if ROCm available)"
        echo ""
        echo "To install this wheel in your project:"
        echo "   pip install $WHEEL_FILE"
        echo ""
        echo "To use in mmdetection3d:"
        echo "   pip install $WHEEL_FILE"
        echo "   # Then import as usual:"
        echo "   import MinkowskiEngine as ME"
    else
        echo "❌ Failed to create wheel."
        exit 1
    fi
else
    echo "❌ Build and test process failed. Checking container logs..."
    # Try to get more information from the container
    docker run --rm \
        "$IMAGE_NAME" \
        bash -c "ls -la /workspace/MinkowskiEngine/dist/ && python setup.py --help"
    exit 1
fi

echo "Step 3: Cleaning up..."
# Optional: remove the builder image
# docker rmi "$IMAGE_NAME"

echo ""
echo "🎉 MinkowskiEngine ROCm wheel is ready for distribution!"
echo "The wheel contains all ROCm dependencies and can be installed like any Python package."
