#!/usr/bin/env python3
"""
Simple test script to verify MinkowskiEngine wheel installation and basic functionality.

Usage:
    python test_wheel_installation.py

Or after installing the wheel:
    pip install MinkowskiEngine-*.whl
    python -c "import MinkowskiEngine as ME; print('Import successful:', ME.__version__)"
"""

import sys
import os
import traceback


def test_basic_import():
    """Test basic MinkowskiEngine import"""
    print("Testing MinkowskiEngine import...")
    try:
        import MinkowskiEngine as ME
        print(f"✅ Import successful! Version: {ME.__version__}")
        return True, ME
    except ImportError as e:
        print(f"❌ Import failed: {e}")
        return False, None


def test_basic_functionality(me):
    """Test basic MinkowskiEngine functionality"""
    print("Testing basic functionality...")
    try:
        # Create simple SparseTensor
        import torch
        coords = torch.IntTensor([[0, 0, 0], [0, 0, 1], [0, 1, 0]])
        feats = torch.FloatTensor([[1.0], [2.0], [3.0]])

        s = me.SparseTensor(feats, coords)
        print("✅ SparseTensor creation successful")

        # Test basic operation
        result = s.F.sum().item()
        expected = 6.0
        if abs(result - expected) < 1e-6:
            print("✅ SparseTensor operations successful")
        else:
            print(f"❌ SparseTensor operation failed: got {result}, expected {expected}")
            return False

        return True
    except Exception as e:
        print(f"❌ Basic functionality test failed: {e}")
        traceback.print_exc()
        return False


def test_gpu_availability(me):
    """Test GPU availability"""
    print("Testing GPU availability...")
    try:
        import torch

        # Check CUDA
        cuda_available = me.is_cuda_available()
        print(f"CUDA available: {cuda_available}")

        # Check ROCm
        rocm_available = False
        if hasattr(torch.version, 'hip') and torch.version.hip is not None:
            if hasattr(torch, 'hip') and hasattr(torch.hip, 'is_available'):
                rocm_available = torch.hip.is_available()
        print(f"ROCm available: {rocm_available}")

        if cuda_available or rocm_available:
            print("✅ GPU backend available")
            return True
        else:
            print("⚠️  No GPU backend available (CPU-only mode)")
            return True  # CPU-only is still valid
    except Exception as e:
        print(f"❌ GPU availability test failed: {e}")
        return False


def test_convolution(me):
    """Test basic convolution operation"""
    print("Testing convolution operations...")
    try:
        import torch

        # Create convolution layer
        conv = me.MinkowskiConvolution(
            in_channels=1,
            out_channels=8,
            kernel_size=3,
            stride=1,
            dimension=3
        )
        print("✅ Convolution layer created")

        # Create test data
        coords = torch.IntTensor([[0, 0, 0], [0, 0, 1], [0, 1, 0]])
        feats = torch.randn(3, 1)

        s = me.SparseTensor(feats, coords)
        output = conv(s)

        if isinstance(output, me.SparseTensor) and output.F.shape[1] == 8:
            print("✅ Convolution operation successful")
            return True
        else:
            print("❌ Convolution operation failed")
            return False
    except Exception as e:
        print(f"❌ Convolution test failed: {e}")
        traceback.print_exc()
        return False


def main():
    """Main test function"""
    print("🧪 MinkowskiEngine Wheel Installation Test")
    print("=" * 50)

    # Test 1: Import
    success, me = test_basic_import()
    if not success:
        print("\n❌ Wheel installation test FAILED at import stage")
        return False

    # Test 2: Basic functionality
    if not test_basic_functionality(me):
        print("\n❌ Wheel installation test FAILED at basic functionality stage")
        return False

    # Test 3: GPU availability
    if not test_gpu_availability(me):
        print("\n❌ Wheel installation test FAILED at GPU availability stage")
        return False

    # Test 4: Convolution
    if not test_convolution(me):
        print("\n❌ Wheel installation test FAILED at convolution stage")
        return False

    print("\n" + "=" * 50)
    print("✅ All tests passed! MinkowskiEngine wheel is working correctly.")
    print("\nNext steps:")
    print("1. You can now use MinkowskiEngine in your projects")
    print("2. For GPU acceleration, ensure you have ROCm/CUDA drivers installed")
    print("3. Import as: import MinkowskiEngine as ME")

    return True


if __name__ == '__main__':
    success = main()
    sys.exit(0 if success else 1)
