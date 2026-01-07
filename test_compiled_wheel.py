#!/usr/bin/env python3
"""
Test script to run after wheel compilation to verify it works.

This script is designed to be run inside the Docker container after building
the MinkowskiEngine wheel to ensure the compiled wheel is functional.

Usage in Docker:
    python setup.py bdist_wheel --force_rocm --rocm_home=/opt/rocm
    pip install dist/MinkowskiEngine-*.whl
    python test_compiled_wheel.py
"""

import sys
import os
import subprocess
import glob
import argparse


def install_wheel(dist_dir="dist"):
    """Install the compiled wheel if not already installed"""
    # Check if MinkowskiEngine is already installed
    try:
        import MinkowskiEngine
        print("✅ MinkowskiEngine is already installed")
        return True
    except ImportError:
        pass

    print("Looking for compiled wheel...")
    wheel_files = glob.glob(os.path.join(dist_dir, "MinkowskiEngine-*.whl"))

    if not wheel_files:
        print("❌ No wheel files found in dist/ directory")
        return False

    wheel_file = wheel_files[0]
    print(f"Found wheel: {wheel_file}")

    print("Installing wheel...")
    try:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "--force-reinstall", wheel_file])
        print("✅ Wheel installed successfully")
        return True
    except subprocess.CalledProcessError as e:
        print(f"❌ Wheel installation failed: {e}")
        return False


def test_wheel_functionality():
    """Test that the installed wheel works"""
    print("Testing wheel functionality...")

    try:
        import MinkowskiEngine as ME
        print(f"✅ MinkowskiEngine imported successfully (version: {ME.__version__})")

        # Test basic functionality
        import torch

        # Check backend availability
        cuda_available = ME.is_cuda_available()
        rocm_available = (hasattr(torch.version, 'hip') and
                         torch.version.hip is not None and
                         hasattr(torch, 'hip') and
                         hasattr(torch.hip, 'is_available') and
                         torch.hip.is_available())

        print(f"CUDA available: {cuda_available}")
        print(f"ROCm available: {rocm_available}")

        if not (cuda_available or rocm_available):
            print("⚠️  Warning: Neither CUDA nor ROCm available - running in CPU-only mode")

        # Test SparseTensor creation
        coords = torch.IntTensor([[0, 0, 0], [0, 0, 1], [0, 1, 0]])
        feats = torch.FloatTensor([[1.0], [2.0], [3.0]])

        s = ME.SparseTensor(feats, coords)
        print("✅ SparseTensor creation successful")

        # Test basic operation
        result = s.F.sum().item()
        if abs(result - 6.0) < 1e-6:
            print("✅ SparseTensor operations successful")
        else:
            print(f"❌ SparseTensor operation failed: got {result}")
            return False

        # Test convolution if we have a backend
        if cuda_available or rocm_available:
            conv = ME.MinkowskiConvolution(
                in_channels=1,
                out_channels=8,
                kernel_size=3,
                stride=1,
                dimension=3
            )

            output = conv(s)
            if isinstance(output, ME.SparseTensor) and output.F.shape[1] == 8:
                print("✅ Convolution operation successful")
            else:
                print("❌ Convolution operation failed")
                return False

            # Test GPU operations
            try:
                s_gpu = s.cuda() if cuda_available else s.hip()
                conv_gpu = conv.cuda() if cuda_available else conv.hip()
                output_gpu = conv_gpu(s_gpu)

                if isinstance(output_gpu, ME.SparseTensor):
                    print("✅ GPU operations successful")
                else:
                    print("❌ GPU operations failed")
                    return False
            except Exception as e:
                print(f"❌ GPU operations failed: {e}")
                return False
        else:
            print("⚠️  Skipping GPU tests (CPU-only mode)")

        return True

    except Exception as e:
        print(f"❌ Wheel functionality test failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def main():
    """Main test function"""
    parser = argparse.ArgumentParser(description="Test compiled MinkowskiEngine wheel")
    parser.add_argument("--dist-dir", default="dist", help="Directory containing wheel files")
    args = parser.parse_args()

    print("🧪 Testing Compiled MinkowskiEngine Wheel")
    print("=" * 50)

    # Install the wheel
    if not install_wheel(args.dist_dir):
        print("\n❌ Wheel compilation test FAILED")
        return False

    # Test functionality
    if not test_wheel_functionality():
        print("\n❌ Wheel functionality test FAILED")
        return False

    print("\n" + "=" * 50)
    print("✅ Compiled wheel test PASSED!")
    print("The MinkowskiEngine ROCm wheel is ready for distribution.")
    return True


if __name__ == '__main__':
    success = main()
    sys.exit(0 if success else 1)
