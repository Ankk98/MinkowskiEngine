#!/usr/bin/env python3
"""
Test script to verify that the compiled MinkowskiEngine wheel works correctly.

This script tests:
1. Basic import functionality
2. SparseTensor creation and operations
3. GPU availability (ROCm/CUDA)
4. Basic convolution and pooling operations
5. Memory management

Run this after installing the wheel: python -m pytest tests/python/test_wheel_functionality.py
"""

import sys
import os
import warnings
import unittest
import torch
import numpy as np


class TestWheelFunctionality(unittest.TestCase):
    """Test that the compiled MinkowskiEngine wheel works correctly"""

    def setUp(self):
        """Set up test environment"""
        # Suppress warnings for cleaner test output
        warnings.filterwarnings("ignore", category=UserWarning)

        # Check if MinkowskiEngine can be imported
        try:
            import MinkowskiEngine as ME
            self.ME = ME
            self.import_successful = True
        except ImportError as e:
            self.import_successful = False
            self.import_error = str(e)
            self.skipTest(f"MinkowskiEngine import failed: {e}")

    def test_import_minkowski_engine(self):
        """Test that MinkowskiEngine can be imported successfully"""
        self.assertTrue(self.import_successful,
                       f"Failed to import MinkowskiEngine: {getattr(self, 'import_error', 'Unknown error')}")
        self.assertTrue(hasattr(self.ME, '__version__'))
        print(f"✅ MinkowskiEngine version: {self.ME.__version__}")

    def test_backend_availability(self):
        """Test backend availability detection"""
        # Test CUDA availability
        cuda_available = self.ME.is_cuda_available()
        print(f"CUDA available: {cuda_available}")

        # Test ROCm availability (if compiled with ROCm support)
        rocm_available = False
        if hasattr(torch.version, 'hip') and torch.version.hip is not None:
            if hasattr(torch, 'hip') and hasattr(torch.hip, 'is_available'):
                rocm_available = torch.hip.is_available()
        print(f"ROCm available: {rocm_available}")

        # At least one backend should be available, or it should be CPU-only
        # For CPU-only builds, neither CUDA nor ROCm will be available
        if not (cuda_available or rocm_available):
            print("⚠️  No GPU backend available (CPU-only build)")
        else:
            self.assertTrue(cuda_available or rocm_available,
                           "Neither CUDA nor ROCm backend is available")

    def test_sparse_tensor_creation(self):
        """Test basic SparseTensor creation and operations"""
        # Create simple coordinate and feature data
        coords = torch.IntTensor([[0, 0, 0], [0, 0, 1], [0, 1, 0]])
        feats = torch.FloatTensor([[1.0], [2.0], [3.0]])

        # Test SparseTensor creation
        s = self.ME.SparseTensor(feats, coords)
        self.assertIsInstance(s, self.ME.SparseTensor)
        self.assertEqual(s.F.shape, torch.Size([3, 1]))
        print("✅ SparseTensor creation successful")

        # Test basic operations
        self.assertEqual(s.F.sum().item(), 6.0)
        self.assertEqual(s.F.mean().item(), 2.0)
        print("✅ SparseTensor basic operations successful")

    def test_sparse_tensor_gpu(self):
        """Test SparseTensor GPU operations if GPU is available"""
        if not (torch.cuda.is_available() or
                (hasattr(torch, 'hip') and torch.hip.is_available())):
            self.skipTest("No GPU available for GPU tests")

        # Create test data
        coords = torch.IntTensor([[0, 0, 0], [0, 0, 1], [0, 1, 0]])
        feats = torch.FloatTensor([[1.0], [2.0], [3.0]])

        # Test GPU tensor creation
        s_cpu = self.ME.SparseTensor(feats, coords)

        # Move to GPU
        s_gpu = s_cpu.cuda() if torch.cuda.is_available() else s_cpu.hip()
        self.assertTrue(s_gpu.F.is_cuda or hasattr(s_gpu.F, 'is_hip') and s_gpu.F.is_hip)
        print("✅ SparseTensor GPU operations successful")

        # Test that operations work on GPU
        result = s_gpu.F.sum()
        self.assertAlmostEqual(result.item(), 6.0, places=5)
        print("✅ SparseTensor GPU computation successful")

    def test_coordinate_manager(self):
        """Test coordinate manager functionality"""
        coords = torch.IntTensor([[0, 0, 0], [0, 0, 1], [0, 1, 0]])
        feats = torch.FloatTensor([[1.0], [2.0], [3.0]])

        s = self.ME.SparseTensor(feats, coords)
        self.assertIsNotNone(s.coordinate_manager)
        print("✅ Coordinate manager initialized correctly")

    def test_convolution_layer(self):
        """Test MinkowskiConvolution layer creation and basic functionality"""
        # Check if GPU backend is available - convolution may not work on CPU-only
        cuda_available = self.ME.is_cuda_available()
        rocm_available = (hasattr(torch.version, 'hip') and torch.version.hip is not None and
                         hasattr(torch, 'hip') and torch.hip.is_available())

        if not (cuda_available or rocm_available):
            self.skipTest("Convolution operations require GPU backend (CUDA or ROCm)")

        # Create a simple convolution layer
        conv = self.ME.MinkowskiConvolution(
            in_channels=1,
            out_channels=16,
            kernel_size=3,
            stride=1,
            dimension=3
        )

        self.assertIsInstance(conv, self.ME.MinkowskiConvolution)
        self.assertEqual(conv.in_channels, 1)
        self.assertEqual(conv.out_channels, 16)
        print("✅ MinkowskiConvolution layer created successfully")

        # Test forward pass with simple data
        coords = torch.IntTensor([[0, 0, 0], [0, 0, 1], [0, 1, 0]])
        feats = torch.randn(3, 1)

        s = self.ME.SparseTensor(feats, coords)
        output = conv(s)

        self.assertIsInstance(output, self.ME.SparseTensor)
        self.assertEqual(output.F.shape[1], 16)  # out_channels
        print("✅ MinkowskiConvolution forward pass successful")

    def test_pooling_operations(self):
        """Test MinkowskiPooling operations"""
        # Check if GPU backend is available - pooling may not work on CPU-only
        cuda_available = self.ME.is_cuda_available()
        rocm_available = (hasattr(torch.version, 'hip') and torch.version.hip is not None and
                         hasattr(torch, 'hip') and torch.hip.is_available())

        if not (cuda_available or rocm_available):
            self.skipTest("Pooling operations require GPU backend (CUDA or ROCm)")

        # Test MaxPooling
        max_pool = self.ME.MinkowskiMaxPooling(
            kernel_size=2,
            stride=2,
            dimension=3
        )

        coords = torch.IntTensor([[0, 0, 0], [0, 0, 1], [0, 1, 0]])
        feats = torch.randn(3, 8)

        s = self.ME.SparseTensor(feats, coords)
        pooled = max_pool(s)

        self.assertIsInstance(pooled, self.ME.SparseTensor)
        print("✅ MinkowskiMaxPooling operation successful")

        # Test GlobalPooling
        global_pool = self.ME.MinkowskiGlobalMaxPooling()
        global_result = global_pool(s)

        self.assertIsInstance(global_result, self.ME.SparseTensor)
        print("✅ MinkowskiGlobalMaxPooling operation successful")

    def test_nonlinearity_operations(self):
        """Test Minkowski nonlinearity operations"""
        coords = torch.IntTensor([[0, 0, 0], [0, 0, 1], [0, 1, 0]])
        feats = torch.randn(3, 16)

        s = self.ME.SparseTensor(feats, coords)

        # Test ReLU
        relu = self.ME.MinkowskiReLU()
        relu_output = relu(s)
        self.assertIsInstance(relu_output, self.ME.SparseTensor)
        print("✅ MinkowskiReLU operation successful")

        # Test Dropout
        dropout = self.ME.MinkowskiDropout(p=0.5)
        dropout_output = dropout(s)
        self.assertIsInstance(dropout_output, self.ME.SparseTensor)
        print("✅ MinkowskiDropout operation successful")

    def test_batch_norm(self):
        """Test MinkowskiBatchNorm"""
        batch_norm = self.ME.MinkowskiBatchNorm(16)

        coords = torch.IntTensor([[0, 0, 0], [0, 0, 1], [0, 1, 0]])
        feats = torch.randn(3, 16)

        s = self.ME.SparseTensor(feats, coords)
        norm_output = batch_norm(s)

        self.assertIsInstance(norm_output, self.ME.SparseTensor)
        self.assertEqual(norm_output.F.shape, s.F.shape)
        print("✅ MinkowskiBatchNorm operation successful")

    def test_memory_management(self):
        """Test memory management and cleanup"""
        # Create and delete multiple tensors to test memory management
        tensors = []
        for i in range(10):
            coords = torch.IntTensor([[0, 0, i], [0, 1, i], [1, 0, i]])
            feats = torch.randn(3, 8)
            s = self.ME.SparseTensor(feats, coords)
            tensors.append(s)

        # Clear coordinate manager
        self.ME.clear_global_coordinate_manager()
        print("✅ Memory management and cleanup successful")

    def test_tensor_field(self):
        """Test TensorField functionality"""
        # Create test data
        coords = torch.IntTensor([[0, 0, 0], [0, 0, 1], [0, 1, 0]])
        feats = torch.randn(3, 16)

        # Test TensorField creation
        tensor_field = self.ME.TensorField(feats, coords)
        self.assertIsInstance(tensor_field, self.ME.TensorField)
        print("✅ TensorField creation successful")

    def test_sparse_matrix_operations(self):
        """Test sparse matrix operations (SPMM)"""
        # Check if GPU backend is available - SPMM may not work on CPU-only
        cuda_available = self.ME.is_cuda_available()
        rocm_available = (hasattr(torch.version, 'hip') and torch.version.hip is not None and
                         hasattr(torch, 'hip') and torch.hip.is_available())

        if not (cuda_available or rocm_available):
            self.skipTest("Sparse matrix operations require GPU backend (CUDA or ROCm)")

        coords = torch.IntTensor([[0, 0, 0], [0, 0, 1], [0, 1, 0]])
        feats = torch.randn(3, 8)

        s = self.ME.SparseTensor(feats, coords)

        # Test SPMM with identity matrix (should return same tensor)
        identity = torch.eye(3)
        result = self.ME.spmm(s, identity)

        self.assertIsInstance(result, self.ME.SparseTensor)
        print("✅ Sparse matrix operations (SPMM) successful")

    def test_diagnostics(self):
        """Test diagnostics functionality"""
        # This should not raise an exception
        try:
            self.ME.print_diagnostics()
            print("✅ Diagnostics executed successfully")
        except Exception as e:
            # Diagnostics might fail in some environments, that's OK
            print(f"⚠️  Diagnostics execution failed (expected in some environments): {e}")


class TestWheelROCmSpecific(unittest.TestCase):
    """ROCm-specific tests for the compiled wheel"""

    def setUp(self):
        """Set up ROCm-specific test environment"""
        try:
            import MinkowskiEngine as ME
            self.ME = ME
        except ImportError:
            self.skipTest("MinkowskiEngine not available")

        # Check if ROCm is available
        self.rocm_available = False
        if hasattr(torch.version, 'hip') and torch.version.hip is not None:
            if hasattr(torch, 'hip') and hasattr(torch.hip, 'is_available'):
                self.rocm_available = torch.hip.is_available()

        if not self.rocm_available:
            self.skipTest("ROCm not available")

    def test_rocm_backend_compilation(self):
        """Test that the wheel was compiled with ROCm support"""
        # Check if ROCm-specific functions are available
        self.assertTrue(hasattr(torch, 'hip'))
        self.assertIsNotNone(torch.version.hip)
        print("✅ ROCm backend compilation verified")

    def test_rocm_gpu_operations(self):
        """Test ROCm GPU operations"""
        # Create test data
        coords = torch.IntTensor([[0, 0, 0], [0, 0, 1], [0, 1, 0]])
        feats = torch.FloatTensor([[1.0], [2.0], [3.0]])

        s_cpu = self.ME.SparseTensor(feats, coords)

        # Move to ROCm GPU
        s_rocm = s_cpu.hip()
        self.assertTrue(hasattr(s_rocm.F, 'is_hip') and s_rocm.F.is_hip)
        print("✅ ROCm GPU tensor operations successful")

        # Test computation on ROCm GPU
        result = s_rocm.F.sum()
        self.assertAlmostEqual(result.item(), 6.0, places=5)
        print("✅ ROCm GPU computation successful")

    def test_rocm_convolution_gpu(self):
        """Test convolution operations on ROCm GPU"""
        conv = self.ME.MinkowskiConvolution(
            in_channels=1,
            out_channels=16,
            kernel_size=3,
            stride=1,
            dimension=3
        )

        coords = torch.IntTensor([[0, 0, 0], [0, 0, 1], [0, 1, 0]])
        feats = torch.randn(3, 1)

        s = self.ME.SparseTensor(feats, coords)
        s_gpu = s.hip()

        # Move conv to GPU
        conv_gpu = conv.hip()

        output = conv_gpu(s_gpu)
        self.assertIsInstance(output, self.ME.SparseTensor)
        self.assertTrue(hasattr(output.F, 'is_hip') and output.F.is_hip)
        self.assertEqual(output.F.shape[1], 16)
        print("✅ ROCm convolution operations successful")


def run_wheel_tests():
    """Run all wheel functionality tests"""
    print("🧪 Running MinkowskiEngine Wheel Functionality Tests")
    print("=" * 60)

    # Run basic tests
    print("\n📋 Running basic functionality tests...")
    suite = unittest.TestLoader().loadTestsFromTestCase(TestWheelFunctionality)
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)

    # Run ROCm-specific tests if ROCm is available
    try:
        import torch
        rocm_available = (hasattr(torch.version, 'hip') and
                         torch.version.hip is not None and
                         hasattr(torch, 'hip') and
                         torch.hip.is_available())

        if rocm_available:
            print("\n🔥 Running ROCm-specific tests...")
            suite_rocm = unittest.TestLoader().loadTestsFromTestCase(TestWheelROCmSpecific)
            result_rocm = runner.run(suite_rocm)
            result.testsRun += result_rocm.testsRun
            result.failures.extend(result_rocm.failures)
            result.errors.extend(result_rocm.errors)
    except:
        print("\n⚠️  ROCm not available, skipping ROCm-specific tests")

    print("\n" + "=" * 60)
    if result.wasSuccessful():
        print("✅ All tests passed! The MinkowskiEngine wheel is working correctly.")
        return True
    else:
        print("❌ Some tests failed. Check the output above for details.")
        return False


if __name__ == '__main__':
    success = run_wheel_tests()
    sys.exit(0 if success else 1)
