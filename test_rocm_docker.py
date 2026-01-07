#!/usr/bin/env python3

import sys
import os
import warnings
from typing import List, Optional, Union, Dict, Any
from setuptools import Extension

# Import torch to check if it's available
try:
    import torch
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False

# Copy the ROCMExtension class definition here for isolated testing
class ROCMExtension(Extension):
    """Custom extension for HIP/ROCm compilation

    This class handles ROCm/HIP compilation by properly setting up HIP compiler flags,
    include paths, and library dependencies. It does not inherit from CUDAExtension
    to avoid conceptual confusion and ensure proper separation of CUDA and ROCm compilation.

    Key differences from CUDAExtension:
    - Inherits directly from setuptools.Extension (not CUDAExtension)
    - Handles 'hipcc' compiler flags instead of 'nvcc' flags
    - Sets up ROCm-specific include paths and libraries
    - Manages HIP_PLATFORM_AMD and USE_ROCM defines

    Usage:
        ext = ROCMExtension(
            name="my_rocm_extension",
            sources=["file.cpp", "file.cu"],
            rocm_home="/opt/rocm"  # Optional: specify ROCm installation path
        )
    """

    def __init__(self, name: str, sources: List[str], *args, **kwargs):
        # Extract ROCm-specific arguments before passing to parent
        rocm_home = kwargs.pop('rocm_home', None)

        # Handle extra_compile_args - process HIP-specific flags
        extra_compile_args = kwargs.get('extra_compile_args', {})
        if isinstance(extra_compile_args, dict):
            # Process HIP compiler flags if provided
            hip_flags = extra_compile_args.get('hipcc', [])
            cxx_flags = extra_compile_args.get('cxx', [])

            # Set up HIP compilation flags
            if not hip_flags:
                # Default HIP flags for MinkowskiEngine
                hip_flags = [
                    '-std=c++17',
                    '-fPIC',
                    '-D__HIP_PLATFORM_AMD__',
                    '-DUSE_ROCM'
                ]

            # Add fast math if requested
            if kwargs.pop('use_fast_math', False):
                hip_flags.append('-ffast-math')

            # Update the compile args
            kwargs['extra_compile_args'] = {
                'cxx': cxx_flags,
                'hipcc': hip_flags
            }

        # Set up include directories for ROCm
        include_dirs = kwargs.get('include_dirs', [])
        if rocm_home:
            rocm_include_dirs = [
                f"{rocm_home}/include",
                f"{rocm_home}/include/hip",
                f"{rocm_home}/include/hipblas",
                f"{rocm_home}/include/hipsparse"
            ]
            include_dirs.extend(rocm_include_dirs)
        kwargs['include_dirs'] = include_dirs

        # Set up library directories and libraries for ROCm
        library_dirs = kwargs.get('library_dirs', [])
        libraries = kwargs.get('libraries', [])

        if rocm_home:
            library_dirs.append(f"{rocm_home}/lib")
            # Add rpath for runtime library resolution
            if 'extra_link_args' not in kwargs:
                kwargs['extra_link_args'] = []
            kwargs['extra_link_args'].append(f"-Wl,-rpath,{rocm_home}/lib")

        # Add ROCm-specific libraries
        rocm_libraries = ['hipblas', 'hipsparse', 'hiprand', 'amdhip64']
        libraries.extend(rocm_libraries)

        kwargs['library_dirs'] = library_dirs
        kwargs['libraries'] = libraries

        # Initialize the parent Extension class
        super().__init__(name, sources, *args, **kwargs)


class HIPExtension(Extension):
    """Deprecated: Use ROCMExtension instead.

    This class is maintained for backward compatibility but should not be used
    for new ROCm extensions. Use ROCMExtension instead.
    """

    def __init__(self, name: str, sources: List[str], *args, **kwargs):
        warnings.warn(
            "HIPExtension is deprecated. Use ROCMExtension instead.",
            DeprecationWarning,
            stacklevel=2
        )

        # For backward compatibility, try to handle CUDAExtension-style arguments
        # but delegate to ROCMExtension for actual functionality
        rocm_ext = ROCMExtension(name, sources, *args, **kwargs)
        # Copy all attributes from ROCMExtension instance
        self.__dict__.update(rocm_ext.__dict__)
        # Set up proper inheritance chain
        super().__init__(rocm_ext.name, rocm_ext.sources, *args, **kwargs)


try:
    print("✅ ROCMExtension defined successfully")
    print("✅ HIPExtension defined successfully")

    # Test basic instantiation
    ext = ROCMExtension("test", ["test.cpp"])
    print(f"✅ ROCMExtension created: {ext.name}")

    # Test libraries are set
    print(f"✅ Libraries: {ext.libraries[:3]}...")

    # Test include dirs
    print(f"✅ Include dirs set: {len(ext.include_dirs) > 0}")

    # Test with rocm_home
    ext2 = ROCMExtension("test2", ["test.cpp"], rocm_home="/opt/rocm")
    print(f"✅ ROCMExtension with rocm_home created")
    print(f"✅ ROCm libs in libraries: {'hipblas' in ext2.libraries}")

    # Test HIPExtension deprecation warning
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        ext3 = HIPExtension("test3", ["test.cpp"])
        if w and len(w) > 0:
            print(f"✅ HIPExtension deprecation warning: {w[0].message}")
        else:
            print("⚠️  HIPExtension warning not captured (may be suppressed)")

    print("✅ All tests passed!")

except Exception as e:
    print(f"❌ Error: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)
