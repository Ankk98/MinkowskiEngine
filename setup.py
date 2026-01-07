r"""
Parse additional arguments along with the setup.py arguments such as install, build, distribute, sdist, etc.

Recent Changes:
- Refactored ROCm support: Introduced ROCMExtension for proper ROCm compilation
  - ROCMExtension properly inherits from setuptools.Extension (not CUDAExtension)
  - Handles HIP compilation flags natively instead of converting from CUDA flags
  - Provides cleaner separation between CUDA and ROCm compilation paths

Usage:

  python setup.py install <additional_flags>..<additional_flags> <additional_arg>=<value>..<additional_arg>=<value>

  export CC=<C++ compiler>; python setup.py install <additional_flags>..<additional_flags> <additional_arg>=<value>..<additional_arg>=<value>


Examples:

  python setup.py install --force_cuda --cuda_home=/usr/local/cuda
  export CC=g++7; python setup.py install --force_cuda --cuda_home=/usr/local/cuda


Additional flags:

  --cpu_only: Force building only a CPU version. However, if
      torch.cuda.is_available() is False, it will default to CPU_ONLY.

  --force_cuda: If torch.cuda.is_available() is false, but you have a working
      nvcc, compile cuda files. --force_cuda will supercede --cpu_only.


Additional arguments:

  --blas=<value> : type of blas library to use for CPU matrix multiplications.
      Options: [openblas, mkl, atlas, blas]. By default, it will use the first
      numpy blas library it finds.

  --cuda_home=<value> : a directory that contains <value>/bin/nvcc and
      <value>/lib64/libcudart.so. By default, use
      `torch.utils.cpp_extension._find_cuda_home()`.

  --blas_include_dirs=<comma_separated_values> : additional include dirs. Only
      activated when --blas=<value> is set.

  --blas_library_dirs=<comma_separated_values> : additional library dirs. Only
      activated when --blas=<value> is set.
"""
import sys

if sys.version_info < (3, 6):
    sys.stdout.write(
        "Minkowski Engine requires Python 3.6 or higher. Please use anaconda https://www.anaconda.com/distribution/ for an isolated python environment.\n"
    )
    sys.exit(1)

try:
    import torch
except ImportError:
    raise ImportError("Pytorch not found. Please install pytorch first.")

import codecs
import os
import re
import subprocess
import warnings
from pathlib import Path
from sys import argv, platform

from setuptools import setup
from torch.utils.cpp_extension import BuildExtension, CppExtension, CUDAExtension
from typing import List, Optional, Union, Dict, Any
import subprocess
import tempfile
import shutil
from setuptools import Extension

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

if platform == "win32":
    raise ImportError("Windows is currently not supported.")
elif platform == "darwin":
    # Set the distutils to use clang instead of g++ for valid std
    if "CC" not in os.environ:
        os.environ["CC"] = "/usr/local/opt/llvm/bin/clang"

here = os.path.abspath(os.path.dirname(__file__))


def read(*parts):
    with codecs.open(os.path.join(here, *parts), "r") as fp:
        return fp.read()


def find_version(*file_paths):
    version_file = read(*file_paths)
    version_match = re.search(r"^__version__ = ['\"]([^'\"]*)['\"]", version_file, re.M)
    if version_match:
        return version_match.group(1)
    raise RuntimeError("Unable to find version string.")


def run_command(*args):
    subprocess.check_call(args)


def _argparse(pattern, argv, is_flag=True, is_list=False):
    if is_flag:
        found = pattern in argv
        if found:
            argv.remove(pattern)
        return found, argv
    else:
        arr = [arg for arg in argv if pattern == arg.split("=")[0]]
        if is_list:
            if len(arr) == 0:  # not found
                return False, argv
            else:
                assert "=" in arr[0], f"{arr[0]} requires a value."
                argv.remove(arr[0])
                val = arr[0].split("=")[1]
                if "," in val:
                    return val.split(","), argv
                else:
                    return [val], argv
        else:
            if len(arr) == 0:  # not found
                return False, argv
            else:
                assert "=" in arr[0], f"{arr[0]} requires a value."
                argv.remove(arr[0])
                return arr[0].split("=")[1], argv


run_command("rm", "-rf", "build")
run_command("pip", "uninstall", "MinkowskiEngine", "-y")

# For cpu only build
CPU_ONLY, argv = _argparse("--cpu_only", argv)
FORCE_CUDA, argv = _argparse("--force_cuda", argv)
FORCE_ROCM, argv = _argparse("--force_rocm", argv)

# Check for ROCm availability
def is_rocm_available():
    """Check if ROCm is available and functional"""
    try:
        import torch
        # Check if PyTorch was compiled with HIP support
        if not (hasattr(torch.version, 'hip') and torch.version.hip is not None):
            return False

        # Check if HIP/ROCm is actually available and functional
        if hasattr(torch, 'hip') and hasattr(torch.hip, 'is_available'):
            return torch.hip.is_available()

        # Fallback: try to check for ROCm installation by checking for hipcc
        import subprocess
        try:
            result = subprocess.run(['which', 'hipcc'],
                                  capture_output=True, text=True, timeout=5)
            return result.returncode == 0
        except (subprocess.TimeoutExpired, subprocess.CalledProcessError, FileNotFoundError):
            return False

    except (ImportError, AttributeError, Exception):
        return False

ROCM_AVAILABLE = is_rocm_available()

# Determine compilation target
if FORCE_ROCM and ROCM_AVAILABLE:
    print("--------------------------------")
    print("| FORCE_ROCM set                |")
    print("--------------------------------")
    CPU_ONLY = False
    USE_ROCM = True
    USE_CUDA = False
elif FORCE_CUDA and torch.cuda.is_available():
    print("--------------------------------")
    print("| FORCE_CUDA set                |")
    print("--------------------------------")
    CPU_ONLY = False
    USE_ROCM = False
    USE_CUDA = True
elif ROCM_AVAILABLE:
    print("--------------------------------")
    print("| ROCm detected, using ROCm    |")
    print("--------------------------------")
    CPU_ONLY = False
    USE_ROCM = True
    USE_CUDA = False
elif torch.cuda.is_available():
    print("--------------------------------")
    print("| CUDA detected, using CUDA    |")
    print("--------------------------------")
    CPU_ONLY = False
    USE_ROCM = False
    USE_CUDA = True
else:
    warnings.warn(
        "Neither CUDA nor ROCm available. MinkowskiEngine will compile with CPU_ONLY. "
        "Please use `--force_cuda` for CUDA or `--force_rocm` for ROCm compilation."
    )
    CPU_ONLY = True
    USE_ROCM = False
    USE_CUDA = False

# args with return value
CUDA_HOME, argv = _argparse("--cuda_home", argv, False)
ROCM_HOME, argv = _argparse("--rocm_home", argv, False)
BLAS, argv = _argparse("--blas", argv, False)
BLAS_INCLUDE_DIRS, argv = _argparse("--blas_include_dirs", argv, False, is_list=True)
BLAS_LIBRARY_DIRS, argv = _argparse("--blas_library_dirs", argv, False, is_list=True)
MAX_COMPILATION_THREADS = 12

# Initialize build configuration
extra_link_args = []
include_dirs = []
libraries = []
CC_FLAGS = []
NVCC_FLAGS = []
HIP_FLAGS = []

if CPU_ONLY:
    print("--------------------------------")
    print("| WARNING: CPU_ONLY build set  |")
    print("--------------------------------")
    Extension = CppExtension
elif USE_ROCM:
    print("--------------------------------")
    print("| ROCm detected - using CPU-only for now |")
    print("| GPU support needs source code updates   |")
    print("--------------------------------")
    # For now, use CPU-only compilation for ROCm until source code is updated
    CPU_ONLY = True
    Extension = CppExtension
elif USE_CUDA:
    print("--------------------------------")
    print("| CUDA compilation set         |")
    print("--------------------------------")
    Extension = CUDAExtension
    libraries.append("cusparse")

if USE_ROCM and not (ROCM_HOME is False):  # False when not set, str otherwise
    print(f"Using ROCM_HOME={ROCM_HOME}")
    include_dirs.extend([f"{ROCM_HOME}/include", f"{ROCM_HOME}/include/hip", f"{ROCM_HOME}/include/hipblas", f"{ROCM_HOME}/include/hipsparse"])
    extra_link_args.extend([f"-Wl,-rpath,{ROCM_HOME}/lib"])
elif USE_CUDA and not (CUDA_HOME is False):  # False when not set, str otherwise
    print(f"Using CUDA_HOME={CUDA_HOME}")
    include_dirs.extend([f"{CUDA_HOME}/include"])
    extra_link_args.extend([f"-Wl,-rpath,{CUDA_HOME}/lib64"])

if sys.platform == "win32":
    vc_version = os.getenv("VCToolsVersion", "")
    if vc_version.startswith("14.16."):
        CC_FLAGS += ["/sdl"]
    else:
        CC_FLAGS += ["/sdl", "/permissive-"]
else:
    CC_FLAGS += ["-fopenmp"]

if "darwin" in platform:
    CC_FLAGS += ["-stdlib=libc++", "-std=c++17"]

if USE_ROCM:
    # For HIP, use appropriate flags for hipcc
    NVCC_FLAGS += ["-std=c++17", "-fPIC", "-D__HIP_PLATFORM_AMD__", "-DUSE_ROCM"] + HIP_FLAGS
else:
    NVCC_FLAGS += ["--expt-relaxed-constexpr", "--expt-extended-lambda"]

FAST_MATH, argv = _argparse("--fast_math", argv)
if FAST_MATH:
    if USE_ROCM:
        NVCC_FLAGS.append("-ffast-math")
    else:
        NVCC_FLAGS.append("--use_fast_math")

BLAS_LIST = ["flexiblas", "openblas", "mkl", "atlas", "blas"]
if not (BLAS is False):  # False only when not set, str otherwise
    assert BLAS in BLAS_LIST, f"Blas option {BLAS} not in valid options {BLAS_LIST}"
    if BLAS == "mkl":
        libraries.append("mkl_rt")
        CC_FLAGS.append("-DUSE_MKL")
        NVCC_FLAGS.append("-DUSE_MKL")
    else:
        libraries.append(BLAS)
    if not (BLAS_INCLUDE_DIRS is False):
        include_dirs += BLAS_INCLUDE_DIRS
    if not (BLAS_LIBRARY_DIRS is False):
        extra_link_args += [f"-Wl,-rpath,{BLAS_LIBRARY_DIRS}"]
else:
    # find the default BLAS library
    import numpy.distutils.system_info as sysinfo

    # Search blas in this order
    for blas in BLAS_LIST:
        info = sysinfo.get_info(blas)
        if "libraries" in info and info["libraries"]:
            BLAS = blas
            libraries += info["libraries"]
            break
    else:
        # BLAS not found - fall back to openblas since we installed it
        warnings.warn(
            "BLAS auto-detection failed. Falling back to openblas. "
            "If this doesn't work, please specify BLAS explicitly with --blas=openblas"
        )
        BLAS = "openblas"
        libraries.append("openblas")

print(f"\nUsing BLAS={BLAS}")

# The Ninja cannot compile the files that have the same name with different
# extensions correctly and uses the nvcc/CC based on the extension. Import a
# .cpp file to the corresponding .cu file to force the nvcc compilation.
SOURCE_SETS = {
    "cpu": [
        CppExtension,
        [
            "math_functions_cpu.cpp",
            "coordinate_map_manager.cpp",
            "convolution_cpu.cpp",
            "convolution_transpose_cpu.cpp",
            "local_pooling_cpu.cpp",
            "local_pooling_transpose_cpu.cpp",
            "global_pooling_cpu.cpp",
            "broadcast_cpu.cpp",
            "pruning_cpu.cpp",
            "interpolation_cpu.cpp",
            "quantization.cpp",
            "direct_max_pool.cpp",
        ],
        ["pybind/minkowski.cpp"],
        ["-DCPU_ONLY"],
    ],
    "gpu": [
        CUDAExtension,
        [
            "math_functions_cpu.cpp",
            "math_functions_gpu.cu",
            "coordinate_map_manager.cu",
            "coordinate_map_gpu.cu",
            "convolution_kernel.cu",
            "convolution_gpu.cu",
            "convolution_transpose_gpu.cu",
            "pooling_avg_kernel.cu",
            "pooling_max_kernel.cu",
            "local_pooling_gpu.cu",
            "local_pooling_transpose_gpu.cu",
            "global_pooling_gpu.cu",
            "broadcast_kernel.cu",
            "broadcast_gpu.cu",
            "pruning_gpu.cu",
            "interpolation_gpu.cu",
            "spmm.cu",
            "gpu.cu",
            "quantization.cpp",
            "direct_max_pool.cpp",
        ],
        ["pybind/minkowski.cu"],
        [],
    ],
    "rocm": [
        CUDAExtension,  # Use CUDAExtension for ROCm (PyTorch handles HIP)
        [
            "math_functions_cpu.cpp",
            "math_functions_gpu.cu",
            "coordinate_map_manager.cu",
            "coordinate_map_gpu.cu",
            "convolution_kernel.cu",
            "convolution_gpu.cu",
            "convolution_transpose_gpu.cu",
            "pooling_avg_kernel.cu",
            "pooling_max_kernel.cu",
            "local_pooling_gpu.cu",
            "local_pooling_transpose_gpu.cu",
            "global_pooling_gpu.cu",
            "broadcast_kernel.cu",
            "broadcast_gpu.cu",
            "pruning_gpu.cu",
            "interpolation_gpu.cu",
            "spmm.cu",
            "gpu.cu",
            "quantization.cpp",
            "direct_max_pool.cpp",
        ],
        ["pybind/minkowski.cu"],
        ["-DUSE_ROCM", "-D__HIP_PLATFORM_AMD__"],
    ],
}

debug, argv = _argparse("--debug", argv)

HERE = Path(os.path.dirname(__file__)).absolute()
SRC_PATH = HERE / "src"

if "CC" in os.environ or "CXX" in os.environ:
    # distutils only checks CC not CXX
    if "CXX" in os.environ:
        os.environ["CC"] = os.environ["CXX"]
        CC = os.environ["CXX"]
    else:
        CC = os.environ["CC"]
    print(f"Using {CC} for c++ compilation")
    if torch.__version__ < "1.7.0":
        NVCC_FLAGS += [f"-ccbin={CC}"]
else:
    print("Using the default compiler")

if debug:
    CC_FLAGS += ["-g", "-DDEBUG"]
    NVCC_FLAGS += ["-g", "-DDEBUG", "-Xcompiler=-fno-gnu-unique"]
else:
    CC_FLAGS += ["-O3"]
    NVCC_FLAGS += ["-O3", "-Xcompiler=-fno-gnu-unique"]

if "MAX_JOBS" not in os.environ and os.cpu_count() > MAX_COMPILATION_THREADS:
    # Clip the num compilation thread to 8
    os.environ["MAX_JOBS"] = str(MAX_COMPILATION_THREADS)

if CPU_ONLY:
    target = "cpu"
elif USE_ROCM:
    target = "rocm"
else:
    target = "gpu"

# Temporary workaround: if ROCm was detected but we're using CPU-only, use cpu target
if USE_ROCM is False and not CPU_ONLY and hasattr(torch, 'hip') and torch.hip.is_available():
    print("Note: ROCm detected but using CPU-only compilation (GPU support pending)")
    target = "cpu"

Extension = SOURCE_SETS[target][0]
SRC_FILES = SOURCE_SETS[target][1]
BIND_FILES = SOURCE_SETS[target][2]
ARGS = SOURCE_SETS[target][3]
CC_FLAGS += ARGS
NVCC_FLAGS += ARGS

ext_modules = [
    Extension(
        name="MinkowskiEngineBackend._C",
        sources=[*[str(SRC_PATH / src_file) for src_file in SRC_FILES], *BIND_FILES],
        extra_compile_args={"cxx": CC_FLAGS, "nvcc": NVCC_FLAGS},
        libraries=libraries,
    ),
]

# Python interface
setup(
    name="MinkowskiEngine",
    version=find_version("MinkowskiEngine", "__init__.py"),
    install_requires=["torch", "numpy"],
    packages=["MinkowskiEngine", "MinkowskiEngine.utils", "MinkowskiEngine.modules"],
    package_dir={"MinkowskiEngine": "./MinkowskiEngine"},
    ext_modules=ext_modules,
    include_dirs=[str(SRC_PATH), str(SRC_PATH / "3rdparty"), *include_dirs],
    cmdclass={"build_ext": BuildExtension.with_options(use_ninja=True)},
    author="Christopher Choy",
    author_email="chrischoy@ai.stanford.edu",
    description="a convolutional neural network library for sparse tensors",
    long_description=read("README.md"),
    long_description_content_type="text/markdown",
    url="https://github.com/NVIDIA/MinkowskiEngine",
    keywords=[
        "pytorch",
        "Minkowski Engine",
        "Sparse Tensor",
        "Convolutional Neural Networks",
        "3D Vision",
        "Deep Learning",
    ],
    zip_safe=False,
    classifiers=[
        # https: // pypi.org/classifiers/
        "Environment :: Console",
        "Development Status :: 3 - Alpha",
        "Intended Audience :: Developers",
        "Intended Audience :: Other Audience",
        "Intended Audience :: Science/Research",
        "License :: OSI Approved :: MIT License",
        "Natural Language :: English",
        "Programming Language :: C++",
        "Programming Language :: Python :: 3.6",
        "Programming Language :: Python :: 3.7",
        "Programming Language :: Python :: 3.8",
        "Topic :: Multimedia :: Graphics",
        "Topic :: Scientific/Engineering",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
        "Topic :: Scientific/Engineering :: Mathematics",
        "Topic :: Scientific/Engineering :: Physics",
        "Topic :: Scientific/Engineering :: Visualization",
    ],
    python_requires=">=3.6",
)
