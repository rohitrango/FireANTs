# Copyright (c) 2026 Rohit Jena. All rights reserved.
# 
# This file is part of FireANTs, distributed under the terms of
# the FireANTs License version 1.0. A copy of the license can be found
# in the LICENSE file at the root of this repository.
#
# IMPORTANT: This code is part of FireANTs and its use, reproduction, or
# distribution must comply with the full license terms, including:
# - Maintaining all copyright notices and bibliography references
# - Using only approved (re)-distribution channels 
# - Proper attribution in derivative works
#
# For full license details, see: https://github.com/rohitrango/FireANTs/blob/main/LICENSE 


from setuptools import setup, Extension
from torch.utils import cpp_extension
import torch
import os
import re
from pathlib import Path

source_dir = Path(__file__).resolve().parent
include_dir = str(source_dir / 'include')
version = re.search(r'^version\s*=\s*"([^"\n]+)"', (source_dir / 'pyproject.toml').read_text(), re.M).group(1)
cuda_version = os.environ.get('CUDA_VERSION')
distribution_name = f'fireants-fused-ops-cu{cuda_version}' if cuda_version else 'fireants_fused_ops'
build_torch = os.environ.get('FIREANTS_TORCH_VERSION')

setup(
    name=distribution_name,
    version=version,
    python_requires='>=3.8',
    url='https://github.com/rohitrango/FireANTs',
    description='Fused CUDA operations for FireANTs',
    author='Rohit Jena',
    ext_modules=[
        cpp_extension.CUDAExtension(
            name='fireants_fused_ops',
            sources=[
                'src/src.cpp',
                'src/CrossCorrelation.cu',  
                'src/TiledCrossCorrelation.cu',
                'src/FusedGridSampler.cu',
                'src/FusedGridSamplerGenericLabel.cu',
                'src/FusedGridComposer.cu',
                'src/FusedGenerateGrid.cu',
                'src/AdamUtils.cu',
                'src/GaussianBlurFFT.cu',
                'src/FieldSmoothing.cu',
                'src/MutualInformation.cu'
            ],
            include_dirs=[include_dir] + torch.utils.cpp_extension.include_paths(),
            library_dirs=torch.utils.cpp_extension.library_paths(),
            extra_compile_args={
                 'nvcc': ['-lineinfo'],
            }
            #extra_compile_args={
                #'cxx': ['-O3'],
                #'nvcc': ['-O3']
            #}
        )
    ],
    cmdclass={'build_ext': cpp_extension.BuildExtension},
    install_requires=[f'torch=={build_torch}' if build_torch else 'torch>=2.3.0'],
)
