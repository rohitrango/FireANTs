"""Optional standalone build: python setup_quantized.py build_ext --inplace."""
from pathlib import Path
from setuptools import setup
from torch.utils.cpp_extension import BuildExtension, CUDAExtension

root = Path(__file__).resolve().parent
setup(
    name="fireants_quantized_ops",
    version="0.1.0",
    ext_modules=[CUDAExtension("fireants_quantized_ops", sources=[
        str(root / "src" / name) for name in (
            "QuantizedDisplacement.cpp", "QuantizedSampler.cu", "QuantizedField.cu")])],
    cmdclass={"build_ext": BuildExtension},
)
