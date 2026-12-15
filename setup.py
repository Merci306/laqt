from setuptools import setup, find_packages
from torch.utils.cpp_extension import BuildExtension, CUDAExtension

setup(
    name="vllm_lamq",
    version="0.1.0",
    packages=find_packages(),
    ext_modules=[
        CUDAExtension(
            name="vllm_lamq._C",
            sources=["vllm_lamq/csrc/rht128_kernels.cu", "vllm_lamq/csrc/rtr3_kernels.cu"],
            extra_compile_args={
                "cxx": ["-O3", "-std=c++17"],
                "nvcc": ["-O3", "--use_fast_math", "-std=c++17"],
            },
        )
    ],
    cmdclass={"build_ext": BuildExtension},
    entry_points={
        "vllm.general_plugins": [
            "lookatmyquant = vllm_lamq.plugin:register",
        ],
    },
)
