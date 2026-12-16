import os
from setuptools import find_packages, setup
from torch.utils.cpp_extension import BuildExtension, CUDAExtension

nvcc_flags = ["-O3", "--use_fast_math", "-std=c++20"]
if os.environ.get("CXX"):
    nvcc_flags += ["-ccbin", os.environ["CXX"]]

setup(
    name="vllm-lamq",
    version="0.2.0",
    packages=find_packages(),
    package_data={"vllm_lamq": ["dsl/pretuned.json"]},  # Triton kernel 的按设备调参库
    ext_modules=[
        CUDAExtension(
            name="vllm_lamq._C",
            sources=["vllm_lamq/csrc/lamq_kernels.cu"],
            extra_compile_args={
                "cxx": ["-O3", "-std=c++20"],
                "nvcc": nvcc_flags,
            },
        )
    ],
    cmdclass={"build_ext": BuildExtension},
    entry_points={
        "vllm.general_plugins": [
            "lookatmyquant = vllm_lamq.plugin:register",
        ]
    },
)
