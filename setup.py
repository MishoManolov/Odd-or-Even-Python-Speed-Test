from setuptools import setup, Extension

# Define the C extension module
fastops_module = Extension(
    'fastops',
    sources=['extension.c'],
    # Extra compiler arguments for MSVC (Windows)
    extra_compile_args=['/O2', '/Oi', '/Ot', '/arch:AVX2'] 
)

# Run the setup sequence
setup(
    name='fastops',
    version='1.0',
    description='A high-performance custom C extension for arithmetic vs bitwise math',
    ext_modules=[fastops_module]
)