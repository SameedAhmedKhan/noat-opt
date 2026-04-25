from distutils.core import setup
from pathlib import Path

scripts = ["run_clm", "validate_clm"]
bash_scripts = Path("scripts").glob("*.sh")

setup(
    name="noat_opt",
    version="1.0.0",
    packages=[
        "quantization",
        "quantization.quantizers",
        "transformers_language",
        "transformers_language.models",
    ],
    py_modules=scripts,
    scripts=[str(path) for path in bash_scripts],
    entry_points={"console_scripts": [f"{script} = {script}:main" for script in scripts]},
    url="",
    license="BSD 3-Clause Clear License",
    author="Yelysei Bondarenko and Markus Nagel and Tijmen Blankevoort",
    author_email="{ybond, markusn, tijmen}@qti.qualcomm.com",
    description="OPT-only no-op-aware attention training and quantization toolkit",
)
