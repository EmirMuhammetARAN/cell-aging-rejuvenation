"""Package setup for cell-aging-rejuvenation."""

from setuptools import find_packages, setup

setup(
    name="cell-aging-rejuvenation",
    version="2.0.0",
    description=(
        "Zero-leakage generative translation, continuous passage control, and 4-Shield "
        "morphological validation for label-free MSC aging and rejuvenation."
    ),
    author="Emir Muhammet Aran",
    python_requires=">=3.10",
    packages=find_packages(),
    install_requires=[
        "torch>=2.0.0",
        "torchvision>=0.15.0",
        "torchaudio>=2.0.0",
        "diffusers>=0.21.0",
        "transformers>=4.30.0",
        "accelerate>=0.20.0",
        "timm>=0.9.0",
        "peft>=0.4.0",
        "lpips>=0.1.4",
        "pytorch-fid>=0.3.0",
        "numpy>=1.21.0",
        "pandas>=2.0.0",
        "Pillow>=9.0.0",
        "opencv-python>=4.7.0",
        "scipy>=1.10.0",
        "scikit-learn>=1.3.0",
        "scikit-image>=0.21.0",
        "matplotlib>=3.7.0",
        "pyyaml>=6.0",
        "tqdm>=4.65.0",
    ],
    entry_points={
        "console_scripts": [
            "prepare-data-v5=src.data.prepare_data_v5:main",
            "eval-classifiers-v5=src.inference.classifier.eval_classifiers_v5:main",
            "run-inference-v5=src.inference.run_inference_v5:main",
        ],
    },
)
