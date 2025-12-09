#!/usr/bin/env python3
"""
Workflow Utility Script
Provides helper commands for testing and debugging individual components
"""

import os
import sys
import argparse
import subprocess
from pathlib import Path


def test_imports():
    """Test if all required packages are installed"""
    print("Testing required imports...")
    packages = {
        "cv2": "opencv-python",
        "numpy": "numpy",
        "pandas": "pandas",
        "matplotlib": "matplotlib",
        "sklearn": "scikit-learn",
        "tensorflow": "tensorflow",
        "PIL": "Pillow",
        "jupyter": "jupyter",
    }
    
    missing = []
    for module, package in packages.items():
        try:
            __import__(module)
            print(f"  ✓ {module} (from {package})")
        except ImportError:
            print(f"  ✗ {module} (from {package}) - NOT INSTALLED")
            missing.append(package)
    
    if missing:
        print(f"\nMissing packages: {', '.join(missing)}")
        print(f"Install with: pip install {' '.join(missing)}")
        return False
    
    print("\n✓ All packages installed!")
    return True


def test_files():
    """Check if all required files exist"""
    print("\nChecking required files...")
    workspace = Path(__file__).parent
    
    required_files = {
        "Data": "directory",
        "haarcascade_frontalface_default.xml": "file",
        "preprocessing/haar_cascade_face_detection.ipynb": "file",
        "preprocessing/face_augmentation.ipynb": "file",
        "classical_ML/PCA_feature_extraction.ipynb": "file",
        "CNN_architecture/CNN_architectures.ipynb": "file",
        "transfer_learning/transfer_learning.ipynb": "file",
        "evaluation/evaluation.ipynb": "file",
    }
    
    missing = []
    for item, item_type in required_files.items():
        path = workspace / item
        if path.exists():
            if item_type == "directory":
                count = len(list(path.glob("**/*")))
                print(f"  ✓ {item}/ (contains {count} items)")
            else:
                size = path.stat().st_size / 1024
                print(f"  ✓ {item} ({size:.1f} KB)")
        else:
            print(f"  ✗ {item} - MISSING")
            missing.append(item)
    
    if missing:
        print(f"\nMissing files: {', '.join(missing)}")
        return False
    
    print("\n✓ All required files found!")
    return True


def test_jupyter():
    """Test if Jupyter is working"""
    print("\nTesting Jupyter installation...")
    try:
        result = subprocess.run(
            ["jupyter", "--version"],
            capture_output=True,
            text=True,
            timeout=5
        )
        if result.returncode == 0:
            print(f"  ✓ Jupyter version: {result.stdout.strip()}")
            return True
        else:
            print(f"  ✗ Jupyter error: {result.stderr}")
            return False
    except Exception as e:
        print(f"  ✗ Jupyter not found or error: {e}")
        return False


def test_tensorflow():
    """Test TensorFlow and GPU"""
    print("\nTesting TensorFlow...")
    try:
        import tensorflow as tf
        print(f"  ✓ TensorFlow version: {tf.__version__}")
        
        # Check for GPU
        gpus = tf.config.list_physical_devices('GPU')
        if gpus:
            print(f"  ✓ GPU detected: {len(gpus)} device(s)")
            for gpu in gpus:
                print(f"    - {gpu.name}")
        else:
            print(f"  ⚠ No GPU detected (will use CPU - slower)")
        
        return True
    except Exception as e:
        print(f"  ✗ TensorFlow error: {e}")
        return False


def test_opencv():
    """Test OpenCV"""
    print("\nTesting OpenCV...")
    try:
        import cv2
        print(f"  ✓ OpenCV version: {cv2.__version__}")
        
        # Try loading cascade
        workspace = Path(__file__).parent
        cascade_path = workspace / "haarcascade_frontalface_default.xml"
        
        cascade = cv2.CascadeClassifier(str(cascade_path))
        if cascade.empty():
            print(f"  ✗ Could not load cascade classifier from {cascade_path}")
            return False
        else:
            print(f"  ✓ Cascade classifier loaded successfully")
            return True
    except Exception as e:
        print(f"  ✗ OpenCV error: {e}")
        return False


def list_notebooks():
    """List all notebooks"""
    print("\nAvailable notebooks:")
    workspace = Path(__file__).parent
    
    notebooks = sorted(workspace.glob("*.ipynb"))
    for i, nb in enumerate(notebooks, 1):
        size = nb.stat().st_size / (1024 * 1024)
        print(f"  {i}. {nb.name} ({size:.2f} MB)")


def list_models():
    """List generated models"""
    print("\nGenerated models:")
    workspace = Path(__file__).parent
    
    models = sorted(workspace.glob("*.h5"))
    if not models:
        print("  (No models generated yet)")
    else:
        for model in models:
            size = model.stat().st_size / (1024 * 1024)
            print(f"  • {model.name} ({size:.2f} MB)")


def run_full_test():
    """Run all tests"""
    print("=" * 80)
    print("RUNNING FULL SYSTEM TEST")
    print("=" * 80 + "\n")
    
    tests = [
        ("Imports", test_imports),
        ("Files", test_files),
        ("Jupyter", test_jupyter),
        ("TensorFlow", test_tensorflow),
        ("OpenCV", test_opencv),
    ]
    
    results = []
    for name, test_func in tests:
        try:
            result = test_func()
            results.append((name, result))
        except Exception as e:
            print(f"\n✗ Error in {name} test: {e}")
            results.append((name, False))
    
    print("\n" + "=" * 80)
    print("TEST RESULTS")
    print("=" * 80)
    
    for name, result in results:
        status = "✓ PASS" if result else "✗ FAIL"
        print(f"{status}: {name}")
    
    all_passed = all(result for _, result in results)
    
    print("\n" + "=" * 80)
    if all_passed:
        print("✓ ALL TESTS PASSED - Ready to run workflow!")
    else:
        print("✗ Some tests failed - fix issues above before running workflow")
    print("=" * 80)
    
    return 0 if all_passed else 1


def run_notebook_test(notebook_name):
    """Test run a single notebook"""
    workspace = Path(__file__).parent
    notebook_path = workspace / notebook_name
    
    if not notebook_path.exists():
        print(f"✗ Notebook not found: {notebook_name}")
        return 1
    
    print(f"Testing notebook: {notebook_name}")
    print("=" * 80)
    
    try:
        result = subprocess.run(
            [
                "jupyter", "nbconvert",
                "--to", "notebook",
                "--execute",
                "--ExecutePreprocessor.timeout=600",  # 10 min timeout for test
                "--output", str(notebook_path.with_stem(f"{notebook_path.stem}_test")),
                str(notebook_path)
            ],
            cwd=workspace,
            timeout=700
        )
        
        return result.returncode
    except subprocess.TimeoutExpired:
        print("✗ Notebook execution timed out")
        return 1
    except Exception as e:
        print(f"✗ Error executing notebook: {e}")
        return 1


def main():
    parser = argparse.ArgumentParser(
        description="Deep Learning Workflow Utility",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python workflow_utils.py --test              Run all system tests
  python workflow_utils.py --import-test       Test Python imports only
  python workflow_utils.py --list-notebooks    List all notebooks
  python workflow_utils.py --list-models       List generated models
  python workflow_utils.py --test-notebook haar_cascade_face_detection.ipynb
        """
    )
    
    parser.add_argument(
        "--test",
        action="store_true",
        help="Run all system tests"
    )
    parser.add_argument(
        "--import-test",
        action="store_true",
        help="Test Python imports only"
    )
    parser.add_argument(
        "--file-test",
        action="store_true",
        help="Test file/directory existence"
    )
    parser.add_argument(
        "--jupyter-test",
        action="store_true",
        help="Test Jupyter installation"
    )
    parser.add_argument(
        "--tf-test",
        action="store_true",
        help="Test TensorFlow and GPU"
    )
    parser.add_argument(
        "--cv-test",
        action="store_true",
        help="Test OpenCV and cascade classifier"
    )
    parser.add_argument(
        "--list-notebooks",
        action="store_true",
        help="List available notebooks"
    )
    parser.add_argument(
        "--list-models",
        action="store_true",
        help="List generated models"
    )
    parser.add_argument(
        "--test-notebook",
        type=str,
        metavar="NOTEBOOK",
        help="Test run a specific notebook"
    )
    
    args = parser.parse_args()
    
    if not any(vars(args).values()):
        parser.print_help()
        return 0
    
    if args.test:
        return run_full_test()
    
    if args.import_test:
        return 0 if test_imports() else 1
    
    if args.file_test:
        return 0 if test_files() else 1
    
    if args.jupyter_test:
        return 0 if test_jupyter() else 1
    
    if args.tf_test:
        return 0 if test_tensorflow() else 1
    
    if args.cv_test:
        return 0 if test_opencv() else 1
    
    if args.list_notebooks:
        list_notebooks()
        return 0
    
    if args.list_models:
        list_models()
        return 0
    
    if args.test_notebook:
        return run_notebook_test(args.test_notebook)
    
    return 0


if __name__ == "__main__":
    sys.exit(main())
