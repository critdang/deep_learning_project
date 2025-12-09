# Deep Learning Face Recognition - Complete Workflow Guide

Automated workflow scripts to execute your complete deep learning pipeline from data preprocessing through model evaluation. **No more running notebooks one by one!**

## 🚀 Quick Start (30 seconds)

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Run the workflow
python run_workflow.py

# That's it! Grab coffee and wait 1-3 hours ☕
```

Monitor progress:
```bash
tail -f workflow_log.txt
```

## 📋 The 6-Stage Pipeline

| # | Stage | Input | Output | Time |
|---|-------|-------|--------|------|
| 1 | **Haar Cascade Face Detection** | `Data/` | `Detected_Data/` | 5-15 min |
| 2 | **Data Augmentation** | `Detected_Data/` | `dataset_faces_try_augmented/` (4x larger) | 10-20 min |
| 3 | **Classical ML (PCA/SVM/KNN)** | Augmented data | Performance reports | 5-10 min |
| 4 | **Custom CNN Models** | Augmented data | 2 CNN models (.h5) | 30-60 min |
| 5 | **Transfer Learning** | Augmented data | 3 Transfer models (.h5) | 30-60 min |
| 6 | **Model Evaluation** | 5 models | Metrics, confusion matrices, ROC curves | 5-10 min |

**Total Runtime:** 1-3 hours (depends on GPU availability and dataset size)

## 📦 How to Use

### Option 1: Python Script (Recommended - Best Error Handling)
```bash
python run_workflow.py
```
✅ Cross-platform (Windows, macOS, Linux)
✅ Better error handling and recovery
✅ Detailed progress logging
✅ Output verification after each stage
✅ Automatic resume on failure

### Option 2: Shell Script (macOS/Linux only)
```bash
chmod +x run_workflow.sh  # First time only
./run_workflow.sh
```

### Option 3: Manual Individual Execution
```bash
# Run specific notebooks manually (if one stage fails)
jupyter nbconvert --to notebook --execute --output output.ipynb notebook_name.ipynb
```

## 🔧 Before Running: System Verification

Verify your system is ready:

```bash
# Test all dependencies and files
python workflow_utils.py --test

# Individual tests
python workflow_utils.py --import-test      # Check Python packages
python workflow_utils.py --file-test        # Check required files
python workflow_utils.py --tf-test          # Check TensorFlow & GPU
python workflow_utils.py --cv-test          # Check OpenCV & cascade
python workflow_utils.py --list-notebooks   # List all notebooks
python workflow_utils.py --list-models      # List generated models
```

## 📂 Required Directory Structure

```
Your Project Directory/
├── Data/                                    (REQUIRED - Your raw images)
│   ├── Thailand/                           (image files here)
│   └── Vietnam/                            (image files here)
├── haarcascade_frontalface_default.xml      (REQUIRED - Cascade file)
├── haar_cascade_face_detection.ipynb        (REQUIRED)
├── face_augmentation.ipynb                  (REQUIRED)
├── PCA_feature_extraction.ipynb             (REQUIRED)
├── CNN_architectures.ipynb                  (REQUIRED)
├── transfer_learning.ipynb                  (REQUIRED)
├── evaluation.ipynb                       (REQUIRED)
├── run_workflow.py                          (NEW - Main script)
├── run_workflow.sh                          (NEW - Alternative script)
├── workflow_config.py                       (NEW - Configuration)
├── workflow_utils.py                        (NEW - Testing utility)
└── requirements.txt                         (NEW - Dependencies)
```

## 📦 Python Dependencies

Install all required packages:

```bash
pip install -r requirements.txt
```

Or manually:
```bash
pip install numpy pandas matplotlib seaborn scikit-learn tensorflow opencv-python Pillow jupyter
```

**Recommended versions:**
- Python: 3.8+
- TensorFlow: 2.x
- NumPy: 1.19+
- OpenCV: 4.5+

## 📊 What the Workflow Generates

### ✅ 5 Trained Models (200-500 MB each)
```
3-Layer-CNN_face_model.h5           # Custom 3-layer CNN
5-Layer-CNN_face_model.h5           # Custom 5-layer CNN
VGG16_Transfer_finetuned.h5         # Fine-tuned VGG16
ResNet50_Transfer_finetuned.h5      # Fine-tuned ResNet50
MobileNetV2_Transfer_finetuned.h5   # Fine-tuned MobileNetV2
```

### ✅ Processed Data
```
Detected_Data/                      # Detected faces from Haar Cascade
dataset_faces_try_augmented/        # Augmented dataset (4x original size)
```

### ✅ Visualizations & Reports
```
confusion_matrix_3layer.png         # Confusion matrix - 3-layer CNN
confusion_matrix_5layer.png         # Confusion matrix - 5-layer CNN
confusion_matrix_vgg16.png          # Confusion matrix - VGG16
confusion_matrix_resnet50.png       # Confusion matrix - ResNet50
confusion_matrix_mobilenet.png      # Confusion matrix - MobileNetV2
roc_curve_comparison.png            # ROC curves for all models
cnn_comparison_results.png          # CNN training history
transfer_learning_comparison.png    # Transfer learning comparison
workflow_log.txt                    # Detailed execution log
```

## 🎯 All Commands Reference

### Installation & Setup
```bash
cd /Users/huydangquoc/Desktop/Final_DeepLearning_Group_Project
pip install -r requirements.txt
python workflow_utils.py --test
```

### Run Workflow
```bash
python run_workflow.py              # Python script (RECOMMENDED)
./run_workflow.sh                   # Shell script alternative
```

### Monitor & Debug
```bash
tail -f workflow_log.txt            # Real-time log monitoring
cat workflow_log.txt                # View complete log
python workflow_utils.py --test     # Verify system is ready
python workflow_utils.py --tf-test  # Check GPU availability
```

### Individual Notebook Execution
```bash
# If you need to run specific notebooks manually
jupyter nbconvert --to notebook --execute --output output.ipynb haar_cascade_face_detection.ipynb
jupyter nbconvert --to notebook --execute --output output.ipynb face_augmentation.ipynb
jupyter nbconvert --to notebook --execute --output output.ipynb PCA_feature_extraction.ipynb
jupyter nbconvert --to notebook --execute --output output.ipynb CNN_architectures.ipynb
jupyter nbconvert --to notebook --execute --output output.ipynb transfer_learning.ipynb
jupyter nbconvert --to notebook --execute --output output.ipynb evaluation.ipynb
```

## 🔍 Troubleshooting Guide

### ❌ "Jupyter command not found"
```bash
pip install jupyter
```

### ❌ "Module not found" (numpy, tensorflow, etc.)
```bash
# Install missing package
pip install <package_name>

# Or reinstall all dependencies
pip install -r requirements.txt
```

### ❌ "File not found" or "No such file or directory"
```bash
# Verify all required files exist
python workflow_utils.py --file-test

# Check if you're in the correct directory
pwd
cd /Users/huydangquoc/Desktop/Final_DeepLearning_Group_Project
```

### ❌ "Out of memory" errors
- Close other applications
- Reduce batch_size in notebooks (edit and re-run)
- Use GPU instead of CPU (see GPU section below)

### ❌ "GPU not being used"
```bash
# Check if GPU is detected
python -c "import tensorflow as tf; print(tf.config.list_physical_devices('GPU'))"

# If empty list, install CUDA/cuDNN:
# Visit: https://www.tensorflow.org/install/source#gpu
```

### ❌ Process interrupts or gets stuck
```bash
# Kill the Jupyter process
pkill -f jupyter

# Restart from where it stopped
python run_workflow.py
```

### ❌ One stage fails - how to resume?
The script automatically skips completed stages. To resume:
```bash
python run_workflow.py
# It will detect completed stages and continue from the failed one
```

## ⏱️ Estimated Execution Times

| Stage | Duration |
|-------|----------|
| Face Detection | 5-15 minutes |
| Data Augmentation | 10-20 minutes |
| Classical ML (PCA) | 5-10 minutes |
| CNN Training (3 & 5 layer) | 30-60 minutes |
| Transfer Learning | 30-60 minutes |
| Evaluation | 5-10 minutes |
| **TOTAL** | **1-3 hours** |

⚡ **Using GPU:** Cuts time in half!
⚡ **Using CPU:** Takes full 1-3 hours

## 💡 Performance Tips

### Speed Up Execution
1. **Use GPU** - Most impactful optimization
   ```bash
   python -c "import tensorflow as tf; print(tf.config.list_physical_devices('GPU'))"
   ```
   If empty, install CUDA/cuDNN

2. **Reduce epochs** - Edit notebooks and set `epochs = 5` for testing
3. **Smaller batch size** - Faster training (trades memory for speed)
4. **Skip augmentation** - Set `augmentations_factor = 1` for testing

### Verify System Health
```bash
# Check GPU
nvidia-smi

# Check available memory
python -c "import psutil; print(psutil.virtual_memory())"

# List TensorFlow devices
python -c "import tensorflow as tf; print(tf.sysconfig.get_build_info()['cuda_version'])"
```

## ✅ Verification Checklist

After workflow completes, verify:

- [ ] `Detected_Data/` folder exists with detected faces
- [ ] `dataset_faces_try_augmented/` has ~4x more images
- [ ] All 5 `.h5` model files exist and are > 10 MB
- [ ] `workflow_log.txt` shows "All stages completed successfully!"
- [ ] PNG visualization files are generated
- [ ] No error messages in the log file

```bash
# Quick verification script
ls -lh *.h5                          # Check model files exist
du -sh Detected_Data/                # Check detected data size
du -sh dataset_faces_try_augmented/  # Check augmented data size
grep -i "error\|failed" workflow_log.txt  # Check for errors
```

## 🗺️ Pipeline Visual Flow

```
DATA INPUT: Data/ (Thailand/, Vietnam/)
                          │
                          ▼
        ┌─────────────────────────────┐
        │ STAGE 1: Haar Face Detection │
        └─────────────────────────────┘
                          │
                Detected_Data/ folder
                          │
                          ▼
        ┌─────────────────────────────┐
        │  STAGE 2: Data Augmentation  │
        └─────────────────────────────┘
                          │
        dataset_faces_try_augmented/
                          │
        ┌─────────┬───────┴───────┬──────────┐
        │         │               │          │
        ▼         ▼               ▼          ▼
    ┌────┐  ┌────────┐  ┌──────────────┐  (etc)
    │ PCA│  │3-CNN   │  │Transfer: VGG │
    │SVM │  │5-CNN   │  │ResNet/Mobile │
    │KNN │  └────────┘  └──────────────┘
    └────┘
        │
        └─────────────┬──────────────┘
                      │
            ALL 5 MODELS (.h5 files)
                      │
                      ▼
        ┌──────────────────────────────┐
        │  STAGE 6: Model Evaluation   │
        │   Confusion matrices         │
        │   Classification reports     │
        │   ROC curves                 │
        └──────────────────────────────┘
                      │
            FINAL OUTPUTS & RESULTS
```

## 📝 Log File Locations

Monitor execution progress:

```bash
# Python script log
tail -f workflow_log.txt

# Shell script log
tail -f workflow_shell.log
```

Expected log contents:
- Timestamp of each stage
- Input/output paths
- File counts and sizes
- Execution time per stage
- Any warnings or errors
- Completion status

## 🎓 Understanding the Models

### Stage 4: Custom CNN Models
- **3-Layer CNN:** Shallow, faster training, baseline comparison
- **5-Layer CNN:** Deeper, learns more complex features, slightly slower

### Stage 5: Transfer Learning Models
- **VGG16:** Good for feature extraction
- **ResNet50:** Good balance of speed and accuracy
- **MobileNetV2:** Fastest, best for deployment

### Stage 6: Evaluation
Uses all 5 models to compare performance metrics:
- Accuracy
- Precision & Recall
- F1-Score
- Confusion matrices
- ROC-AUC scores

## 🆘 Need More Help?

1. **Check the log file first:**
   ```bash
   cat workflow_log.txt
   ```

2. **Test individual components:**
   ```bash
   python workflow_utils.py --test
   ```

3. **Verify system requirements:**
   ```bash
   python workflow_utils.py --import-test
   python workflow_utils.py --tf-test
   ```

4. **Run individual notebooks manually** if one stage fails:
   ```bash
   jupyter nbconvert --to notebook --execute --output output.ipynb problem_notebook.ipynb
   ```

## 📊 Files Created by This Setup

```
run_workflow.py              # Main workflow orchestrator (~300 lines)
run_workflow.sh              # Shell script alternative (~250 lines)
workflow_config.py           # Configuration settings (customize here)
workflow_utils.py            # Testing & debugging utility
requirements.txt             # Python dependencies
README_WORKFLOW.md           # This file
```

All these files automate your entire pipeline!
