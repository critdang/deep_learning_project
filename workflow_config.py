"""
Workflow Configuration File
Customize workflow parameters without modifying the main scripts
"""

# ============================================================================
# WORKFLOW EXECUTION SETTINGS
# ============================================================================

# Set to True to execute each stage, False to skip
EXECUTE_STAGES = {
    "face_detection": True,
    "data_augmentation": True,
    "classical_ml_pca": True,
    "cnn_architectures": True,
    "transfer_learning": True,
    "model_evaluation": True,
}

# Timeout for notebook execution (in seconds)
# Default: 3600 (1 hour) - increase if training takes longer
NOTEBOOK_EXECUTION_TIMEOUT = 3600

# Continue execution even if a stage fails
CONTINUE_ON_ERROR = False

# ============================================================================
# PATHS AND DIRECTORIES
# ============================================================================

# Input/Output directory paths (relative to workspace)
PATHS = {
    "raw_data": "Data",
    "detected_data": "Detected_Data",
    "augmented_data": "dataset_faces_try_augmented",
    "models": ".",  # Where to save trained models
    "cascade_classifier": "haarcascade_frontalface_default.xml",
}

# ============================================================================
# NOTEBOOK CONFIGURATION
# ============================================================================

NOTEBOOKS = {
    "face_detection": {
        "name": "haar_cascade_face_detection.ipynb",
        "description": "Detects and crops faces from raw images using Haar Cascade",
        "required_inputs": ["Data"],
        "expected_outputs": ["Detected_Data"],
    },
    "data_augmentation": {
        "name": "face_augmentation.ipynb",
        "description": "Augments detected faces to increase dataset size",
        "required_inputs": ["Detected_Data"],
        "expected_outputs": ["dataset_faces_try_augmented"],
    },
    "classical_ml_pca": {
        "name": "PCA_feature_extraction.ipynb",
        "description": "Applies PCA and trains SVM/KNN classifiers",
        "required_inputs": ["dataset_faces_try_augmented"],
        "expected_outputs": [],  # Outputs are printed, not files
    },
    "cnn_architectures": {
        "name": "CNN_architectures.ipynb",
        "description": "Trains custom 3-layer and 5-layer CNN models",
        "required_inputs": ["dataset_faces_try_augmented"],
        "expected_outputs": ["3-Layer-CNN_face_model.h5", "5-Layer-CNN_face_model.h5"],
    },
    "transfer_learning": {
        "name": "transfer_learning.ipynb",
        "description": "Fine-tunes VGG16, ResNet50, and MobileNetV2 models",
        "required_inputs": ["dataset_faces_try_augmented"],
        "expected_outputs": [
            "VGG16_Transfer_finetuned.h5",
            "ResNet50_Transfer_finetuned.h5",
            "MobileNetV2_Transfer_finetuned.h5",
        ],
    },
    "model_evaluation": {
        "name": "evaluation.ipynb",
        "description": "Evaluates all 5 models with metrics and visualizations",
        "required_inputs": [
            "3-Layer-CNN_face_model.h5",
            "5-Layer-CNN_face_model.h5",
            "VGG16_Transfer_finetuned.h5",
            "ResNet50_Transfer_finetuned.h5",
            "MobileNetV2_Transfer_finetuned.h5",
        ],
        "expected_outputs": [],  # Outputs are plots and reports
    },
}

# ============================================================================
# LOGGING SETTINGS
# ============================================================================

LOGGING = {
    "log_file": "workflow_log.txt",
    "verbose": True,  # Print detailed output
    "save_notebook_outputs": True,  # Save executed notebooks with outputs
}

# ============================================================================
# VALIDATION SETTINGS
# ============================================================================

VALIDATION = {
    "check_requirements_before_start": True,
    "verify_outputs_after_each_stage": True,
    "check_model_file_sizes": True,  # Warn if model files are suspiciously small
    "min_model_file_size_mb": 10,  # Minimum expected model file size in MB
}

# ============================================================================
# PERFORMANCE SETTINGS
# ============================================================================

PERFORMANCE = {
    "max_parallel_notebooks": 1,  # Run notebooks sequentially (1) or in parallel
    "gpu_enabled": True,  # Use GPU if available
}

# ============================================================================
# NOTIFICATION SETTINGS
# ============================================================================

NOTIFICATIONS = {
    "send_email_on_completion": False,  # Set to True to enable email notifications
    "email_recipient": "your-email@example.com",
    "email_on_error": True,
}

# ============================================================================
# OPTIONAL: CUSTOM PARAMETERS FOR EACH STAGE
# ============================================================================

# These can be used to inject parameters into notebooks programmatically
# (would require modifying notebooks to use config file parameters)

STAGE_PARAMETERS = {
    "face_detection": {
        "cascade_scale_factor": 1.1,
        "min_neighbors": 44,
        "min_size": (30, 30),
    },
    "data_augmentation": {
        "augmentation_factor": 4,
        "target_size": (150, 150),
        "batch_size": 1,
    },
    "cnn_architectures": {
        "image_height": 224,
        "image_width": 224,
        "batch_size": 32,
        "epochs": 20,
    },
    "transfer_learning": {
        "image_height": 224,
        "image_width": 224,
        "batch_size": 32,
        "epochs": 10,
        "learning_rate": 0.0001,
    },
}

# ============================================================================
# DEBUG SETTINGS
# ============================================================================

DEBUG = {
    "dry_run": False,  # Show what would be run without actually running
    "skip_slow_stages": False,  # Skip CNN and Transfer Learning for quick test
    "limit_samples": False,  # Use only subset of data for testing
    "limit_samples_count": 100,  # Number of samples to use if limit_samples=True
}
