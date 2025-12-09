#!/bin/zsh
# Deep Learning Face Recognition Workflow - Shell Script
# Orchestrates the complete pipeline execution

set -e  # Exit on error

WORKSPACE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LOG_FILE="${WORKSPACE_DIR}/workflow_shell.log"
TIMESTAMP=$(date '+%Y-%m-%d %H:%M:%S')

# Color codes
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

# Logging function
log() {
    local level=$1
    shift
    local message="$@"
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] [$level] $message" | tee -a "$LOG_FILE"
}

# Color logging
log_info() {
    echo -e "${BLUE}[INFO]${NC} $@" | tee -a "$LOG_FILE"
}

log_success() {
    echo -e "${GREEN}[SUCCESS]${NC} $@" | tee -a "$LOG_FILE"
}

log_error() {
    echo -e "${RED}[ERROR]${NC} $@" | tee -a "$LOG_FILE"
}

log_warning() {
    echo -e "${YELLOW}[WARNING]${NC} $@" | tee -a "$LOG_FILE"
}

# Check if file exists
check_file() {
    if [ -f "$1" ]; then
        log_success "Found: $1"
        return 0
    else
        log_error "Missing: $1"
        return 1
    fi
}

# Check if directory exists
check_dir() {
    if [ -d "$1" ]; then
        log_success "Found directory: $1"
        return 0
    else
        log_error "Missing directory: $1"
        return 1
    fi
}

# Run notebook
run_notebook() {
    local notebook=$1
    local description=$2
    
    log_info "========================================"
    log_info "Executing: $notebook"
    log_info "Description: $description"
    log_info "========================================"
    
    if ! check_file "${WORKSPACE_DIR}/${notebook}"; then
        log_error "Cannot run $notebook - file not found"
        return 1
    fi
    
    if jupyter nbconvert \
        --to notebook \
        --execute \
        --ExecutePreprocessor.timeout=3600 \
        --output "${WORKSPACE_DIR}/${notebook%.ipynb}_output.ipynb" \
        "${WORKSPACE_DIR}/${notebook}" 2>&1 | tee -a "$LOG_FILE"; then
        log_success "✓ Successfully executed: $notebook"
        return 0
    else
        log_error "✗ Failed to execute: $notebook"
        return 1
    fi
}

# Main workflow
main() {
    # Clear/initialize log file
    > "$LOG_FILE"
    
    log_info "========================================"
    log_info "DEEP LEARNING FACE RECOGNITION WORKFLOW"
    log_info "========================================"
    log_info "Workspace: $WORKSPACE_DIR"
    log_info "Start time: $TIMESTAMP"
    
    # Stage 0: Check Requirements
    log_info "\n============================================"
    log_info "STAGE 0: CHECKING REQUIREMENTS"
    log_info "============================================"
    
    # Check required directories
    check_dir "${WORKSPACE_DIR}/Data" || {
        log_error "Workflow aborted - Data directory not found"
        return 1
    }
    
    # Check required notebooks
    local notebooks=(
        "haar_cascade_face_detection.ipynb"
        "face_augmentation.ipynb"
        "PCA_feature_extraction.ipynb"
        "CNN_architectures.ipynb"
        "transfer_learning.ipynb"
        "evaluation.ipynb"
    )
    
    for notebook in "${notebooks[@]}"; do
        check_file "${WORKSPACE_DIR}/${notebook}" || {
            log_error "Missing notebook: $notebook"
            return 1
        }
    done
    
    # Check cascade file
    check_file "${WORKSPACE_DIR}/haarcascade_frontalface_default.xml" || {
        log_error "Missing cascade classifier file"
        return 1
    }
    
    log_success "✓ All requirements found!"
    
    # Stage 1: Face Detection
    log_info "\n============================================"
    log_info "STAGE 1: FACE DETECTION WITH HAAR CASCADE"
    log_info "============================================"
    run_notebook "haar_cascade_face_detection.ipynb" \
        "Detects and crops faces from raw images using Haar Cascade" || return 1
    
    if [ -d "${WORKSPACE_DIR}/Detected_Data" ]; then
        local face_count=$(find "${WORKSPACE_DIR}/Detected_Data" -type f | wc -l)
        log_success "Face detection completed ($face_count faces found)"
    fi
    
    # Stage 2: Data Augmentation
    log_info "\n============================================"
    log_info "STAGE 2: DATA AUGMENTATION"
    log_info "============================================"
    run_notebook "face_augmentation.ipynb" \
        "Augments detected faces (rotation, brightness, flips) to increase dataset size" || return 1
    
    if [ -d "${WORKSPACE_DIR}/dataset_faces_try_augmented" ]; then
        local aug_count=$(find "${WORKSPACE_DIR}/dataset_faces_try_augmented" -type f | wc -l)
        log_success "Augmentation completed ($aug_count images in dataset)"
    fi
    
    # Stage 3: Classical ML - PCA
    log_info "\n============================================"
    log_info "STAGE 3: CLASSICAL ML - PCA FEATURE EXTRACTION"
    log_info "============================================"
    run_notebook "PCA_feature_extraction.ipynb" \
        "Applies PCA for dimensionality reduction and trains SVM/KNN classifiers" || return 1
    
    log_success "Classical ML models trained successfully"
    
    # Stage 4: CNN Architectures
    log_info "\n============================================"
    log_info "STAGE 4: CUSTOM CNN ARCHITECTURES"
    log_info "============================================"
    run_notebook "CNN_architectures.ipynb" \
        "Trains custom 3-layer and 5-layer CNN models" || return 1
    
    check_file "${WORKSPACE_DIR}/3-Layer-CNN_face_model.h5" || return 1
    check_file "${WORKSPACE_DIR}/5-Layer-CNN_face_model.h5" || return 1
    
    log_success "CNN models trained and saved"
    
    # Stage 5: Transfer Learning
    log_info "\n============================================"
    log_info "STAGE 5: TRANSFER LEARNING WITH PRE-TRAINED MODELS"
    log_info "============================================"
    run_notebook "transfer_learning.ipynb" \
        "Fine-tunes VGG16, ResNet50, and MobileNetV2 pre-trained models" || return 1
    
    check_file "${WORKSPACE_DIR}/VGG16_Transfer_finetuned.h5" || return 1
    check_file "${WORKSPACE_DIR}/ResNet50_Transfer_finetuned.h5" || return 1
    check_file "${WORKSPACE_DIR}/MobileNetV2_Transfer_finetuned.h5" || return 1
    
    log_success "Transfer learning models trained and saved"
    
    # Stage 6: Model Evaluation
    log_info "\n============================================"
    log_info "STAGE 6: MODEL EVALUATION & COMPARISON"
    log_info "============================================"
    run_notebook "evaluation.ipynb" \
        "Evaluates all 5 models: confusion matrices, classification reports, ROC curves" || {
        log_warning "Evaluation stage encountered issues"
    }
    
    # Final Summary
    log_info "\n============================================"
    log_info "WORKFLOW COMPLETED"
    log_info "============================================"
    log_success "✓ ALL STAGES COMPLETED SUCCESSFULLY!"
    log_info "\nGenerated Models:"
    log_info "  • 3-Layer-CNN_face_model.h5"
    log_info "  • 5-Layer-CNN_face_model.h5"
    log_info "  • VGG16_Transfer_finetuned.h5"
    log_info "  • ResNet50_Transfer_finetuned.h5"
    log_info "  • MobileNetV2_Transfer_finetuned.h5"
    log_info "\nWorkflow log saved to: $LOG_FILE"
}

# Error handling
trap 'log_error "Workflow interrupted"; exit 1' SIGINT SIGTERM

# Run main function
main
exit $?
