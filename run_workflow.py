#!/usr/bin/env python3
"""
Deep Learning Face Recognition Workflow Automation
Orchestrates the entire pipeline from data preprocessing to model evaluation
"""

import os
import sys
import time
import subprocess
from pathlib import Path
from datetime import datetime


class WorkflowManager:
    """Manages the execution of the deep learning workflow"""
    
    def __init__(self, workspace_dir):
        self.workspace_dir = Path(workspace_dir)
        self.start_time = None
        self.log_file = self.workspace_dir / "workflow_log.txt"
        self.failed_stages = []
        
    def log(self, message, level="INFO"):
        """Log messages to both console and file"""
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        log_message = f"[{timestamp}] [{level}] {message}"
        print(log_message)
        
        with open(self.log_file, "a") as f:
            f.write(log_message + "\n")
    
    def check_requirements(self):
        """Verify all required files and folders exist"""
        self.log("=" * 80)
        self.log("🔍 CHECKING WORKFLOW REQUIREMENTS")
        self.log("=" * 80)
        
        # Check for required folders
        required_dirs = ["Data"]
        missing_dirs = []
        
        for dir_name in required_dirs:
            dir_path = self.workspace_dir / dir_name
            if dir_path.exists():
                count = len(list(dir_path.glob("**/*")))
                self.log(f"✅ Found directory: {dir_name} ({count} items)")
            else:
                self.log(f"❌ Missing directory: {dir_name}", level="ERROR")
                missing_dirs.append(dir_name)
        
        # Check for required notebooks
        required_notebooks = [
            "preprocessing/haar_cascade_face_detection.ipynb",
            "preprocessing/face_augmentation.ipynb",
            "classical_ML/PCA_feature_extraction.ipynb",
            "CNN_architecture/CNN_architectures.ipynb",
            "transfer_learning/transfer_learning.ipynb",
            "evaluation/evaluation.ipynb"
        ]
        
        missing_notebooks = []
        for notebook in required_notebooks:
            notebook_path = self.workspace_dir / notebook
            if notebook_path.exists():
                self.log(f"✓ Found notebook: {notebook}")
            else:
                self.log(f"✗ Missing notebook: {notebook}", level="ERROR")
                missing_notebooks.append(notebook)
        
        # Check for required XML file
        xml_file = self.workspace_dir / "haarcascade_frontalface_default.xml"
        if xml_file.exists():
            self.log(f"✓ Found cascade file: haarcascade_frontalface_default.xml")
        else:
            self.log(f"✗ Missing cascade file: haarcascade_frontalface_default.xml", level="ERROR")
        
        if missing_dirs or missing_notebooks:
            self.log("\n⚠️  MISSING REQUIREMENTS - Some files are missing!", level="ERROR")
            return False
        
        self.log("\n✓ All requirements found!\n")
        return True
    
    def run_notebook(self, notebook_name, description=""):
        """Execute a Jupyter notebook without creating output files"""
        notebook_path = self.workspace_dir / notebook_name
        
        if not notebook_path.exists():
            self.log(f"✗ Notebook not found: {notebook_name}", level="ERROR")
            return False
        
        self.log("=" * 80)
        self.log(f"🚀 STARTING: {notebook_name}")
        if description:
            self.log(f"📝 {description}")
        self.log("=" * 80)
        
        try:
            # Execute notebook in-place using nbconvert
            # --execute: run the notebook
            # --inplace: modify the original file instead of creating *_output.ipynb
            # --ExecutePreprocessor.timeout=600: increase timeout to 10 minutes per cell
            cmd = [
                "jupyter", "nbconvert",
                "--to", "notebook",
                "--execute",
                "--inplace",
                "--ExecutePreprocessor.timeout=600",
                str(notebook_path)
            ]
            
            self.log(f"⏳ Executing notebook (this may take several minutes)...\n")
            
            # Run with live output streaming
            process = subprocess.Popen(
                cmd, 
                cwd=self.workspace_dir, 
                stdout=subprocess.PIPE, 
                stderr=subprocess.STDOUT,
                text=True
            )
            
            # Stream output in real-time
            for line in process.stdout:
                line = line.rstrip()
                if line:
                    self.log(f"  {line}")
            
            return_code = process.wait()
            
            if return_code == 0:
                self.log(f"✅ Successfully completed: {notebook_name}\n")
                return True
            else:
                self.log(f"❌ Error executing {notebook_name} (exit code: {return_code})", level="ERROR")
                self.failed_stages.append(notebook_name)
                return False
                
        except Exception as e:
            # Fallback to nbconvert if papermill not available
            self.log(f"⚠️  Papermill not available, using nbconvert...", level="WARNING")
            return self._run_notebook_nbconvert(notebook_name)
    
    def _run_notebook_nbconvert(self, notebook_name):
        """Fallback: Execute notebook using nbconvert"""
        notebook_path = self.workspace_dir / notebook_name
        
        try:
            cmd = [
                "jupyter", "nbconvert",
                "--to", "notebook",
                "--execute",
                "--ExecutePreprocessor.timeout=3600",
                "--inplace",
                str(notebook_path)
            ]
            
            self.log(f"Running with nbconvert...\n")
            result = subprocess.run(cmd, cwd=self.workspace_dir, capture_output=True, text=True)
            
            if result.returncode == 0:
                self.log(f"✅ Successfully completed: {notebook_name}\n")
                return True
            else:
                self.log(f"❌ Error executing {notebook_name}", level="ERROR")
                if result.stderr:
                    self.log(f"Details: {result.stderr[:500]}", level="ERROR")
                self.failed_stages.append(notebook_name)
                return False
                
        except Exception as e:
            self.log(f"❌ Exception executing {notebook_name}: {str(e)}", level="ERROR")
            self.failed_stages.append(notebook_name)
            return False
    
    def verify_output(self, expected_output, description=""):
        """Verify that expected output files/folders exist"""
        self.log(f"Verifying output: {description}...")
        
        if isinstance(expected_output, str):
            expected_output = [expected_output]
        
        all_exist = True
        for output in expected_output:
            output_path = self.workspace_dir / output
            if output_path.exists():
                if output_path.is_dir():
                    num_items = len(list(output_path.glob("**/*")))
                    self.log(f"  ✓ {output} (contains {num_items} items)")
                else:
                    size_mb = output_path.stat().st_size / (1024 * 1024)
                    self.log(f"  ✓ {output} ({size_mb:.2f} MB)")
            else:
                self.log(f"  ✗ Missing: {output}", level="ERROR")
                all_exist = False
        
        return all_exist
    
    def run_workflow(self):
        """Execute the complete workflow"""
        self.start_time = time.time()
        
        # Clear previous log
        with open(self.log_file, "w") as f:
            f.write("")
        
        self.log("=" * 80)
        self.log("DEEP LEARNING FACE RECOGNITION WORKFLOW")
        self.log("=" * 80)
        self.log(f"Workspace: {self.workspace_dir}\n")
        
        # Stage 1: Check Requirements
        if not self.check_requirements():
            self.log("\nWorkflow aborted: Missing requirements", level="ERROR")
            return False
        
        # Stage 1: Face Detection with Haar Cascade
        self.log("\n" + "=" * 80)
        self.log("STAGE 1: FACE DETECTION WITH HAAR CASCADE")
        self.log("=" * 80)
        if self.run_notebook(
            "preprocessing/haar_cascade_face_detection.ipynb",
            "Detects and crops faces from raw images using Haar Cascade"
        ):
            self.verify_output(
                ["Detected_Data/Thailand", "Detected_Data/Vietnam"],
                "Face detection output"
            )
        else:
            self.log("Workflow aborted at Stage 1", level="ERROR")
            return False
        
        # Stage 2: Face Augmentation
        self.log("\n" + "=" * 80)
        self.log("STAGE 2: DATA AUGMENTATION")
        self.log("=" * 80)
        if self.run_notebook(
            "preprocessing/face_augmentation.ipynb",
            "Augments detected faces (rotation, brightness, flips) to increase dataset size"
        ):
            self.verify_output(
                ["dataset_faces_try_augmented/Thailand", "dataset_faces_try_augmented/Vietnam"],
                "Augmented dataset"
            )
        else:
            self.log("Workflow aborted at Stage 2", level="ERROR")
            return False
        
        # Stage 3: Classical ML - PCA Feature Extraction
        self.log("\n" + "=" * 80)
        self.log("STAGE 3: CLASSICAL ML - PCA FEATURE EXTRACTION & SVM/KNN")
        self.log("=" * 80)
        if self.run_notebook(
            "classical_ML/PCA_feature_extraction.ipynb",
            "Applies PCA for dimensionality reduction and trains SVM/KNN classifiers"
        ):
            self.log("Classical ML models trained successfully")
        else:
            self.log("Workflow aborted at Stage 3", level="ERROR")
            return False
        
        # Stage 4: CNN Architectures
        self.log("\n" + "=" * 80)
        self.log("STAGE 4: CUSTOM CNN ARCHITECTURES")
        self.log("=" * 80)
        if self.run_notebook(
            "CNN_architecture/CNN_architectures.ipynb",
            "Trains custom 3-layer and 5-layer CNN models"
        ):
            self.verify_output(
                ["models/custom_cnn/CNN_3Layer_CustomModel.h5", "models/custom_cnn/CNN_5Layer_CustomModel.h5"],
                "CNN model outputs"
            )
        else:
            self.log("Workflow aborted at Stage 4", level="ERROR")
            return False
        
        # Stage 5: Transfer Learning
        self.log("\n" + "=" * 80)
        self.log("STAGE 5: TRANSFER LEARNING WITH PRE-TRAINED MODELS")
        self.log("=" * 80)
        if self.run_notebook(
            "transfer_learning/transfer_learning.ipynb",
            "Fine-tunes VGG16, ResNet50, and MobileNetV2 pre-trained models"
        ):
            self.verify_output(
                [
                    "models/transfer_learning/VGG16_TransferLearning.h5",
                    "models/transfer_learning/ResNet50_TransferLearning.h5",
                    "models/transfer_learning/MobileNetV2_TransferLearning.h5"
                ],
                "Transfer learning model outputs"
            )
        else:
            self.log("Workflow aborted at Stage 5", level="ERROR")
            return False
        
        # Stage 6: Model Evaluation
        self.log("\n" + "=" * 80)
        self.log("STAGE 6: MODEL EVALUATION & COMPARISON")
        self.log("=" * 80)
        if self.run_notebook(
            "evaluation/evaluation.ipynb",
            "Evaluates all 5 models: confusion matrices, classification reports, ROC curves"
        ):
            self.log("Evaluation completed successfully")
        else:
            self.log("Warning: Evaluation stage encountered issues", level="WARNING")
        
        # Final Summary
        elapsed_time = time.time() - self.start_time
        minutes, seconds = divmod(int(elapsed_time), 60)
        
        self.log("\n" + "=" * 80)
        self.log("WORKFLOW COMPLETED")
        self.log("=" * 80)
        
        if self.failed_stages:
            self.log(f"⚠️  Some stages failed: {', '.join(self.failed_stages)}", level="WARNING")
            self.log(f"Total execution time: {minutes}m {seconds}s")
            return False
        else:
            self.log("✓ ALL STAGES COMPLETED SUCCESSFULLY!")
            self.log(f"Total execution time: {minutes}m {seconds}s")
            self.log(f"\nGenerated Models:")
            self.log("  Custom CNN Models (models/custom_cnn/):")
            self.log("    • CNN_3Layer_CustomModel.h5")
            self.log("    • CNN_5Layer_CustomModel.h5")
            self.log("  Transfer Learning Models (models/transfer_learning/):")
            self.log("    • VGG16_TransferLearning.h5")
            self.log("    • ResNet50_TransferLearning.h5")
            self.log("    • MobileNetV2_TransferLearning.h5")
            self.log(f"\nResults and visualizations saved to workspace directory")
            return True


def main():
    """Main entry point"""
    workspace_dir = Path(__file__).parent
    
    manager = WorkflowManager(workspace_dir)
    success = manager.run_workflow()
    
    print(f"\nWorkflow log saved to: {manager.log_file}")
    
    sys.exit(0 if success else 1)


if __name__ == "__main__":
    main()
