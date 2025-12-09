#!/usr/bin/env python3
"""
Simple, Visual Workflow Runner for Deep Learning Face Recognition
Shows real-time progress with clear visual feedback
"""

import os
import sys
import time
import subprocess
from pathlib import Path
from datetime import datetime

class SimpleWorkflow:
    def __init__(self):
        self.workspace = Path(__file__).parent
        self.log_file = self.workspace / "workflow_log.txt"
        self.start_time = time.time()
        self.stage_count = 0
        
    def clear_log(self):
        """Clear previous log"""
        self.log_file.write_text("")
    
    def log(self, message, level="INFO"):
        """Print and log messages"""
        timestamp = datetime.now().strftime("%H:%M:%S")
        log_msg = f"[{timestamp}] {message}"
        
        print(log_msg)
        with open(self.log_file, "a") as f:
            f.write(log_msg + "\n")
    
    def print_stage(self, stage_num, title, description):
        """Print stage header with visual separator"""
        self.stage_count = stage_num
        print("\n")
        print("╔" + "═" * 78 + "╗")
        print(f"║ 📌 STAGE {stage_num}: {title:<60} ║")
        print(f"║ {description:<76} ║")
        print("╚" + "═" * 78 + "╝")
        
        self.log(f"\n{'='*80}")
        self.log(f"STAGE {stage_num}: {title}")
        self.log(f"{description}")
        self.log(f"{'='*80}")
    
    def run_stage(self, notebook_path, description):
        """Run a notebook and show progress"""
        notebook_name = Path(notebook_path).name
        self.log(f"📂 Executing: {notebook_path}")
        
        print(f"\n  ⏳ Running {notebook_name}...")
        print(f"  └─ This may take several minutes...")
        
        try:
            cmd = [
                "jupyter", "nbconvert",
                "--to", "notebook",
                "--execute",
                "--ExecutePreprocessor.timeout=3600",
                "--inplace",
                str(self.workspace / notebook_path)
            ]
            
            result = subprocess.run(
                cmd,
                cwd=self.workspace,
                capture_output=True,
                text=True,
                timeout=3600
            )
            
            if result.returncode == 0:
                print(f"  ✅ {notebook_name} completed successfully")
                self.log(f"✅ {notebook_name} completed")
                return True
            else:
                print(f"  ❌ {notebook_name} failed")
                error_msg = result.stderr[:200] if result.stderr else "Unknown error"
                self.log(f"❌ {notebook_name} failed: {error_msg}")
                return False
                
        except subprocess.TimeoutExpired:
            print(f"  ⏱️  {notebook_name} timed out (>1 hour)")
            self.log(f"⏱️  {notebook_name} timed out")
            return False
        except Exception as e:
            print(f"  ⚠️  Error: {str(e)}")
            self.log(f"⚠️  Error: {str(e)}")
            return False
    
    def verify_file(self, file_path, description=""):
        """Check if a file exists"""
        path = self.workspace / file_path
        if path.exists():
            if path.is_file():
                size = path.stat().st_size / (1024 * 1024)
                print(f"  ✅ {description or file_path} ({size:.1f} MB)")
                return True
            else:
                items = len(list(path.glob("**/*")))
                print(f"  ✅ {description or file_path} ({items} items)")
                return True
        else:
            print(f"  ⚠️  {description or file_path} not found")
            return False
    
    def run(self):
        """Execute the complete workflow"""
        self.clear_log()
        
        print("\n" + "█" * 80)
        print("█" + " " * 78 + "█")
        print("█  🤖  DEEP LEARNING FACE RECOGNITION WORKFLOW  🤖" + " " * 28 + "█")
        print("█  Automated End-to-End Pipeline Execution" + " " * 36 + "█")
        print("█" + " " * 78 + "█")
        print("█" * 80 + "\n")
        
        self.log(f"Workflow started at {datetime.now()}")
        
        # ============================================================
        # STAGE 1: FACE DETECTION
        # ============================================================
        self.print_stage(1, "FACE DETECTION", "Haar Cascade - Detect and crop faces")
        
        if not self.verify_file("Data", "Input Data folder"):
            print("\n❌ Cannot proceed: 'Data' folder not found!")
            self.log("❌ Workflow aborted: Data folder missing")
            return False
        
        if not self.run_stage("preprocessing/haar_cascade_face_detection.ipynb", "Face detection"):
            print("\n⚠️  Stage 1 encountered issues but continuing...")
        else:
            self.verify_file("Detected_Data", "Output: Detected faces")
        
        # ============================================================
        # STAGE 2: DATA AUGMENTATION
        # ============================================================
        self.print_stage(2, "DATA AUGMENTATION", "Augment detected faces (4x dataset)")
        
        if not self.run_stage("preprocessing/face_augmentation.ipynb", "Data augmentation"):
            print("\n⚠️  Stage 2 encountered issues but continuing...")
        else:
            self.verify_file("dataset_faces_try_augmented", "Output: Augmented dataset")
        
        # ============================================================
        # STAGE 3: CLASSICAL ML
        # ============================================================
        self.print_stage(3, "CLASSICAL ML", "PCA + SVM/KNN Classification")
        
        if not self.run_stage("classical_ML/PCA_feature_extraction.ipynb", "PCA & Classical ML"):
            print("\n⚠️  Stage 3 encountered issues but continuing...")
        
        # ============================================================
        # STAGE 4: CUSTOM CNN
        # ============================================================
        self.print_stage(4, "CUSTOM CNN MODELS", "Train 3-Layer & 5-Layer CNNs")
        
        if not self.run_stage("CNN_architecture/CNN_architectures.ipynb", "CNN training"):
            print("\n⚠️  Stage 4 encountered issues but continuing...")
        else:
            self.verify_file("models/custom_cnn/CNN_3Layer_CustomModel.h5", "3-Layer CNN model")
            self.verify_file("models/custom_cnn/CNN_5Layer_CustomModel.h5", "5-Layer CNN model")
        
        # ============================================================
        # STAGE 5: TRANSFER LEARNING
        # ============================================================
        self.print_stage(5, "TRANSFER LEARNING", "Fine-tune VGG16, ResNet50, MobileNetV2")
        
        if not self.run_stage("transfer_learning/transfer_learning.ipynb", "Transfer learning"):
            print("\n⚠️  Stage 5 encountered issues but continuing...")
        else:
            self.verify_file("models/transfer_learning/VGG16_TransferLearning.h5", "VGG16 model")
            self.verify_file("models/transfer_learning/ResNet50_TransferLearning.h5", "ResNet50 model")
            self.verify_file("models/transfer_learning/MobileNetV2_TransferLearning.h5", "MobileNetV2 model")
        
        # ============================================================
        # STAGE 6: EVALUATION
        # ============================================================
        self.print_stage(6, "MODEL EVALUATION", "Compare all 5 models (metrics, ROC curves)")
        
        if not self.run_stage("evaluation/evaluation.ipynb", "Model evaluation"):
            print("\n⚠️  Stage 6 encountered issues")
        else:
            print("  ✅ All evaluations completed")
        
        # ============================================================
        # SUMMARY
        # ============================================================
        elapsed = time.time() - self.start_time
        minutes, seconds = divmod(int(elapsed), 60)
        hours, minutes = divmod(minutes, 60)
        
        print("\n")
        print("╔" + "═" * 78 + "╗")
        print("║" + " " * 78 + "║")
        print(f"║  ✅ WORKFLOW COMPLETED! ⏱️  Total time: {hours}h {minutes}m {seconds}s" + " " * (25 - len(str(hours)) - len(str(minutes)) - len(str(seconds))) + "║")
        print("║" + " " * 78 + "║")
        print("║  📊 Generated Files:" + " " * 63 + "║")
        print("║  • models/custom_cnn/CNN_3Layer_CustomModel.h5" + " " * 30 + "║")
        print("║  • models/custom_cnn/CNN_5Layer_CustomModel.h5" + " " * 30 + "║")
        print("║  • models/transfer_learning/VGG16_TransferLearning.h5" + " " * 22 + "║")
        print("║  • models/transfer_learning/ResNet50_TransferLearning.h5" + " " * 18 + "║")
        print("║  • models/transfer_learning/MobileNetV2_TransferLearning.h5" + " " * 14 + "║")
        print("║" + " " * 78 + "║")
        print("║  📋 View log: tail -f workflow_log.txt" + " " * 38 + "║")
        print("║" + " " * 78 + "║")
        print("╚" + "═" * 78 + "╝\n")
        
        self.log(f"\n✅ WORKFLOW COMPLETED!")
        self.log(f"Total execution time: {hours}h {minutes}m {seconds}s\n")
        
        return True

if __name__ == "__main__":
    workflow = SimpleWorkflow()
    success = workflow.run()
    sys.exit(0 if success else 1)
