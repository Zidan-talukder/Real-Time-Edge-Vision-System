# File: Development_Engine/train_detector.py
import argparse
import sys
import os

# Ensure the script can always find the training_modules folder
current_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.append(current_dir)

from training_modules.detector_utils import YOLOTrainer

def main():
    parser = argparse.ArgumentParser(description="YOLO Training Engine")
    parser.add_argument("--data", type=str, required=True, help="Path to your data.yaml file")
    parser.add_argument("--model", type=str, default="yolov8n.pt", help="Base YOLO model (e.g., yolov8s.pt)")
    parser.add_argument("--epochs", type=int, default=25, help="Number of training epochs")
    parser.add_argument("--imgsz", type=int, default=640, help="Image size (e.g., 640)")
    parser.add_argument("--name", type=str, default="yolo_production", help="Name of the saved model folder")
    args = parser.parse_args()

    print("==================================================")
    print(" DETECTOR TRAINING ENGINE INITIATED")
    print("==================================================\n")

    # Safely resolve the models directory at the project root level
    project_root = os.path.dirname(current_dir)
    models_dir = os.path.join(project_root, "models")

    # Initialize and run the training
    try:
        trainer = YOLOTrainer(model_version=args.model)
        trainer.train(
            data_yaml=args.data, 
            epochs=args.epochs, 
            imgsz=args.imgsz,
            project_dir=models_dir,
            run_name=args.name
        )
        print(f"\n[SUCCESS] Training complete. Weights are in {models_dir}/{args.name}.")
    except Exception as e:
        print(f"\n[ERROR] Training failed: {e}")

if __name__ == "__main__":
    main()