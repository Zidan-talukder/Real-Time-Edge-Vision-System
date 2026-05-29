# File: Development_Engine/training_modules/detector_utils.py
from ultralytics import YOLO

class YOLOTrainer:
    """Handles YOLO model training and checkpoint management."""
    
    def __init__(self, model_version="yolov8n.pt"):
        # Loads the chosen pre-trained model for transfer learning
        self.model = YOLO(model_version)
        
    def train(self, data_yaml, epochs=25, imgsz=640, project_dir="../models", run_name="yolo_production"):
        """
        Trains the model using the provided data config.
        """
        print(f"[INFO] Initializing YOLO training for {epochs} epochs...")
        
        # Train the model with dynamic paths and names
        results = self.model.train(
            data=data_yaml,
            epochs=epochs,
            imgsz=imgsz,
            project=project_dir, 
            name=run_name
        )
        return results