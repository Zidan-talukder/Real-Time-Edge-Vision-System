import os
from tensorflow.keras.preprocessing.image import ImageDataGenerator

class DataPipeline:
    """Handles automatic dataset loading, class counting, and augmentation."""
    
    def __init__(self, dataset_path, batch_size=16, img_size=(224, 224)):
        self.dataset_path = dataset_path
        self.batch_size = batch_size
        self.img_size = img_size
        # Dynamically count classes based on folder structure
        self.num_classes = len(os.listdir(dataset_path)) 
        
    def get_generators(self):
        print(f"[INFO] Found {self.num_classes} classes in {self.dataset_path}")
        
        # Apply data augmentation to prevent overfitting
        datagen = ImageDataGenerator(
            rescale=1./255, 
            validation_split=0.2,
            rotation_range=20,
            width_shift_range=0.2,
            height_shift_range=0.2,
            horizontal_flip=True
        )
        
        train_gen = datagen.flow_from_directory(
            self.dataset_path,
            target_size=self.img_size,
            batch_size=self.batch_size,
            class_mode='categorical',
            subset='training'
        )
        
        val_gen = datagen.flow_from_directory(
            self.dataset_path,
            target_size=self.img_size,
            batch_size=self.batch_size,
            class_mode='categorical',
            subset='validation'
        )
        
        return train_gen, val_gen, self.num_classes