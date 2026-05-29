from tensorflow.keras.models import Sequential, Model
from tensorflow.keras.layers import Conv2D, MaxPooling2D, BatchNormalization, Flatten, Dense, Dropout
from tensorflow.keras.applications import MobileNetV2, VGG16

class ModelBuilder:
    """Constructs dynamic models for Transfer Learning or Training from Scratch."""
    
    @staticmethod
    def build(model_type, num_classes, input_shape=(224, 224, 3)):
        print(f"[INFO] Assembling {model_type.upper()} architecture...")
        
        if model_type.lower() == 'mobilenet':
            base_model = MobileNetV2(weights='imagenet', include_top=False, input_shape=input_shape)
            base_model.trainable = False  # Freeze the base layers
            x = Flatten()(base_model.output)
            x = Dense(128, activation='relu')(x)
            output = Dense(num_classes, activation='softmax')(x)
            return Model(inputs=base_model.input, outputs=output)
            
        elif model_type.lower() == 'vgg16':
            base_model = VGG16(weights='imagenet', include_top=False, input_shape=input_shape)
            base_model.trainable = False
            x = Flatten()(base_model.output)
            x = Dense(128, activation='relu')(x)
            output = Dense(num_classes, activation='softmax')(x)
            return Model(inputs=base_model.input, outputs=output)
            
        elif model_type.lower() == 'custom_cnn':
            # A clean, lightweight CNN from scratch
            model = Sequential([
                Conv2D(32, (3, 3), activation='relu', input_shape=input_shape),
                MaxPooling2D((2, 2)),
                BatchNormalization(),
                Conv2D(64, (3, 3), activation='relu'),
                MaxPooling2D((2, 2)),
                Flatten(),
                Dense(128, activation='relu'),
                Dropout(0.2),
                Dense(num_classes, activation='softmax')
            ])
            return model
            
        else:
            raise ValueError("Unsupported model. Choose: mobilenet, vgg16, custom_cnn")