import argparse
import os
from tensorflow.keras.callbacks import ModelCheckpoint
from training_modules.data_pipeline import DataPipeline
from training_modules.model_builder import ModelBuilder

def main():
    # Setup terminal commands
    parser = argparse.ArgumentParser(description="Universal Model Training Engine")
    parser.add_argument("--dataset", type=str, required=True, help="Path to your dataset folder")
    parser.add_argument("--model", type=str, default="mobilenet", choices=['mobilenet', 'vgg16', 'custom_cnn'])
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch_size", type=int, default=16)
    args = parser.parse_args()

    print("==================================================")
    print(f" INITIATING TRAINING PIPELINE: {args.model.upper()}")
    print("==================================================\n")

    # 1. Prepare Data
    pipeline = DataPipeline(args.dataset, batch_size=args.batch_size)
    train_gen, val_gen, num_classes = pipeline.get_generators()

    # 2. Build Architecture
    model = ModelBuilder.build(args.model, num_classes)
    model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])

    # 3. Setup Checkpoints (Saves directly to your deployment folder)
    os.makedirs('../models', exist_ok=True)
    save_path = f"../models/{args.model}_production.h5"
    checkpoint = ModelCheckpoint(save_path, save_best_only=True, monitor='val_accuracy', verbose=1)

    # 4. Train Model
    print(f"[INFO] Training for {args.epochs} epochs...\n")
    model.fit(
        train_gen,
        validation_data=val_gen,
        epochs=args.epochs,
        callbacks=[checkpoint]
    )
    
    print(f"\n[SUCCESS] Model fully trained and saved to {save_path}.")
    print("[*] Ready for immediate inference in the Deployment Engine.")

if __name__ == "__main__":
    main()