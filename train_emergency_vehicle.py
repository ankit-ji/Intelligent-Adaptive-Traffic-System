import torch
from ultralytics import YOLO
import os
import sys

def verify_environment():
    print("\n=== Environment Verification ===")
    print(f"Python version: {sys.version}")
    print(f"PyTorch version: {torch.__version__}")
    print(f"CUDA available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"CUDA version: {torch.version.cuda}")
        print(f"Current device: {torch.cuda.current_device()}")
        print(f"Device name: {torch.cuda.get_device_name(0)}")
    print("===========================\n")

def main():
    verify_environment()

    try:
        # Set paths
        dataset_dir = os.path.join(os.path.dirname(__file__), 'Emergency Vehicle Priority.v2i.yolov8')
        data_yaml_path = os.path.join(dataset_dir, 'data.yaml')

        print(f"Using dataset from: {dataset_dir}")
        print(f"Data YAML path: {data_yaml_path}")
        print(f"Training data exists: {os.path.exists(os.path.join(dataset_dir, 'train', 'images'))}")
        print(f"Validation data exists: {os.path.exists(os.path.join(dataset_dir, 'valid', 'images'))}")

        if not os.path.exists(data_yaml_path):
            raise FileNotFoundError(f"Data YAML file not found at {data_yaml_path}")

        # Select device
        device = 0 if torch.cuda.is_available() else 'cpu'

        print("\nInitializing YOLO model...")
        model = YOLO('yolov8n.pt')  # nano model (lightweight for 4GB GPU)
        print("Model initialized successfully!")

        # Training configuration (optimized for GTX 1650 Ti + 8GB RAM)
        results = model.train(
            data=data_yaml_path,
            epochs=60,             # slightly fewer epochs
            imgsz=416,             # reduced image size
            batch=1,               # batch size = 1
            device=device,         # use GPU 0 if available
            workers=2,             # avoid CPU overload
            cache=False,           # don’t cache dataset in RAM
            optimizer='AdamW',
            lr0=0.001,             # initial learning rate
            patience=15,           # early stopping
            mosaic=0.5,            # lighter augmentation
            mixup=0.0,             # disable mixup
            auto_augment=None,     # disable auto augment
            flipud=0.0,
            fliplr=0.5,
            hsv_h=0.015,
            hsv_s=0.7,
            hsv_v=0.4,
            name='light_model',    # results folder name
            val=True,
            plots=True
        )

        # Evaluate model after training
        metrics = model.val(
            conf=0.001,
            iou=0.6,
            max_det=300,
            save_json=True,
            save_conf=True,
            save_txt=True,
        )

        print("\nTraining completed!")
        print(f"\nDetailed Metrics:")
        print(f"- mAP50-95: {metrics.box.map:.4f}")
        print(f"- mAP50: {metrics.box.map50:.4f}")
        print(f"- mAP75: {metrics.box.map75:.4f}")
        print(f"- Precision: {metrics.box.precision.mean():.4f}")
        print(f"- Recall: {metrics.box.recall.mean():.4f}")
        print(f"- F1 Score: {2 * (metrics.box.precision.mean() * metrics.box.recall.mean()) / (metrics.box.precision.mean() + metrics.box.recall.mean() + 1e-16):.4f}")

    except Exception as e:
        print(f"\nError occurred: {str(e)}")
        print("\nTraceback:")
        import traceback
        traceback.print_exc()
        sys.exit(1)

if __name__ == "__main__":
    main()
