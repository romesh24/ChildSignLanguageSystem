import cv2
import os
import numpy as np
from PIL import Image

class ImageProcessor:
    def __init__(self):
        print("Image Processor initialized")
    
    def load_and_preprocess_image(self, image_path, target_size=(224, 224)):
        """Load and preprocess a single image for the model"""
        try:
            # Load image
            image = cv2.imread(image_path)
            if image is None:
                raise ValueError(f"Could not load image from {image_path}")
            
            # Resize image
            image = cv2.resize(image, target_size)
            
            # Convert BGR to RGB
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            
            # Normalize pixel values to [0, 1]
            image = image.astype(np.float32) / 255.0
            
            # Convert to PyTorch format (H, W, C) -> (C, H, W)
            image = np.transpose(image, (2, 0, 1))
            
            return image
            
        except Exception as e:
            print(f"Error processing image {image_path}: {e}")
            return None
    
    def prepare_dataset_structure(self, base_path):
        """Create the folder structure for the dataset"""
        folders = ['train', 'val', 'test']
        sign_classes = ['hello', 'thankyou', 'please', 'yes', 'no', 'help', 'eat', 'drink']
        
        for folder in folders:
            folder_path = os.path.join(base_path, folder)
            os.makedirs(folder_path, exist_ok=True)
            
            for sign_class in sign_classes:
                class_path = os.path.join(folder_path, sign_class)
                os.makedirs(class_path, exist_ok=True)
        
        print("Dataset structure created successfully!")
        return sign_classes

if __name__ == "__main__":
    processor = ImageProcessor()
    print("Image processor is working!")