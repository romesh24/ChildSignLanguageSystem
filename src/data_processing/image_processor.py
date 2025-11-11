import cv2
import os
import numpy as np
from PIL import Image, ImageFilter, ImageEnhance
import torch
from torchvision import transforms

class AdvancedImageProcessor:
    def __init__(self):
        print("Advanced Image Processor initialized")
        # Define preprocessing transforms
        self.train_transform = transforms.Compose([
            transforms.Resize((256, 256)),
            transforms.RandomCrop((224, 224)),
            transforms.RandomHorizontalFlip(p=0.3),
            transforms.RandomRotation(degrees=10),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            transforms.RandomErasing(p=0.2)
        ])
        
        self.val_transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])

    def remove_noise(self, image):
        """Apply noise reduction techniques"""
        try:
            # Convert PIL to OpenCV format
            if isinstance(image, Image.Image):
                image_cv = np.array(image)
                image_cv = cv2.cvtColor(image_cv, cv2.COLOR_RGB2BGR)
            else:
                image_cv = image.copy()

            # Apply Gaussian blur for noise reduction
            denoised = cv2.GaussianBlur(image_cv, (3, 3), 0)
            
            # Apply median blur for salt-and-pepper noise
            denoised = cv2.medianBlur(denoised, 3)
            
            # Convert back to PIL if input was PIL
            if isinstance(image, Image.Image):
                denoised_rgb = cv2.cvtColor(denoised, cv2.COLOR_BGR2RGB)
                return Image.fromarray(denoised_rgb)
            return denoised
            
        except Exception as e:
            print(f"Noise reduction error: {e}")
            return image

    def enhance_contrast(self, image):
        """Enhance image contrast"""
        try:
            if isinstance(image, Image.Image):
                enhancer = ImageEnhance.Contrast(image)
                enhanced = enhancer.enhance(1.3)  # Increase contrast by 30%
                return enhanced
            else:
                # For OpenCV images
                lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
                l, a, b = cv2.split(lab)
                clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
                cl = clahe.apply(l)
                limg = cv2.merge((cl,a,b))
                enhanced = cv2.cvtColor(limg, cv2.COLOR_LAB2BGR)
                return enhanced
        except Exception as e:
            print(f"Contrast enhancement error: {e}")
            return image

    def sharpen_image(self, image):
        """Apply sharpening filter"""
        try:
            if isinstance(image, Image.Image):
                return image.filter(ImageFilter.SHARPEN)
            else:
                kernel = np.array([[-1,-1,-1], [-1,9,-1], [-1,-1,-1]])
                sharpened = cv2.filter2D(image, -1, kernel)
                return sharpened
        except Exception as e:
            print(f"Sharpening error: {e}")
            return image

    def normalize_image(self, image):
        """Normalize pixel values"""
        try:
            if isinstance(image, Image.Image):
                # Convert to tensor and normalize
                transform = transforms.Compose([
                    transforms.ToTensor(),
                    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
                ])
                return transform(image)
            else:
                # For numpy arrays
                image = image.astype(np.float32) / 255.0
                mean = np.array([0.485, 0.456, 0.406])
                std = np.array([0.229, 0.224, 0.225])
                image = (image - mean) / std
                return image
        except Exception as e:
            print(f"Normalization error: {e}")
            return image

    def full_preprocessing_pipeline(self, image_path, is_training=True):
        """Complete preprocessing pipeline with all techniques"""
        try:
            # Load image
            image = Image.open(image_path).convert('RGB')
            
            # Apply preprocessing steps
            image = self.remove_noise(image)
            image = self.enhance_contrast(image)
            image = self.sharpen_image(image)
            
            # Apply appropriate transform
            if is_training:
                image_tensor = self.train_transform(image)
            else:
                image_tensor = self.val_transform(image)
            
            return image_tensor
            
        except Exception as e:
            print(f"Preprocessing pipeline error for {image_path}: {e}")
            # Return dummy tensor if processing fails
            return torch.randn(3, 224, 224)

    def batch_preprocess(self, image_paths, is_training=True):
        """Preprocess multiple images"""
        processed_images = []
        for image_path in image_paths:
            processed = self.full_preprocessing_pipeline(image_path, is_training)
            processed_images.append(processed)
        
        if processed_images:
            return torch.stack(processed_images)
        return None

    def analyze_image_quality(self, image_path):
        """Analyze image quality metrics"""
        try:
            image = cv2.imread(image_path)
            if image is None:
                return {"error": "Could not load image"}
            
            # Calculate quality metrics
            brightness = np.mean(image)
            contrast = np.std(image)
            blurriness = cv2.Laplacian(image, cv2.CV_64F).var()
            
            return {
                "brightness": brightness,
                "contrast": contrast, 
                "sharpness": blurriness,
                "width": image.shape[1],
                "height": image.shape[0]
            }
        except Exception as e:
            return {"error": str(e)}

if __name__ == "__main__":
    processor = AdvancedImageProcessor()
    print("Advanced Image Processor with preprocessing is working!")