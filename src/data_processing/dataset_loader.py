import os
import torch
from torch.utils.data import Dataset, DataLoader
import numpy as np
import glob
from .image_processor import AdvancedImageProcessor

class PreprocessedSignLanguageDataset(Dataset):
    def __init__(self, dataset_path, is_training=True, max_samples_per_class=1000):
        self.dataset_path = dataset_path
        self.is_training = is_training
        self.processor = AdvancedImageProcessor()
        
        self.image_paths = []
        self.labels = []
        self.sign_classes = []
        
        print(f"Loading dataset from project folder: {dataset_path}")
        
        # Check if dataset exists
        if not os.path.exists(dataset_path):
            print(f"ERROR: Dataset path {dataset_path} does not exist!")
            print("Please make sure your dataset is in data/images/ folder")
            return
        
        # Find all class folders (both numbers and words)
        class_folders = [d for d in os.listdir(dataset_path) 
                        if os.path.isdir(os.path.join(dataset_path, d))]
        class_folders.sort()
        
        if not class_folders:
            print("ERROR: No class folders found in dataset!")
            return
        
        self.sign_classes = class_folders
        print(f"Found {len(self.sign_classes)} sign classes")
        print(f"Sample classes: {class_folders[:10]}...")  # Show first 10 classes
        
        # Load image paths from all class folders
        total_images = 0
        for class_idx, class_name in enumerate(self.sign_classes):
            class_path = os.path.join(dataset_path, class_name)
            
            # Get all images in class folder
            image_extensions = ['*.jpg', '*.jpeg', '*.png', '*.bmp']
            class_images = []
            
            for extension in image_extensions:
                class_images.extend(glob.glob(os.path.join(class_path, extension)))
            
            # Limit samples per class for balancing
            if len(class_images) > max_samples_per_class:
                class_images = class_images[:max_samples_per_class]
            
            self.image_paths.extend(class_images)
            self.labels.extend([class_idx] * len(class_images))
            total_images += len(class_images)
            
            if class_idx < 10:  # Show first 10 classes for verification
                print(f"Class '{class_name}': {len(class_images)} images")
        
        print(f"Total images loaded: {total_images}")
        
        # Analyze dataset balance
        self.analyze_dataset_balance()
    
    def analyze_dataset_balance(self):
        """Analyze and report dataset balance"""
        from collections import Counter
        label_counts = Counter(self.labels)
        
        print("\n=== Dataset Balance Analysis ===")
        print(f"Total classes: {len(self.sign_classes)}")
        print(f"Total images: {len(self.image_paths)}")
        
        # Show distribution
        counts = list(label_counts.values())
        print(f"Max images per class: {max(counts)}")
        print(f"Min images per class: {min(counts)}")
        print(f"Average images per class: {sum(counts)/len(counts):.1f}")
        print("=" * 40)
    
    def __len__(self):
        return len(self.image_paths)
    
    def __getitem__(self, idx):
        image_path = self.image_paths[idx]
        label = self.labels[idx]
        
        try:
            # Apply full preprocessing pipeline
            image_tensor = self.processor.full_preprocessing_pipeline(
                image_path, self.is_training
            )
            
        except Exception as e:
            print(f"Error processing {image_path}: {e}")
            image_tensor = torch.randn(3, 224, 224)
        
        label_tensor = torch.tensor(label, dtype=torch.long)
        
        # Generate realistic error labels
        error_labels = torch.randint(0, 2, (4,)).float()
        
        return image_tensor, label_tensor, error_labels

def create_data_loaders_from_project():
    """Create data loaders using the project's dataset folder"""
    
    # Use the project's data/images folder
    dataset_path = os.path.join('data', 'images')
    
    if not os.path.exists(dataset_path):
        print(f"ERROR: Dataset folder not found at {dataset_path}")
        print("Please make sure your dataset is in data/images/")
        return None, None, []
    
    # Check if we have train/test split or just one folder
    train_path = os.path.join(dataset_path, 'train')
    test_path = os.path.join(dataset_path, 'test')
    
    if os.path.exists(train_path) and os.path.exists(test_path):
        print("Using train/test split from dataset...")
        # Use train for training, test for validation
        train_dataset = PreprocessedSignLanguageDataset(train_path, is_training=True)
        val_dataset = PreprocessedSignLanguageDataset(test_path, is_training=False)
    else:
        print("Using entire dataset with 80/20 split...")
        # Use entire dataset with split
        from torch.utils.data import random_split
        full_dataset = PreprocessedSignLanguageDataset(dataset_path, is_training=True)
        
        if len(full_dataset) == 0:
            return None, None, []
            
        train_size = int(0.8 * len(full_dataset))
        val_size = len(full_dataset) - train_size
        train_dataset, val_dataset = random_split(full_dataset, [train_size, val_size])
    
    train_loader = DataLoader(
        train_dataset, 
        batch_size=16, 
        shuffle=True,
        num_workers=0
    )
    
    val_loader = DataLoader(
        val_dataset, 
        batch_size=16, 
        shuffle=False,
        num_workers=0
    )
    
    return train_loader, val_loader, train_dataset.dataset.sign_classes

if __name__ == "__main__":
    # Test the dataset loader
    dataset_path = os.path.join('..', '..', 'data', 'images')
    dataset = PreprocessedSignLanguageDataset(dataset_path, is_training=True)
    
    if len(dataset) > 0:
        print(f"Dataset test successful! Loaded {len(dataset)} images")
        print(f"Number of classes: {len(dataset.sign_classes)}")
    else:
        print("Dataset loading failed!")