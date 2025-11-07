import os
import torch
from torch.utils.data import Dataset, DataLoader
import numpy as np
from .image_processor import ImageProcessor

class SignLanguageDataset(Dataset):
    def __init__(self, data_dir, sign_classes, transform=None):
        self.data_dir = data_dir
        self.sign_classes = sign_classes
        self.transform = transform
        self.image_processor = ImageProcessor()
        
        self.image_paths = []
        self.labels = []
        
        # Load all image paths and labels
        for class_idx, sign_class in enumerate(sign_classes):
            class_dir = os.path.join(data_dir, sign_class)
            if os.path.exists(class_dir):
                for image_file in os.listdir(class_dir):
                    if image_file.lower().endswith(('.png', '.jpg', '.jpeg')):
                        self.image_paths.append(os.path.join(class_dir, image_file))
                        self.labels.append(class_idx)
        
        print(f"Loaded {len(self.image_paths)} images from {data_dir}")
    
    def __len__(self):
        return len(self.image_paths)
    
    def __getitem__(self, idx):
        image_path = self.image_paths[idx]
        label = self.labels[idx]
        
        # Load and preprocess image
        image = self.image_processor.load_and_preprocess_image(image_path)
        
        if image is None:
            # Return a dummy image if loading fails
            image = np.random.rand(3, 224, 224).astype(np.float32)
        
        # Convert to tensor
        image_tensor = torch.tensor(image, dtype=torch.float32)
        label_tensor = torch.tensor(label, dtype=torch.long)
        
        # Generate dummy error labels for now
        error_labels = torch.randint(0, 2, (4,)).float()
        
        return image_tensor, label_tensor, error_labels

def create_data_loaders(data_dir, sign_classes, batch_size=8):
    """Create data loaders for train, validation, and test sets"""
    
    train_dataset = SignLanguageDataset(
        os.path.join(data_dir, 'train'), 
        sign_classes
    )
    val_dataset = SignLanguageDataset(
        os.path.join(data_dir, 'val'), 
        sign_classes
    )
    test_dataset = SignLanguageDataset(
        os.path.join(data_dir, 'test'), 
        sign_classes
    )
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
    
    return train_loader, val_loader, test_loader

if __name__ == "__main__":
    # Test the dataset loader
    sign_classes = ['hello', 'thankyou', 'please', 'yes', 'no', 'help', 'eat', 'drink']
    dataset = SignLanguageDataset('../../data/images/train', sign_classes)
    print(f"Dataset size: {len(dataset)}")