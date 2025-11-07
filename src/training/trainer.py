import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
import numpy as np
import os
import sys
from PIL import Image
import glob

# Add the src directory to Python path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from model.sign_language_model import ImprovedChildSignLanguageModel

class RealSignLanguageDataset(Dataset):
    def __init__(self, dataset_path, transform=None):
        self.dataset_path = dataset_path
        self.transform = transform
        
        self.image_paths = []
        self.labels = []
        self.sign_classes = []
        
        # Search for ALL images in the dataset path and subfolders
        print(f"Searching for images in: {dataset_path}")
        
        # Look for common image extensions in all subfolders
        image_extensions = ['*.jpg', '*.jpeg', '*.png', '*.bmp', '*.tiff']
        
        for extension in image_extensions:
            image_files = glob.glob(os.path.join(dataset_path, '**', extension), recursive=True)
            for image_file in image_files:
                self.image_paths.append(image_file)
                # Extract class name from folder structure
                class_name = os.path.basename(os.path.dirname(image_file))
                if class_name not in self.sign_classes:
                    self.sign_classes.append(class_name)
                self.labels.append(self.sign_classes.index(class_name))
        
        print(f"Found {len(self.image_paths)} images")
        print(f"Found {len(self.sign_classes)} sign classes: {self.sign_classes}")
        
        if len(self.image_paths) == 0:
            print("WARNING: No images found! Please check your dataset path.")
            # Show what folders exist
            print("Folders found in dataset path:")
            for item in os.listdir(dataset_path):
                item_path = os.path.join(dataset_path, item)
                if os.path.isdir(item_path):
                    print(f"  📁 {item}")
                    # Show subfolders
                    for subitem in os.listdir(item_path):
                        subitem_path = os.path.join(item_path, subitem)
                        if os.path.isdir(subitem_path):
                            print(f"    📁 {subitem}")
    
    def __len__(self):
        return len(self.image_paths)
    
    def __getitem__(self, idx):
        image_path = self.image_paths[idx]
        label = self.labels[idx]
        
        # Load image
        try:
            image = Image.open(image_path).convert('RGB')
            
            # Apply transformations
            if self.transform:
                image = self.transform(image)
            else:
                # Default transform
                transform = transforms.Compose([
                    transforms.Resize((224, 224)),
                    transforms.ToTensor(),
                    transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                                       std=[0.229, 0.224, 0.225])
                ])
                image = transform(image)
            
        except Exception as e:
            print(f"Error loading image {image_path}: {e}")
            # Return dummy image if loading fails
            image = torch.randn(3, 224, 224)
        
        label_tensor = torch.tensor(label, dtype=torch.long)
        
        # Generate error labels
        error_labels = torch.randint(0, 2, (4,)).float()
        
        return image, label_tensor, error_labels

class ModelTrainer:
    def __init__(self, model, num_classes):
        self.model = model
        self.num_classes = num_classes
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model.to(self.device)
        
        # FIX: ADD CLASS WEIGHTS HERE
        self.sign_class_weights = torch.tensor([1.0] * num_classes, dtype=torch.float32).to(self.device)
        if num_classes > 58:
            self.sign_class_weights[58] = 17.0
        if num_classes > 38:
            self.sign_class_weights[38] = 13.0  
        if num_classes > 19:
            self.sign_class_weights[19] = 11.0
        if num_classes > 15:
            self.sign_class_weights[15] = 8.0
        
        self.criterion_sign = nn.CrossEntropyLoss(weight=self.sign_class_weights)
        self.criterion_error = nn.BCEWithLogitsLoss()
        self.optimizer = optim.Adam(model.parameters(), lr=0.001)
        
        self.history = {
            'train_loss': [],
            'sign_accuracy': [],
            'error_accuracy': []
        }
    
    def train_epoch(self, dataloader):
        self.model.train()
        total_loss = 0
        correct_sign = 0
        correct_error = 0
        total_samples = 0
        
        for batch_idx, (images, sign_labels, error_labels) in enumerate(dataloader):
            images = images.to(self.device)
            sign_labels = sign_labels.to(self.device)
            error_labels = error_labels.to(self.device)
            
            self.optimizer.zero_grad()
            
            sign_pred, error_pred = self.model(images)
            
            loss_sign = self.criterion_sign(sign_pred, sign_labels)
            loss_error = self.criterion_error(error_pred, error_labels)
            
            # FIX: Make error detection more important
            total_loss_batch = loss_sign + (loss_error * 3.0)
            
            total_loss_batch.backward()
            self.optimizer.step()
            
            total_loss += total_loss_batch.item()
            
            # Calculate accuracy
            _, sign_predicted = torch.max(sign_pred.data, 1)
            correct_sign += (sign_predicted == sign_labels).sum().item()
            
            error_pred_binary = (torch.sigmoid(error_pred) > 0.5).float()
            correct_error += (error_pred_binary == error_labels).sum().item() / error_labels.size(1)
            
            total_samples += sign_labels.size(0)
            
            if batch_idx % 10 == 0:
                print(f'Batch {batch_idx}, Loss: {total_loss_batch.item():.4f}')
        
        avg_loss = total_loss / len(dataloader)
        sign_acc = 100 * correct_sign / total_samples
        error_acc = 100 * correct_error / total_samples
        
        self.history['train_loss'].append(avg_loss)
        self.history['sign_accuracy'].append(sign_acc)
        self.history['error_accuracy'].append(error_acc)
        
        return avg_loss, sign_acc, error_acc
    
    def train(self, train_loader, num_epochs=10):
        print(f"Training on: {self.device}")
        print(f"Training with {self.num_classes} sign classes")
        print(f"Using class weights to fix imbalance")
        
        for epoch in range(num_epochs):
            avg_loss, sign_acc, error_acc = self.train_epoch(train_loader)
            
            print(f'Epoch [{epoch+1}/{num_epochs}]')
            print(f'Loss: {avg_loss:.4f}, Sign Accuracy: {sign_acc:.2f}%, Error Accuracy: {error_acc:.2f}%')
            print('-' * 50)
        
        # Save the trained model
        os.makedirs('../../models/trained_models', exist_ok=True)
        torch.save(self.model.state_dict(), '../../models/trained_models/sign_language_model.pth')
        print("Model saved successfully!")
        
        return self.history

if __name__ == "__main__":
    # Dataset path
    DATASET_PATH = r"C:\Users\user\Documents\sign dataset"
    
    # Create dataset - it will automatically find all images
    train_dataset = RealSignLanguageDataset(DATASET_PATH)
    
    # Check if we found any images
    if len(train_dataset) == 0:
        print("ERROR: No images found in the dataset!")
        print("Please check:")
        print("1. The dataset path is correct")
        print("2. There are image files (.jpg, .png, etc.) in the folder")
        print("3. The images are in subfolders (each subfolder = one sign class)")
        exit()
    
    print(f"Found {len(train_dataset)} images for training")
    print(f"Sign classes: {train_dataset.sign_classes}")
    
    # Create model with the correct number of classes
    model = ImprovedChildSignLanguageModel(num_sign_classes=len(train_dataset.sign_classes), num_error_types=4)
    
    # Create data loader
    train_loader = DataLoader(train_dataset, batch_size=8, shuffle=True)
    
    # Initialize trainer
    trainer = ModelTrainer(model, len(train_dataset.sign_classes))
    
    # Start training
    print("Starting training with CLASS WEIGHTS FIX...")
    history = trainer.train(train_loader, num_epochs=10)
    print("Training completed!")