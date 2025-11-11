import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, random_split
import numpy as np
import os
import sys
import glob
from PIL import Image
from torchvision import transforms

# Add the src directory to Python path
current_dir = os.path.dirname(os.path.abspath(__file__))
src_dir = os.path.join(current_dir, '..')
sys.path.append(src_dir)

from model.sign_language_model import ImprovedChildSignLanguageModel

# ========== IMAGE PROCESSOR ==========
class AdvancedImageProcessor:
    def __init__(self):
        # Define preprocessing transforms
        self.train_transform = transforms.Compose([
            transforms.Resize((256, 256)),
            transforms.RandomCrop((224, 224)),
            transforms.RandomHorizontalFlip(p=0.3),
            transforms.RandomRotation(degrees=10),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])
        
        self.val_transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])

    def full_preprocessing_pipeline(self, image_path, is_training=True):
        """Complete preprocessing pipeline"""
        try:
            # Load image
            image = Image.open(image_path).convert('RGB')
            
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

# ========== DATASET LOADER ==========
class PreprocessedSignLanguageDataset(Dataset):
    def __init__(self, dataset_path, is_training=True, max_samples_per_class=1000):
        self.dataset_path = dataset_path
        self.is_training = is_training
        self.processor = AdvancedImageProcessor()
        
        self.image_paths = []
        self.labels = []
        self.sign_classes = []
        
        print(f"Loading dataset from: {dataset_path}")
        
        # Check if dataset exists
        if not os.path.exists(dataset_path):
            print(f"ERROR: Dataset path {dataset_path} does not exist!")
            return
        
        # Find ALL folders that contain images (skip empty folders)
        all_folders = [d for d in os.listdir(dataset_path) 
                      if os.path.isdir(os.path.join(dataset_path, d))]
        
        # Filter only folders that actually contain images
        valid_class_folders = []
        for folder in all_folders:
            folder_path = os.path.join(dataset_path, folder)
            
            # Check if folder has images
            image_extensions = ['*.jpg', '*.jpeg', '*.png', '*.bmp']
            has_images = False
            for extension in image_extensions:
                if glob.glob(os.path.join(folder_path, extension)):
                    has_images = True
                    break
            
            if has_images:
                valid_class_folders.append(folder)
        
        valid_class_folders.sort()
        
        if not valid_class_folders:
            print("ERROR: No folders with images found!")
            print("Available folders:", all_folders)
            return
        
        self.sign_classes = valid_class_folders
        print(f"Found {len(self.sign_classes)} sign classes with images")
        
        # Load image paths from all valid class folders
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
            
            # Show info for each class
            print(f"Class '{class_name}': {len(class_images)} images")
        
        print(f"Total images loaded: {total_images}")
        
        if total_images == 0:
            print("ERROR: No images found in any folder!")
            print("Please check your dataset structure")
    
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
        
        # Generate error labels
        error_labels = torch.randint(0, 2, (4,)).float()
        
        return image_tensor, label_tensor, error_labels

# ========== DATA LOADER FUNCTION ==========
def create_data_loaders_from_project():
    """Create data loaders using the project's dataset folder"""
    
    # Use the project's data/images folder
    dataset_path = os.path.join('data', 'images')
    
    if not os.path.exists(dataset_path):
        print(f"ERROR: Dataset folder not found at {dataset_path}")
        print("Please make sure your dataset is in data/images/")
        return None, None, []
    
    print("Searching for dataset folders with images...")
    
    # First, check if there are folders with images directly in data/images
    full_dataset = PreprocessedSignLanguageDataset(dataset_path, is_training=True)
    
    if len(full_dataset) == 0:
        print("No images found in data/images/")
        print("Looking in subfolders...")
        
        # Check common subfolder structures
        possible_paths = [
            os.path.join(dataset_path, 'train'),
            os.path.join(dataset_path, 'test'), 
            os.path.join(dataset_path, 'valid'),
            os.path.join(dataset_path, 'val')
        ]
        
        for path in possible_paths:
            if os.path.exists(path):
                print(f"Checking {path}...")
                full_dataset = PreprocessedSignLanguageDataset(path, is_training=True)
                if len(full_dataset) > 0:
                    print(f"Found dataset in {path}")
                    break
    
    if len(full_dataset) == 0:
        print("ERROR: No images found anywhere!")
        print("Please check your dataset structure:")
        print("- Put sign folders (1, 2, 3, A, B, C, etc.) directly in data/images/")
        print("- OR put them in data/images/train/")
        return None, None, []
        
    print(f"Successfully loaded dataset with {len(full_dataset)} images")
    print(f"Number of classes: {len(full_dataset.sign_classes)}")
    
    # Split dataset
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
    
    return train_loader, val_loader, full_dataset.sign_classes

# ========== TRAINER CLASS ==========
class AdvancedModelTrainer:
    def __init__(self, model, num_classes, device=None):
        self.model = model
        self.num_classes = num_classes
        
        # Set device
        if device is None:
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        else:
            self.device = device
            
        self.model.to(self.device)
        
        # Enhanced loss functions
        self.criterion_sign = nn.CrossEntropyLoss()
        self.criterion_error = nn.BCEWithLogitsLoss()
        
        # Advanced optimizer
        self.optimizer = optim.AdamW(
            model.parameters(), 
            lr=0.001,
            weight_decay=0.01
        )
        
        # Learning rate scheduler
        self.scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer, mode='min', patience=3, factor=0.5
        )
        
        self.history = {
            'train_loss': [],
            'val_loss': [],
            'train_sign_accuracy': [],
            'val_sign_accuracy': [],
            'train_error_accuracy': [],
            'val_error_accuracy': [],
            'learning_rates': []
        }
    
    def train_epoch(self, train_loader):
        self.model.train()
        total_loss = 0
        correct_sign = 0
        correct_error = 0
        total_samples = 0
        
        for batch_idx, (images, sign_labels, error_labels) in enumerate(train_loader):
            images = images.to(self.device)
            sign_labels = sign_labels.to(self.device)
            error_labels = error_labels.to(self.device)
            
            self.optimizer.zero_grad()
            
            sign_pred, error_pred = self.model(images)
            
            # Calculate losses
            loss_sign = self.criterion_sign(sign_pred, sign_labels)
            loss_error = self.criterion_error(error_pred, error_labels)
            
            # Weighted total loss
            total_loss_batch = loss_sign + (loss_error * 0.5)
            
            total_loss_batch.backward()
            
            # Gradient clipping
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            
            self.optimizer.step()
            
            total_loss += total_loss_batch.item()
            
            # Calculate accuracy
            _, sign_predicted = torch.max(sign_pred.data, 1)
            correct_sign += (sign_predicted == sign_labels).sum().item()
            
            error_pred_binary = (torch.sigmoid(error_pred) > 0.5).float()
            correct_error += (error_pred_binary == error_labels).sum().item() / error_labels.size(1)
            
            total_samples += sign_labels.size(0)
            
            if batch_idx % 10 == 0:
                current_lr = self.optimizer.param_groups[0]['lr']
                print(f'Batch {batch_idx}, Loss: {total_loss_batch.item():.4f}')
        
        avg_loss = total_loss / len(train_loader)
        sign_acc = 100 * correct_sign / total_samples
        error_acc = 100 * correct_error / total_samples
        
        return avg_loss, sign_acc, error_acc
    
    def validate_epoch(self, val_loader):
        self.model.eval()
        total_loss = 0
        correct_sign = 0
        correct_error = 0
        total_samples = 0
        
        with torch.no_grad():
            for images, sign_labels, error_labels in val_loader:
                images = images.to(self.device)
                sign_labels = sign_labels.to(self.device)
                error_labels = error_labels.to(self.device)
                
                sign_pred, error_pred = self.model(images)
                
                loss_sign = self.criterion_sign(sign_pred, sign_labels)
                loss_error = self.criterion_error(error_pred, error_labels)
                total_loss_batch = loss_sign + (loss_error * 0.5)
                
                total_loss += total_loss_batch.item()
                
                _, sign_predicted = torch.max(sign_pred.data, 1)
                correct_sign += (sign_predicted == sign_labels).sum().item()
                
                error_pred_binary = (torch.sigmoid(error_pred) > 0.5).float()
                correct_error += (error_pred_binary == error_labels).sum().item() / error_labels.size(1)
                
                total_samples += sign_labels.size(0)
        
        avg_loss = total_loss / len(val_loader)
        sign_acc = 100 * correct_sign / total_samples
        error_acc = 100 * correct_error / total_samples
        
        return avg_loss, sign_acc, error_acc
    
    def train(self, train_loader, val_loader, num_epochs=20):
        print(f"Training on: {self.device}")
        print(f"Training with {self.num_classes} sign classes")
        
        best_val_loss = float('inf')
        patience_counter = 0
        patience = 5
        
        for epoch in range(num_epochs):
            # Training phase
            train_loss, train_sign_acc, train_error_acc = self.train_epoch(train_loader)
            
            # Validation phase
            val_loss, val_sign_acc, val_error_acc = self.validate_epoch(val_loader)
            
            # Update learning rate
            self.scheduler.step(val_loss)
            current_lr = self.optimizer.param_groups[0]['lr']
            
            # Update history
            self.history['train_loss'].append(train_loss)
            self.history['val_loss'].append(val_loss)
            self.history['train_sign_accuracy'].append(train_sign_acc)
            self.history['val_sign_accuracy'].append(val_sign_acc)
            self.history['train_error_accuracy'].append(train_error_acc)
            self.history['val_error_accuracy'].append(val_error_acc)
            self.history['learning_rates'].append(current_lr)
            
            print(f'\nEpoch [{epoch+1}/{num_epochs}]')
            print(f'LR: {current_lr:.6f}')
            print(f'Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}')
            print(f'Train Sign Acc: {train_sign_acc:.2f}%, Val Sign Acc: {val_sign_acc:.2f}%')
            print('-' * 50)
            
            # Save best model
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                patience_counter = 0
                self.save_model('best_model.pth')
                print(f'✅ New best model saved! Val Loss: {val_loss:.4f}')
            else:
                patience_counter += 1
            
            # Early stopping
            if patience_counter >= patience:
                print(f'🛑 Early stopping after {epoch+1} epochs')
                break
        
        # Load best model for final use
        self.load_model('best_model.pth')
        print("Training completed! Best model loaded.")
        
        return self.history
    
    def save_model(self, filename='sign_language_model.pth'):
        """Save model to file"""
        model_path = os.path.join('..', '..', 'models', 'trained_models', filename)
        os.makedirs(os.path.dirname(model_path), exist_ok=True)
        torch.save(self.model.state_dict(), model_path)
    
    def load_model(self, filename='sign_language_model.pth'):
        """Load model from file"""
        model_path = os.path.join('..', '..', 'models', 'trained_models', filename)
        if os.path.exists(model_path):
            self.model.load_state_dict(torch.load(model_path, map_location=self.device))
            print(f"Model loaded from {model_path}")
        else:
            print(f"Model file {model_path} not found")

# ========== MAIN EXECUTION ==========
if __name__ == "__main__":
    # Use project dataset
    train_loader, val_loader, sign_classes = create_data_loaders_from_project()
    
    if train_loader is None:
        print("ERROR: Could not load dataset!")
        exit()
    
    print(f"Found {len(sign_classes)} sign classes: {sign_classes}")
    
    # Create model
    model = ImprovedChildSignLanguageModel(
        num_sign_classes=len(sign_classes), 
        num_error_types=4
    )
    
    # Initialize trainer
    trainer = AdvancedModelTrainer(model, len(sign_classes))
    
    # Start training
    print("Starting training...")
    history = trainer.train(train_loader, val_loader, num_epochs=20)
    print("Training completed!")