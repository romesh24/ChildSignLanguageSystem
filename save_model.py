import torch
import os
from torchvision import transforms, datasets
import torch.nn as nn

# Create a simple model class (same as your training)
class SimpleSignModel(nn.Module):
    def __init__(self, num_classes):
        super(SimpleSignModel, self).__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.AdaptiveAvgPool2d((1, 1))
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128, 512),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(512, num_classes)
        )
    
    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x

# Get number of classes from your dataset
def get_num_classes():
    dataset_path = "data/train"
    if os.path.exists(dataset_path):
        classes = os.listdir(dataset_path)
        return len(classes)
    return 26  # fallback for 26 letters

# Create and save a basic model
num_classes = get_num_classes()
model = SimpleSignModel(num_classes)

# Save the model
model_path = "trained_models/sign_language_model.pth"
os.makedirs("trained_models", exist_ok=True)
torch.save(model.state_dict(), model_path)

print(f"Model saved successfully at: {model_path}")
print(f"Model file size: {os.path.getsize(model_path)} bytes")