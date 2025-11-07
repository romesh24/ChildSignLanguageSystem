import torch
import torch.nn as nn
import torchvision.models as models

class ImprovedChildSignLanguageModel(nn.Module):
    def __init__(self, num_sign_classes=99, num_error_types=4, dropout_rate=0.5):
        super(ImprovedChildSignLanguageModel, self).__init__()

        # Use a more modern backbone
        self.resnet = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2)
        
        # Unfreeze more layers for better feature extraction
        for param in list(self.resnet.parameters())[:-40]:  # Unfreeze more layers
            param.requires_grad = True

        num_features = self.resnet.fc.in_features
        self.resnet.fc = nn.Identity()

        # Enhanced MLP with batch normalization and more capacity
        self.mlp = nn.Sequential(
            nn.Linear(num_features, 1024),
            nn.BatchNorm1d(1024),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            
            nn.Linear(1024, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            
            nn.Linear(512, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(dropout_rate * 0.5),  # Less dropout in later layers
        )

        # Separate more complex heads for each task
        self.sign_classifier = nn.Sequential(
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, num_sign_classes)
        )
        
        self.error_detector = nn.Sequential(
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, num_error_types)
        )

    def forward(self, x):
        features = self.resnet(x)
        mlp_output = self.mlp(features)
        sign_prediction = self.sign_classifier(mlp_output)
        error_prediction = self.error_detector(mlp_output)
        return sign_prediction, error_prediction