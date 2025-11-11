import torch
import torch.nn as nn
import torchvision.models as models

class ImprovedChildSignLanguageModel(nn.Module):
    def __init__(self, num_sign_classes=99, num_error_types=4, dropout_rate=0.5):
        super(ImprovedChildSignLanguageModel, self).__init__()

        # Load pre-trained ResNet50 with updated weights parameter
        self.resnet = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2)
        
        # Unfreeze more layers for fine-tuning
        for param in list(self.resnet.parameters())[:-40]: 
            param.requires_grad = True

        # Replace the final layer
        num_features = self.resnet.fc.in_features
        self.resnet.fc = nn.Identity()

        # Enhanced MLP with batch normalization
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
            nn.Dropout(dropout_rate * 0.5), 
        )

        # Sign classification head
        self.sign_classifier = nn.Sequential(
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, num_sign_classes)
        )
        
        # Error detection head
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

class FeedbackGenerator:
    def __init__(self, sign_classes, error_types):
        self.sign_classes = sign_classes
        self.error_types = error_types
    
    def generate_feedback(self, sign_pred, error_pred, confidence_threshold=0.7):
        """Generate formative feedback based on model predictions"""
        try:
            # Get the predicted sign
            sign_probs = torch.softmax(sign_pred, dim=0)
            max_prob, sign_idx = torch.max(sign_probs, 0)
            predicted_sign = self.sign_classes[sign_idx]
            
            # Get error predictions
            error_probs = torch.sigmoid(error_pred)
            feedback_messages = []
            
            # Check if sign prediction is confident enough
            if max_prob > confidence_threshold:
                feedback_messages.append(f"✓ Good job! You signed '{predicted_sign}' correctly.")
            else:
                feedback_messages.append(f"⚠ The sign wasn't clear. Try to make your movements more precise.")
            
            # Generate specific error feedback
            error_mapping = {
                0: "handshape",
                1: "location", 
                2: "movement",
                3: "orientation"
            }
            
            for i, error_prob in enumerate(error_probs):
                if error_prob > 0.5:
                    error_type = error_mapping.get(i, "unknown")
                    feedback_messages.append(f"• Improve your {error_type} - focus on getting this right.")
            
            # If no errors detected and sign is confident
            if len(feedback_messages) == 1 and max_prob > confidence_threshold:
                feedback_messages.append("🎉 Excellent! Your articulation is very good.")
            
            return feedback_messages
            
        except Exception as e:
            return [f"Error generating feedback: {e}"]

# Test the model
if __name__ == "__main__":
    print("Testing Improved Sign Language Model...")
    model = ImprovedChildSignLanguageModel(num_sign_classes=8, num_error_types=4)
    
    # Create feedback generator
    sign_classes = ['hello', 'thank you', 'please', 'yes', 'no', 'help', 'eat', 'drink']
    error_types = ['handshape', 'location', 'movement', 'orientation']
    feedback_gen = FeedbackGenerator(sign_classes, error_types)
    
    print("Improved model created successfully!")
    print("Feedback generator ready!")