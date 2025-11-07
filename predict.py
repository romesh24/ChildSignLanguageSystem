import torch
import torch.nn.functional as F
from torchvision import transforms
from PIL import Image
import os

class SignLanguagePredictor:
    def __init__(self, model_path, confidence_threshold=0.7):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.confidence_threshold = confidence_threshold
        
        # Load class names
        self.class_names = self.get_class_names()
        self.num_classes = len(self.class_names)
        
        # Simple model - no complex imports
        self.model = self.create_simple_model()
        self.model.load_state_dict(torch.load(model_path, map_location=self.device))
        self.model.to(self.device)
        self.model.eval()
        
        # Image transformations
        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
        
        print(f"Model loaded from: {model_path}")
        print(f"Number of classes: {self.num_classes}")
        print(f"Classes: {self.class_names}")
    
    def create_simple_model(self):
        """Create a simple CNN model"""
        model = torch.nn.Sequential(
            torch.nn.Conv2d(3, 32, kernel_size=3, padding=1),
            torch.nn.ReLU(),
            torch.nn.MaxPool2d(2),
            torch.nn.Conv2d(32, 64, kernel_size=3, padding=1),
            torch.nn.ReLU(),
            torch.nn.MaxPool2d(2),
            torch.nn.Conv2d(64, 128, kernel_size=3, padding=1),
            torch.nn.ReLU(),
            torch.nn.MaxPool2d(2),
            torch.nn.AdaptiveAvgPool2d((1, 1)),
            torch.nn.Flatten(),
            torch.nn.Linear(128, 512),
            torch.nn.ReLU(),
            torch.nn.Dropout(0.5),
            torch.nn.Linear(512, self.num_classes)
        )
        return model
    
    def get_class_names(self):
        """Get class names from dataset"""
        dataset_path = "data/train"
        if os.path.exists(dataset_path):
            classes = sorted(os.listdir(dataset_path))
            return classes
        else:
            return ["A", "B", "C", "D", "E", "F", "G", "H", "I", "J"]
    
    def predict(self, image_path):
        """Predict if image contains a valid sign language gesture"""
        try:
            image = Image.open(image_path).convert('RGB')
            input_tensor = self.transform(image).unsqueeze(0).to(self.device)
            
            with torch.no_grad():
                outputs = self.model(input_tensor)
                probabilities = F.softmax(outputs, dim=1)
                max_prob, predicted = torch.max(probabilities, 1)
                
            confidence = max_prob.item()
            predicted_class = self.class_names[predicted.item()]
            
            if confidence < self.confidence_threshold:
                return {
                    "status": "ERROR",
                    "message": "This is not a recognized sign language gesture",
                    "confidence": confidence,
                    "predicted_class": "Unknown"
                }
            else:
                return {
                    "status": "VALID", 
                    "message": f"This is a valid sign for: {predicted_class}",
                    "confidence": confidence,
                    "predicted_class": predicted_class
                }
                
        except Exception as e:
            return {
                "status": "ERROR",
                "message": f"Error processing image: {str(e)}",
                "confidence": 0.0,
                "predicted_class": "Unknown"
            }

def main():
    # Find model file
    model_file = None
    search_paths = ["trained_models/", "models/trained_models/", "src/model/", ""]
    
    for path in search_paths:
        if os.path.exists(path):
            for file in os.listdir(path):
                if file.endswith('.pth') or file.endswith('.pt'):
                    model_file = os.path.join(path, file)
                    break
        if model_file:
            break
    
    if not model_file:
        print("No model file found. Please check these folders:")
        for path in search_paths:
            if os.path.exists(path):
                print(f"  {path}: {os.listdir(path)}")
        return
    
    print(f"Found model: {model_file}")
    
    # Initialize predictor
    predictor = SignLanguagePredictor(model_file)
    
    # Test with image
    image_path = input("Enter image path: ").strip()
    
    if not os.path.exists(image_path):
        print("Image file not found!")
        return
        
    result = predictor.predict(image_path)
    
    print(f"Result: {result['status']}")
    print(f"Message: {result['message']}")
    print(f"Confidence: {result['confidence']:.4f}")
    if result['status'] == 'VALID':
        print(f"Predicted Sign: {result['predicted_class']}")

if __name__ == "__main__":
    main()