def test_single_image():
    """Test a single image using the trained model"""
    import torch
    import torchvision.transforms as transforms
    from PIL import Image
    import os
    
    # Find the model file
    model_path = None
    for location in ["../models/trained_models/", "../trained_models/", "../src/model/"]:
        if os.path.exists(location):
            for file in os.listdir(location):
                if file.endswith(('.pth', '.pt')):
                    model_path = os.path.join(location, file)
                    break
        if model_path:
            break
    
    if not model_path:
        print("No trained model found. Please train the model first.")
        return
    
    # Load model
    from src.model.sign_language_model import ImprovedChildSignLanguageModel
    
    # Get class names from training data
    from torchvision.datasets import ImageFolder
    train_path = "../data/train"
    dataset = ImageFolder(train_path)
    class_names = dataset.classes
    num_classes = len(class_names)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = ImprovedChildSignLanguageModel(num_classes=num_classes)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.to(device)
    model.eval()
    
    # Get image path from user
    image_path = input("Enter the path to your test image: ").strip()
    
    if not os.path.exists(image_path):
        print("Image file not found!")
        return
    
    # Preprocess and predict
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    image = Image.open(image_path).convert('RGB')
    image_tensor = transform(image).unsqueeze(0).to(device)
    
    with torch.no_grad():
        outputs = model(image_tensor)
        probabilities = torch.nn.functional.softmax(outputs, dim=1)
        confidence, predicted = torch.max(probabilities, 1)
    
    predicted_class = class_names[predicted.item()]
    confidence_score = confidence.item()
    
    print(f"\nPredicted: {predicted_class}")
    print(f"Confidence: {confidence_score:.2%}")
    
    if confidence_score >= 0.7:
        print("RESULT: Correct sign language")
    else:
        print("RESULT: Error sign language")