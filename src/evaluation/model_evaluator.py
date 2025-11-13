import torch
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix
import numpy as np
import os

class ModelEvaluator:
    def __init__(self, model, sign_classes):
        self.model = model
        self.sign_classes = sign_classes
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    def evaluate_model(self, test_loader):
        self.model.eval()
        all_sign_preds = []
        all_sign_labels = []
        all_error_preds = []
        all_error_labels = []
        
        with torch.no_grad():
            for images, sign_labels, error_labels in test_loader:
                images = images.to(self.device)
                sign_pred, error_pred = self.model(images)
                
                # Get predictions
                sign_pred_class = torch.argmax(sign_pred, dim=1)
                error_pred_binary = (torch.sigmoid(error_pred) > 0.5).float()
                
                all_sign_preds.extend(sign_pred_class.cpu().numpy())
                all_sign_labels.extend(sign_labels.numpy())
                all_error_preds.extend(error_pred_binary.cpu().numpy())
                all_error_labels.extend(error_labels.numpy())
        
        return all_sign_preds, all_sign_labels, all_error_preds, all_error_labels
    
    def generate_performance_report(self, sign_preds, sign_labels, error_preds, error_labels):
        """Generate detailed performance report"""
        print("=== MODEL PERFORMANCE REPORT ===")
        print(f"Overall Sign Accuracy: {np.mean(np.array(sign_preds) == np.array(sign_labels)) * 100:.2f}%")
        
        # Confusion Matrix for Sign Classification
        cm = confusion_matrix(sign_labels, sign_preds)
        plt.figure(figsize=(10, 8))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                   xticklabels=self.sign_classes, 
                   yticklabels=self.sign_classes)
        plt.title('Sign Classification Confusion Matrix')
        plt.ylabel('True Label')
        plt.xlabel('Predicted Label')
        plt.savefig('results/graphs/confusion_matrix.png')
        plt.close()
        
        # Error Detection Performance
        error_accuracy = np.mean(np.array(error_preds) == np.array(error_labels)) * 100
        print(f"Error Detection Accuracy: {error_accuracy:.2f}%")
        
        # Save detailed report
        report = classification_report(sign_labels, sign_preds, target_names=self.sign_classes)
        with open('results/performance_reports/detailed_report.txt', 'w') as f:
            f.write("SIGN LANGUAGE MODEL PERFORMANCE REPORT\n")
            f.write("=" * 50 + "\n")
            f.write(f"Sign Classification Accuracy: {np.mean(np.array(sign_preds) == np.array(sign_labels)) * 100:.2f}%\n")
            f.write(f"Error Detection Accuracy: {error_accuracy:.2f}%\n\n")
            f.write("Classification Report:\n")
            f.write(report)
        
        print("Performance report saved!")

# Test the evaluator
if __name__ == "__main__":
    print("Model Evaluator ready!")