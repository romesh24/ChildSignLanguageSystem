import matplotlib.pyplot as plt
import torch
import numpy as np
import os

def plot_training_history(history, save_path=None):
    """Plot training history"""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
    
    # Plot loss
    ax1.plot(history['train_loss'], label='Training Loss')
    ax1.set_title('Training Loss')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Loss')
    ax1.legend()
    
    # Plot accuracy
    ax2.plot(history['sign_accuracy'], label='Sign Accuracy')
    ax2.plot(history['error_accuracy'], label='Error Accuracy')
    ax2.set_title('Training Accuracy')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Accuracy (%)')
    ax2.legend()
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path)
        print(f"Training plot saved to {save_path}")
    
    plt.show()

def save_model(model, filepath):
    """Save model to file"""
    torch.save(model.state_dict(), filepath)
    print(f"Model saved to {filepath}")

def load_model(model, filepath):
    """Load model from file"""
    if os.path.exists(filepath):
        model.load_state_dict(torch.load(filepath))
        print(f"Model loaded from {filepath}")
        return model
    else:
        print(f"Model file {filepath} not found")
        return None

if __name__ == "__main__":
    print("Helper functions are ready!")