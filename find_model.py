import os

print("Searching for model files...")

# Search all folders for .pth or .pt files
for root, dirs, files in os.walk("."):
    for file in files:
        if file.endswith('.pth') or file.endswith('.pt'):
            full_path = os.path.join(root, file)
            print(f"Found: {full_path}")
            print(f"File size: {os.path.getsize(full_path)} bytes")

# Also check if model is saved with other names
print("\nAll files in key folders:")
folders_to_check = [".", "src", "src/model", "models", "trained_models", "results"]
for folder in folders_to_check:
    if os.path.exists(folder):
        print(f"\n{folder}/:")
        for item in os.listdir(folder):
            print(f"  {item}")