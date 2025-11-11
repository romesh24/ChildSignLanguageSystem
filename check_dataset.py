import os

def check_dataset_structure():
    """Check what's actually in the dataset folder"""
    dataset_path = r"C:\Users\user\Documents\sign dataset"
    print("=== DATASET STRUCTURE ANALYSIS ===")
    print(f"Checking: {dataset_path}")
    
    if not os.path.exists(dataset_path):
        print("ERROR: Dataset path does not exist!")
        return False
    
    items = os.listdir(dataset_path)
    if not items:
        print("ERROR: Dataset folder is empty!")
        return False
    
    print("Folder contents:")
    total_images = 0
    
    for item in items:
        item_path = os.path.join(dataset_path, item)
        if os.path.isdir(item_path):
            # Count images in this folder
            images = [f for f in os.listdir(item_path) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
            total_images += len(images)
            print(f"FOLDER: {item}: {len(images)} images")
            
            # Show subfolders
            for subitem in os.listdir(item_path):
                subitem_path = os.path.join(item_path, subitem)
                if os.path.isdir(subitem_path):
                    sub_images = [f for f in os.listdir(subitem_path) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
                    total_images += len(sub_images)
                    print(f"  SUBFOLDER: {subitem}: {len(sub_images)} images")
        else:
            if item.lower().endswith(('.jpg', '.jpeg', '.png')):
                total_images += 1
                print(f"IMAGE: {item}")
    
    print(f"TOTAL IMAGES FOUND: {total_images}")
    
    if total_images == 0:
        print("ERROR: No images found in the dataset!")
        return False
    else:
        print(f"SUCCESS: Found {total_images} images total")
        return True

if __name__ == "__main__":
    check_dataset_structure()