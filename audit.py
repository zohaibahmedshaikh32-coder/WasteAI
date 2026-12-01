import os
from pathlib import Path
from collections import defaultdict
from PIL import Image, ImageFile

# Enable strict loading for corruption check
ImageFile.LOAD_TRUNCATED_IMAGES = False

def run_audit(dataset_dir):
    root = Path(dataset_dir)
    if not root.exists():
        print(f"ERROR: Path does not exist: {root}")
        print("Please check that your folder is at data/raw/dataset")
        return

    # The 6 classes we want
    target_classes = ['cardboard', 'glass', 'metal', 'paper', 'plastic', 'trash']
    
    # Find what folders actually exist
    actual_folders = [d.name for d in root.iterdir() if d.is_dir()]
    print(f"Folders found in dataset: {actual_folders}\n")
    
    class_counts = defaultdict(int)
    corrupted_files = []
    image_extensions = {'.jpg', '.jpeg', '.png'}

    print("=== AUDITING TARGET CLASSES ===")
    
    for cls in actual_folders:
        # Check if this folder is one of our 6 target classes (ignoring case)
        if cls.lower() not in target_classes:
            print(f"Skipping non-target class: {cls}")
            continue
            
        class_dir = root / cls
        print(f"Scanning {cls}...")
        
        for file in class_dir.rglob('*'):
            if file.is_file() and file.suffix.lower() in image_extensions:
                # 1. Count it
                class_counts[cls] += 1
                
                # 2. Check for corruption (only check a few to save time if dataset is huge)
                # We will check all of them to be safe.
                try:
                    with Image.open(file) as img:
                        img.load() # Forces Pillow to read the image data
                except Exception as e:
                    corrupted_files.append(str(file))
    
    # Print Results
    print("\n=== FINAL AUDIT RESULTS ===")
    total_images = 0
    for cls, count in class_counts.items():
        print(f"{cls.capitalize()}: {count} images")
        total_images += count
        
    print(f"\nTOTAL IMAGES (6 Classes): {total_images}")
    print(f"TOTAL CORRUPTED IMAGES: {len(corrupted_files)}")
    
    if len(corrupted_files) > 0:
        print("\nFirst 5 corrupted files (you should delete these):")
        for f in corrupted_files[:5]:
            print(f" - {f}")

# Run the function pointing to where you put the original folder
if __name__ == "__main__":
    # UPDATE THIS PATH if you named your folder differently
    run_audit("data/raw/dataset") 