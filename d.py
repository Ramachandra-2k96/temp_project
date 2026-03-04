import os
from datasets import load_dataset
from tqdm import tqdm

# 1. Load the dataset
print("Loading dataset...")
ds = load_dataset("docling-project/DocLayNet-v1.2")

# 2. Define the base path
base_dir = "images"

def extract_images(split_name, save_subdir):
    # Create the directory: images/[split]/GT/
    target_path = os.path.join(base_dir, save_subdir,"validate_cleaned" if split_name == "val" else f"{split_name}_cleaned")
    os.makedirs(target_path, exist_ok=True)
    
    print(f"Processing {split_name} split...")
    
    # 3. Iterate and save
    # DocLayNet provides the image in the 'image' column as a PIL object
    for i, example in enumerate(tqdm(ds[split_name])):
        img = example['image']
        
        # numbering starts from 1.jpg
        file_name = f"{i + 1}.jpg"
        save_path = os.path.join(target_path, file_name)
        
        # Save as JPEG (DocLayNet images are typically RGB)
        img.save(save_path, "JPEG")

# 4. Run for all splits
splits_mapping = {
    "train": "train",
    "validation": "val",
    "test": "test"
}

for hf_split, folder_name in splits_mapping.items():
    extract_images(hf_split, folder_name)

print("Extraction complete!")