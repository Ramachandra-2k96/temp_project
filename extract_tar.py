

import tarfile
import os
import shutil

_CLASSES = [
    "letter",
    "form",
    "email",
    "handwritten",
    "advertisement",
    "scientific report",
    "scientific publication",
    "specification",
    "file folder",
    "news article",
    "budget",
    "invoice",
    "presentation",
    "questionnaire",
    "resume",
    "memo",
]

def load_labels(label_files):
    """
    Reads label files and returns a dictionary mapping filepath to (split, class_name).
    """
    file_info = {}
    for file_path in label_files:
        if not os.path.exists(file_path):
            print(f"Warning: {file_path} not found. Skipping.")
            continue
            
        # Determine split from filename (train.txt -> train, val.txt -> val, test.txt -> test)
        filename = os.path.basename(file_path)
        if "train" in filename:
            split = "train"
        elif "val" in filename:
            split = "val"
        elif "test" in filename:
            split = "test"
        else:
            split = "other"

        print(f"Reading {file_path} as split '{split}'...")
        with open(file_path, 'r') as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) >= 2:
                    image_path = parts[0]
                    # The label in the file is an integer index
                    try:
                        label_idx = int(parts[1])
                        if 0 <= label_idx < len(_CLASSES):
                           file_info[image_path] = (split, _CLASSES[label_idx])
                    except ValueError:
                        continue
    return file_info

def extract_and_organize(tar_path, label_files, output_dir="extracted_dataset"):
    # 1. Load the mapping
    mapping = load_labels(label_files)
    print(f"Loaded {len(mapping)} file mappings.")

    if not mapping:
        print("No mappings found. Exiting.")
        return

    # 2. Create output directories will happen dynamically
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
    
    # 3. Stream the tar file
    print(f"Opening tar file: {tar_path}")
    count = 0
    try:
        with tarfile.open(tar_path, "r:gz") as tar:
            for member in tar:
                if not member.isfile():
                    continue
                
                # Check if this file is in our mapping
                # The tar paths might match exactly the paths in the text files, 
                # or they might have a leading './' or 'images/'. 
                
                # The tar file has a root 'images/' directory, but the text files do not include it.
                # We strip 'images/' from the member name to match the keys in our mapping.
                clean_name = member.name
                if clean_name.startswith("images/"):
                    clean_name = clean_name[7:] # len("images/") == 7
                    
                info = mapping.get(clean_name)
                
                if info:
                    split, class_name = info
                    # Structure: output_dir/split/class_name/filename
                    target_dir = os.path.join(output_dir, split, class_name)
                    if not os.path.exists(target_dir):
                        os.makedirs(target_dir, exist_ok=True)

                    # Use original filename
                    filename = os.path.basename(member.name)
                    target_path = os.path.join(target_dir, filename)
                    
                    # Extract 
                    source = tar.extractfile(member)
                    if source:
                        with open(target_path, "wb") as dest:
                            shutil.copyfileobj(source, dest)
                        count += 1
                        if count % 1000 == 0:
                            print(f"Extracted {count} files...", end='\r')
                
    except FileNotFoundError:
        print(f"Error: Tar file {tar_path} not found.")
    except Exception as e:
        print(f"Error during extraction: {e}")
    
    print(f"\nExtraction complete. Total files extracted: {count}")

if __name__ == "__main__":
    tar_file = "/home/ramachandra/Downloads/TCS_Docs/rvl-cdip.tar.gz"
    txt_files = ["/home/ramachandra/Downloads/TCS_Docs/new_one/train.txt", "/home/ramachandra/Downloads/TCS_Docs/new_one/val.txt", "/home/ramachandra/Downloads/TCS_Docs/new_one/test.txt"]
    extract_and_organize(tar_file, txt_files)
