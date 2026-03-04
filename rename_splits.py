import os
import shutil
from PIL import Image

DATASET_DIR = "extracted_dataset"

SPLIT_RENAMES = {
    "train": "train_cleaned",
    "val":   "val_cleaned",
    "test":  "test_cleaned",
}

def convert_to_jpg(src, dst_jpg):
    """Convert any image file to JPG and save at dst_jpg. Always saves regardless of quality/size."""
    img = Image.open(src)
    # Convert palette or RGBA modes so JPG save works
    if img.mode in ("RGBA", "P", "LA"):
        img = img.convert("RGB")
    elif img.mode != "RGB":
        img = img.convert("RGB")
    img.save(dst_jpg, "JPEG", quality=95)

def flatten_and_rename(dataset_dir=DATASET_DIR):
    if not os.path.exists(dataset_dir):
        print(f"Error: '{dataset_dir}' does not exist.")
        return

    for old_name, new_name in SPLIT_RENAMES.items():
        old_path = os.path.join(dataset_dir, old_name)
        new_path = os.path.join(dataset_dir, new_name)

        if not os.path.exists(old_path):
            print(f"Skipping '{old_name}': folder not found.")
            continue

        # Create the flat destination folder
        os.makedirs(new_path, exist_ok=True)

        moved = 0
        failed = 0
        for class_folder in os.listdir(old_path):
            class_dir = os.path.join(old_path, class_folder)
            if not os.path.isdir(class_dir):
                continue
            for fname in os.listdir(class_dir):
                src = os.path.join(class_dir, fname)
                if not os.path.isfile(src):
                    continue

                # Build destination filename with .jpg extension
                base = os.path.splitext(fname)[0]
                jpg_name = base + ".jpg"
                dst = os.path.join(new_path, jpg_name)

                # Avoid name collisions by prefixing class name
                if os.path.exists(dst):
                    jpg_name = f"{class_folder}_{jpg_name}"
                    dst = os.path.join(new_path, jpg_name)

                try:
                    convert_to_jpg(src, dst)
                    os.remove(src)  # remove original after successful conversion
                    moved += 1
                except Exception as e:
                    print(f"  Failed to convert {src}: {e}")
                    failed += 1

            if moved % 1000 == 0 and moved > 0:
                print(f"  {moved} files converted...", end='\r')

        # Remove the now-empty old split folder
        shutil.rmtree(old_path)
        print(f"{old_name}/ -> {new_name}/  ({moved} converted, {failed} failed)")

    print("\nDone. Current structure:")
    for entry in sorted(os.listdir(dataset_dir)):
        full = os.path.join(dataset_dir, entry)
        if os.path.isdir(full):
            file_count = sum(
                1 for f in os.listdir(full) if os.path.isfile(os.path.join(full, f))
            )
            print(f"  {entry}/  ({file_count} files)")

if __name__ == "__main__":
    flatten_and_rename()
