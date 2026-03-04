import os
from PIL import Image
import torch
from torch.utils.data import Dataset
from torchvision import transforms

# class VintageDocumentDataset(Dataset):
#     def __init__(self, root_dir, image_size=(512, 512), split="train"):
#         """
#         Args:
#             root_dir (str): Root directory containing 'GT' and 'old' folders.
#             image_size (tuple): Target size (height, width) for resizing.
#             split (str): 'train' or 'val'.
#         """
#         self.root_dir = root_dir
#         self.split = split
#         self.image_size = image_size
        
#         self.gt_dir = os.path.join(root_dir, "GT")
#         self.input_dir = os.path.join(root_dir, "old")
        
#         valid_extensions = ('.jpg', '.png', '.jpeg', '.tif', '.tiff', '.bmp')
        
#         self.image_pairs = []
        
#         # Walk through the GT directory to find all images including those in subfolders
#         if os.path.exists(self.gt_dir) and os.path.exists(self.input_dir):
#             for root, dirs, files in os.walk(self.gt_dir):
#                 for file in files:
#                     if file.lower().endswith(valid_extensions):
#                         gt_path = os.path.join(root, file)
                        
#                         # Get relative path from GT root (e.g. "letter/image001.tif")
#                         rel_path = os.path.relpath(gt_path, self.gt_dir)
                        
#                         # Check if corresponding file exists in 'old' directory.
#                         # Input images might be .jpg or match the GT extension
#                         rel_root, ext = os.path.splitext(rel_path)
                        
#                         # Case 1: Same extension (e.g. both .png)
#                         input_rel_path_same = rel_path
#                         input_path_same = os.path.join(self.input_dir, input_rel_path_same)
                        
#                         # Case 2: Forced .jpg (legacy optimization)
#                         input_rel_path_jpg = rel_root + ".jpg"
#                         input_path_jpg = os.path.join(self.input_dir, input_rel_path_jpg)

#                         if os.path.exists(input_path_same):
#                             self.image_pairs.append((rel_path, input_rel_path_same))
#                         elif os.path.exists(input_path_jpg):
#                             self.image_pairs.append((rel_path, input_rel_path_jpg))
        
#         if len(self.image_pairs) == 0:
#             print(f"Warning: No paired images found in {root_dir}")

#         self.transform = None 

#     def __len__(self):
#         return len(self.image_pairs)

#     def __getitem__(self, idx):
#         # Unpack the tuple of paths
#         gt_rel_path, input_rel_path = self.image_pairs[idx]
        
#         gt_path = os.path.join(self.gt_dir, gt_rel_path)
#         input_path = os.path.join(self.input_dir, input_rel_path)
        
#         # Load images
#         # GT is Black and White (L), Input is also Grayscale (L) for single channel model
#         gt_image = Image.open(gt_path).convert("L")
#         input_image = Image.open(input_path).convert("L")
        
#         # Apply transforms
#         # Both are 1-channel now
        
#         # Input Transform
#         input_transform = transforms.Compose([
#             transforms.Resize(self.image_size),
#             transforms.ToTensor(),
#             transforms.Normalize((0.5,), (0.5,))
#         ])
        
#         # Grayscale Transform
#         gt_transform = transforms.Compose([
#             transforms.Resize(self.image_size),
#             transforms.ToTensor(),
#             transforms.Normalize((0.5,), (0.5,))
#         ])
        
#         input_tensor = input_transform(input_image)
#         gt_tensor = gt_transform(gt_image)
        
#         return input_tensor, gt_tensor

class VintageDocumentDataset(Dataset):
    def __init__(self, root_dir, image_size=(256, 256), split="train", color=False):
        """
        New Dataset class for the structure:
        root_dir/
          train/
             train_cleaned/ (GT)
             train_shabby/  (Input)
          validate/
             validate_cleaned/
             validate_shabby/
          test/
             test_cleaned/
             test_shabby/
        
        It attempts to adapt even if root_dir points to a specific subfolder (e.g. .../train).
        """
        self.image_size = image_size
        self.color = color  # True -> RGB (3 ch), False -> Grayscale (1 ch)
        self.image_pairs = [] # List of (input_path, gt_path_str)
        
        # Determine paths
        # Logic: 
        # 1. If root_dir ends with {split}, we use it as base.
        # 2. Else we assume root_dir is top-level and append {split}.
        
        if os.path.basename(root_dir) in ['train', 'validate', 'test', 'val']:
            # Case: root_dir='/.../train'
            search_path = root_dir
        else:
            # Case: root_dir='/.../denoising-shabby-pages', split='train'
            # Adjust 'val' -> 'validate' mapping based on folder existence
            if split == 'val' and not os.path.exists(os.path.join(root_dir, 'val')):
                 search_path = os.path.join(root_dir, 'validate')
            else:
                 search_path = os.path.join(root_dir, split)
        
        # Find input/gt folders inside search_path
        input_dir = None
        gt_dir = None
        
        if os.path.exists(search_path):
            candidates = os.listdir(search_path)
            # Look for *_shabby and *_cleaned
            # More robust: contains 'shabby' or 'cleaned'
            for d in candidates:
                full_d = os.path.join(search_path, d)
                if not os.path.isdir(full_d): continue
                
                if 'shabby' in d.lower():
                    input_dir = full_d
                elif 'cleaned' in d.lower():
                    gt_dir = full_d
        
        if not input_dir or not gt_dir:
            print(f"[Dataset] Warning: Could not find paired folders (*_shabby, *_cleaned) in {search_path}")
            # Try exploring parent or children just in case? No, fail fast.
        else:
            # print(f"[Dataset] Found Input Dir: {input_dir}")
            # print(f"[Dataset] Found GT Dir:    {gt_dir}")
            
            # Collect matching files
            valid_exts = ('.png', '.jpg', '.jpeg', '.tif', '.bmp', '.pdf') # Added pdf just in case but they are pngs
            
            # Since confirmed filenames are identical
            input_files = [f for f in os.listdir(input_dir) if f.lower().endswith(valid_exts)]
            
            for f in input_files:
                inp_p = os.path.join(input_dir, f)
                gt_p = os.path.join(gt_dir, f) # Expect identical name
                
                if os.path.exists(gt_p):
                    self.image_pairs.append((inp_p, gt_p))
                
        if len(self.image_pairs) == 0:
            print(f"[Dataset] ERROR: No paired images found in {search_path}")

    def __len__(self):
        return len(self.image_pairs)

    def __getitem__(self, idx):
        inp_path, gt_path = self.image_pairs[idx]
        
        mode = "RGB" if self.color else "L"
        ch = 3 if self.color else 1
        try:
            input_image = Image.open(inp_path).convert(mode)
            gt_image = Image.open(gt_path).convert(mode)
        except Exception as e:
            print(f"Error loading {inp_path}: {e}")
            return torch.zeros((ch, *self.image_size)), torch.zeros((ch, *self.image_size))

        # Shared transforms (Resize -> Tensor -> Norm)
        norm_mean = (0.5, 0.5, 0.5) if self.color else (0.5,)
        norm_std  = (0.5, 0.5, 0.5) if self.color else (0.5,)
        transform = transforms.Compose([
            transforms.Resize(self.image_size),
            transforms.ToTensor(),
            transforms.Normalize(norm_mean, norm_std),
        ])
        
        input_tensor = transform(input_image)
        gt_tensor = transform(gt_image)
        
        return input_tensor, gt_tensor

if __name__ == "__main__":
    # Test block
    from torch.utils.data import DataLoader
    
    # Path found from user command: /home/ramachandra/Downloads/TCS_Docs/denoising-shabby-pages
    root = "/home/ramachandra/Downloads/TCS_Docs/denoising-shabby-pages"
    
    print(f"Testing root: {root}")
    
    # Test Train - Grayscale
    print("\n--- Testing Train Split (Grayscale) ---")
    ds_train = VintageDocumentDataset(root_dir=root, split="train", color=False)
    print(f"Train Dataset size: {len(ds_train)}")
    
    if len(ds_train) > 0:
        dl = DataLoader(ds_train, batch_size=2)
        inp, gt = next(iter(dl))
        print(f"Train Batch: Input {inp.shape}, GT {gt.shape}")

    # Test Train - Color
    print("\n--- Testing Train Split (Color/RGB) ---")
    ds_train_color = VintageDocumentDataset(root_dir=root, split="train", color=True)
    print(f"Train Dataset size: {len(ds_train_color)}")

    if len(ds_train_color) > 0:
        dl = DataLoader(ds_train_color, batch_size=2)
        inp, gt = next(iter(dl))
        print(f"Train Batch: Input {inp.shape}, GT {gt.shape}")

    # Test Validate
    print("\n--- Testing Validate Split ---")
    ds_val = VintageDocumentDataset(root_dir=root, split="validate", color=False)
    print(f"Val Dataset size: {len(ds_val)}")
