import os
import multiprocessing
from multiprocessing import Pool, Manager
from pdf2image import convert_from_path, pdfinfo_from_path
from PIL import Image
import time

# Try to import tqdm for progress bar, fallback to simple print if not available
try:
    from tqdm import tqdm
except ImportError:
    # Simple fallback generator
    def tqdm(iterable, total=None):
        print(f"Processing {total} files...")
        for i, item in enumerate(iterable):
            yield item
            if i % 5 == 0:
                print(f"Processed {i+1}/{total}", end='\r')
        print(f"\nFinished processing {total} files.")

# Configuration
SOURCE_DIR = os.path.abspath("archive/Pdf")
# Structure: petrain_data -> train  -> GT
TARGET_DIR = os.path.abspath("petrain_data/train/GT")

def init_worker():
    """Ignore SIGINT in worker processes to allow proper shutdown on Ctrl+C"""
    import signal
    signal.signal(signal.SIGINT, signal.SIG_IGN)

def process_pdf_file(args):
    """
    Worker function to process a single PDF file.
    Args:
        args: tuple containing (file_path, counter, lock)
    """
    pdf_path, counter, lock = args
    processed_count = 0
    
    try:
        # Get total page count first to avoid loading entire PDF into memory
        # This prevents RAM exhaustion on large PDF files
        try:
            info = pdfinfo_from_path(pdf_path)
            total_pages = int(info["Pages"])
        except Exception:
            # Fallback if pdfinfo fails (though unlikely if convert works)
            # Maybe just try processing normally or skip?
            # Let's fallback to processing the whole file carefully if info fails,
            # but usually it's better to just let the error propagate if the PDF is corrupt.
            raise ValueError("Could not read PDF info")

        # Process in chunks of 10 pages
        # This ensures we only hold a small number of images in RAM at once
        chunk_size = 10
        
        for i in range(1, total_pages + 1, chunk_size):
            first_page = i
            last_page = min(i + chunk_size - 1, total_pages)
            
            # Convert PDF chunk to images
            images = convert_from_path(
                pdf_path, 
                first_page=first_page, 
                last_page=last_page,
                thread_count=1
            )
            
            for img in images:
                # Resize image to Width 842px * Height 595px
                img = img.resize((595, 842), Image.Resampling.LANCZOS)
                
                # Convert to Grayscale
                img = img.convert('L')
                
                # Get safe unique number
                with lock:
                    counter.value += 1
                    file_number = counter.value
                
                # Save as PNG
                save_name = f"{file_number}.png"
                save_path = os.path.join(TARGET_DIR, save_name)
                img.save(save_path, "PNG", optimize=True)
                processed_count += 1
            
            # Help garbage collector
            del images

        return (True, pdf_path, processed_count)

    except Exception as e:
        return (False, pdf_path, str(e))

def main():
    # Performance timer start
    start_time = time.time()
    
    # Create target directory
    os.makedirs(TARGET_DIR, exist_ok=True)
    
    if not os.path.exists(SOURCE_DIR):
        print(f"Error: Source directory not found at {SOURCE_DIR}")
        return

    # Gather all PDF files
    pdf_files = [
        os.path.join(SOURCE_DIR, f) 
        for f in os.listdir(SOURCE_DIR) 
        if f.lower().endswith('.pdf')
    ]
    
    total_files = len(pdf_files)
    print(f"Found {total_files} PDF files to process.")
    
    if total_files == 0:
        return

    # Use multiprocessing Manager for shared state across processes
    with Manager() as manager:
        # Shared counter for sequential naming (1.png, 2.png, etc.)
        counter = manager.Value('i', 0)
        lock = manager.Lock()
        
        # Prepare arguments for each task
        # We pass the lock and counter to workers
        tasks = [(f, counter, lock) for f in pdf_files]
        
        # Determine number of worker processes
        # Limit the number of threads to 8
        num_workers = 8
        print(f"Starting processing with {num_workers} worker threads...")
        
        # Create Process Pool
        with Pool(processes=num_workers, initializer=init_worker) as pool:
            results = list(tqdm(
                pool.imap_unordered(process_pdf_file, tasks),
                total=total_files
            ))

    # Summary
    success_count = sum(1 for r in results if r[0])
    error_count = total_files - success_count
    total_images = sum(r[2] for r in results if r[0] and isinstance(r[2], int))
    
    end_time = time.time()
    duration = end_time - start_time
    
    print("\n" + "="*40)
    print(f"Processing Complete in {duration:.2f} seconds.")
    print(f"PDFs Processed: {success_count}")
    print(f"Errors: {error_count}")
    print(f"Total Images Generated: {total_images}")
    print(f"Output Directory: {TARGET_DIR}")
    print("="*40)

    if error_count > 0:
        print("\nFailed files:")
        for r in results:
            if not r[0]:
                print(f"- {os.path.basename(r[1])}: {r[2]}")

if __name__ == "__main__":
    main()
