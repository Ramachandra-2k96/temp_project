import boto3
import zipfile
import io
import os
from multiprocessing import Pool, Manager
from botocore import UNSIGNED
from botocore.config import Config
from tqdm import tqdm

# --- CONFIGURATION ---
BUCKET_NAME = 'digitalcorpora'
# Path to the zip files in the bucket
PREFIX = 'corpora/files/CC-MAIN-2021-31-PDF-UNTRUNCATED/zipfiles/'
TARGET_PDF_COUNT = 10000
OUTPUT_DIR = "downloaded_pdfs"

def process_zip_shard(args):
    """
    Worker function to download and extract PDFs from a single zip file.
    """
    key, counter, lock = args
    
    # Check if target reached before doing any work
    if counter.value >= TARGET_PDF_COUNT:
        return 0

    extracted_count = 0
    # Initialize S3 client per process (required for multiprocessing)
    s3 = boto3.client('s3', config=Config(signature_version=UNSIGNED))

    try:
        # Check one more time before download
        if counter.value >= TARGET_PDF_COUNT:
            return 0

        # Download the zip into memory
        zip_obj = s3.get_object(Bucket=BUCKET_NAME, Key=key)
        # using a context manager here to ensure memory is freed
        with io.BytesIO(zip_obj['Body'].read()) as buffer:
            with zipfile.ZipFile(buffer) as z:
                # Identify PDF files first
                pdf_files = [f for f in z.infolist() if f.filename.endswith('.pdf')]
                
                for file_info in pdf_files:
                    # Check/Update counter safely
                    with lock:
                        if counter.value >= TARGET_PDF_COUNT:
                            break
                        counter.value += 1
                        val_snapshot = counter.value
                    
                    # Extract file
                    z.extract(file_info, OUTPUT_DIR)
                    extracted_count += 1
                    
    except Exception as e:
        # In a real scenario, you might want to log this
        pass
        
    return extracted_count

def download_10k_pdfs():
    if not os.path.exists(OUTPUT_DIR):
        os.makedirs(OUTPUT_DIR)

    print("Listing available zip files from S3...")
    s3 = boto3.client('s3', config=Config(signature_version=UNSIGNED))
    
    # List objects
    paginator = s3.get_paginator('list_objects_v2')
    pages = paginator.paginate(Bucket=BUCKET_NAME, Prefix=PREFIX)

    zip_keys = []
    for page in pages:
        if "Contents" not in page:
            continue
        for obj in page['Contents']:
            if obj['Key'].endswith('.zip'):
                zip_keys.append(obj['Key'])
    
    print(f"Found {len(zip_keys)} zip files.")
    
    if not zip_keys:
        return

    # Use a reasonable number of workers for network I/O
    # Network bound tasks can often handle more concurrency than CPU cores
    num_workers = 2
    # num_workers = min(8, (multiprocessing.cpu_count() or 1) * 1)
    print(f"Starting download with {num_workers} workers...")
    
    with Manager() as manager:
        # Shared counter and lock
        counter = manager.Value('i', 0)
        lock = manager.Lock()
        
        # Create tasks
        tasks = [(key, counter, lock) for key in zip_keys]
        
        with Pool(processes=num_workers) as pool:
            with tqdm(total=TARGET_PDF_COUNT, unit='pdf') as pbar:
                # We use imap_unordered to process tasks.
                # Tracking progress is slightly delayed as we only update
                # after a whole zip is processed, but it's simpler.
                
                last_count = 0
                for _ in pool.imap_unordered(process_zip_shard, tasks):
                    current_count = counter.value
                    diff = current_count - last_count
                    if diff > 0:
                        pbar.update(diff)
                    last_count = current_count
                    
                    if current_count >= TARGET_PDF_COUNT:
                        pool.terminate()
                        break
                        
    print(f"\nDownload completed. Total PDFs: {min(counter.value, TARGET_PDF_COUNT)} (approx)")

if __name__ == "__main__":
    try:
        download_10k_pdfs()
    except Exception as e:
        print(f"An error occurred: {e}")