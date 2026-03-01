import cv2
import numpy as np
from PIL import Image
from augraphy import *

# Define the pipeline
pipeline = AugraphyPipeline(
    ink_phase=[
        InkBleed(p=0.4),
        BleedThrough(p=0.4),
        InkShifter(p=0.3),
        Letterpress(p=0.3),
    ],
    paper_phase=[
        PaperFactory(p=0.5),
        ColorPaper(p=0.3),
        WaterMark(p=0.3),
    ],
    post_phase=[
        DirtyDrum(p=0.4),
        LightingGradient(p=0.5),
        SubtleNoise(p=0.5),
        Jpeg(p=0.5),
        Brightness(p=0.4),
        LowInkPeriodicLines(p=0.3),
        LowInkRandomLines(p=0.3),
        Folding(p=0.3),
        PageBorder(p=0.4),
        ShadowCast(p=0.4),
        Faxify(p=0.3),
        Scribbles(p=0.2),
        Moire(p=0.3),
    ]
)

# Load image and get original DPI
img_path = "/home/ramachandra/Downloads/TCS_Docs/denoising-shabby-pages/test/test_cleaned/0004-State-2021_How-to-Password-Protect-PDF-Documents.pdf-2.png"
pil_img = Image.open(img_path)
original_dpi = pil_img.info.get('dpi', (300, 300))

# Convert to CV2 format and ensure uint8 to prevent numpy float errors
cv2_img = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR).astype(np.uint8)

# Run pipeline
data = pipeline(cv2_img)

# Handle output whether it returns dict or raw array
noisy_img = data["output"] if isinstance(data, dict) else data
noisy_img = noisy_img.astype(np.uint8)

# Convert back to PIL to preserve original DPI and resolution
out_pil = Image.fromarray(cv2.cvtColor(noisy_img, cv2.COLOR_BGR2RGB))
out_pil.save("noisy_doc.jpg", dpi=original_dpi, quality=85, subsampling=0)