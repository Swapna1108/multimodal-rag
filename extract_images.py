import fitz
import os
import hashlib

pdf_path = "data/BCS601-module-4-pdf.pdf"
doc = fitz.open(pdf_path)

os.makedirs("data/extracted_images", exist_ok=True)

image_count = 0
seen_hashes = set()  # keeps track of images we've already saved

for page_num in range(len(doc)):
    page = doc[page_num]
    images = page.get_images(full=True)
    
    for img_index, img in enumerate(images):
        xref = img[0]
        base_image = doc.extract_image(xref)
        image_bytes = base_image["image"]
        image_ext = base_image["ext"]
        
        # Create a unique fingerprint of this image
        img_hash = hashlib.md5(image_bytes).hexdigest()
        
        if img_hash in seen_hashes:
            continue  # skip duplicate (likely watermark/logo)
        
        seen_hashes.add(img_hash)
        
        image_count += 1
        image_filename = f"data/extracted_images/page{page_num+1}_img{img_index+1}.{image_ext}"
        
        with open(image_filename, "wb") as f:
            f.write(image_bytes)
        
        print(f"Saved: {image_filename}")

print(f"\nTotal unique images extracted: {image_count}")