import fitz  # this is PyMuPDF, used for reading PDFs

# Open the PDF
pdf_path = "data/BCS601-module-4-pdf.pdf"
doc = fitz.open(pdf_path)

# Loop through each page and print the text
for page_num in range(len(doc)):
    page = doc[page_num]
    text = page.get_text()
    print(f"--- Page {page_num + 1} ---")
    print(text)
    print()