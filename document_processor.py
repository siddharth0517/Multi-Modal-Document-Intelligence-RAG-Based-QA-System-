import fitz  
from PIL import Image
import pytesseract
import io
import os
import config

pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"

class DocumentProcessor:
    def __init__(self, pdf_path):
        self.pdf_path = pdf_path
        try:
            self.doc = fitz.open(pdf_path)
        except Exception as e:
            print(f"Error opening PDF: {e}")
            self.doc = None
        
    def extract_text_chunks(self):
        if not self.doc: return []
        chunks = []
        for page_num in range(len(self.doc)):
            page = self.doc[page_num]
            text = page.get_text()
            if text.strip():
                chunks.append({
                    'type': 'text',
                    'content': text,
                    'page': page_num + 1,
                    'source': f'Page {page_num + 1}'
                })
        return chunks
    
    def extract_tables(self):
        # Simple table extraction based on text blocks
        if not self.doc: return []
        tables = []
        for page_num in range(len(self.doc)):
            page = self.doc[page_num]
            blocks = page.get_text("dict")["blocks"]
            for block in blocks:
                if "lines" in block and len(block["lines"]) > 2:
                    # Heuristic: Blocks with many lines often contain tables or lists
                    table_text = ""
                    for line in block["lines"]:
                        for span in line["spans"]:
                            table_text += span["text"] + " | "
                        table_text += "\n"
                    if table_text.strip():
                        tables.append({
                            'type': 'table',
                            'content': table_text,
                            'page': page_num + 1,
                            'source': f'Table Page {page_num + 1}'
                        })
        return tables
    
    def extract_images_with_ocr(self, output_folder=config.IMAGES_DIR):
        if not self.doc: return []
        images_data = []
        
        for page_num in range(len(self.doc)):
            page = self.doc[page_num]
            image_list = page.get_images()
            
            for img_index, img in enumerate(image_list):
                try:
                    xref = img[0]
                    base_image = self.doc.extract_image(xref)
                    image_bytes = base_image["image"]
                    
                    # Save Image
                    image_filename = os.path.join(output_folder, f"p{page_num+1}_img{img_index}.png")
                    with open(image_filename, "wb") as f:
                        f.write(image_bytes)
                    
                    # OCR
                    img_pil = Image.open(io.BytesIO(image_bytes))
                    ocr_text = pytesseract.image_to_string(img_pil)
                    
                    if ocr_text.strip():
                        images_data.append({
                            'type': 'image',
                            'content': f"[Image Content from Page {page_num+1}]: {ocr_text}",
                            'page': page_num + 1,
                            'image_path': image_filename,
                            'source': f'Image Page {page_num + 1}'
                        })
                except Exception as e:
                    print(f"OCR Warning on page {page_num+1}: {e}")
                    # Continue even if one image fails
                    continue 
        return images_data
    
    def process_document(self):
        if not self.doc: return []
        print(f"Processing: {self.pdf_path}")
        
        chunks = []
        chunks.extend(self.extract_text_chunks())
        chunks.extend(self.extract_tables())
        chunks.extend(self.extract_images_with_ocr())
        
        print(f"Total chunks extracted: {len(chunks)}")
        return chunks
    
    def close(self):
        if self.doc: self.doc.close()

if __name__ == "__main__":
    # Test run
    config.create_directories()
    proc = DocumentProcessor(config.PDF_PATH)
    data = proc.process_document()
    proc.close()