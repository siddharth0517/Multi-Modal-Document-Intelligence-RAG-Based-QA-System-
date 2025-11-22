import os
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, 'data')

RAW_DATA_DIR = os.path.join(DATA_DIR, 'raw')
PROCESSED_DATA_DIR = os.path.join(DATA_DIR, 'processed')
VECTOR_STORE_DIR = os.path.join(DATA_DIR, 'vector_store')
IMAGES_DIR = os.path.join(DATA_DIR, 'images')

# Files
PDF_PATH = os.path.join(RAW_DATA_DIR, 'qatar_test_doc.pdf')
CHUNKS_PATH = os.path.join(PROCESSED_DATA_DIR, 'extracted_chunks.json')
VECTOR_STORE_PATH = os.path.join(VECTOR_STORE_DIR, 'faiss_index')

# Models
EMBEDDING_MODEL = 'sentence-transformers/all-MiniLM-L6-v2'
# Using Nvidia Nemotron via OpenRouter
LLM_MODEL = "nvidia/nemotron-nano-12b-v2-vl:free"
OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY")

def create_directories():
    directories = [
        DATA_DIR,
        RAW_DATA_DIR,
        PROCESSED_DATA_DIR,
        VECTOR_STORE_DIR,
        IMAGES_DIR
    ]
    for directory in directories:
        os.makedirs(directory, exist_ok=True)
    print("✓ All directories checked/created")

if __name__ == "__main__":
    create_directories()
    if not OPENROUTER_API_KEY:
        print("⚠️  WARNING: OPENROUTER_API_KEY not found in .env file!")