# 📊 Multi-Modal RAG System for Financial Document Intelligence

## Excellence Track Submission | Powered by Nvidia Nemotron-12B

This project implements an advanced **Retrieval-Augmented Generation (RAG)** pipeline designed to analyze complex financial documents (like IMF reports). Unlike standard text-only systems, this solution uses a **Multi-Modal** approach to ingest and understand text, structured tables, and images (charts/graphs).

It features an interactive Chat UI that displays not just the answer, but the model's internal reasoning (Chain of Thought) and precise source citations.

### 🚀 Key Features

####  Multi-Modal Ingestion:

+ Text: Extracts standard text using PyMuPDF.

+ Tables: Preserves table structure for financial data analysis.

+ Images (OCR): Uses Tesseract OCR to extract and "read" text from charts, graphs, and scanned figures.

#### Advanced Reasoning Engine:

+ Powered by Nvidia Nemotron-12B (via OpenRouter) for superior logic and synthesis.

+ Capable of resolving discrepancies between text and visual data sources.

#### Transparent User Interface:

+ 🧠 Reasoning Trace: Dropdown shows how the model arrived at the answer.

+ 📎 Smart Citations: Links answers back to specific pages and source types (Text/Table/Image).

+ Optimized Vector Search: Uses FAISS for high-speed semantic retrieval.

### 🛠️ Prerequisites

Before running the code, you must install the Tesseract OCR engine on your machine. The Python library is just a wrapper and will fail without the actual software.

+ Windows: Download Installer (Note the install path, usually C:\Program Files\Tesseract-OCR)

+ Mac: brew install tesseract

+ Linux: sudo apt-get install tesseract-ocr

### 📦 Installation

#### Clone the repository
```
git clone <your-repo-url>
cd <your-repo-name>
```

#### Install Python Dependencies
```
pip install -r requirements.txt
```

#### Configure API Key
Create a file named .env in the root directory and add your OpenRouter API Key:
```
OPENROUTER_API_KEY=sk-or-v1-your-key-goes-here
```

### 🏃‍♂️ How to Run

#### Step 1: Prepare Data

+ Place your target PDF file in the data/raw/ directory.

+ Default configuration looks for a file named qatar_test_doc.pdf. You can change this path in config.py.

#### Step 2: Run the Ingestion Pipeline

This script handles directory setup, PDF parsing (Text+OCR), and Vector Embedding creation.
```
python run_pipeline.py
```

Watch the console output. You should see "Images (OCR): X" indicating successful visual extraction.

#### Step 3: Launch the App

Start the Streamlit interface to interact with your document.
```
streamlit run app.py
```

### 📂 Project Structure
```
├── app.py                 # Main Streamlit Chat Interface
├── config.py              # Configuration (Paths, Models, API Keys)
├── create_embeddings.py   # Generates FAISS vector index
├── document_processor.py  # Core logic for PDF/OCR extraction
├── llm_qa.py              # RAG Logic & Nvidia API Integration
├── process_document.py    # Orchestrator script for ingestion
├── run_pipeline.py        # Helper script to run full setup
├── vector_store.py        # Vector database management (FAISS)
└── requirements.txt       # Python dependencies
```

### 🧪 Example Queries to Try

Once the app is running with the sample Qatar IMF report:

+ Visual Reasoning: "What is the trend in Real GDP growth according to the charts?"

+ Data Extraction: "What is the projected inflation rate for 2025?"

+ Complex Synthesis: "Summarize the discrepancies between the text and the charts regarding GDP."
