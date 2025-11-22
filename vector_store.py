from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
import pickle
import os

class VectorStore:
    def __init__(self, model_name='sentence-transformers/all-MiniLM-L6-v2'):
        self.embeddings = HuggingFaceEmbeddings(
            model_name=model_name,
            model_kwargs={'device': 'cpu'}, # Change to 'cuda' if you have a GPU
            encode_kwargs={'normalize_embeddings': True}
        )
        self.vectorstore = None
        self.chunks = []
        
    def create_embeddings(self, chunks):
        self.chunks = chunks
        documents = []
        for i, chunk in enumerate(chunks):
            doc = Document(
                page_content=chunk['content'],
                metadata={
                    'page': chunk['page'],
                    'type': chunk['type'],
                    'source': chunk['source'],
                    'id': i
                }
            )
            documents.append(doc)
        
        self.vectorstore = FAISS.from_documents(documents, self.embeddings)
        
    def search(self, query, k=5):
        if not self.vectorstore: return []
        results = self.vectorstore.similarity_search_with_score(query, k=k)
        return [{
            'chunk': {
                'content': doc.page_content,
                'source': doc.metadata['source'],
                'type': doc.metadata['type']
            },
            'score': float(score)
        } for doc, score in results]
    
    def save(self, filepath):
        self.vectorstore.save_local(filepath)
        with open(f"{filepath}_chunks.pkl", 'wb') as f:
            pickle.dump(self.chunks, f)
    
    def load(self, filepath):
        self.vectorstore = FAISS.load_local(
            filepath, 
            self.embeddings, 
            allow_dangerous_deserialization=True
        )
        with open(f"{filepath}_chunks.pkl", 'rb') as f:
            self.chunks = pickle.load(f)