import os
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_ollama import OllamaEmbeddings


PDF_DIR = "data/pdfs"
DB_DIR = "chroma_db"

def load_pdfs(pdf_dir: str):
    docs = []
    for fn in os.listdir(pdf_dir):
        if fn.lower().endswith(".pdf"):
            path = os.path.join(pdf_dir, fn)
            loader = PyPDFLoader(path)
            docs.extend(loader.load())  # chaque page = 1 document
    return docs

def main():
    docs = load_pdfs(PDF_DIR)
    if not docs:
        raise SystemExit("Aucun PDF trouvé dans data/pdfs")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=150
    )
    chunks = splitter.split_documents(docs)

    embeddings = OllamaEmbeddings(model="nomic-embed-text")

    vectordb = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=DB_DIR
    )
    vectordb.persist()
    print(f"✅ Index créé: {len(chunks)} chunks dans {DB_DIR}")

if __name__ == "__main__":
    main()
