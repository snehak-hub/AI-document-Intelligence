from pathlib import Path

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter


def process_pdf(pdf_path:str):
    # 1:load pdf 
    loader=PyPDFLoader(pdf_path)
    documents=loader.load()


    if not documents:
        raise ValueError("No  text could be extracted from this pdf.")

    # 2:split tect into chunks
    text_splitter=RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50
    )

    chunks=text_splitter.split_documents(documents)

    if not chunks:
        raise ValueError("No text chunks were created.")

    
    # 3:Return extracted chunks 

    return chunks

