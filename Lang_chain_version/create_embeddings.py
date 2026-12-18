# TODO: cambiare modello per crediti (huggingface?)
# prima riprovare in altro giorno
# oppure meno testo in pdf, giusto per test e finire pipeline
# step5 -> "retiever" .... (fino a fine risposta modello)

#crea gli embeddings dei chunk creati da create_chunks.py 
# e li salva in un database persistente Chroma per il retrieval

import hashlib
import os
from pathlib import Path

from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_google_genai import GoogleGenerativeAIEmbeddings

from create_chunks import load_and_split_pdfs

PROJECT_DIRECTORY = Path(__file__).resolve().parent.parent
CHROMA_DIRECTORY = Path(__file__).resolve().parent / "chroma_db"
COLLECTION_NAME = "document_chunks"
MODEL_NAME = "gemini-embedding-001"


def main() -> None:
    # Carica la chiave dal file .env nella root del progetto e segnala se manca.
    load_dotenv(PROJECT_DIRECTORY / ".env")
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY non impostata nel file .env o nell'ambiente.")

    # Riutilizza i chunk prodotti dal passo precedente, mantenendo i metadati di origine.
    _, chunks = load_and_split_pdfs()

    # Configura lo stesso modello Gemini, il task di retrieval e la dimensione della versione principale.
    embeddings = GoogleGenerativeAIEmbeddings(
        model=MODEL_NAME,
        google_api_key=api_key,
        task_type="RETRIEVAL_DOCUMENT",
        output_dimensionality=768,
    )

    # Apre una collection LangChain-Chroma persistente, separata dal database della versione principale.
    vector_store = Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=embeddings,
        persist_directory=str(CHROMA_DIRECTORY),
    )

    # Crea ID stabili per evitare duplicati quando si reindicizzano chunk invariati.
    # forma list comprehension (più compatta di un for tradizionale) per generare un ID unico per ogni chunk basato su metadati e contenuto
    chunk_ids = [
        hashlib.sha256(
            (
                f"{chunk.metadata['source']}:{chunk.metadata.get('page', 0)}:"
                f"{chunk.metadata.get('start_index', 0)}:{chunk.page_content}"
            ).encode("utf-8")
        ).hexdigest()
        #per la list comprehension,la definizione del ciclo sta alla fine e permette di saltare l'append alla lista
        for chunk in chunks
    ]

    # Genera gli embedding tramite LangChain e salva i chunk insieme ai metadati in Chroma.
    vector_store.add_documents(documents=chunks, ids=chunk_ids)
    print(f"Salvati {len(chunks)} chunk in {CHROMA_DIRECTORY}")


if __name__ == "__main__":
    main()
