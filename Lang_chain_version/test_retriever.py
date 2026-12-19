import os
from pathlib import Path

import chromadb
from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_google_genai import GoogleGenerativeAIEmbeddings

# Configurazione del database manuale e dei parametri di retrieval.
PROJECT_DIRECTORY = Path(__file__).resolve().parent.parent
CHROMA_DIRECTORY = PROJECT_DIRECTORY / "chroma_db"
COLLECTION_NAME = "document_chunks"
MODEL_NAME = "gemini-embedding-001"
OUTPUT_DIMENSIONALITY = 768
NUMBER_OF_RESULTS = 3

# -- prosssimo step---
# from langchain_core.documents import Document
# from langchain_core.prompts import PromptTemplate
#
# # Modello di prompt da comporre con la domanda e i chunk recuperati.
# PROMPT_TEMPLATE = PromptTemplate.from_template(
#     """Rispondi alla domanda usando solo le informazioni nel contesto.
# Se il contesto non contiene la risposta, dillo chiaramente.
#
# Contesto:
# {context}
#
# Domanda: {question}
#
# Risposta:"""
# )
#
#
# def format_context(documents: list[Document]) -> str:
#     """Aggiunge fonte e indice a ogni chunk per riconoscerlo nel contesto."""
#     context_parts = []
#     for index, document in enumerate(documents, start=1):
#         source = document.metadata.get("source", "fonte non disponibile")
#         chunk_index = document.metadata.get("chunk_index", "non disponibile")
#         context_parts.append(
#             f"[Estratto {index} - {source}, chunk {chunk_index}]\n"
#             f"{document.page_content}"
#         )
#     return "\n\n".join(context_parts)
# --fine  prosssimo step---


def main() -> None:
    # Carica la chiave Gemini e verifica che il database manuale esista e contenga dati.
    load_dotenv(PROJECT_DIRECTORY / ".env")
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY non impostata nel file .env o nell'ambiente.")
    if not CHROMA_DIRECTORY.is_dir():
        raise FileNotFoundError(f"Database Chroma manuale non trovato: {CHROMA_DIRECTORY}")

    client = chromadb.PersistentClient(path=str(CHROMA_DIRECTORY))
    collection = client.get_collection(name=COLLECTION_NAME)
    collection_size = collection.count()
    if collection_size == 0:
        raise RuntimeError(f"La collection Chroma '{COLLECTION_NAME}' è vuota.")

    # Collega LangChain alla collection esistente, usando Gemini solo per l'embedding query.
    embeddings = GoogleGenerativeAIEmbeddings(
        model=MODEL_NAME,
        google_api_key=api_key,
        task_type="RETRIEVAL_QUERY",
        output_dimensionality=OUTPUT_DIMENSIONALITY,
    )
    vector_store = Chroma(
        client=client,
        collection_name=COLLECTION_NAME,
        embedding_function=embeddings,
    )
    retriever = vector_store.as_retriever(
        search_kwargs={"k": min(NUMBER_OF_RESULTS, collection_size)}
    )

    # Esegue la ricerca e mostra i chunk recuperati con i relativi metadati.
    query = input("Inserisci una domanda per cercare nei documenti: ").strip()
    if not query:
        raise ValueError("La domanda non può essere vuota.")

    documents = retriever.invoke(query)
    if not documents:
        raise RuntimeError("Il retriever non ha restituito documenti.")

    print(f"\nChunk restituiti: {len(documents)}")
    for index, document in enumerate(documents, start=1):
        print(f"\nChunk {index}")
        print(f"Metadati: {document.metadata}")
        print(document.page_content)
        print("-" * 30)

    # -- prosssimo step---
    #     # Prepara il prompt per il passo successivo, senza inviarlo a un modello chat.
    #     prompt = PROMPT_TEMPLATE.format(
    #         context=format_context(documents),
    #         question=query,
    #     )
    #     print("\nPrompt preparato (non inviato a un modello chat):")
    #     print(prompt)
    # --fine  prosssimo step---


if __name__ == "__main__":
    # Avvia la prova interattiva del retriever.
    main()
