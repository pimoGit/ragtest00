import os
from pathlib import Path

from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI
#continuità con file test_retriever.py per il recupero dei documenti pertinenti alla domanda dell'utente.
from test_retriever import main as retrieve_documents


# Configurazione del progetto e del modello Gemini usato per generare la risposta finale.
PROJECT_DIRECTORY = Path(__file__).resolve().parent.parent
CHAT_MODEL_NAME = "gemini-3.5-flash-lite"

# Separa le istruzioni permanenti (system) dal messaggio dell'utente (human).
#il contesto potrebbe anche stare nel ruolo system, ma potrebbe prendere info del contesto come istruzioni del sistema.
CHAT_PROMPT_TEMPLATE = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "Rispondi alla domanda usando solo le informazioni presenti nel contesto. "
            "Se il contesto non contiene la risposta, dillo chiaramente.",
        ),
        (
            "human",
            "Contesto:\n{context}\n\nDomanda:\n{question}",
        ),
    ]
)


def format_context(documents: list[Document]) -> str:
    """Trasforma i chunk recuperati in un unico contesto leggibile."""
    context_parts = []
    for index, document in enumerate(documents, start=1):
        # Usa i metadati per indicare da quale documento e posizione arriva ogni estratto.
        source = document.metadata.get("source", "fonte non disponibile")
        start_index = document.metadata.get("start_index", "non disponibile")
        context_parts.append(
            f"[Estratto {index} - {source}, posizione carattere {start_index}]\n"
            f"{document.page_content}"
        )
    return "\n\n".join(context_parts)


def main() -> None:
    # Avvia il retriever esistente, che chiede la domanda e restituisce i chunk pertinenti.
    query, documents = retrieve_documents()

    # Compone i messaggi con i ruoli distinti: istruzioni system e richiesta human.
    messages = CHAT_PROMPT_TEMPLATE.invoke(
        {
            "context": format_context(documents),
            "question": query,
        }
    )
    print("\nInvio della risposta al modello Gemini...")

    # Carica la stessa chiave Gemini già usata dall'embedding e dal retriever.
    load_dotenv(PROJECT_DIRECTORY / ".env")
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY non impostata nel file .env o nell'ambiente.")

    # Crea il modello chat e invia la sequenza di messaggi con i rispettivi ruoli.
    chat_model = ChatGoogleGenerativeAI(
        model=CHAT_MODEL_NAME,
        google_api_key=api_key,
    )
    response = chat_model.invoke(messages)

    # Stampa la risposta generata dal modello.
    print("\nRisposta:")
    print(response.content)


if __name__ == "__main__":
    main()
