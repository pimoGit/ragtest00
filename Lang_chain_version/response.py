from langchain_core.documents import Document
from langchain_core.prompts import PromptTemplate

from test_retriever import main as retrieve_documents


# Definisce il formato delle istruzioni da dare al modello nella fase successiva.
# Per ora viene usato solo per preparare il testo e non invia ancora la domanda a un LLM.
PROMPT_TEMPLATE = PromptTemplate.from_template(
    """Rispondi alla domanda usando solo le informazioni nel contesto.
Se il contesto non contiene la risposta, dillo chiaramente.

Contesto:
{context}

Domanda: {question}

Risposta:"""
)


def format_context(documents: list[Document]) -> str:
    """Trasforma i chunk recuperati in un unico contesto leggibile."""
    context_parts = []
    for index, document in enumerate(documents, start=1):
        # Usa i metadati per indicare da quale documento e posizione arriva ogni estratto.
        source = document.metadata.get("source", "fonte non disponibile")
        chunk_index = document.metadata.get("chunk_index", "non disponibile")
        context_parts.append(
            f"[Estratto {index} - {source}, chunk {chunk_index}]\n"
            f"{document.page_content}"
        )
    return "\n\n".join(context_parts)


def main() -> None:
    # Avvia il retriever esistente, che chiede la domanda e restituisce i chunk pertinenti.
    query, documents = retrieve_documents()

    # Inserisce nel prompt il contesto recuperato e la domanda originale dell'utente.
    prompt = PROMPT_TEMPLATE.format(
        context=format_context(documents),
        question=query,
    )
    print("\nPrompt preparato (non inviato a un modello chat):")
    print(prompt)


if __name__ == "__main__":
    main()
