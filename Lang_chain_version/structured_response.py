from pydantic import BaseModel, Field

from response import generate_response


class StructuredResponse(BaseModel):
    """Struttura finale da serializzare in JSON per la risposta RAG."""

    domanda: str
    risposta: str
    contesto_corrispondente: bool = Field(
        description="True se i chunk contengono informazioni sufficienti per rispondere."
    )
    numero_chunk_contesto: int = Field(
        ge=0,
        description="Numero di chunk recuperati e forniti al modello come contesto.",
    )


def main() -> None:
    # Recupera la domanda, i chunk e la risposta strutturata prodotta da response.py.
    query, documents, answer = generate_response()

    # Completa i campi determinabili dal programma e valida il risultato con Pydantic.
    #domda e numero chunk contesto sono determinabili dal programma, mentre risposta e contesto_corrispondente vengono dal modello.
    result = StructuredResponse(
        domanda=query,
        risposta=answer.risposta,
        contesto_corrispondente=answer.contesto_corrispondente,
        numero_chunk_contesto=len(documents),
    )

    # Stampa il JSON finale, mantenendo la struttura definita dal modello Pydantic.
    print(result.model_dump_json(indent=2))


if __name__ == "__main__":
    main()
