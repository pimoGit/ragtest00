# Importa gli strumenti per gestire gli argomenti da riga di comando.
import argparse
# Importa Path per lavorare con i percorsi dei file.
import hashlib  # Serve a creare ID stabili a partire dal file e dall'indice del chunk.
from pathlib import Path

# Per lettura folder/pdf: importa il lettore che estrae il testo dai PDF.
from pypdf import PdfReader
# Per lettura folder/pdf: importa l'errore specifico dei PDF non leggibili.
from pypdf.errors import PdfReadError

from text_chunking import split_text_into_chunks

# Imposta il modello di embedding scelto per il progetto.
MODEL_NAME = "gemini-embedding-001"
# Definisce il separatore di 30 trattini tra i risultati.
SEPARATOR = "-" * 30


# Per lettura folder/pdf: raccoglie i PDF contenuti nelle cartelle passate allo script.
def collect_input_paths(input_paths: list[Path]) -> list[Path]:
    # Prepara l'elenco dei file da elaborare, mantenendo l'ordine dei file nella cartella.
    collected_paths: list[Path] = []
    # Esamina ogni percorso ricevuto dalla riga di comando.
    for input_path in input_paths:
        # Se il percorso è una cartella, cerca i PDF direttamente al suo interno.
        if input_path.is_dir():
            # Ordina i PDF per rendere ripetibile l'ordine di elaborazione.
            pdf_paths = sorted(input_path.glob("*.pdf"))
            # Segnala esplicitamente le cartelle senza PDF.
            if not pdf_paths:
                raise ValueError(f"la cartella non contiene file PDF: {input_path}")
            # Aggiunge tutti i PDF trovati all'elenco di elaborazione.
            collected_paths.extend(pdf_paths)
        # Se è un file, conserva il comportamento di input singolo già supportato.
        else:
            # Aggiunge il file all'elenco di elaborazione.
            collected_paths.append(input_path)
    # Restituisce i file espliciti e i PDF trovati nelle cartelle.
    return collected_paths


# Per lettura folder/pdf: estrae il testo delle pagine PDF o legge un file UTF-8.
def read_input_text(input_path: Path) -> str:
    # Riconosce i PDF senza distinguere maiuscole e minuscole nell'estensione.
    if input_path.suffix.lower() == ".pdf":
        # Apre il documento PDF usando pypdf.
        reader = PdfReader(input_path)
        # Estrae il testo di ogni pagina, ignorando pagine senza testo.
        return "\n\n".join(page.extract_text() or "" for page in reader.pages)
    # Mantiene la lettura UTF-8 per i file testuali già supportati.
    return input_path.read_text(encoding="utf-8")


# Definisce il punto di ingresso principale dello script.
def main() -> None:
    # Crea il parser che legge e descrive gli argomenti del comando.
    parser = argparse.ArgumentParser(
        # Spiega brevemente lo scopo dello script nella guida CLI.
        # --- INIZIO MODIFICA: aggiorna la descrizione per indicare il chunking ---
        description="Crea e salva embedding per i chunk dei file di testo o PDF indicati."
        # --- FINE MODIFICA: descrizione aggiornata ---
    # Conclude la configurazione iniziale del parser.
    )
    # Aggiunge l'argomento obbligatorio per i file da elaborare.
    parser.add_argument(
        # Assegna all'argomento il nome interno "inputs".
        "inputs",
        # Richiede almeno un percorso e accetta più file.
        nargs="+",
        # Converte ogni percorso fornito in un oggetto Path.
        type=Path,
        # Mostra FILE_OR_FOLDER come nome dell'argomento nella guida.
        metavar="FILE_OR_FOLDER",
        # Descrive i file di testo e le cartelle contenenti PDF accettati.
        help="percorso di un file di testo/PDF o di una cartella con PDF",
    # Conclude la definizione dell'argomento dei file.
    )
    # Legge dalla riga di comando i percorsi dei file o delle cartelle.
    requested_paths = parser.parse_args().inputs
    # Converte le cartelle in elenchi di PDF e comunica eventuali cartelle senza PDF.
    try:
        input_paths = collect_input_paths(requested_paths)
    except ValueError as error:
        parser.error(str(error))

    # Prepara una lista per associare ogni percorso al testo letto.
    input_texts: list[tuple[Path, str]] = []
    # Elabora i percorsi specificati dall'utente.
    for input_path in input_paths:
        # Rifiuta percorsi che non corrispondono a file regolari.
        if not input_path.is_file():
            # Mostra l'errore nel formato standard di argparse.
            parser.error(f"il percorso non è un file: {input_path}")
        # Gestisce separatamente la lettura del testo o l'estrazione dal PDF.
        try:
            # Legge i file testuali o estrae il testo dal PDF.
            text = read_input_text(input_path)
        # Intercetta errori di lettura, codifica o struttura del PDF.
        except (OSError, UnicodeError, PdfReadError) as error:
            # Comunica quale file non è stato possibile leggere e perché.
            parser.error(f"impossibile leggere {input_path}: {error}")
        # Controlla che il documento contenga testo estraibile.
        if not text.strip():
            # Interrompe l'esecuzione se il file è vuoto o il PDF è una scansione.
            parser.error(f"nessun testo estraibile dal file: {input_path}")
        # Conserva il percorso insieme al testo letto.
        input_texts.append((input_path, text))

    # Carica il modulo GenAI solo quando lo script deve generare embedding.
    from google.genai import types
    # Carica il client configurato per accedere a Gemini.
    from config import get_genai_client
    # Carica la configurazione per salvare i vettori nella collection persistente.
    from chroma_config import get_chroma_collection

    # Crea il client Gemini usando la configurazione del progetto.
    client = get_genai_client()
    # Apre la collection persistente senza usare una funzione di embedding di Chroma.
    collection = get_chroma_collection()
    # --- INIZIO PARTE NUOVA: genera e salva un embedding per ogni chunk ---
    for input_path, text in input_texts:  # Elabora ogni file che l'utente ha passato allo script.
        source = str(input_path.resolve())  # Usa il percorso assoluto come riferimento stabile al file.
        chunks = split_text_into_chunks(text)  # Suddivide il contenuto usando i limiti impostati sopra.
        chunk_ids: list[str] = []  # Raccoglie gli ID stabili da assegnare ai chunk.
        embeddings: list[list[float]] = []  # Raccoglie i vettori restituiti da Gemini.
        documents: list[str] = []  # Raccoglie i testi originali da salvare con i vettori.
        metadatas: list[dict[str, str | int]] = []  # Raccoglie la fonte e la posizione di ciascun chunk.

        for chunk_index, (start, end, chunk) in enumerate(chunks):  # Elabora ogni chunk con il suo indice.
            response = client.models.embed_content(  # Richiede a Gemini l'embedding del chunk corrente.
                model=MODEL_NAME,  # Seleziona il modello di embedding configurato per il progetto.
                contents=chunk,  # Invia al modello solo il testo di questo chunk.
                config=types.EmbedContentConfig(  # Imposta il tipo di embedding da generare.
                    task_type="RETRIEVAL_DOCUMENT",  # Ottimizza il vettore per il recupero di documenti.
                    output_dimensionality=768,  # Richiede vettori compatibili con la collection.
                ),  # Conclude la configurazione della richiesta.
            )  # Conclude la chiamata al servizio Gemini.
            if not response.embeddings or not response.embeddings[0].values:  # Verifica che il vettore esista.
                raise RuntimeError(  # Segnala il problema invece di salvare un record incompleto.
                    f"il modello non ha restituito un embedding per "  # Introduce il contesto dell'errore.
                    f"{input_path}, chunk {chunk_index}"  # Identifica il file e il chunk interessati.
                )  # Conclude la costruzione dell'errore.

            chunk_id = hashlib.sha256(  # Crea un ID stabile per questo file e questa posizione.
                f"{source}:{chunk_index}".encode("utf-8")  # Converte il riferimento in byte per l'hash.
            ).hexdigest()  # Ottiene una stringa utilizzabile come ID in Chroma.
            chunk_ids.append(chunk_id)  # Aggiunge l'ID alla lista destinata a Chroma.
            embeddings.append(list(response.embeddings[0].values))  # Conserva il vettore numerico.
            documents.append(chunk)  # Conserva il testo associato al vettore.
            metadatas.append(  # Aggiunge i dati necessari per ritrovare il pezzo nel file.
                {  # Inizia i metadati associati a questo chunk.
                    "source": source,  # Salva il percorso del documento originale.
                    "chunk_index": chunk_index,  # Salva la posizione progressiva del chunk.
                    "char_start": start,  # Salva l'indice del primo carattere nel documento.
                    "char_end": end,  # Salva l'indice esclusivo dopo l'ultimo carattere.
                }  # Conclude i metadati di questo chunk.
            )  # Conclude l'aggiunta dei metadati alla lista.

            print(f"File: {input_path} - chunk {chunk_index + 1}/{len(chunks)}")  # Mostra l'avanzamento.
            print(f"Testo:\n{chunk}")  # Mostra il contenuto effettivamente trasformato.
            print(f"Dimensione embedding: {len(response.embeddings[0].values)}")  # Mostra la dimensione.
            print(SEPARATOR)  # Separa l'output del chunk dal successivo.

        collection.delete(where={"source": source})  # Rimuove eventuali chunk precedenti dello stesso file.
        collection.upsert(  # Inserisce i chunk nuovi o aggiorna quelli con lo stesso ID.
            ids=chunk_ids,  # Associa ogni vettore al suo ID stabile.
            embeddings=embeddings,  # Salva tutti gli embedding generati per il file.
            documents=documents,  # Salva i testi originali dei chunk.
            metadatas=metadatas,  # Salva fonte e posizione di ogni chunk.
        )  # Conclude l'operazione di persistenza in Chroma.
        print(f"Salvati {len(chunks)} chunk nella collection document_chunks")  # Conferma il numero salvato.
    # --- FINE PARTE NUOVA: genera e salva un embedding per ogni chunk ---


# Esegue main solo quando questo file viene avviato direttamente.
if __name__ == "__main__":
    # Avvia la lettura dei file e la generazione degli embedding.
    main()
