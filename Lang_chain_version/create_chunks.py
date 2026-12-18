from pathlib import Path

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader

SOURCES_DIRECTORY = Path(__file__).resolve().parent.parent / "sources"


def load_and_split_pdfs() -> tuple[list[Path], list[Document]]:
    # Verifica che la cartella condivisa delle sorgenti esista prima di cercare i PDF.
    if not SOURCES_DIRECTORY.is_dir():
        raise FileNotFoundError(f"Cartella dei PDF non trovata: {SOURCES_DIRECTORY}")

    # Raccoglie in ordine alfabetico i PDF presenti direttamente nella cartella sorgente.
    pdf_paths = sorted(SOURCES_DIRECTORY.glob("*.pdf"))
    if not pdf_paths:
        raise FileNotFoundError(f"Nessun PDF trovato in: {SOURCES_DIRECTORY}")

    # Estrae il testo di ogni pagina e lo salva in Document con fonte e numero di pagina.
    documents = []
    #per ogni pdf nella cartella sorgente, crea un oggetto Document per ogni pagina del PDF. Uno per ogni iterazione del for
    for pdf_path in pdf_paths:
        reader = PdfReader(str(pdf_path))
        loaded_documents = [
            Document(
                page_content=page.extract_text() or "",
                metadata={"source": str(pdf_path.resolve()), "page": page_number},
            )
            # Associa a ogni pagina un indice da conservare nei metadati del Document.
            for page_number, page in enumerate(reader.pages)
        ]
        if not any(document.page_content.strip() for document in loaded_documents):
            raise ValueError(f"Nessun testo estraibile dal PDF: {pdf_path}")
        
        # alla fine di ogni giro del for, estende la lista dei documents con i documenti caricati dal PDF corrente
        documents.extend(loaded_documents)

    # Configura chunk di 700 caratteri con 100 caratteri sovrapposti e posizione iniziale.
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=700,
        chunk_overlap=100,
        add_start_index=True,
    )
    # Divide i documenti mantenendo nei chunk i metadati della pagina di origine.
    chunks = splitter.split_documents(documents)

    return pdf_paths, chunks


def main() -> None:
    # Carica i PDF e crea i chunk per mostrarli a schermo.
    pdf_paths, chunks = load_and_split_pdfs()

    # Mostra quanti PDF e chunk sono stati elaborati senza salvarli in un database.
    print(f"PDF letti: {len(pdf_paths)}")
    print(f"Chunk creati: {len(chunks)}")
    # Stampa ogni chunk con il PDF, la pagina e la posizione da cui proviene.
    for index, chunk in enumerate(chunks, start=1):
        source = Path(chunk.metadata["source"]).name
        page = chunk.metadata.get("page", 0) + 1
        start_index = chunk.metadata.get("start_index", 0)
        print(f"\nChunk {index} - {source}, pagina {page}, carattere {start_index}")
        #print(chunk.page_content)
        print("-" * 30)


if __name__ == "__main__":
    main()
