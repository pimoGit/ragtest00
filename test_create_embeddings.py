import unittest  # Importa il framework di test incluso nella libreria standard di Python.
from pathlib import Path  # Importa Path per verificare la raccolta dei PDF.
from tempfile import TemporaryDirectory  # Crea cartelle temporanee per i test.
from unittest.mock import Mock, patch  # Simula le pagine PDF senza file PDF reali.

from create_embeddings import collect_input_paths, read_input_text  # Importa le funzioni di lettura.
from text_chunking import split_text_into_chunks  # Importa la funzione da verificare.


class InputDocumentTests(unittest.TestCase):  # Verifica la raccolta e l'estrazione dei documenti.
    def test_folder_without_pdfs_is_rejected(self) -> None:  # Verifica che una cartella vuota non passi inosservata.
        with TemporaryDirectory() as temporary_directory:  # Prepara una cartella senza PDF.
            with self.assertRaisesRegex(ValueError, "non contiene file PDF"):  # Si aspetta un errore esplicito.
                collect_input_paths([Path(temporary_directory)])  # Prova a raccogliere i file mancanti.

    def test_folder_collects_pdf_files_in_sorted_order(self) -> None:  # Verifica la lettura dei PDF nella cartella.
        with TemporaryDirectory() as temporary_directory:  # Prepara una cartella temporanea isolata.
            source_folder = Path(temporary_directory)  # Converte il percorso temporaneo in Path.
            (source_folder / "secondo.pdf").touch()  # Crea il secondo PDF fittizio.
            (source_folder / "primo.pdf").touch()  # Crea il primo PDF fittizio.

            self.assertEqual(  # Controlla che i PDF siano raccolti in ordine alfabetico.
                collect_input_paths([source_folder]),  # Espande il percorso della cartella.
                [source_folder / "primo.pdf", source_folder / "secondo.pdf"],  # Attende entrambi i PDF ordinati.
            )  # Conclude il controllo dell'elenco.

    def test_pdf_pages_are_joined_into_document_text(self) -> None:  # Verifica l'estrazione del testo dalle pagine.
        first_page = Mock()  # Crea una pagina simulata.
        first_page.extract_text.return_value = "Prima pagina."  # Imposta il testo della prima pagina.
        second_page = Mock()  # Crea una seconda pagina simulata.
        second_page.extract_text.return_value = "Seconda pagina."  # Imposta il testo della seconda pagina.
        with patch("create_embeddings.PdfReader") as pdf_reader:  # Evita di richiedere un PDF reale.
            pdf_reader.return_value.pages = [first_page, second_page]  # Fornisce le pagine simulate al lettore.

            self.assertEqual(  # Verifica che il testo delle pagine sia separato da una riga vuota.
                read_input_text(Path("documento.pdf")),  # Esegue l'estrazione dal percorso PDF.
                "Prima pagina.\n\nSeconda pagina.",  # Attende il testo unito nell'ordine delle pagine.
            )  # Conclude il controllo del testo estratto.


class SplitTextIntoChunksTests(unittest.TestCase):  # Raggruppa i test della funzione di chunking.
    def test_short_text_is_returned_as_one_chunk(self) -> None:  # Verifica il caso di testo più piccolo del limite.
        text = "Testo breve."  # Prepara un documento che non richiede suddivisione.

        self.assertEqual(  # Confronta il risultato con un unico chunk che copre tutto il testo.
            split_text_into_chunks(text),  # Esegue la funzione con i parametri predefiniti.
            [(0, len(text), text)],  # Attende inizio, fine esclusiva e contenuto del chunk.
        )  # Conclude il controllo del risultato.

    def test_long_text_splits_at_sentence_boundaries_with_overlap(self) -> None:  # Verifica più chunk e sovrapposizione.
        text = "Alfa beta gamma. " * 12  # Crea testo abbastanza lungo con confini di frase ripetuti.

        chunks = split_text_into_chunks(text, chunk_size=60, overlap=10)  # Usa valori ridotti per il test.

        self.assertGreater(len(chunks), 1)  # Controlla che il testo sia stato diviso.
        self.assertTrue(chunks[0][2].endswith("."))  # Verifica che il primo chunk termini a fine frase.
        for start, end, chunk in chunks:  # Controlla i contenuti e gli intervalli di ciascun chunk.
            self.assertEqual(text[start:end], chunk)  # Verifica che gli indici puntino al testo corretto.
            self.assertLessEqual(len(chunk), 60)  # Verifica che il chunk non superi il limite impostato.
        self.assertLess(chunks[1][0], chunks[0][1])  # Verifica che due chunk consecutivi si sovrappongano.

    def test_invalid_chunk_parameters_are_rejected(self) -> None:  # Verifica la validazione dei parametri.
        with self.assertRaises(ValueError):  # Si aspetta un errore per una sovrapposizione troppo ampia.
            split_text_into_chunks("testo", chunk_size=10, overlap=10)  # Passa una configurazione non valida.


if __name__ == "__main__":  # Rileva l'esecuzione diretta di questo file.
    unittest.main()  # Avvia i test quando il file viene eseguito come programma.
