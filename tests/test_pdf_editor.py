"""Pruebas unitarias para la lógica de edición de PDF (sin requerir Ollama)."""

from __future__ import annotations

import os
import tempfile
import unittest

import fitz  # PyMuPDF

from pdf_editor import (
    Replacement,
    apply_replacements,
    build_page_chunks,
    count_all_occurrences,
    count_occurrences,
    extract_pdf_pages,
    extract_pdf_text,
    get_page_count,
    render_page_png,
)


def _create_sample_pdf(path: str) -> None:
    doc = fitz.open()
    page = doc.new_page()
    page.insert_text((72, 100), "Contrato de Juan Perez - Año 2025", fontsize=12)
    page.insert_text((72, 130), "Cliente: Juan Perez", fontsize=12)
    doc.save(path)
    doc.close()


class TestPdfEditor(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp_dir = tempfile.TemporaryDirectory()
        self.input_pdf = os.path.join(self.tmp_dir.name, "sample.pdf")
        self.output_pdf = os.path.join(self.tmp_dir.name, "output.pdf")
        _create_sample_pdf(self.input_pdf)

    def tearDown(self) -> None:
        self.tmp_dir.cleanup()

    def test_page_count_and_extract_text(self) -> None:
        self.assertEqual(get_page_count(self.input_pdf), 1)
        text = extract_pdf_text(self.input_pdf)
        self.assertIn("Juan Perez", text)
        self.assertIn("2025", text)

    def test_count_occurrences(self) -> None:
        self.assertEqual(count_occurrences(self.input_pdf, "Juan Perez"), 2)
        self.assertEqual(count_occurrences(self.input_pdf, "2025"), 1)
        self.assertEqual(count_occurrences(self.input_pdf, "NoExiste"), 0)

    def test_count_all_occurrences(self) -> None:
        counts = count_all_occurrences(
            self.input_pdf, ["Juan Perez", "2025", "", "NoExiste"]
        )
        self.assertEqual(counts, [2, 1, 0, 0])

    def test_render_page_png(self) -> None:
        png = render_page_png(self.input_pdf, 0, zoom=1.0)
        self.assertTrue(png.startswith(b"\x89PNG"))

    def test_apply_replacements(self) -> None:
        reps = [
            Replacement(buscar="Juan Perez", reemplazar="Maria Lopez", enabled=True),
            Replacement(buscar="2025", reemplazar="2026", enabled=True),
            Replacement(buscar="Contrato", reemplazar="IGNORAR", enabled=False),
        ]
        saved_path, total = apply_replacements(self.input_pdf, reps, self.output_pdf)
        self.assertEqual(saved_path, self.output_pdf)
        self.assertEqual(total, 3)

        new_text = extract_pdf_text(self.output_pdf)
        self.assertIn("Maria Lopez", new_text)
        self.assertIn("2026", new_text)
        self.assertIn("Contrato", new_text)
        self.assertNotIn("Juan Perez", new_text)
        self.assertNotIn("IGNORAR", new_text)

    def test_apply_overlapping_replacements_prefers_longer_match(self) -> None:
        reps = [
            Replacement(buscar="Juan", reemplazar="Carlos", enabled=True),
            Replacement(buscar="Juan Perez", reemplazar="Maria Lopez", enabled=True),
        ]
        _, total = apply_replacements(self.input_pdf, reps, self.output_pdf)
        self.assertEqual(total, 2)

        new_text = extract_pdf_text(self.output_pdf)
        self.assertIn("Maria Lopez", new_text)
        self.assertNotIn("Carlos", new_text)
        self.assertNotIn("Juan Perez", new_text)

    def test_extract_pdf_pages_and_build_chunks(self) -> None:
        pages = extract_pdf_pages(self.input_pdf)
        self.assertEqual(len(pages), 1)
        self.assertIn("Página 1", pages[0])

        chunks = build_page_chunks(["A" * 40, "B" * 40, "C" * 40], max_chars=90)
        self.assertEqual(len(chunks), 2)
        self.assertIn("A" * 40, chunks[0])
        self.assertIn("B" * 40, chunks[0])
        self.assertIn("C" * 40, chunks[1])

        split_chunks = build_page_chunks(["X" * 250], max_chars=100)
        self.assertGreater(len(split_chunks), 2)


if __name__ == "__main__":
    unittest.main()
