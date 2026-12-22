"""Pruebas unitarias para la lógica de edición de PDF (mockeando Ollama)."""

from __future__ import annotations

import json
import os
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pymupdf

from pdf_editor import (
    OperationCancelledError,
    Replacement,
    apply_replacements,
    build_page_chunks,
    count_all_occurrences,
    count_occurrences,
    extract_pdf_pages,
    extract_pdf_text,
    get_page_count,
    list_ollama_models,
    propose_replacements,
    render_page_png,
)


def _create_sample_pdf(path: str) -> None:
    doc = pymupdf.open()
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

    def test_render_page_png_invalid_zoom_raises(self) -> None:
        with self.assertRaises(ValueError):
            render_page_png(self.input_pdf, 0, zoom=0)

    def test_render_page_png_empty_pdf_raises(self) -> None:
        empty_pdf = os.path.join(self.tmp_dir.name, "empty.pdf")
        doc = pymupdf.open()
        doc.new_page()
        doc.delete_page(0)
        try:
            doc.save(empty_pdf)
        except ValueError:
            doc.close()
            self.skipTest("PyMuPDF does not allow saving a 0-page PDF")
        doc.close()
        with self.assertRaises(ValueError):
            render_page_png(empty_pdf, 0)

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

    def test_apply_replacements_adjacent_lines_both_replaced(self) -> None:
        tight_pdf = os.path.join(self.tmp_dir.name, "tight.pdf")
        doc = pymupdf.open()
        page = doc.new_page()
        page.insert_text((72, 100), "ALPHA", fontsize=12)
        page.insert_text((72, 111), "BETA", fontsize=12)
        doc.save(tight_pdf)
        doc.close()

        reps = [
            Replacement(buscar="ALPHA", reemplazar="ONE", enabled=True),
            Replacement(buscar="BETA", reemplazar="TWO", enabled=True),
        ]
        _, total = apply_replacements(tight_pdf, reps, self.output_pdf)
        self.assertEqual(total, 2)
        new_text = extract_pdf_text(self.output_pdf)
        self.assertIn("ONE", new_text)
        self.assertIn("TWO", new_text)

    def test_apply_replacements_skips_noop(self) -> None:
        reps = [Replacement(buscar="2025", reemplazar="2025", enabled=True)]
        _, total = apply_replacements(self.input_pdf, reps, self.output_pdf)
        self.assertEqual(total, 0)

    def test_apply_replacements_same_input_output_raises(self) -> None:
        reps = [Replacement(buscar="2025", reemplazar="2026", enabled=True)]
        with self.assertRaises(ValueError):
            apply_replacements(self.input_pdf, reps, self.input_pdf)

    def test_apply_replacements_preserves_images(self) -> None:
        img_pdf = os.path.join(self.tmp_dir.name, "with_image.pdf")
        doc = pymupdf.open()
        page = doc.new_page()
        pix = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, 20, 20), 0)
        pix.clear_with(200)
        page.insert_image(pymupdf.Rect(50, 70, 250, 140), pixmap=pix)
        page.insert_text((72, 100), "Texto Sobre Imagen", fontsize=12)
        doc.save(img_pdf)
        doc.close()

        reps = [Replacement(buscar="Texto Sobre Imagen", reemplazar="Nuevo Texto", enabled=True)]
        apply_replacements(img_pdf, reps, self.output_pdf)

        with pymupdf.open(self.output_pdf) as out_doc:
            self.assertGreaterEqual(len(out_doc[0].get_images()), 1)
            self.assertIn("Nuevo Texto", out_doc[0].get_text("text"))

    def test_apply_replacements_cleans_temp_file_on_error(self) -> None:
        created_paths: list[str] = []
        orig_mkstemp = tempfile.mkstemp

        def tracking_mkstemp(*args, **kwargs):
            fd, path = orig_mkstemp(*args, **kwargs)
            created_paths.append(path)
            return fd, path

        with patch("pdf_editor.tempfile.mkstemp", side_effect=tracking_mkstemp):
            with self.assertRaises(Exception):
                apply_replacements(
                    os.path.join(self.tmp_dir.name, "does_not_exist.pdf"),
                    [Replacement(buscar="a", reemplazar="b", enabled=True)],
                    output_path=None,
                )

        self.assertEqual(len(created_paths), 1)
        self.assertFalse(os.path.exists(created_paths[0]))

    def test_extract_pdf_pages_and_build_chunks_skips_blank_pages(self) -> None:
        pdf_path = os.path.join(self.tmp_dir.name, "with_blank.pdf")
        doc = pymupdf.open()
        p1 = doc.new_page()
        p1.insert_text((72, 100), "Primera pagina con texto", fontsize=12)
        doc.new_page()  # blank page
        p3 = doc.new_page()
        p3.insert_text((72, 100), "Tercera pagina con texto", fontsize=12)
        doc.save(pdf_path)
        doc.close()

        pages = extract_pdf_pages(pdf_path)
        self.assertEqual(len(pages), 3)
        self.assertIn("Página 1", pages[0])
        self.assertEqual(pages[1], "")
        self.assertIn("Página 3", pages[2])

        chunks = build_page_chunks(pages, max_chars=60)
        self.assertEqual(len(chunks), 2)
        self.assertFalse(any("Página 2" in chunk for chunk in chunks))

        grouped = build_page_chunks(["A" * 40, "B" * 40, "C" * 40], max_chars=90)
        self.assertEqual(len(grouped), 2)

        split_chunks = build_page_chunks(["X" * 250], max_chars=100)
        self.assertGreater(len(split_chunks), 2)

    def test_list_ollama_models_handles_object_and_dict(self) -> None:
        mock_client = MagicMock()
        mock_client.list.return_value = SimpleNamespace(
            models=[SimpleNamespace(model="qwen2.5:7b"), {"name": "llama3.1:8b"}]
        )
        with patch("pdf_editor.ollama.Client", return_value=mock_client):
            models = list_ollama_models("http://localhost:11434")
        self.assertEqual(models, ["qwen2.5:7b", "llama3.1:8b"])

    def test_propose_replacements_chunking_null_and_dedup(self) -> None:
        multi_pdf = os.path.join(self.tmp_dir.name, "multi.pdf")
        doc = pymupdf.open()
        p1 = doc.new_page()
        p1.insert_text((72, 100), "Cliente Juan Perez en 2025", fontsize=12)
        p2 = doc.new_page()
        p2.insert_text((72, 100), "Otro Juan Perez en 2025", fontsize=12)
        doc.save(multi_pdf)
        doc.close()

        responses = [
            {
                "message": {
                    "content": json.dumps(
                        {
                            "reemplazos": [
                                {"buscar": "Juan Perez", "reemplazar": "Maria Lopez"},
                                {"buscar": "2025", "reemplazar": None},
                                {"buscar": None, "reemplazar": "IGNORAR"},
                                {"buscar": "Cliente", "reemplazar": "Cliente"},
                            ]
                        }
                    )
                }
            },
            SimpleNamespace(
                message=SimpleNamespace(
                    content=json.dumps(
                        {
                            "reemplazos": [
                                {"buscar": "Juan Perez", "reemplazar": "CONFLICTO"},
                            ]
                        }
                    )
                )
            ),
        ]
        mock_client = MagicMock()
        mock_client.chat.side_effect = responses
        progress_events: list[tuple[int, int]] = []

        with patch("pdf_editor.ollama.Client", return_value=mock_client):
            reps = propose_replacements(
                multi_pdf,
                "Cambia Juan Perez por Maria Lopez y borra 2025",
                model="qwen2.5",
                max_chars=60,
                on_progress=lambda cur, tot: progress_events.append((cur, tot)),
            )

        self.assertEqual(len(progress_events), 2)
        self.assertEqual(len(reps), 2)
        self.assertEqual(reps[0].buscar, "Juan Perez")
        self.assertEqual(reps[0].reemplazar, "Maria Lopez")
        self.assertEqual(reps[0].occurrences, 2)
        self.assertEqual(reps[1].buscar, "2025")
        self.assertEqual(reps[1].reemplazar, "")
        self.assertEqual(reps[1].occurrences, 2)

    def test_propose_replacements_invalid_json_raises(self) -> None:
        mock_client = MagicMock()
        mock_client.chat.return_value = {"message": {"content": "no es json"}}
        with patch("pdf_editor.ollama.Client", return_value=mock_client):
            with self.assertRaises(ValueError):
                propose_replacements(self.input_pdf, "Cambia algo", model="qwen2.5")

    def test_propose_replacements_cancellation_raises(self) -> None:
        mock_client = MagicMock()
        with patch("pdf_editor.ollama.Client", return_value=mock_client):
            with self.assertRaises(OperationCancelledError):
                propose_replacements(
                    self.input_pdf,
                    "Cambia algo",
                    model="qwen2.5",
                    should_cancel=lambda: True,
                )
        mock_client.chat.assert_not_called()


if __name__ == "__main__":
    unittest.main()
