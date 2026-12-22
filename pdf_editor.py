"""Lógica de edición de PDFs in-place usando PyMuPDF y Ollama."""

from __future__ import annotations

import json
import os
import tempfile
from dataclasses import dataclass
from typing import Any

import fitz  # PyMuPDF
import ollama


@dataclass
class Replacement:
    """Representa un cambio propuesto de texto dentro del PDF."""

    buscar: str
    reemplazar: str
    enabled: bool = True
    occurrences: int = 0


def list_ollama_models(host: str = "http://localhost:11434") -> list[str]:
    """Obtiene la lista de modelos instalados en el servidor de Ollama."""
    client = ollama.Client(host=host)
    response = client.list()
    models: list[str] = []

    raw_models = getattr(response, "models", None)
    if raw_models is None and isinstance(response, dict):
        raw_models = response.get("models", [])

    for item in raw_models or []:
        name = getattr(item, "model", None) or getattr(item, "name", None)
        if name is None and isinstance(item, dict):
            name = item.get("model") or item.get("name")
        if name:
            models.append(str(name))

    return models


def extract_pdf_text(pdf_path: str) -> str:
    """Extrae el texto completo de un archivo PDF."""
    with fitz.open(pdf_path) as doc:
        pages_text = []
        for idx, page in enumerate(doc, start=1):
            pages_text.append(f"--- Página {idx} ---\n{page.get_text('text')}")
        return "\n\n".join(pages_text)


def count_occurrences(pdf_path: str, text: str) -> int:
    """Cuenta cuántas veces aparece un texto en el PDF."""
    if not text:
        return 0
    return count_all_occurrences(pdf_path, [text])[0]


def count_all_occurrences(pdf_path: str, terms: list[str]) -> list[int]:
    """Cuenta ocurrencias de múltiples términos abriendo el PDF una sola vez."""
    if not terms:
        return []
    counts = [0] * len(terms)
    with fitz.open(pdf_path) as doc:
        for page in doc:
            for idx, text in enumerate(terms):
                if text:
                    counts[idx] += len(page.search_for(text))
    return counts


def get_page_count(pdf_path: str) -> int:
    """Devuelve el número total de páginas de un PDF."""
    with fitz.open(pdf_path) as doc:
        return len(doc)


def render_page_png(pdf_path: str, page_index: int, zoom: float = 1.4) -> bytes:
    """Renderiza una página del PDF como bytes PNG para mostrarla en la UI."""
    with fitz.open(pdf_path) as doc:
        page_index = max(0, min(page_index, len(doc) - 1))
        page = doc[page_index]
        matrix = fitz.Matrix(zoom, zoom)
        pix = page.get_pixmap(matrix=matrix, alpha=False)
        return pix.tobytes("png")


def propose_replacements(
    pdf_path: str,
    instruction: str,
    model: str,
    host: str = "http://localhost:11434",
) -> list[Replacement]:
    """Consulta a Ollama para obtener una lista de reemplazos exactos."""
    pdf_text = extract_pdf_text(pdf_path)

    system_prompt = (
        "Eres un asistente experto en edición precisa de documentos PDF. "
        "Tu única tarea es devolver un objeto JSON válido con los reemplazos exactos "
        "que deben hacerse en el texto del PDF según la instrucción del usuario. "
        "El campo 'buscar' debe coincidir EXACTAMENTE con una cadena que exista en el texto. "
        "No incluyas explicaciones ni texto fuera del JSON. "
        'Formato requerido: {"reemplazos": [{"buscar": "texto exacto actual", "reemplazar": "texto nuevo"}]}'
    )

    user_prompt = (
        f"Texto del PDF:\n\"\"\"\n{pdf_text}\n\"\"\"\n\n"
        f"Instrucción del usuario:\n{instruction}"
    )

    client = ollama.Client(host=host)
    response = client.chat(
        model=model,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        format="json",
    )

    content = response["message"]["content"]
    try:
        data: Any = json.loads(content)
    except json.JSONDecodeError as exc:
        raise ValueError(
            f"Ollama devolvió una respuesta que no es JSON válido: {exc}"
        ) from exc

    if not isinstance(data, dict):
        raise ValueError("La respuesta JSON de Ollama debe ser un objeto con la clave 'reemplazos'.")

    raw_items = data.get("reemplazos", [])
    if not isinstance(raw_items, list):
        raise ValueError("La clave 'reemplazos' en la respuesta de Ollama debe ser una lista.")

    parsed_pairs: list[tuple[str, str]] = []
    for item in raw_items:
        if not isinstance(item, dict):
            continue
        buscar = str(item.get("buscar", "")).strip()
        reemplazar = str(item.get("reemplazar", ""))
        if buscar:
            parsed_pairs.append((buscar, reemplazar))

    counts = count_all_occurrences(pdf_path, [b for b, _ in parsed_pairs])
    return [
        Replacement(
            buscar=buscar,
            reemplazar=reemplazar,
            enabled=occ > 0,
            occurrences=occ,
        )
        for (buscar, reemplazar), occ in zip(parsed_pairs, counts)
    ]


def _detect_span_style(page: fitz.Page, rect: fitz.Rect) -> tuple[float, tuple[float, float, float]]:
    """Intenta estimar tamaño de fuente y color RGB del texto dentro de un rectángulo."""
    default_size = max(rect.height * 0.75, 6.0)
    default_color = (0.0, 0.0, 0.0)

    try:
        info = page.get_text("dict", clip=rect)
        for block in info.get("blocks", []):
            for line in block.get("lines", []):
                for span in line.get("spans", []):
                    size = float(span.get("size", default_size))
                    raw_color = int(span.get("color", 0))
                    r = ((raw_color >> 16) & 255) / 255.0
                    g = ((raw_color >> 8) & 255) / 255.0
                    b = (raw_color & 255) / 255.0
                    return size, (r, g, b)
    except Exception:
        pass

    return default_size, default_color


def apply_replacements(
    input_path: str,
    replacements: list[Replacement],
    output_path: str | None = None,
) -> tuple[str, int]:
    """Aplica los reemplazos habilitados sobre el PDF y guarda el resultado.

    Si output_path es None, crea un archivo temporal para previsualización.
    Prioriza los términos más largos y evita superponer texto si dos reglas
    coinciden con la misma área.
    Devuelve (ruta_guardada, cantidad_total_de_ocurrencias_reemplazadas).
    """
    active = sorted(
        (r for r in replacements if r.enabled and r.buscar),
        key=lambda r: len(r.buscar),
        reverse=True,
    )

    if output_path is None:
        fd, output_path = tempfile.mkstemp(prefix="ollama_pdf_", suffix=".pdf")
        os.close(fd)

    total_applied = 0
    with fitz.open(input_path) as doc:
        for page in doc:
            # Recopilar coincidencias y estilos evitando áreas superpuestas
            pending: list[tuple[fitz.Rect, str, float, tuple[float, float, float]]] = []
            reserved_rects: list[fitz.Rect] = []
            for rep in active:
                areas = page.search_for(rep.buscar)
                for rect in areas:
                    if any(rect.intersects(other) for other in reserved_rects):
                        continue
                    fontsize, color = _detect_span_style(page, rect)
                    pending.append((rect, rep.reemplazar, fontsize, color))
                    reserved_rects.append(rect)

            if not pending:
                continue

            for rect, _, _, _ in pending:
                page.add_redact_annot(rect, fill=(1, 1, 1))
            page.apply_redactions()

            for rect, new_text, fontsize, color in pending:
                if new_text:
                    baseline_y = rect.y1 - max(rect.height * 0.18, 1.0)
                    page.insert_text(
                        (rect.x0, baseline_y),
                        new_text,
                        fontsize=fontsize,
                        color=color,
                    )
                total_applied += 1

        doc.save(output_path, deflate=True, garbage=3)

    return output_path, total_applied
