"""Lógica de edición de PDFs in-place usando PyMuPDF y Ollama."""

from __future__ import annotations

import json
import os
import tempfile
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import ollama
import pymupdf


class OperationCancelledError(Exception):
    """Se lanza cuando el usuario cancela un análisis en curso."""


@dataclass
class Replacement:
    """Representa un cambio propuesto de texto dentro del PDF."""

    buscar: str
    reemplazar: str
    enabled: bool = True
    occurrences: int = 0


def _coerce_text(value: Any) -> str:
    """Convierte valores JSON a cadena tratando null/None como texto vacío."""
    if value is None:
        return ""
    return str(value)


def _extract_message_content(response: Any) -> str:
    """Extrae el contenido textual de la respuesta de Ollama (dict u objeto)."""
    message = None
    if isinstance(response, dict):
        message = response.get("message")
    else:
        message = getattr(response, "message", None)

    if isinstance(message, dict):
        content = message.get("content")
    else:
        content = getattr(message, "content", None)

    if not isinstance(content, str):
        raise ValueError("La respuesta de Ollama no contiene texto en message.content.")
    return content


def list_ollama_models(
    host: str = "http://localhost:11434",
    timeout: float = 15.0,
) -> list[str]:
    """Obtiene la lista de modelos instalados en el servidor de Ollama."""
    client = ollama.Client(host=host, timeout=timeout)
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


def extract_pdf_pages(pdf_path: str) -> list[str]:
    """Extrae el texto de cada página del PDF.

    Las páginas vacías o solo con imágenes devuelven una cadena vacía para
    no generar llamadas innecesarias al modelo local.
    """
    with pymupdf.open(pdf_path) as doc:
        pages: list[str] = []
        for idx, page in enumerate(doc, start=1):
            raw_text = page.get_text("text")
            if raw_text.strip():
                pages.append(f"--- Página {idx} ---\n{raw_text}")
            else:
                pages.append("")
        return pages


def extract_pdf_text(pdf_path: str) -> str:
    """Extrae el texto completo de un archivo PDF."""
    return "\n\n".join(page for page in extract_pdf_pages(pdf_path) if page.strip())


def build_page_chunks(pages: list[str], max_chars: int = 6000) -> list[str]:
    """Agrupa páginas en bloques de hasta max_chars caracteres.

    Si una sola página excede max_chars, la divide en sub-bloques con
    un pequeño solapamiento para no truncar información.
    """
    if max_chars <= 0:
        raise ValueError("max_chars debe ser mayor que 0.")

    chunks: list[str] = []
    current_parts: list[str] = []
    current_len = 0

    for page_text in pages:
        if not page_text.strip():
            continue

        if len(page_text) > max_chars:
            if current_parts:
                chunks.append("\n\n".join(current_parts))
                current_parts = []
                current_len = 0

            overlap = min(200, max_chars // 10)
            step = max(max_chars - overlap, 1)
            for start in range(0, len(page_text), step):
                piece = page_text[start : start + max_chars]
                if piece.strip():
                    chunks.append(piece)
            continue

        added_len = len(page_text) + (2 if current_parts else 0)
        if current_parts and current_len + added_len > max_chars:
            chunks.append("\n\n".join(current_parts))
            current_parts = [page_text]
            current_len = len(page_text)
        else:
            current_parts.append(page_text)
            current_len += added_len

    if current_parts:
        chunks.append("\n\n".join(current_parts))

    return chunks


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
    with pymupdf.open(pdf_path) as doc:
        for page in doc:
            for idx, text in enumerate(terms):
                if text:
                    counts[idx] += len(page.search_for(text))
    return counts


def get_page_count(pdf_path: str) -> int:
    """Devuelve el número total de páginas de un PDF."""
    with pymupdf.open(pdf_path) as doc:
        return len(doc)


def render_page_png(pdf_path: str, page_index: int, zoom: float = 1.4) -> bytes:
    """Renderiza una página del PDF como bytes PNG para mostrarla en la UI."""
    if zoom <= 0:
        raise ValueError("zoom debe ser mayor que 0.")
    with pymupdf.open(pdf_path) as doc:
        if len(doc) == 0:
            raise ValueError("El PDF no contiene páginas.")
        page_index = max(0, min(page_index, len(doc) - 1))
        page = doc[page_index]
        matrix = pymupdf.Matrix(zoom, zoom)
        pix = page.get_pixmap(matrix=matrix, alpha=False)
        return pix.tobytes("png")


def propose_replacements(
    pdf_path: str,
    instruction: str,
    model: str,
    host: str = "http://localhost:11434",
    max_chars: int = 6000,
    num_ctx: int = 4096,
    timeout: float = 120.0,
    on_progress: Callable[[int, int], None] | None = None,
    should_cancel: Callable[[], bool] | None = None,
) -> list[Replacement]:
    """Consulta a Ollama por bloques de páginas para obtener reemplazos exactos."""
    pages = extract_pdf_pages(pdf_path)
    chunks = build_page_chunks(pages, max_chars=max_chars)
    if not chunks:
        return []

    system_prompt = (
        "Eres un asistente experto en edición precisa de documentos PDF. "
        "Tu única tarea es devolver un objeto JSON válido con los reemplazos exactos "
        "que deben hacerse en el fragmento del PDF según la instrucción del usuario. "
        "El campo 'buscar' debe coincidir EXACTAMENTE con una cadena que exista en el texto. "
        "Si se debe borrar texto, usa cadena vacía \"\" en 'reemplazar'. "
        'Si en este fragmento no hay nada que cambiar, devuelve {"reemplazos": []}. '
        "No incluyas explicaciones ni texto fuera del JSON. "
        'Formato requerido: {"reemplazos": [{"buscar": "texto exacto actual", "reemplazar": "texto nuevo"}]}'
    )

    client = ollama.Client(host=host, timeout=timeout)
    parsed_by_buscar: dict[str, str] = {}
    total_chunks = len(chunks)

    for idx, chunk_text in enumerate(chunks, start=1):
        if should_cancel is not None and should_cancel():
            raise OperationCancelledError("Operación cancelada por el usuario.")
        if on_progress is not None:
            on_progress(idx, total_chunks)

        user_prompt = (
            f"Fragmento del PDF ({idx}/{total_chunks}):\n\"\"\"\n{chunk_text}\n\"\"\"\n\n"
            f"Instrucción del usuario:\n{instruction}"
        )

        response = client.chat(
            model=model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            format="json",
            options={"num_ctx": num_ctx},
        )

        if should_cancel is not None and should_cancel():
            raise OperationCancelledError("Operación cancelada por el usuario.")

        content = _extract_message_content(response)
        try:
            data: Any = json.loads(content)
        except json.JSONDecodeError as exc:
            raise ValueError(
                f"Ollama devolvió una respuesta que no es JSON válido en el bloque {idx}/{total_chunks}: {exc}"
            ) from exc

        if not isinstance(data, dict):
            raise ValueError(
                f"La respuesta JSON de Ollama (bloque {idx}/{total_chunks}) debe ser un objeto con la clave 'reemplazos'."
            )

        raw_items = data.get("reemplazos", [])
        if not isinstance(raw_items, list):
            raise ValueError(
                f"La clave 'reemplazos' en el bloque {idx}/{total_chunks} debe ser una lista."
            )

        for item in raw_items:
            if not isinstance(item, dict):
                continue
            buscar = _coerce_text(item.get("buscar")).strip()
            reemplazar = _coerce_text(item.get("reemplazar"))
            if not buscar or buscar == reemplazar:
                continue
            # Conservar la primera propuesta para evitar reglas duplicadas/en conflicto
            if buscar not in parsed_by_buscar:
                parsed_by_buscar[buscar] = reemplazar

    parsed_pairs = list(parsed_by_buscar.items())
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


def _rects_overlap_significantly(a: pymupdf.Rect, b: pymupdf.Rect, threshold: float = 0.15) -> bool:
    """Devuelve True si dos rectángulos se solapan más allá de un umbral relativo."""
    inter = a & b
    if inter.is_empty:
        return False
    min_area = min(a.get_area(), b.get_area())
    if min_area <= 0:
        return False
    return (inter.get_area() / min_area) > threshold


def _detect_span_style(
    page: pymupdf.Page, rect: pymupdf.Rect
) -> tuple[float, tuple[float, float, float]]:
    """Estima tamaño de fuente y color RGB del span con mayor solapamiento en rect."""
    default_size = max(rect.height * 0.75, 6.0)
    default_color = (0.0, 0.0, 0.0)

    best_area = 0.0
    best_style = (default_size, default_color)

    try:
        info = page.get_text("dict", clip=rect)
        for block in info.get("blocks", []):
            for line in block.get("lines", []):
                for span in line.get("spans", []):
                    bbox = pymupdf.Rect(span.get("bbox", rect))
                    area = (bbox & rect).get_area()
                    if area > best_area:
                        best_area = area
                        size = float(span.get("size", default_size))
                        raw_color = int(span.get("color", 0))
                        r = ((raw_color >> 16) & 255) / 255.0
                        g = ((raw_color >> 8) & 255) / 255.0
                        b = (raw_color & 255) / 255.0
                        best_style = (size, (r, g, b))
    except Exception:
        pass

    return best_style


def apply_replacements(
    input_path: str,
    replacements: list[Replacement],
    output_path: str | None = None,
) -> tuple[str, int]:
    """Aplica los reemplazos habilitados sobre el PDF y guarda el resultado.

    Si output_path es None, crea un archivo temporal para previsualización.
    Prioriza los términos más largos, omite reemplazos idénticos, evita
    superponer texto si dos reglas coinciden con la misma área y preserva
    imágenes/fondos subyacentes.
    Devuelve (ruta_guardada, cantidad_total_de_ocurrencias_reemplazadas).
    """
    active = sorted(
        (r for r in replacements if r.enabled and r.buscar and r.buscar != r.reemplazar),
        key=lambda r: len(r.buscar),
        reverse=True,
    )

    created_temp = False
    if output_path is None:
        fd, output_path = tempfile.mkstemp(prefix="ollama_pdf_", suffix=".pdf")
        os.close(fd)
        created_temp = True
    elif os.path.abspath(output_path) == os.path.abspath(input_path):
        raise ValueError("La ruta de salida no puede ser igual al PDF de entrada.")

    total_applied = 0
    try:
        with pymupdf.open(input_path) as doc:
            for page in doc:
                pending: list[tuple[pymupdf.Rect, str, float, tuple[float, float, float]]] = []
                reserved_rects: list[pymupdf.Rect] = []
                for rep in active:
                    areas = page.search_for(rep.buscar)
                    for rect in areas:
                        if any(_rects_overlap_significantly(rect, other) for other in reserved_rects):
                            continue
                        fontsize, color = _detect_span_style(page, rect)
                        pending.append((rect, rep.reemplazar, fontsize, color))
                        reserved_rects.append(rect)

                if not pending:
                    continue

                for rect, _, _, _ in pending:
                    page.add_redact_annot(rect, fill=(1, 1, 1))
                # No eliminar imágenes/logotipos/sellos que estén debajo del texto
                page.apply_redactions(images=pymupdf.PDF_REDACT_IMAGE_NONE)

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
    except Exception:
        if created_temp and os.path.exists(output_path):
            try:
                os.remove(output_path)
            except OSError:
                pass
        raise

    return output_path, total_applied
