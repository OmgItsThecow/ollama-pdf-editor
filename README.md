# Ollama PDF Editor (Linux)

Aplicación de escritorio para Linux (PySide6 + PyMuPDF + Ollama) que permite cambiar información puntual dentro de un PDF usando instrucciones en lenguaje natural con un modelo local de Ollama.

## Requisitos
- Linux con Python 3.10+
- [Ollama](https://ollama.com/) instalado y ejecutándose localmente (`http://localhost:11434`) con al menos un modelo descargado (por ejemplo: `ollama pull qwen2.5`).

## Instalación y ejecución rápida

```bash
chmod +x run.sh
./run.sh
```

La primera vez creará un entorno virtual `.venv`, instalará `PySide6`, `pymupdf` y `ollama`, y abrirá la aplicación.

## Uso
1. Pulsa **Abrir PDF...** para cargar tu documento.
2. Verifica el host de Ollama (`http://localhost:11434`) y elige tu modelo.
3. Escribe qué información deseas cambiar (ej.: *"Cambia 'Juan Pérez' por 'María López' y el año 2025 por 2026"*).
4. Pulsa **Proponer cambios con Ollama**.
5. Revisa la tabla de reemplazos (puedes editar, añadir, quitar o desmarcar filas).
6. Pulsa **Aplicar y previsualizar** para ver el resultado en el visor integrado.
7. Cuando estés conforme, pulsa **Guardar PDF como...**.
