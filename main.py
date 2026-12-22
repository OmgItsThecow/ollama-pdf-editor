"""Interfaz gráfica de escritorio para Linux (PySide6) — Editor de PDF con Ollama."""

from __future__ import annotations

import os
import shutil
import sys

from PySide6.QtCore import Qt, QThread, Signal
from PySide6.QtGui import QPixmap
from PySide6.QtWidgets import (
    QApplication,
    QComboBox,
    QFileDialog,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QScrollArea,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from pdf_editor import (
    OperationCancelledError,
    Replacement,
    apply_replacements,
    count_all_occurrences,
    get_page_count,
    list_ollama_models,
    propose_replacements,
    render_page_png,
)


class ModelsWorker(QThread):
    loaded = Signal(list)
    failed = Signal(str)

    def __init__(self, host: str) -> None:
        super().__init__()
        self.host = host

    def run(self) -> None:
        try:
            models = list_ollama_models(self.host)
            self.loaded.emit(models)
        except Exception as exc:
            self.failed.emit(str(exc))


class ProposeWorker(QThread):
    progress = Signal(int, int)
    finished_ok = Signal(list)
    cancelled = Signal()
    failed = Signal(str)

    def __init__(self, pdf_path: str, instruction: str, model: str, host: str) -> None:
        super().__init__()
        self.pdf_path = pdf_path
        self.instruction = instruction
        self.model = model
        self.host = host

    def run(self) -> None:
        try:
            reps = propose_replacements(
                pdf_path=self.pdf_path,
                instruction=self.instruction,
                model=self.model,
                host=self.host,
                on_progress=lambda current, total: self.progress.emit(current, total),
                should_cancel=self.isInterruptionRequested,
            )
            self.finished_ok.emit(reps)
        except OperationCancelledError:
            self.cancelled.emit()
        except Exception as exc:
            self.failed.emit(str(exc))


class MainWindow(QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("Ollama PDF Editor")
        self.resize(1220, 780)

        self.input_pdf_path: str | None = None
        self.preview_pdf_path: str | None = None
        self.show_original: bool = False
        self.preview_dirty: bool = False
        self.current_page: int = 0
        self.total_pages: int = 0
        self.zoom: float = 1.35

        self._models_worker: ModelsWorker | None = None
        self._propose_worker: ProposeWorker | None = None

        self._build_ui()
        self._refresh_models()

    def _build_ui(self) -> None:
        central = QWidget()
        self.setCentralWidget(central)
        root_layout = QHBoxLayout(central)
        root_layout.setContentsMargins(10, 10, 10, 10)

        splitter = QSplitter(Qt.Orientation.Horizontal)
        root_layout.addWidget(splitter)

        # Panel izquierdo: controles
        left = QWidget()
        left_layout = QVBoxLayout(left)
        left_layout.setContentsMargins(0, 0, 8, 0)
        left_layout.setSpacing(10)

        # 1. Archivo PDF
        file_group = QGroupBox("1. Documento PDF")
        file_layout = QHBoxLayout(file_group)
        self.file_label = QLabel("Ningún archivo seleccionado")
        self.file_label.setWordWrap(True)
        self.btn_open = QPushButton("Abrir PDF...")
        self.btn_open.clicked.connect(self._open_pdf)
        file_layout.addWidget(self.file_label, 1)
        file_layout.addWidget(self.btn_open)
        left_layout.addWidget(file_group)

        # 2. Configuración Ollama
        ollama_group = QGroupBox("2. Modelo local de Ollama")
        ollama_layout = QVBoxLayout(ollama_group)

        host_row = QHBoxLayout()
        host_row.addWidget(QLabel("Host:"))
        self.host_input = QLineEdit("http://localhost:11434")
        host_row.addWidget(self.host_input, 1)
        ollama_layout.addLayout(host_row)

        model_row = QHBoxLayout()
        model_row.addWidget(QLabel("Modelo:"))
        self.model_combo = QComboBox()
        self.model_combo.setEditable(True)
        self.model_combo.setMinimumWidth(180)
        self.btn_refresh_models = QPushButton("Actualizar")
        self.btn_refresh_models.clicked.connect(self._refresh_models)
        model_row.addWidget(self.model_combo, 1)
        model_row.addWidget(self.btn_refresh_models)
        ollama_layout.addLayout(model_row)
        left_layout.addWidget(ollama_group)

        # 3. Instrucción en lenguaje natural
        prompt_group = QGroupBox("3. ¿Qué información deseas cambiar?")
        prompt_layout = QVBoxLayout(prompt_group)
        self.instruction_edit = QPlainTextEdit()
        self.instruction_edit.setPlaceholderText(
            "Ejemplo: Cambia el nombre 'Juan Pérez' por 'María López' y la fecha 2025 por 2026."
        )
        self.instruction_edit.setMaximumHeight(110)
        prompt_btn_row = QHBoxLayout()
        self.btn_propose = QPushButton("Proponer cambios con Ollama")
        self.btn_propose.clicked.connect(self._propose_changes)
        self.btn_cancel = QPushButton("Cancelar")
        self.btn_cancel.setEnabled(False)
        self.btn_cancel.clicked.connect(self._cancel_propose)
        prompt_btn_row.addWidget(self.btn_propose, 1)
        prompt_btn_row.addWidget(self.btn_cancel)
        prompt_layout.addWidget(self.instruction_edit)
        prompt_layout.addLayout(prompt_btn_row)
        left_layout.addWidget(prompt_group)

        # 4. Tabla de cambios propuestos
        table_group = QGroupBox("4. Cambios a aplicar (puedes editarlos o desmarcarlos)")
        table_layout = QVBoxLayout(table_group)
        self.table = QTableWidget(0, 4)
        self.table.setHorizontalHeaderLabels(["Aplicar", "Buscar", "Reemplazar", "Coinc."])
        header = self.table.horizontalHeader()
        header.setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        header.setSectionResizeMode(2, QHeaderView.ResizeMode.Stretch)
        header.setSectionResizeMode(3, QHeaderView.ResizeMode.ResizeToContents)
        self.table.itemChanged.connect(self._on_table_changed)
        table_layout.addWidget(self.table)

        table_btn_row = QHBoxLayout()
        btn_add_row = QPushButton("Añadir fila")
        btn_add_row.clicked.connect(self._add_empty_row)
        btn_remove_row = QPushButton("Quitar fila")
        btn_remove_row.clicked.connect(self._remove_selected_row)
        table_btn_row.addWidget(btn_add_row)
        table_btn_row.addWidget(btn_remove_row)
        table_btn_row.addStretch()
        table_layout.addLayout(table_btn_row)
        left_layout.addWidget(table_group, 1)

        # 5. Acciones finales
        actions_row = QHBoxLayout()
        self.btn_apply = QPushButton("Aplicar y previsualizar")
        self.btn_apply.clicked.connect(self._apply_preview)
        self.btn_save = QPushButton("Guardar PDF como...")
        self.btn_save.clicked.connect(self._save_pdf)
        self.btn_save.setEnabled(False)
        actions_row.addWidget(self.btn_apply)
        actions_row.addWidget(self.btn_save)
        left_layout.addLayout(actions_row)

        # Panel derecho: vista previa
        right = QWidget()
        right_layout = QVBoxLayout(right)
        right_layout.setContentsMargins(8, 0, 0, 0)

        nav_row = QHBoxLayout()
        self.btn_prev = QPushButton("◀ Anterior")
        self.btn_prev.clicked.connect(self._prev_page)
        self.page_label = QLabel("Página 0 / 0")
        self.btn_next = QPushButton("Siguiente ▶")
        self.btn_next.clicked.connect(self._next_page)
        self.btn_toggle_view = QPushButton("Ver original")
        self.btn_toggle_view.setCheckable(True)
        self.btn_toggle_view.setEnabled(False)
        self.btn_toggle_view.toggled.connect(self._on_toggle_view)
        btn_zoom_out = QPushButton("−")
        btn_zoom_out.setFixedWidth(34)
        btn_zoom_out.clicked.connect(lambda: self._change_zoom(-0.2))
        btn_zoom_in = QPushButton("+")
        btn_zoom_in.setFixedWidth(34)
        btn_zoom_in.clicked.connect(lambda: self._change_zoom(0.2))

        nav_row.addWidget(self.btn_prev)
        nav_row.addWidget(self.page_label)
        nav_row.addWidget(self.btn_next)
        nav_row.addStretch()
        nav_row.addWidget(self.btn_toggle_view)
        nav_row.addWidget(QLabel("Zoom:"))
        nav_row.addWidget(btn_zoom_out)
        nav_row.addWidget(btn_zoom_in)
        right_layout.addLayout(nav_row)

        self.preview_label = QLabel("Abre un PDF para ver su vista previa aquí.")
        self.preview_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(self.preview_label)
        right_layout.addWidget(scroll, 1)

        splitter.addWidget(left)
        splitter.addWidget(right)
        splitter.setSizes([520, 700])

        self.statusBar().showMessage("Listo.")

    def _set_propose_busy(self, busy: bool) -> None:
        self.btn_open.setEnabled(not busy)
        self.btn_propose.setEnabled(not busy)
        self.btn_apply.setEnabled(not busy)
        self.btn_cancel.setEnabled(busy)

    def _on_table_changed(self, _item: QTableWidgetItem) -> None:
        if self.preview_pdf_path is not None:
            self.preview_dirty = True

    def _refresh_models(self) -> None:
        if self._models_worker is not None and self._models_worker.isRunning():
            return
        host = self.host_input.text().strip() or "http://localhost:11434"
        self.btn_refresh_models.setEnabled(False)
        self.statusBar().showMessage(f"Consultando modelos en {host}...")
        self._models_worker = ModelsWorker(host)
        self._models_worker.loaded.connect(self._on_models_loaded)
        self._models_worker.failed.connect(self._on_models_failed)
        self._models_worker.start()

    def _on_models_loaded(self, models: list[str]) -> None:
        self.btn_refresh_models.setEnabled(True)
        current = self.model_combo.currentText()
        self.model_combo.clear()
        self.model_combo.addItems(models)
        if current and current in models:
            self.model_combo.setCurrentText(current)
        elif models:
            self.model_combo.setCurrentIndex(0)
        self.statusBar().showMessage(f"{len(models)} modelo(s) detectado(s) en Ollama.")

    def _on_models_failed(self, err: str) -> None:
        self.btn_refresh_models.setEnabled(True)
        self.statusBar().showMessage(f"No se pudo conectar con Ollama: {err}")

    def _open_pdf(self) -> None:
        if self._propose_worker is not None and self._propose_worker.isRunning():
            QMessageBox.information(
                self,
                "Análisis en curso",
                "Espera a que termine o cancela el análisis actual antes de abrir otro PDF.",
            )
            return

        path, _ = QFileDialog.getOpenFileName(
            self, "Seleccionar archivo PDF", "", "Archivos PDF (*.pdf)"
        )
        if not path:
            return

        try:
            page_count = get_page_count(path)
        except Exception as exc:
            QMessageBox.critical(
                self,
                "Error al abrir PDF",
                f"No se pudo leer el archivo PDF (puede estar dañado o protegido con contraseña):\n{exc}",
            )
            return

        self._cleanup_preview()
        self.input_pdf_path = path
        self.current_page = 0
        self.total_pages = page_count
        self.show_original = False
        self.preview_dirty = False
        self.btn_toggle_view.blockSignals(True)
        self.btn_toggle_view.setChecked(False)
        self.btn_toggle_view.setEnabled(False)
        self.btn_toggle_view.setText("Ver original")
        self.btn_toggle_view.blockSignals(False)
        self.file_label.setText(os.path.basename(path))
        self.btn_save.setEnabled(False)
        self._render_current_page()
        self.statusBar().showMessage(f"PDF cargado: {path} ({self.total_pages} págs.)")

    def _propose_changes(self) -> None:
        if self._propose_worker is not None and self._propose_worker.isRunning():
            return
        if not self.input_pdf_path:
            QMessageBox.warning(self, "Falta PDF", "Primero abre un archivo PDF.")
            return
        instruction = self.instruction_edit.toPlainText().strip()
        if not instruction:
            QMessageBox.warning(
                self, "Falta instrucción", "Describe qué información quieres cambiar."
            )
            return
        model = self.model_combo.currentText().strip()
        if not model:
            QMessageBox.warning(
                self, "Falta modelo", "Selecciona o escribe un modelo de Ollama."
            )
            return

        host = self.host_input.text().strip() or "http://localhost:11434"
        self._set_propose_busy(True)
        self.statusBar().showMessage(f"Consultando a {model}...")

        self._propose_worker = ProposeWorker(
            self.input_pdf_path, instruction, model, host
        )
        self._propose_worker.progress.connect(
            lambda current, total: self.statusBar().showMessage(
                f"Analizando bloque {current} / {total} con {model}..."
            )
        )
        self._propose_worker.finished_ok.connect(self._on_proposed_ok)
        self._propose_worker.cancelled.connect(self._on_proposed_cancelled)
        self._propose_worker.failed.connect(self._on_proposed_failed)
        self._propose_worker.start()

    def _cancel_propose(self) -> None:
        if self._propose_worker is not None and self._propose_worker.isRunning():
            self._propose_worker.requestInterruption()
            self.btn_cancel.setEnabled(False)
            self.statusBar().showMessage("Cancelando análisis...")

    def _on_proposed_ok(self, replacements: list[Replacement]) -> None:
        self._set_propose_busy(False)
        self.table.blockSignals(True)
        self.table.setRowCount(0)
        for rep in replacements:
            self._append_replacement(rep)
        self.table.blockSignals(False)
        if self.preview_pdf_path is not None:
            self.preview_dirty = True

        if replacements:
            self.statusBar().showMessage(
                f"Ollama propuso {len(replacements)} cambio(s). Revísalos y pulsa 'Aplicar y previsualizar'."
            )
        else:
            self.statusBar().showMessage(
                "No se propusieron cambios (verifica la instrucción o si el PDF es escaneado)."
            )

    def _on_proposed_cancelled(self) -> None:
        self._set_propose_busy(False)
        self.statusBar().showMessage("Análisis cancelado. La tabla no se modificó.")

    def _on_proposed_failed(self, err: str) -> None:
        self._set_propose_busy(False)
        self.statusBar().showMessage("Error al consultar Ollama.")
        QMessageBox.critical(self, "Error de Ollama", f"No se pudo obtener respuesta:\n{err}")

    def _append_replacement(self, rep: Replacement) -> None:
        row = self.table.rowCount()
        self.table.insertRow(row)

        chk = QTableWidgetItem()
        chk.setFlags(Qt.ItemFlag.ItemIsUserCheckable | Qt.ItemFlag.ItemIsEnabled)
        chk.setCheckState(Qt.CheckState.Checked if rep.enabled else Qt.CheckState.Unchecked)
        self.table.setItem(row, 0, chk)

        self.table.setItem(row, 1, QTableWidgetItem(rep.buscar))
        self.table.setItem(row, 2, QTableWidgetItem(rep.reemplazar))

        occ_item = QTableWidgetItem(str(rep.occurrences))
        occ_item.setFlags(Qt.ItemFlag.ItemIsEnabled)
        occ_item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
        self.table.setItem(row, 3, occ_item)

    def _add_empty_row(self) -> None:
        self.table.blockSignals(True)
        self._append_replacement(Replacement("", "", True, 0))
        self.table.blockSignals(False)
        if self.preview_pdf_path is not None:
            self.preview_dirty = True

    def _remove_selected_row(self) -> None:
        row = self.table.currentRow()
        if row >= 0:
            self.table.removeRow(row)
            if self.preview_pdf_path is not None:
                self.preview_dirty = True

    def _collect_replacements(self) -> list[Replacement]:
        rows_data: list[tuple[int, bool, str, str]] = []
        for row in range(self.table.rowCount()):
            chk = self.table.item(row, 0)
            buscar_item = self.table.item(row, 1)
            reemplazar_item = self.table.item(row, 2)
            buscar = buscar_item.text() if buscar_item else ""
            reemplazar = reemplazar_item.text() if reemplazar_item else ""
            enabled = chk is not None and chk.checkState() == Qt.CheckState.Checked
            rows_data.append((row, enabled, buscar, reemplazar))

        counts = (
            count_all_occurrences(self.input_pdf_path, [b for _, _, b, _ in rows_data])
            if self.input_pdf_path
            else [0] * len(rows_data)
        )

        reps: list[Replacement] = []
        self.table.blockSignals(True)
        try:
            for (row, enabled, buscar, reemplazar), occ in zip(rows_data, counts):
                occ_item = self.table.item(row, 3)
                if occ_item:
                    occ_item.setText(str(occ))
                reps.append(
                    Replacement(
                        buscar=buscar,
                        reemplazar=reemplazar,
                        enabled=enabled,
                        occurrences=occ,
                    )
                )
        finally:
            self.table.blockSignals(False)
        return reps

    def _apply_preview(self) -> None:
        if not self.input_pdf_path:
            return
        try:
            reps = self._collect_replacements()
        except Exception as exc:
            QMessageBox.critical(self, "Error al leer PDF", str(exc))
            return

        if not any(r.enabled and r.buscar and r.buscar != r.reemplazar for r in reps):
            QMessageBox.information(
                self, "Sin cambios", "No hay reemplazos activos distintos para aplicar."
            )
            return

        try:
            preview_path, count = apply_replacements(self.input_pdf_path, reps, output_path=None)
        except Exception as exc:
            QMessageBox.critical(self, "Error al editar PDF", str(exc))
            return

        self._cleanup_preview()
        self.preview_pdf_path = preview_path
        self.preview_dirty = False
        self.show_original = False
        self.btn_toggle_view.blockSignals(True)
        self.btn_toggle_view.setChecked(False)
        self.btn_toggle_view.setEnabled(True)
        self.btn_toggle_view.setText("Ver original")
        self.btn_toggle_view.blockSignals(False)
        self.btn_save.setEnabled(True)
        self._render_current_page()
        self.statusBar().showMessage(
            f"Se reemplazaron {count} coincidencia(s). Revisa la vista previa antes de guardar."
        )

    def _on_toggle_view(self, checked: bool) -> None:
        self.show_original = checked
        self.btn_toggle_view.setText("Ver editado" if checked else "Ver original")
        self._render_current_page()

    def _save_pdf(self) -> None:
        if not self.preview_pdf_path:
            return

        if self.preview_dirty:
            answer = QMessageBox.question(
                self,
                "Cambios sin aplicar",
                "Modificaste la tabla después de la última vista previa.\n"
                "¿Deseas guardar la vista previa anterior de todos modos?",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No,
            )
            if answer != QMessageBox.StandardButton.Yes:
                return

        default_dir = os.path.dirname(self.input_pdf_path) if self.input_pdf_path else ""
        base = os.path.splitext(os.path.basename(self.input_pdf_path or "documento.pdf"))[0]
        suggested = os.path.join(default_dir, f"{base}_editado.pdf")

        dest, _ = QFileDialog.getSaveFileName(
            self, "Guardar PDF editado", suggested, "Archivos PDF (*.pdf)"
        )
        if not dest:
            return
        if not dest.lower().endswith(".pdf"):
            dest = f"{dest}.pdf"

        try:
            shutil.copyfile(self.preview_pdf_path, dest)
            self.statusBar().showMessage(f"PDF guardado en: {dest}")
            QMessageBox.information(self, "Guardado", f"Archivo guardado correctamente en:\n{dest}")
        except Exception as exc:
            QMessageBox.critical(self, "Error al guardar", str(exc))

    def _render_current_page(self) -> None:
        if self.show_original or not self.preview_pdf_path:
            path = self.input_pdf_path
        else:
            path = self.preview_pdf_path

        if not path or self.total_pages <= 0:
            self.preview_label.clear()
            self.preview_label.setText("Abre un PDF para ver su vista previa aquí.")
            self.page_label.setText("Página 0 / 0")
            self.btn_prev.setEnabled(False)
            self.btn_next.setEnabled(False)
            return

        try:
            png_bytes = render_page_png(path, self.current_page, zoom=self.zoom)
        except Exception as exc:
            QMessageBox.critical(self, "Error de vista previa", f"No se pudo renderizar la página:\n{exc}")
            return

        pix = QPixmap()
        pix.loadFromData(png_bytes, "PNG")
        self.preview_label.setPixmap(pix)
        mode = "Original" if path == self.input_pdf_path else "Editado"
        self.page_label.setText(f"Página {self.current_page + 1} / {self.total_pages} ({mode})")
        self.btn_prev.setEnabled(self.current_page > 0)
        self.btn_next.setEnabled(self.current_page < self.total_pages - 1)

    def _prev_page(self) -> None:
        if self.current_page > 0:
            self.current_page -= 1
            self._render_current_page()

    def _next_page(self) -> None:
        if self.current_page < self.total_pages - 1:
            self.current_page += 1
            self._render_current_page()

    def _change_zoom(self, delta: float) -> None:
        self.zoom = max(0.6, min(3.0, self.zoom + delta))
        self._render_current_page()

    def _cleanup_preview(self) -> None:
        if self.preview_pdf_path and os.path.exists(self.preview_pdf_path):
            try:
                os.remove(self.preview_pdf_path)
            except OSError:
                pass
        self.preview_pdf_path = None

    def closeEvent(self, event) -> None:  # noqa: N802
        for worker, wait_ms in ((self._models_worker, 1500), (self._propose_worker, 3000)):
            if worker is not None and worker.isRunning():
                worker.requestInterruption()
                if not worker.wait(wait_ms):
                    worker.terminate()
                    worker.wait(500)
        self._cleanup_preview()
        super().closeEvent(event)


def main() -> None:
    app = QApplication(sys.argv)
    window = MainWindow()
    window.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
