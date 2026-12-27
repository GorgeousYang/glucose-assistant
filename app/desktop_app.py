"""
Standalone Windows Desktop Launcher for 血糖小助手 (pywebview / WebView2 + embedded HTTP server).
Runs without requiring an external browser or pre-installed Python when packaged with PyInstaller.
"""
import ctypes
import os
import re
import sys
import threading
import time
import urllib.request

# Ensure source root is importable when running un-frozen
if not getattr(sys, "frozen", False):
    _src_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    if _src_root not in sys.path:
        sys.path.insert(0, _src_root)

import webview

from app.web_server import DATA_DIR, start_background_server


def _init_windows_dpi_and_appid() -> None:
    if sys.platform != "win32":
        return
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(1)
    except Exception:
        try:
            ctypes.windll.user32.SetProcessDPIAware()
        except Exception:
            pass
    try:
        ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("GlycoBridge.Desktop.App")
    except Exception:
        pass


def _sanitize_pdf_metadata(pdf_path: str) -> None:
    """Best-effort pure-stdlib scrubber: set /Author to gorgeous and blank tool traces."""
    try:
        with open(pdf_path, "rb") as f:
            raw = f.read()
        info_match = re.search(rb"/Info\s+(\d+)\s+(\d+)\s+R", raw)
        if not info_match:
            return
        obj_num = int(info_match.group(1))
        gen_num = int(info_match.group(2))
        new_info = (
            f"\n{obj_num} {gen_num} obj\n"
            "<< /Author (gorgeous) /Title () /Subject () /Keywords () /Creator () /Producer () >>\n"
            "endobj\n"
        ).encode("latin-1")
        # Append an incremental update only if standard xref table is present
        startxref_m = re.search(rb"startxref\s+(\d+)\s+%%EOF\s*$", raw)
        if not startxref_m or b"\nxref\n" not in raw:
            return
        prev_xref = int(startxref_m.group(1))
        trailer_m = re.search(rb"trailer\s*<<(.*?)>>\s*startxref", raw, re.S)
        if not trailer_m:
            return
        trailer_body = trailer_m.group(1)
        size_m = re.search(rb"/Size\s+(\d+)", trailer_body)
        root_m = re.search(rb"/Root\s+(\d+\s+\d+\s+R)", trailer_body)
        if not size_m or not root_m:
            return
        size_val = max(int(size_m.group(1)), obj_num + 1)
        root_ref = root_m.group(1)
        obj_offset = len(raw) + 1  # skip leading \n
        xref_offset = len(raw) + len(new_info)
        xref_block = (
            "xref\n"
            f"{obj_num} 1\n"
            f"{obj_offset:010d} {gen_num:05d} n \n"
            "trailer\n"
            f"<< /Size {size_val} /Root {root_ref.decode('latin-1')} /Info {obj_num} {gen_num} R /Prev {prev_xref} >>\n"
            "startxref\n"
            f"{xref_offset}\n"
            "%%EOF\n"
        ).encode("latin-1")
        with open(pdf_path, "wb") as f:
            f.write(raw + new_info + xref_block)
    except Exception:
        pass


class DesktopApi:
    def __init__(self):
        self._window = None

    def set_window(self, window) -> None:
        self._window = window

    def save_markdown(self, filename: str, content: str) -> bool:
        if not self._window:
            return False
        dialog_enum = getattr(webview, "FileDialog", None)
        save_mode = dialog_enum.SAVE if dialog_enum is not None else getattr(webview, "SAVE_DIALOG", 30)
        res = self._window.create_file_dialog(
            save_mode,
            save_filename=filename or "brief.md",
            file_types=("Markdown (*.md)", "All files (*.*)"),
        )
        if not res:
            return False
        target_path = res[0] if isinstance(res, (list, tuple)) else str(res)
        if not target_path:
            return False
        with open(target_path, "w", encoding="utf-8") as f:
            f.write(content or "")
        return True

    def save_overview_pdf(self, filename: str) -> bool:
        if not self._window:
            return False
        dialog_enum = getattr(webview, "FileDialog", None)
        save_mode = dialog_enum.SAVE if dialog_enum is not None else getattr(webview, "SAVE_DIALOG", 30)
        res = self._window.create_file_dialog(
            save_mode,
            save_filename=filename or "血糖概览报告.pdf",
            file_types=("PDF (*.pdf)", "All files (*.*)"),
        )
        if not res:
            return False
        target_path = res[0] if isinstance(res, (list, tuple)) else str(res)
        if not target_path:
            return False
        if not target_path.lower().endswith(".pdf"):
            target_path += ".pdf"

        try:
            import clr
            from System import Action

            form = self._window.native
            wv = form.browser.webview
            done = threading.Event()
            holder = {"ok": False, "err": None}

            def _start_print():
                try:
                    core = wv.CoreWebView2
                    settings = core.Environment.CreatePrintSettings()
                    # A4 in inches: 8.27 x 11.69
                    settings.PageWidth = 8.27
                    settings.PageHeight = 11.69
                    settings.MarginTop = 0.45
                    settings.MarginBottom = 0.45
                    settings.MarginLeft = 0.45
                    settings.MarginRight = 0.45
                    settings.ShouldPrintBackgrounds = True
                    settings.ShouldPrintHeaderAndFooter = False
                    task = core.PrintToPdfAsync(target_path, settings)

                    def _poll_task():
                        try:
                            while not task.IsCompleted:
                                time.sleep(0.05)
                            if task.IsFaulted or task.IsCanceled:
                                holder["ok"] = False
                            else:
                                holder["ok"] = bool(task.Result)
                        except Exception as ex:
                            holder["err"] = ex
                        finally:
                            done.set()

                    threading.Thread(target=_poll_task, daemon=True).start()
                except Exception as ex:
                    holder["err"] = ex
                    done.set()

            form.Invoke(Action(_start_print))
            done.wait(timeout=20.0)
            if holder["ok"] and os.path.exists(target_path):
                _sanitize_pdf_metadata(target_path)
                return True
            return False
        except Exception:
            return False


def _wait_for_server(port: int, timeout_sec: float = 5.0) -> None:
    deadline = time.time() + timeout_sec
    url = f"http://127.0.0.1:{port}/api/datasets"
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=1.0) as resp:
                if resp.status == 200:
                    return
        except Exception:
            time.sleep(0.1)


def main() -> None:
    _init_windows_dpi_and_appid()
    server, port = start_background_server(18507)
    _wait_for_server(port, timeout_sec=5.0)

    storage_dir = os.path.join(DATA_DIR, "webview_storage")
    os.makedirs(storage_dir, exist_ok=True)

    api = DesktopApi()
    window = webview.create_window(
        "血糖小助手",
        f"http://127.0.0.1:{port}/",
        width=1320,
        height=860,
        min_size=(960, 640),
        js_api=api,
    )
    api.set_window(window)

    try:
        webview.start(gui="edgechromium", private_mode=False, storage_path=storage_dir)
    finally:
        try:
            server.shutdown()
            server.server_close()
        except Exception:
            pass


if __name__ == "__main__":
    main()
