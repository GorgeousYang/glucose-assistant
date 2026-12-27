"""Optional standalone local server for the decoupled Evaluation Report Card (default port 8508)."""
import os
import sys
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer

EVAL_DIR = os.path.dirname(os.path.abspath(__file__))


class EvalHandler(SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=EVAL_DIR, **kwargs)

    def do_GET(self):
        if self.path in ("/", ""):
            self.path = "/eval_report.html"
        return super().do_GET()

    def log_message(self, format, *args):
        pass


def main():
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8508
    server = ThreadingHTTPServer(("127.0.0.1", port), EvalHandler)
    print(f"GlycoBridge Standalone Eval Report running at http://localhost:{port}", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
