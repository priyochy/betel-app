import os
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import threading
import time
import socket
import webview
from werkzeug.serving import make_server
import app as web_app

HOST, PORT = "127.0.0.1", 5000

def serve():
    server = make_server(HOST, PORT, web_app.app, threaded=True)
    server.serve_forever()

if __name__ == "__main__":
    thread = threading.Thread(target=serve, daemon=True)
    thread.start()
    for _ in range(120):
        try:
            with socket.create_connection((HOST, PORT), timeout=1):
                break
        except OSError:
            time.sleep(1)
    else:
        raise RuntimeError("The local application server did not start.")
    webview.create_window(
        "Betel Leaf Infection Detector",
        f"http://{HOST}:{PORT}",
        width=1280,
        height=850,
        min_size=(900, 650),
    )
    webview.start()
