"""SeisFrame Studio: start the program (run this file, from PyCharm or PowerShell).

    & "$env:USERPROFILE\\anaconda3\\envs\\OpPy\\python.exe" -X utf8 -B studio.py
    options: --checkpoint PATH (any SeisFrame-LSTM checkpoint with its config.json), --port N, --no-window

Starts the local server on 127.0.0.1 and opens the program in its own window (Microsoft Edge in app mode; the default
browser when Edge is not found). Stop with Ctrl+C or the Stop button.
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import threading
import webbrowser
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")

EDGE = (Path(os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)")) / "Microsoft" / "Edge" / "Application" / "msedge.exe",
        Path(os.environ.get("ProgramFiles", r"C:\Program Files")) / "Microsoft" / "Edge" / "Application" / "msedge.exe")


def open_window(url):
    edge = next((p for p in EDGE if p.exists()), None) or (shutil.which("msedge") and Path(shutil.which("msedge")))
    if edge:
        subprocess.Popen([str(edge), f"--app={url}", "--window-size=1680,1020", "--new-window"])
    else:
        webbrowser.open(url)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--port", type=int)
    parser.add_argument("--no-window", action="store_true")
    args = parser.parse_args(argv)
    from seisframe_studio import paths
    from seisframe_studio.server import serve
    paths.quiet_process()
    server, state, url = serve(args.checkpoint, args.port)
    print(f"SeisFrame Studio at {url}  model {state.checkpoint.parent.name}/{state.checkpoint.name}  "
          f"({len(state.inventory.train_designs)} training + {len(state.inventory.validation_designs)} validation"
          f" + {len(state.inventory.test_designs)} test buildings)",
          flush=True)
    if not args.no_window:
        threading.Timer(0.5, open_window, args=(url,)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        print("stopped", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
