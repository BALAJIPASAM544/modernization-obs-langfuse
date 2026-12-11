"""Launch the local web UI for modernization inputs with background Langfuse tracing."""

import argparse
import threading
import webbrowser

from src.ui_server import create_ui_server


def main():
    parser = argparse.ArgumentParser(
        description="Run the AI Modernization Compliance input web UI."
    )
    parser.add_argument("--host", default="127.0.0.1", help="Bind address (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8080, help="Port to listen on (default: 8080)")
    parser.add_argument(
        "--no-browser",
        action="store_true",
        help="Do not automatically open the UI in the default web browser",
    )
    args = parser.parse_args()

    server = create_ui_server(host=args.host, port=args.port)
    actual_host, actual_port = server.server_address[:2]
    display_host = "127.0.0.1" if actual_host == "0.0.0.0" else actual_host
    url = f"http://{display_host}:{actual_port}"

    print(f"Modernization Compliance UI running at {url}")
    print("Press Ctrl+C to stop.")

    if not args.no_browser:
        threading.Timer(0.4, lambda: webbrowser.open(url)).start()

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down UI server...")
    finally:
        server.shutdown()
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
