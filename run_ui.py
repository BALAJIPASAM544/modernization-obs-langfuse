"""Launch the local web UI for modernization inputs with background Langfuse tracing."""

import argparse
import threading
import webbrowser

from src.config import get_settings
from src.logging_config import configure_logging, get_logger
from src.ui_server import create_ui_server

logger = get_logger(__name__)


def main():
    configure_logging()
    settings = get_settings()
    parser = argparse.ArgumentParser(
        description="Run the AI Modernization Compliance input web UI."
    )
    parser.add_argument(
        "--host",
        default=settings.ui_host,
        help=f"Bind address (default from UI_HOST: {settings.ui_host})",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=settings.ui_port,
        help=f"Port to listen on (default from UI_PORT: {settings.ui_port})",
    )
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
    print(f"OpenAPI docs available at {url}/docs")
    print("Press Ctrl+C to stop.")
    logger.info("UI server listening", extra={"url": url, "host": actual_host, "port": actual_port})

    if not args.no_browser:
        threading.Timer(0.4, lambda: webbrowser.open(url)).start()

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        logger.info("Shutting down UI server")
        print("\nShutting down UI server...")
    finally:
        server.shutdown()
        server.server_close()
        server.job_manager.shutdown(wait=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
