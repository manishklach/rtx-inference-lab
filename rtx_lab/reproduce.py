"""Run the same HTTP benchmark against an ephemeral loopback GPU server."""

import socket
import threading
import time


def reproduce(args):
    import uvicorn
    from .benchmark import run
    from .gpu import Decoder
    from .serving import create_app

    app = create_app(lambda: Decoder(True), enable_suffix=True)
    server = uvicorn.Server(uvicorn.Config(app, log_level="warning"))
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        args.url = f"http://127.0.0.1:{sock.getsockname()[1]}"
        thread = threading.Thread(target=server.run, kwargs={"sockets": [sock]})
        thread.start()
        try:
            while not server.started:
                if not thread.is_alive():
                    raise RuntimeError(
                        "The GPU server failed to start; see the startup log"
                    )
                time.sleep(0.1)
            run(args)
        finally:
            server.should_exit = True
            thread.join()
