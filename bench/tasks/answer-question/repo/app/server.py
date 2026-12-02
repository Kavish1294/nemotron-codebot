import http.server

from app.settings import BASE_PORT, PORT_OFFSET


def port():
    return BASE_PORT + PORT_OFFSET


def serve():
    http.server.HTTPServer(("", port()), http.server.SimpleHTTPRequestHandler).serve_forever()
