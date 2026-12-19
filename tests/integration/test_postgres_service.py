import os
import socket
import struct
from urllib.parse import urlparse

import pytest

pytestmark = pytest.mark.integration


def test_postgres_accepts_startup_message() -> None:
    database_url = os.environ.get(
        "DATABASE_URL",
        "postgresql://raaag:replace-this-password@127.0.0.1:5432/raaag",
    )
    database = urlparse(database_url)
    user = database.username or "raaag"
    dbname = database.path.lstrip("/") or "raaag"
    parameters = f"user\0{user}\0database\0{dbname}\0\0".encode()
    startup_message = struct.pack("!II", 8 + len(parameters), 196608) + parameters

    with socket.create_connection(
        (database.hostname or "127.0.0.1", database.port or 5432),
        timeout=5,
    ) as connection:
        connection.sendall(startup_message)
        assert connection.recv(1) == b"R"
