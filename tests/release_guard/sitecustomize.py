"""Network guard for offline test runs, loaded through PYTHONPATH (children inherit it).

Denies every non-loopback connection, and every loopback port that already had a
listener when the run started (services on this machine).  The ports are read
once, when the run starts: a fixed list would refuse a test's own fake server
whenever the system happened to give it one of the listed ports.  A port that
this process starts listening on is its own server and is opened again, so a
port freed by another program and reused by a test is not refused.
"""
import ipaddress
import os
import socket

_MARK = "MMR_TEST_BLOCKED_PORTS"
# The project's service ports stay closed even when nothing is listening yet.
_SERVICES = {6333, 6334, 8000, 8001, 8002, 8003, 8004, 8011, 8170}


def _listening():
    found = set()
    for table in ("/proc/net/tcp", "/proc/net/tcp6"):
        try:
            with open(table) as handle:
                next(handle, None)
                for line in handle:
                    fields = line.split()
                    if len(fields) > 3 and fields[3] == "0A":  # LISTEN
                        found.add(int(fields[1].rsplit(":", 1)[1], 16))
        except OSError:
            pass
    return found


if _MARK not in os.environ:
    os.environ[_MARK] = ",".join(str(port) for port in sorted(_listening()))
_BLOCKED = _SERVICES | {int(port) for port in os.environ[_MARK].split(",") if port}


def _denied(address):
    if not isinstance(address, tuple) or len(address) < 2:
        return False  # unix sockets
    host, port = str(address[0]), address[1]
    if port in _BLOCKED:
        return True
    try:
        return not ipaddress.ip_address(host.split("%")[0]).is_loopback
    except ValueError:
        return host != "localhost"


_connect, _connect_ex = socket.socket.connect, socket.socket.connect_ex


def _guarded_connect(sock, address):
    if _denied(address):
        raise ConnectionRefusedError(f"test network guard: connection to port {address[1]} denied")
    return _connect(sock, address)


def _guarded_connect_ex(sock, address):
    return 111 if _denied(address) else _connect_ex(sock, address)


_listen = socket.socket.listen


def _tracked_listen(sock, *args):
    _listen(sock, *args)
    if sock.family in (socket.AF_INET, socket.AF_INET6):
        port = sock.getsockname()[1]
        if port not in _SERVICES:
            _BLOCKED.discard(port)


socket.socket.listen = _tracked_listen
socket.socket.connect = _guarded_connect
socket.socket.connect_ex = _guarded_connect_ex
