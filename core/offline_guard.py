"""Offline guard: blocks any network connection that leaves this computer.

When enabled, only loopback addresses (localhost / 127.0.0.1 / ::1) and UNIX sockets
are allowed. Any attempt to reach the internet raises OfflineModeError. This is how
the project proves it makes no hidden network calls.
"""
from __future__ import annotations

import ipaddress
import socket
import threading
from typing import Any

_ORIGINALS = {}
_ENABLED = False
_STATE_LOCK = threading.RLock()
_ALLOWED_HOSTS = {"localhost", "127.0.0.1", "::1", "0.0.0.0", "", "ip6-localhost"}


class OfflineModeError(ConnectionError):
    """Raised when code tries to open a non-local network connection in offline mode."""


def _is_local_host(host: Any) -> bool:
    if host is None:
        return True
    if isinstance(host, bytes):
        host = host.decode(errors="ignore")
    host = str(host).strip().lower()
    if host in _ALLOWED_HOSTS:
        return True
    try:
        ip = ipaddress.ip_address(host)
        return ip.is_loopback or ip.is_unspecified
    except ValueError:
        return False


def _check_address(address: Any) -> None:
    if isinstance(address, (tuple, list)) and address:
        host = address[0]
    elif isinstance(address, (str, bytes)):
        return                       # UNIX socket path
    else:
        host = address
    if not _is_local_host(host):
        raise OfflineModeError(
            f"Offline mode blocked a network connection to '{host}'. "
            "EYES OF THE DEVIL runs fully locally. Turn the guard off in Settings only if you must.")


def enable() -> None:
    """Install the guard (idempotent).

    Streamlit runs each browser session's script on its own thread, so enable() can be
    called concurrently. Without the lock, two threads can both pass the _ENABLED check;
    the second then stores the first one's wrapper as the "original", and every later
    connect recurses into itself until RecursionError - including loopback, and it
    survives disable().
    """
    global _ENABLED
    with _STATE_LOCK:
        if _ENABLED:
            return
        _ORIGINALS["connect"] = socket.socket.connect
        _ORIGINALS["connect_ex"] = socket.socket.connect_ex
        _ORIGINALS["getaddrinfo"] = socket.getaddrinfo
        _ORIGINALS["sendto"] = socket.socket.sendto

        def guarded_connect(self, address):
            _check_address(address)
            return _ORIGINALS["connect"](self, address)

        def guarded_connect_ex(self, address):
            _check_address(address)
            return _ORIGINALS["connect_ex"](self, address)

        def guarded_getaddrinfo(host, *args, **kwargs):
            if not _is_local_host(host):
                raise OfflineModeError(f"Offline mode blocked a DNS lookup for '{host}'.")
            return _ORIGINALS["getaddrinfo"](host, *args, **kwargs)

        def guarded_sendto(self, *args):
            # UDP on an unconnected socket never calls connect(), so without this a packet
            # could leave the machine while the guard reports that it is enabled.
            if len(args) >= 2:
                _check_address(args[-1])
            return _ORIGINALS["sendto"](self, *args)

        socket.socket.connect = guarded_connect          # type: ignore[assignment]
        socket.socket.connect_ex = guarded_connect_ex    # type: ignore[assignment]
        socket.getaddrinfo = guarded_getaddrinfo         # type: ignore[assignment]
        socket.socket.sendto = guarded_sendto            # type: ignore[assignment]
        _ENABLED = True


def disable() -> None:
    """Remove the guard (used by tests and the Settings page)."""
    global _ENABLED
    with _STATE_LOCK:
        if not _ENABLED:
            return
        socket.socket.connect = _ORIGINALS["connect"]
        socket.socket.connect_ex = _ORIGINALS["connect_ex"]
        socket.getaddrinfo = _ORIGINALS["getaddrinfo"]
        socket.socket.sendto = _ORIGINALS["sendto"]
        _ENABLED = False


def is_enabled() -> bool:
    return _ENABLED
