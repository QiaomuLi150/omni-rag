"""Opt-in M17-B process guard: only the existing reader service may be contacted."""
import socket

_Socket = socket.socket
_DENY = frozenset({6333,6334,8000,8001,8002,8004})


class ReaderOnlySocket(_Socket):
    def connect(self,address):
        if isinstance(address,tuple) and len(address)>1 and int(address[1]) in _DENY:
            raise ConnectionRefusedError('M17-B frozen-reader guard blocked service '+str(address[1]))
        return super().connect(address)

    def connect_ex(self,address):
        if isinstance(address,tuple) and len(address)>1 and int(address[1]) in _DENY:
            return 111
        return super().connect_ex(address)


socket.socket=ReaderOnlySocket
