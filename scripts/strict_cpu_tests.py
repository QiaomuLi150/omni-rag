"""Run pytest with shared service endpoints blocked, preserving ephemeral fake ports."""
import socket
import sys
import pytest

BLOCKED={8000,8001,8002,8003,8004,8011,6333,6334}
_connect=socket.socket.connect
_connect_ex=socket.socket.connect_ex
def guard(original):
    def wrapped(sock,address,*args,**kwargs):
        if isinstance(address,tuple) and len(address)>1 and address[1] in BLOCKED:
            raise ConnectionRefusedError('strict CPU test guard blocked shared service port')
        return original(sock,address,*args,**kwargs)
    return wrapped
socket.socket.connect=guard(_connect)
socket.socket.connect_ex=guard(_connect_ex)
if __name__=='__main__':
    raise SystemExit(pytest.main(sys.argv[1:]))
