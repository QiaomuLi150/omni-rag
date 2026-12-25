"""Federated Omni-RAG front door, MVP v0: one backend per request (see ``dispatch``), one evidence and response shape (see ``evidence``).  M4 adds one explicit exception: a request that names its
``channels`` runs the two-channel workflow of ``multichannel`` (document evidence from the live backend + audio/video evidence from the lecture backend).

This package only wires the existing live gateway controller and the lecture pipeline together; it changes neither.  Nothing here imports a model client, opens a connection or reads
a setting at import time.
"""

SYSTEM_LABEL = "Federated MVP v0 (one backend per request; cross-backend retrieval and evidence fusion only in the explicit M4 two-channel workflow: document + lecture)"
