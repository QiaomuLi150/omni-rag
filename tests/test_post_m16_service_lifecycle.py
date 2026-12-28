"""Exercise the real launcher with CPU-only stand-ins, never a model service."""
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time


def _comm_becomes(pid, name, timeout=5.0):
    deadline = time.monotonic() + timeout
    comm = Path(f'/proc/{pid}/comm')
    while True:
        if comm.exists() and comm.read_text().strip() == name:
            return True
        if time.monotonic() >= deadline:
            return False
        time.sleep(0.05)


def test_launcher_records_detached_service_that_survives_launcher_exit(tmp_path):
    repo = Path(__file__).resolve().parents[1]
    deploy = tmp_path / 'deploy/minicpmo45'
    deploy.mkdir(parents=True)
    for name in ['start.sh', 'common.sh']:
        shutil.copyfile(repo / 'deploy/minicpmo45' / name, deploy / name)
    binary = tmp_path / 'fake/bin'
    binary.mkdir(parents=True)
    stubs = {
        'nvidia-smi': '#!/bin/sh\necho "5, 80000"\n',
        'ss': '#!/bin/sh\nexit 0\n',
        'curl': '#!/bin/sh\ncase "$*" in *-w*) printf 200;; *) echo "{}";; esac\n',
        'python': '#!/bin/sh\nif [ "$1" = "-m" ]; then exec '+sys.executable+' "$@"; fi\nexec sleep 30\n',
    }
    for name, body in stubs.items():
        path = binary / name
        path.write_text(body)
        path.chmod(0o755)
    env = dict(os.environ, PATH=str(binary)+':'+os.environ['PATH'], MINICPMO_VENV=str(tmp_path/'fake'), TARGET_PHYSICAL_GPU='5', MINICPMO_PORT='8004')
    result = subprocess.run(['bash',str(deploy/'start.sh')],env=env,capture_output=True,text=True,timeout=10)
    pidfile=tmp_path/'runtime/minicpmo45.pid'
    pid=int(pidfile.read_text()) if pidfile.exists() else None
    try:
        assert result.returncode == 0, result.stdout+result.stderr
        assert pid is not None
        # The stub `python` replaces itself with `sleep`; on a busy runner the pid can still
        # show the stub's name for a moment after start.sh returns, so wait for the exec.
        assert _comm_becomes(pid, 'sleep'), Path(f'/proc/{pid}/comm').read_text().strip()
        assert os.getsid(pid)==pid
        assert os.getpgid(pid)==pid
        assert 'minimum 28672 MiB' in result.stdout
    finally:
        if pid and Path(f'/proc/{pid}/comm').exists() and Path(f'/proc/{pid}/comm').read_text().strip()=='sleep':
            os.kill(pid,signal.SIGTERM)
