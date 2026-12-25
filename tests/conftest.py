"""Repository-wide test safety defaults.

Tests marked ``serving`` require the shared local inference services.  They are
never part of the normal CPU suite: an operator must explicitly pass
``--run-serving``.  This is intentionally a test-runner policy rather than a
runtime configuration change.
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import contextlib
import inspect
import queue
import sys
import threading
import time

import anyio.from_thread
import pytest


class _QueuePumpedPortal:
    """Small TestClient portal fallback for this venv's broken thread wakeup.

    The configured environment can create a worker-thread event loop, but its
    selector wakeup does not respond to ``call_soon_threadsafe``.  AnyIO's
    ``BlockingPortal`` therefore accepts the portal and then never executes a
    submitted call.  A short loop-thread queue poll preserves Starlette's
    startup/shutdown and request lifecycle without changing application code.
    """

    def __init__(self) -> None:
        self._loop: asyncio.AbstractEventLoop | None = None
        self._thread: threading.Thread | None = None
        self._ready = threading.Event()
        self._stop_requested = False
        self._drain_until = 0.0
        self._queue: queue.Queue[tuple[object, tuple[object, ...], dict[str, object], concurrent.futures.Future[object] | None]] = queue.Queue()

    def __enter__(self) -> "_QueuePumpedPortal":
        def run() -> None:
            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)
            self._loop = loop

            def pump() -> None:
                while True:
                    try:
                        func, args, kwargs, future = self._queue.get_nowait()
                    except queue.Empty:
                        break
                    if func is None:
                        self._stop_requested = True
                        continue
                    task = loop.create_task(self._invoke(func, *args, **kwargs))

                    def complete(done: asyncio.Future[object], target=future) -> None:
                        if target is None or target.done():
                            return
                        try:
                            target.set_result(done.result())
                        except BaseException as exc:  # pragma: no cover - exercised by route errors
                            target.set_exception(exc)

                    task.add_done_callback(complete)
                if self._stop_requested:
                    pending = [task for task in asyncio.all_tasks(loop) if task is not asyncio.current_task(loop) and not task.done()]
                    now = time.monotonic()
                    if not pending or now >= self._drain_until:
                        for task in pending:
                            task.cancel()
                        loop.stop()
                    else:
                        loop.call_later(0.001, pump)
                else:
                    loop.call_later(0.001, pump)

            self._ready.set()
            loop.call_later(0.001, pump)
            loop.run_forever()
            loop.run_until_complete(loop.shutdown_asyncgens())
            loop.close()

        self._thread = threading.Thread(target=run, name="omni-test-portal", daemon=True)
        self._thread.start()
        if not self._ready.wait(5.0):
            raise RuntimeError("test portal loop did not start")
        return self

    async def _invoke(self, func: object, *args: object, **kwargs: object) -> object:
        value = func(*args, **kwargs)  # type: ignore[operator]
        return await value if inspect.isawaitable(value) else value

    def call(self, func: object, *args: object) -> object:
        future: concurrent.futures.Future[object] = concurrent.futures.Future()
        self._queue.put((func, args, {}, future))
        return future.result(timeout=120.0)

    def start_task_soon(self, func: object, *args: object, name: object = None) -> concurrent.futures.Future[object]:
        future: concurrent.futures.Future[object] = concurrent.futures.Future()
        self._queue.put((func, args, {}, future))
        return future

    def start_task(self, func: object, *args: object, name: object = None) -> tuple[concurrent.futures.Future[object], object]:
        started: concurrent.futures.Future[object] = concurrent.futures.Future()
        result: concurrent.futures.Future[object] = concurrent.futures.Future()

        class TaskStatus:
            def started(self, value: object = None) -> None:
                if not started.done():
                    started.set_result(value)

        self._queue.put((func, args, {"task_status": TaskStatus()}, result))
        result.add_done_callback(lambda done: (not started.done()) and started.set_exception(done.exception() or RuntimeError("task exited before started")))
        return result, started.result(timeout=120.0)

    def __exit__(self, *args: object) -> None:
        self._drain_until = time.monotonic() + 5.0
        self._queue.put((None, (), {}, None))
        # Starlette creates a short-lived portal for an unscoped TestClient
        # request.  Do not make that request wait for deliberately detached
        # application work (for example a timed-out backend worker); the
        # portal thread keeps pumping until that work finishes or the bounded
        # drain deadline cancels it.


@contextlib.contextmanager
def _queue_pumped_portal(**kwargs: object):
    portal = _QueuePumpedPortal()
    with portal:
        yield portal


# This is a test-harness repair only.  Production application code continues
# to use the installed AnyIO/Starlette stack unchanged.
anyio.from_thread.start_blocking_portal = _queue_pumped_portal


def pytest_addoption(parser: pytest.Parser) -> None:
    parser.addoption(
        "--run-serving",
        action="store_true",
        default=False,
        help="run tests marked serving (may call shared local model services)",
    )


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    if config.getoption("--run-serving"):
        return
    skip = pytest.mark.skip(reason="serving test; pass --run-serving explicitly")
    for item in items:
        if "serving" in item.keywords:
            item.add_marker(skip)


_SINGLETONS = (("api.dependencies", "_agent_instance"), ("src.gateway.production_controller", "_controller_instance"))


@pytest.fixture(autouse=True)
def restore_process_singletons():
    """A test that injects a mock agent or controller must not leave it for the next test."""
    saved = [getattr(sys.modules.get(module), name, None) for module, name in _SINGLETONS]
    yield
    for (module, name), value in zip(_SINGLETONS, saved):
        if module in sys.modules:
            setattr(sys.modules[module], name, value)
