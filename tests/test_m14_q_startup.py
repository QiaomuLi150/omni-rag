"""M14-Q startup/lifespan smoke tests with no external services."""

from __future__ import annotations

import asyncio
import time


def test_real_omni_lifespan_starts_and_shuts_down_without_search_stack_or_services():
    from api.omni_app import create_app

    app = create_app(executors={}, load_env=False)

    async def exercise():
        started = time.perf_counter()
        async with asyncio.timeout(3.0):
            async with app.router.lifespan_context(app):
                startup_ms = (time.perf_counter() - started) * 1000.0
                assert startup_ms < 1000.0
        return startup_ms

    startup_ms = asyncio.run(exercise())
    assert startup_ms >= 0.0
