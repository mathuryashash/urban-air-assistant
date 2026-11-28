"""Tests for the rate limiter and the Gemini advice cache (external calls mocked)."""

import json
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi.testclient import TestClient

from app import gemini, main
from app.ratelimit import RateLimiter


def test_rate_limiter_blocks_after_limit_and_recovers():
    limiter = RateLimiter(limit=2, window=10.0)
    assert limiter.allow("a", now=0.0)
    assert limiter.allow("a", now=1.0)
    assert not limiter.allow("a", now=2.0)
    assert limiter.allow("b", now=2.0)  # other clients are unaffected
    assert limiter.allow("a", now=11.0)  # old hits left the window


def test_api_returns_429_when_over_limit():
    original = main.rate_limiter
    main.rate_limiter = RateLimiter(limit=1, window=60.0)
    try:
        client = TestClient(main.app)
        body = {"city": "Delhi"}
        assert client.post("/api/location", json=body).status_code != 429
        resp = client.post("/api/location", json=body)
        assert resp.status_code == 429
        assert resp.headers["Retry-After"] == "60"
        assert client.get("/api/health").status_code == 200  # health is never limited
    finally:
        main.rate_limiter = original


@pytest.mark.asyncio
async def test_gemini_advice_is_cached_for_identical_input():
    gemini._advice_cache.clear()
    payload = {
        "health_summary": "s",
        "recommended_routine": "r",
        "sustainable_alternatives": ["a"],
        "immediate_actions": ["i"],
    }
    response = MagicMock()
    response.status_code = 200
    response.raise_for_status = MagicMock()
    response.json.return_value = {
        "candidates": [{"content": {"parts": [{"text": json.dumps(payload)}]}}]
    }
    post = AsyncMock(return_value=response)
    client = MagicMock()
    client.post = post
    with patch("app.gemini.httpx.AsyncClient") as cls:
        cls.return_value.__aenter__ = AsyncMock(return_value=client)
        cls.return_value.__aexit__ = AsyncMock(return_value=None)
        kwargs = {
            "aqi_band": "Unhealthy",
            "risk_score": 70,
            "lifestyle": {},
            "vulnerable_groups": ["children"],
            "impact_data": {},
            "api_key": "test-key",
        }
        first = await gemini.generate_routine_with_gemini(**kwargs)
        second = await gemini.generate_routine_with_gemini(**kwargs)
    assert first == second
    assert post.await_count == 1
    gemini._advice_cache.clear()
