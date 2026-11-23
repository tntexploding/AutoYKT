"""Offline checks for the shared Rain Classroom traffic governor."""

import asyncio
from datetime import datetime, timezone
from email.utils import format_datetime
import random
import tempfile
import time
import unittest
from pathlib import Path

from aiohttp import web

from autoykt.server.client import (
    PlatformRateLimited,
    PlatformTransientError,
    RequestDeadlineExpired,
    YuketangClient,
)
from autoykt.server.config import ServerConfig, TrafficConfig
from autoykt.server.traffic import RequestGovernor, retry_after_seconds


class TrafficGovernorTest(unittest.IsolatedAsyncioTestCase):
    """Exercise pacing without waiting on wall-clock seconds."""

    async def test_token_bucket_is_global_and_serialized(self):
        clock = [0.0]
        starts = []
        waits = []

        def now():
            return clock[0]

        async def sleep(delay):
            waits.append(delay)
            clock[0] += delay

        policy = TrafficConfig(
            max_concurrency=2,
            requests_per_second=1,
            burst=1,
            jitter_ratio=0,
        )
        governor = RequestGovernor(
            policy, clock=now, sleeper=sleep, randomizer=random.Random(1)
        )

        async def request():
            async with governor.slot():
                starts.append(clock[0])

        await request()
        await request()
        self.assertEqual(starts[0], 0)
        self.assertAlmostEqual(starts[1], 1)
        self.assertEqual(waits, [1.0])

    async def test_retry_after_and_jitter_are_bounded(self):
        timestamp = 1_800_000_000
        http_date = format_datetime(
            datetime.fromtimestamp(timestamp, timezone.utc), usegmt=True
        )
        self.assertEqual(retry_after_seconds("5", now=timestamp), 5)
        self.assertEqual(retry_after_seconds(http_date, now=timestamp - 5), 5)
        self.assertEqual(retry_after_seconds("invalid"), 0)

        policy = TrafficConfig(jitter_ratio=0.2)
        governor = RequestGovernor(policy, randomizer=random.Random(7))
        delayed = governor.jitter(10)
        self.assertGreaterEqual(delayed, 10)
        self.assertLessEqual(delayed, 12)

    async def test_rate_limit_cooldown_escalates_and_caps(self):
        policy = TrafficConfig(
            jitter_ratio=0,
            rate_limit_cooldown_seconds=0.1,
            rate_limit_max_cooldown_seconds=0.3,
        )
        governor = RequestGovernor(policy, clock=lambda: 0)
        self.assertEqual(governor.observe(429, {}), 0.1)
        self.assertEqual(governor.observe(429, {}), 0.2)
        self.assertEqual(governor.observe(429, {}), 0.3)
        with self.assertRaises(ValueError):
            TrafficConfig(
                rate_limit_cooldown_seconds=2,
                rate_limit_max_cooldown_seconds=1,
            )


class GovernedClientTest(unittest.IsolatedAsyncioTestCase):
    """Verify retries and concurrency across local HTTP boundaries."""

    async def asyncSetUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.counts = {
            "get_429": 0,
            "get_503": 0,
            "post_503": 0,
            "post_429": 0,
            "image_503": 0,
        }
        self.active = 0
        self.max_active = 0
        app = web.Application()
        app.router.add_get("/get-429", self.get_429)
        app.router.add_get("/get-503", self.get_503)
        app.router.add_post("/post-503", self.post_503)
        app.router.add_post("/post-429", self.post_429)
        app.router.add_get("/image", self.image)
        app.router.add_get("/slow", self.slow)
        self.runner = web.AppRunner(app)
        await self.runner.setup()
        self.site = web.TCPSite(self.runner, "127.0.0.1", 0)
        await self.site.start()
        port = self.runner.addresses[0][1]
        self.origin = f"http://127.0.0.1:{port}"
        self.config = ServerConfig.model_validate(
            {
                "data_dir": self.temp.name,
                "platform": {
                    "base_url": self.origin,
                    "session_file": str(Path(self.temp.name) / "session.json"),
                    "traffic": {
                        "enabled": True,
                        "max_concurrency": 2,
                        "requests_per_second": 1000,
                        "burst": 10,
                        "retry_attempts": 2,
                        "retry_base_seconds": 0.001,
                        "retry_max_seconds": 0.003,
                        "jitter_ratio": 0,
                        "rate_limit_cooldown_seconds": 0.001,
                    },
                },
            }
        )
        self.client = YuketangClient(self.config)
        self.client.state["cookie"] = "sessionid=fixture"
        self.client.save_session()
        await self.client.__aenter__()

    async def asyncTearDown(self):
        await self.client.__aexit__()
        await self.runner.cleanup()

    async def get_429(self, _request):
        self.counts["get_429"] += 1
        if self.counts["get_429"] == 1:
            return web.json_response(
                {"code": 429}, status=429, headers={"Retry-After": "0"}
            )
        return web.json_response({"code": 0})

    async def get_503(self, _request):
        self.counts["get_503"] += 1
        if self.counts["get_503"] == 1:
            return web.Response(status=503)
        return web.json_response({"code": 0})

    async def post_503(self, _request):
        self.counts["post_503"] += 1
        return web.json_response({"code": 500}, status=503)

    async def post_429(self, _request):
        self.counts["post_429"] += 1
        return web.json_response({"code": 429}, status=429)

    async def image(self, _request):
        self.counts["image_503"] += 1
        if self.counts["image_503"] == 1:
            return web.Response(status=503)
        return web.Response(
            body=b"\x89PNG\r\n\x1a\nfixture",
            content_type="image/png",
        )

    async def slow(self, _request):
        self.active += 1
        self.max_active = max(self.max_active, self.active)
        try:
            await asyncio.sleep(0.03)
            return web.json_response({"code": 0})
        finally:
            self.active -= 1

    async def test_safe_reads_retry_transient_statuses(self):
        self.assertEqual(
            await self.client.request("GET", "/get-429"), {"code": 0}
        )
        self.assertEqual(
            await self.client.request("GET", "/get-503"), {"code": 0}
        )
        self.assertEqual(self.counts["get_429"], 2)
        self.assertEqual(self.counts["get_503"], 2)

    async def test_writes_are_not_replayed_after_uncertain_statuses(self):
        with self.assertRaises(PlatformTransientError):
            await self.client.request("POST", "/post-503", json={"answer": "A"})
        with self.assertRaises(PlatformRateLimited):
            await self.client.request("POST", "/post-429", json={"answer": "B"})
        self.assertEqual(self.counts["post_503"], 1)
        self.assertEqual(self.counts["post_429"], 1)

    async def test_concurrent_requests_share_one_concurrency_limit(self):
        await asyncio.gather(
            *(self.client.request("GET", "/slow") for _ in range(5))
        )
        self.assertEqual(self.max_active, 2)

    async def test_byte_fetches_use_the_same_retry_policy(self):
        data = await self.client.fetch_bytes(self.origin + "/image")
        self.assertTrue(data.startswith(b"\x89PNG"))
        self.assertEqual(self.counts["image_503"], 2)

    async def test_cooldown_never_sends_past_hard_deadline(self):
        self.client.traffic.observe(429, {"Retry-After": "0.03"})
        with self.assertRaises(RequestDeadlineExpired):
            await self.client.request(
                "GET",
                "/slow",
                deadline_timestamp=time.time() + 0.005,
            )
        self.assertEqual(self.max_active, 0)


if __name__ == "__main__":
    unittest.main()
