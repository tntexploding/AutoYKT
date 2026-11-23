"""Offline tests for durable workbench notification publication."""

from contextlib import redirect_stdout
from datetime import datetime, timedelta, timezone
import io
import json
import os
import tempfile
import time
import unittest
from unittest.mock import patch
from uuid import uuid4

from aiohttp import web

from autoykt.server.config import ServerConfig, WorkbenchNotificationConfig
from autoykt.server.cli import build_parser, execute
from autoykt.server.events import EventWriter
from autoykt.server.notifications import (
    WorkbenchNotificationPublisher,
    workbench_message,
)


def notification_event(kind="question_detected", **payload):
    return {
        "schema_version": 1,
        "event_id": uuid4().hex,
        "type": kind,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "domain": "https://changjiang.yuketang.cn",
        "payload": payload,
    }


class WorkbenchPublisherTest(unittest.IsolatedAsyncioTestCase):
    """Exercise the documented HTTP contract on loopback only."""

    async def asyncSetUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.responses = []
        self.publications = []
        self.webhooks = []
        app = web.Application()
        app.router.add_post("/publish", self.publish)
        app.router.add_post("/events", self.webhook)
        self.runner = web.AppRunner(app)
        await self.runner.setup()
        await web.TCPSite(self.runner, "127.0.0.1", 0).start()
        self.addAsyncCleanup(self.runner.cleanup)
        self.origin = f"http://127.0.0.1:{self.runner.addresses[0][1]}"
        env = patch.dict(
            os.environ, {"AUTOYKT_TEST_NOTIFICATION_TOKEN": "wbn_fixture"}
        )
        env.start()
        self.addCleanup(env.stop)
        self.config = ServerConfig.model_validate(
            {
                "data_dir": self.temp.name,
                "platform": {
                    "base_url": "https://changjiang.yuketang.cn",
                    "session_file": os.path.join(
                        self.temp.name, "session.json"
                    ),
                    "traffic": {"enabled": False},
                },
                "workbench_notifications": {
                    "enabled": True,
                    "base_url": self.origin,
                    "endpoint": "/publish",
                    "token_env": "AUTOYKT_TEST_NOTIFICATION_TOKEN",
                    "timeout_seconds": 1,
                    "attempts": 3,
                    "retry_base_seconds": 0.001,
                    "retry_max_seconds": 0.003,
                    "jitter_ratio": 0,
                    "queue_size": 20,
                    "retention_seconds": 3600,
                    "events": [
                        "notification_test",
                        "question_detected",
                        "lesson_disconnected",
                        "login_required",
                        "answer_ready",
                        "submission_result",
                        "classroom_entry_result",
                        "lesson_finished",
                    ],
                },
            }
        )

    async def publish(self, request):
        payload = await request.json()
        self.publications.append(
            {
                "payload": payload,
                "headers": dict(request.headers),
            }
        )
        if self.responses:
            status, body, headers = self.responses.pop(0)
            return web.json_response(body, status=status, headers=headers)
        return web.json_response(
            {
                "created": True,
                "notification": {
                    "id": str(uuid4()),
                    "sequence": len(self.publications),
                },
            },
            status=201,
        )

    async def webhook(self, request):
        self.webhooks.append(await request.json())
        return web.Response(status=204)

    async def publisher(self):
        publisher = WorkbenchNotificationPublisher(self.config)
        await publisher.start()
        return publisher

    def test_workbench_requires_explicit_origin_only_when_enabled(self):
        self.assertEqual(WorkbenchNotificationConfig().base_url, "")
        with self.assertRaisesRegex(ValueError, "base_url is required"):
            WorkbenchNotificationConfig(enabled=True)

    async def test_message_is_filtered_sanitized_and_prioritized(self):
        event = notification_event(
            question="不能进入通知正文的题干",
            answer=["A"],
            name="计算机体系结构",
            deadline=(
                datetime.now(timezone.utc) + timedelta(minutes=2)
            ).isoformat(),
        )
        message = workbench_message(self.config.workbench_notifications, event)
        assert message is not None
        self.assertEqual(message["priority"], "high")
        self.assertEqual(message["title"], "雨课堂发布了新题")
        self.assertIn("计算机体系结构", message["body"])
        self.assertNotIn("不能进入通知正文的题干", message["body"])
        self.assertNotIn("answer", message["body"])
        self.assertEqual(message["url"], "/#services/autoykt/overview")
        self.assertIsNone(
            workbench_message(
                self.config.workbench_notifications,
                notification_event("service_started"),
            )
        )
        finished = workbench_message(
            self.config.workbench_notifications,
            notification_event("lesson_finished"),
        )
        assert finished is not None
        self.assertEqual(finished["priority"], "low")
        self.assertEqual(finished["title"], "雨课堂课堂已结束")

    async def test_event_id_deduplicates_publication(self):
        publisher = await self.publisher()
        try:
            event = notification_event(name="课程")
            self.assertTrue(publisher.enqueue(event))
            self.assertFalse(publisher.enqueue(event))
            await publisher.flush(2)
            self.assertEqual(publisher.status()["pending"], 0)
        finally:
            await publisher.close()
        self.assertEqual(len(self.publications), 1)
        item = self.publications[0]
        self.assertEqual(item["payload"]["event_id"], event["event_id"])
        self.assertEqual(item["headers"]["Authorization"], "Bearer wbn_fixture")
        self.assertNotIn("wbn_fixture", str(item["payload"]))

    async def test_realtime_notifications_have_independent_cooldowns(self):
        publisher = await self.publisher()
        accepted_ids = set()
        try:
            for kind, lesson, question in (
                ("lesson_disconnected", "lesson-1", None),
                ("lesson_disconnected", "lesson-2", None),
                ("login_required", "lesson-1", None),
                ("question_detected", "lesson-1", "question-1"),
                ("question_detected", "lesson-1", "question-2"),
            ):
                with self.subTest(kind=kind, lesson=lesson, question=question):
                    event = {
                        **notification_event(kind),
                        "lesson_id": lesson,
                        "question_id": question,
                    }
                    self.assertTrue(publisher.enqueue(event))
                    self.assertFalse(
                        publisher.enqueue({**event, "event_id": uuid4().hex})
                    )
                    accepted_ids.add(event["event_id"])
            await publisher.flush(2)
        finally:
            await publisher.close()
        self.assertEqual(len(self.publications), len(accepted_ids))
        self.assertEqual(
            {item["payload"]["event_id"] for item in self.publications},
            accepted_ids,
        )

    async def test_realtime_cooldown_survives_restart_after_delayed_delivery(
        self,
    ):
        event = notification_event("lesson_disconnected")
        repeated = {**event, "event_id": uuid4().hex}
        start = time.time()
        with patch("autoykt.server.notifications.time", wraps=time) as clock:
            clock.time.return_value = start
            first = WorkbenchNotificationPublisher(self.config)
            try:
                self.assertTrue(first.enqueue(event))
                clock.time.return_value = start + 90
                self.assertFalse(first.enqueue(repeated))
                await first.start()
                await first.flush(2)
            finally:
                await first.close()

            second = await self.publisher()
            try:
                clock.time.return_value = start + 149
                self.assertFalse(second.enqueue(repeated))
                clock.time.return_value = start + 150
                self.assertTrue(second.enqueue(repeated))
                await second.flush(2)
            finally:
                await second.close()
        self.assertEqual(
            [item["payload"]["event_id"] for item in self.publications],
            [event["event_id"], repeated["event_id"]],
        )

    async def test_429_and_5xx_retry_with_same_identity(self):
        self.responses.extend(
            [
                (429, {"detail": "slow down"}, {"Retry-After": "0"}),
                (503, {"detail": "busy"}, {}),
            ]
        )
        publisher = await self.publisher()
        try:
            event = notification_event(name="课程")
            publisher.enqueue(event)
            await publisher.flush(3)
        finally:
            await publisher.close()
        self.assertEqual(len(self.publications), 3)
        self.assertEqual(
            {item["payload"]["event_id"] for item in self.publications},
            {event["event_id"]},
        )
        self.assertIsNone(publisher.last_error)

    async def test_conflict_is_terminal_and_not_retried(self):
        self.responses.append((409, {"detail": "event_id conflict"}, {}))
        publisher = await self.publisher()
        try:
            publisher.enqueue(notification_event(name="课程"))
            await publisher.flush(2)
        finally:
            await publisher.close()
        self.assertEqual(len(self.publications), 1)
        self.assertEqual(publisher.last_error, "HTTP 409")

    async def test_pending_delivery_survives_publisher_restart(self):
        event = notification_event(name="课程")
        first = WorkbenchNotificationPublisher(self.config)
        self.assertTrue(first.enqueue(event))
        await first.close()

        second = await self.publisher()
        try:
            await second.flush(2)
        finally:
            await second.close()
        self.assertEqual(len(self.publications), 1)
        self.assertEqual(
            self.publications[0]["payload"]["event_id"], event["event_id"]
        )

    async def test_event_writer_runs_both_destinations(self):
        self.config.webhook.url = self.origin + "/events"
        self.config.webhook.events = ["question_detected"]
        writer = EventWriter(self.config)
        await writer.start()
        try:
            await writer.emit(
                "question_detected",
                lesson_id="lesson-1",
                payload={"name": "课程"},
            )
            await writer.flush(2)
            status = writer.delivery_status()
        finally:
            await writer.close()
        self.assertEqual(len(self.webhooks), 1)
        self.assertEqual(len(self.publications), 1)
        self.assertIn("workbench", status)
        self.assertEqual(status["workbench"]["pending"], 0)

    async def test_notify_test_can_use_workbench_without_webhook(self):
        self.config.webhook.url = None
        output = io.StringIO()
        with redirect_stdout(output):
            result = await execute(
                build_parser().parse_args(["notify-test"]), self.config
            )
        report = json.loads(output.getvalue())
        self.assertEqual(result, 0)
        self.assertFalse(report["webhook_accepted"])
        self.assertTrue(report["workbench_published"])
        self.assertEqual(len(self.publications), 1)

    async def test_notify_test_rejects_missing_workbench_token(self):
        self.config.webhook.url = None
        with patch.dict(os.environ, {"AUTOYKT_TEST_NOTIFICATION_TOKEN": ""}):
            with self.assertRaisesRegex(ValueError, "token is missing"):
                await execute(
                    build_parser().parse_args(["notify-test"]), self.config
                )
        self.assertEqual(self.publications, [])


if __name__ == "__main__":
    unittest.main()
