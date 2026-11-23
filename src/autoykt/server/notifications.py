"""Durable publication of selected AutoYKT events to the workbench."""

from __future__ import annotations

import asyncio
from datetime import datetime, timezone
import json
import os
import random
import sqlite3
import ssl
import time
from uuid import uuid4

import aiohttp

from autoykt.server.config import WorkbenchNotificationConfig
from autoykt.server.traffic import retry_after_seconds


HIGH_EVENTS = frozenset(
    {
        "notification_test",
        "question_detected",
        "login_required",
        "entry_mode_unavailable",
        "lesson_disconnected",
        "submission_unresolved",
        "traffic_cooldown_opened",
    }
)
NORMAL_EVENTS = frozenset(
    {
        "classroom_entry_result",
        "lesson_connected",
        "answer_ready",
        "submission_result",
        "traffic_cooldown_recovered",
    }
)
LOW_EVENTS = frozenset({"classroom_task_ended", "lesson_finished"})
TITLES = {
    "notification_test": "AutoYKT 通知链路测试",
    "login_required": "雨课堂需要重新登录",
    "entry_mode_unavailable": "雨课堂课堂入口不可用",
    "classroom_entry_result": "雨课堂进班结果",
    "lesson_connected": "雨课堂课堂已连接",
    "lesson_disconnected": "雨课堂课堂连接中断",
    "lesson_finished": "雨课堂课堂已结束",
    "classroom_task_ended": "雨课堂课堂监听已结束",
    "question_detected": "雨课堂发布了新题",
    "answer_ready": "AutoYKT 已生成答案",
    "submission_result": "AutoYKT 自动作答结果",
    "submission_unresolved": "AutoYKT 提交结果待核对",
    "traffic_cooldown_opened": "AutoYKT 已进入请求冷却",
    "traffic_cooldown_recovered": "AutoYKT 请求冷却已恢复",
}
URL = "/#services/autoykt/overview"
REALTIME_COOLDOWN_SECONDS = 60


def _priority(event):
    kind = event.get("type", "")
    payload = event.get("payload") or {}
    if kind == "classroom_entry_result":
        return "normal" if payload.get("accepted") is True else "high"
    if kind == "submission_result":
        return "normal" if payload.get("accepted") is True else "high"
    if kind in HIGH_EVENTS:
        return "high"
    if kind in NORMAL_EVENTS:
        return "normal"
    if kind in LOW_EVENTS:
        return "low"
    return "normal"


def _realtime_scope(event, priority):
    """Group repeated push alerts by what the notification is about."""
    if priority != "high" or event.get("type") == "notification_test":
        return None
    lesson_id = event.get("lesson_id")
    return json.dumps(
        [
            event.get("domain"),
            event.get("type"),
            lesson_id,
            None if lesson_id else event.get("course_id"),
            event.get("question_id"),
        ],
        separators=(",", ":"),
    )


def _body(event) -> str:  # pylint: disable=too-many-branches
    # pylint: disable=too-many-return-statements
    kind = str(event.get("type") or "")
    payload = event.get("payload") or {}
    if payload.get("name"):
        title = TITLES.get(kind, kind)
        return f"{str(payload['name'])[:160]}：{title}"
    if kind == "classroom_entry_result":
        code = payload.get("code")
        attempts = payload.get("attempts")
        if payload.get("accepted") is True:
            return f"平台已接受进班请求（{attempts or 1} 次请求）。"
        return f"平台未接受进班请求，业务码 {code}，共请求 {attempts} 次。"
    if kind == "submission_result":
        return (
            "平台已接受自动作答，正在回读核实。"
            if payload.get("accepted") is True
            else "平台未接受自动作答，请在雨课堂核对题目的提交状态。"
        )
    if kind == "question_detected":
        return "已发现新题，正在获取题面。"
    if kind == "notification_test":
        return "通知链路测试，请在电脑或手机确认收到。"
    if kind == "answer_ready":
        return "答案已生成，可在服务运行记录中查看。"
    if kind == "login_required":
        return "当前雨课堂会话已失效，请重新完成 Web 登录。"
    if kind == "entry_mode_unavailable":
        return "当前课堂入口不可用，请查看服务运行记录。"
    if kind == "lesson_disconnected":
        return "课堂实时消息连接已中断，服务正在准备恢复。"
    if kind == "lesson_connected":
        return "课堂实时消息连接已建立，开始监听课件和题目。"
    if kind in {"classroom_task_ended", "lesson_finished"}:
        return "本场课堂监听已经结束。"
    if kind == "traffic_cooldown_opened":
        return "雨课堂请求已进入冷却，将在安全间隔后恢复。"
    if kind == "traffic_cooldown_recovered":
        return "雨课堂请求冷却已解除。"
    if kind == "submission_unresolved":
        return "自动作答结果待核对，请在雨课堂查看提交状态。"
    return TITLES.get(kind, kind)


def _expiry(event, now, retention_seconds):
    payload = event.get("payload") or {}
    values = [payload.get("expires_at"), payload.get("deadline")]
    deadline = time.time() + retention_seconds
    for value in values:
        if value is None:
            continue
        try:
            numeric = float(value)
        except (TypeError, ValueError):
            try:
                parsed = datetime.fromisoformat(str(value))
            except ValueError:
                continue
            if parsed.utcoffset() is None:
                continue
            candidate = parsed.timestamp()
        else:
            candidate = numeric / 1000 if numeric > 100_000_000_000 else numeric
        if candidate > now.timestamp():
            deadline = min(deadline, candidate)
    return datetime.fromtimestamp(deadline, timezone.utc).isoformat()


def workbench_message(settings: WorkbenchNotificationConfig, event: dict):
    """Map one internal event to the documented notification contract."""
    if event.get("type") not in settings.events:
        return None
    now = datetime.now(timezone.utc)
    event_id = str(event.get("event_id") or uuid4().hex)
    kind = str(event.get("type") or "")
    return {
        "event_id": event_id,
        "priority": _priority(event),
        "title": TITLES.get(kind, kind)[:120],
        "body": _body(event)[:4000],
        "url": URL,
        "expires_at": _expiry(event, now, settings.retention_seconds),
    }


class WorkbenchNotificationPublisher:
    """Persist and retry major notifications without blocking the classroom."""

    def __init__(self, config):
        self.config = config
        self.settings = config.workbench_notifications
        storage = config.storage / "workbench-notifications.sqlite3"
        config.storage.mkdir(parents=True, exist_ok=True)
        self.db: sqlite3.Connection | None = None
        self.worker: asyncio.Task | None = None
        self.changed = asyncio.Event()
        self.last_delivery: float | None = None
        self.last_error: str | None = None
        if self.settings.enabled:
            self.db = sqlite3.connect(storage)
            self.db.row_factory = sqlite3.Row
            self.db.execute("PRAGMA journal_mode=WAL")
            self.db.execute(
                """CREATE TABLE IF NOT EXISTS deliveries (
                id TEXT PRIMARY KEY, body TEXT NOT NULL,
                priority INTEGER NOT NULL,
                created REAL NOT NULL, expires REAL NOT NULL,
                due REAL NOT NULL, attempts INTEGER NOT NULL DEFAULT 0
            )"""
            )
            self.db.execute(
                "CREATE TABLE IF NOT EXISTS receipts "
                "(id TEXT PRIMARY KEY, delivered REAL, expires REAL)"
            )
            self.db.execute(
                "CREATE TABLE IF NOT EXISTS realtime_cooldowns "
                "(scope TEXT PRIMARY KEY, event_id TEXT NOT NULL, "
                "expires REAL NOT NULL)"
            )
            self.db.commit()

    def enqueue(self, event: dict) -> bool:
        """Queue one selected event; the server deduplicates by event_id."""
        if self.db is None:
            return False
        message = workbench_message(self.settings, event)
        if message is None:
            return False
        now = time.time()
        try:
            expires = max(
                now,
                datetime.fromisoformat(message["expires_at"]).timestamp(),
            )
        except (TypeError, ValueError):
            expires = now + self.settings.retention_seconds
        priority = {"high": 0, "normal": 1, "low": 2}[message["priority"]]
        scope = _realtime_scope(event, message["priority"])
        body = json.dumps(message, ensure_ascii=False, separators=(",", ":"))
        with self.db:
            self.db.execute("DELETE FROM deliveries WHERE expires <= ?", (now,))
            if self.db.execute(
                "SELECT 1 FROM deliveries WHERE id=? UNION ALL "
                "SELECT 1 FROM receipts WHERE id=? AND expires>?",
                (message["event_id"], message["event_id"], now),
            ).fetchone():
                return False
            if scope is not None:
                self.db.execute(
                    "DELETE FROM realtime_cooldowns WHERE expires<=? AND "
                    "NOT EXISTS (SELECT 1 FROM deliveries "
                    "WHERE id=realtime_cooldowns.event_id)",
                    (now,),
                )
                if self.db.execute(
                    "SELECT 1 FROM realtime_cooldowns WHERE scope=?",
                    (scope,),
                ).fetchone():
                    return False
            count = self.db.execute(
                "SELECT COUNT(*) FROM deliveries"
            ).fetchone()[0]
            if count >= self.settings.queue_size:
                victim = self.db.execute(
                    "SELECT id, priority FROM deliveries "
                    "ORDER BY priority DESC, created LIMIT 1"
                ).fetchone()
                if victim["priority"] < priority:
                    return False
                self.db.execute(
                    "DELETE FROM deliveries WHERE id=?", (victim["id"],)
                )
            self.db.execute(
                "INSERT INTO deliveries VALUES (?,?,?,?,?,?,0)",
                (
                    message["event_id"],
                    body,
                    priority,
                    now,
                    expires,
                    now,
                ),
            )
            if scope is not None:
                self.db.execute(
                    "INSERT OR REPLACE INTO realtime_cooldowns VALUES (?,?,?)",
                    (
                        scope,
                        message["event_id"],
                        now + REALTIME_COOLDOWN_SECONDS,
                    ),
                )
        self.changed.set()
        return True

    async def start(self):
        """Start the background publisher when enabled."""
        if self.db is not None and self.worker is None:
            self.worker = asyncio.create_task(self._deliver())

    def _next(self):
        assert self.db is not None
        now = time.time()
        with self.db:
            self.db.execute("DELETE FROM deliveries WHERE expires <= ?", (now,))
            self.db.execute("DELETE FROM receipts WHERE expires <= ?", (now,))
            row = self.db.execute(
                "SELECT * FROM deliveries WHERE due<=? "
                "ORDER BY priority, created LIMIT 1",
                (now,),
            ).fetchone()
            if row:
                self.db.execute(
                    "UPDATE deliveries SET due=? WHERE id=?",
                    (now + self.settings.timeout_seconds + 2, row["id"]),
                )
            return row

    def _retry_delay(self, headers, attempts):
        server_delay = retry_after_seconds(
            headers.get("Retry-After") if headers is not None else None
        )
        if headers is not None and headers.get("Retry-After") is not None:
            return server_delay
        delay = min(
            self.settings.retry_max_seconds,
            self.settings.retry_base_seconds * (2 ** min(attempts - 1, 10)),
        )
        return delay + delay * random.uniform(0, self.settings.jitter_ratio)

    async def _deliver(self):  # pylint: disable=too-many-statements
        assert self.db is not None
        token = os.environ.get(self.settings.token_env, "").strip()
        if not token:
            self.last_error = "notification_token_missing"
            return
        ssl_context = True
        if self.settings.ca_file:
            ssl_context = ssl.create_default_context(
                cafile=str(self.config.resolve(self.settings.ca_file))
            )
        headers = {
            "Authorization": "Bearer " + token,
            "Content-Type": "application/json",
        }
        url = self.settings.base_url.rstrip("/") + self.settings.endpoint
        async with aiohttp.ClientSession(
            timeout=aiohttp.ClientTimeout(total=self.settings.timeout_seconds)
        ) as session:
            while True:
                self.changed.clear()
                row = self._next()
                if row is None:
                    try:
                        await asyncio.wait_for(self.changed.wait(), 1)
                    except asyncio.TimeoutError:
                        pass
                    continue
                retryable = False
                try:
                    async with session.post(
                        url,
                        data=row["body"],
                        headers={
                            **headers,
                            "Idempotency-Key": row["id"],
                        },
                        allow_redirects=False,
                        ssl=ssl_context,
                    ) as response:
                        if response.status in {200, 201}:
                            payload = await response.json(content_type=None)
                            if not isinstance(payload, dict):
                                raise ValueError("invalid publication response")
                            notification = payload.get("notification") or {}
                            if not notification.get("id"):
                                raise ValueError("missing notification receipt")
                            self.last_error = None
                            self.last_delivery = time.time()
                            with self.db:
                                self.db.execute(
                                    "INSERT OR REPLACE INTO receipts "
                                    "VALUES (?,?,?)",
                                    (
                                        row["id"],
                                        self.last_delivery,
                                        row["expires"],
                                    ),
                                )
                                self.db.execute(
                                    "UPDATE realtime_cooldowns "
                                    "SET expires=MAX(expires, ?) WHERE event_id=?",
                                    (
                                        self.last_delivery
                                        + REALTIME_COOLDOWN_SECONDS,
                                        row["id"],
                                    ),
                                )
                                self.db.execute(
                                    "DELETE FROM deliveries WHERE id=?",
                                    (row["id"],),
                                )
                            continue
                        retryable = (
                            response.status == 429
                            or 500 <= response.status < 600
                        )
                        if not retryable:
                            self.last_error = f"HTTP {response.status}"
                            with self.db:
                                self.db.execute(
                                    "DELETE FROM deliveries WHERE id=?",
                                    (row["id"],),
                                )
                            continue
                        self.last_error = f"HTTP {response.status}"
                        delay = self._retry_delay(
                            response.headers, row["attempts"] + 1
                        )
                except (aiohttp.ClientError, asyncio.TimeoutError, ValueError):
                    retryable = True
                    self.last_error = "notification_transport_error"
                    delay = self._retry_delay(None, row["attempts"] + 1)
                with self.db:
                    if row["attempts"] + 1 >= self.settings.attempts:
                        self.db.execute(
                            "DELETE FROM deliveries WHERE id=?", (row["id"],)
                        )
                        self.last_error = (
                            self.last_error or "notification_retry_exhausted"
                        )
                    else:
                        self.db.execute(
                            "UPDATE deliveries SET attempts=attempts+1,due=? "
                            "WHERE id=?",
                            (time.time() + delay, row["id"]),
                        )

    def status(self) -> dict:
        """Return destination-local delivery state."""
        pending = 0
        if self.db is not None:
            pending = self.db.execute(
                "SELECT COUNT(*) FROM deliveries WHERE expires>?",
                (time.time(),),
            ).fetchone()[0]
        return {
            "enabled": self.settings.enabled,
            "configured": bool(
                os.environ.get(self.settings.token_env, "").strip()
            ),
            "pending": pending,
            "worker_alive": self.worker is not None and not self.worker.done(),
            "last_delivery": self.last_delivery,
            "last_error": self.last_error,
        }

    async def flush(self, timeout=5):
        """Wait briefly for queued publications."""

        async def wait():
            while self.status()["pending"]:
                await asyncio.sleep(0.02)

        await asyncio.wait_for(wait(), timeout)

    async def wait_delivered(self, event_id: str, timeout: float):
        """Wait for a successful receipt for one published event."""
        db = self.db
        assert db is not None

        async def wait():
            while not db.execute(
                "SELECT 1 FROM receipts WHERE id=?", (event_id,)
            ).fetchone():
                await asyncio.sleep(0.02)

        await asyncio.wait_for(wait(), timeout)

    async def close(self):
        """Stop delivery and retain unexpired queued notifications."""
        if self.worker:
            self.worker.cancel()
            await asyncio.gather(self.worker, return_exceptions=True)
            self.worker = None
        if self.db is not None:
            self.db.close()
            self.db = None
