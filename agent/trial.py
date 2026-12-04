"""Persistent ten-questions-per-day quota keyed by a trusted customer identity.

One accepted successful chat turn consumes exactly one question regardless of the
number of LLM requests or tokens. Atomic SQLite leases prevent parallel chats from
oversubscribing the daily limit. Days roll over in the configured local timezone.

The old lifetime token-credit tables are intentionally left untouched when this
schema is introduced: there is no reliable timestamp to migrate their historical
usage into calendar days.
"""
from __future__ import annotations

from datetime import datetime, timezone
from functools import lru_cache
import hashlib
from pathlib import Path
import sqlite3
import time
import uuid
from zoneinfo import ZoneInfo

FREE_TRIAL_ENDED_AR = (
    "خلصت أسئلتك المجانية النهارده 🎁 عندك 10 أسئلة جديدة بكرة، "
    "أو رقّي باقتك عشان تكمل دلوقتي."
)
RESERVATION_TTL_SECONDS = 300


class DuplicateQuestion(Exception):
    """A request with this identity and idempotency key was already accepted."""


class TrialStore:
    """Durable, one-charge-per-answer daily question ledger."""

    def __init__(self, db_path: str, daily_limit: int = 10,
                 timezone_name: str = "Africa/Cairo", clock=None):
        self.daily_limit = max(0, int(daily_limit))
        self.timezone_name = timezone_name
        self.timezone = ZoneInfo(timezone_name)
        self._clock = clock or (lambda: datetime.now(timezone.utc))
        path = Path(db_path).expanduser()
        if not path.is_absolute():
            path = Path(__file__).resolve().parent.parent / path
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = str(path)
        with self._connection() as db:
            db.execute("PRAGMA journal_mode=WAL")
            db.execute("""CREATE TABLE IF NOT EXISTS daily_question_usage (
                identity_hash TEXT NOT NULL,
                local_day TEXT NOT NULL,
                used_questions INTEGER NOT NULL DEFAULT 0 CHECK (used_questions >= 0),
                PRIMARY KEY (identity_hash, local_day)
            )""")
            db.execute("""CREATE TABLE IF NOT EXISTS daily_question_reservations (
                reservation_id TEXT PRIMARY KEY,
                identity_hash TEXT NOT NULL,
                local_day TEXT NOT NULL,
                expires_at INTEGER NOT NULL
            )""")
            db.execute("""CREATE TABLE IF NOT EXISTS daily_question_requests (
                identity_hash TEXT NOT NULL, request_hash TEXT NOT NULL, local_day TEXT NOT NULL,
                reservation_id TEXT NOT NULL UNIQUE, completed INTEGER NOT NULL DEFAULT 0,
                PRIMARY KEY (identity_hash, request_hash, local_day)
            )""")
            db.execute("""CREATE INDEX IF NOT EXISTS daily_question_leases_by_identity
                          ON daily_question_reservations(identity_hash, local_day)""")

    def _connection(self):
        return sqlite3.connect(self.path, timeout=10, isolation_level=None)

    @staticmethod
    def _identity(user_id: str) -> str:
        """Store a hash rather than the raw user ID/email."""
        if not user_id:
            raise ValueError("customer identity is required")
        return hashlib.sha256(user_id.encode("utf-8")).hexdigest()

    def _day(self) -> str:
        return self._clock().astimezone(self.timezone).date().isoformat()

    def reserve(self, user_id: str, request_id: str | None = None) -> str | None:
        """Atomically reserve one slot for today's question; return None if full."""
        identity = self._identity(user_id)
        today = self._day()
        now = int(time.time())
        with self._connection() as db:
            db.execute("BEGIN IMMEDIATE")
            try:
                db.execute("DELETE FROM daily_question_reservations WHERE expires_at <= ?", (now,))
                if request_id:
                    request_hash = self._identity(request_id)
                    db.execute("""DELETE FROM daily_question_requests WHERE local_day < ?
                                  OR (completed=0 AND reservation_id NOT IN
                                      (SELECT reservation_id FROM daily_question_reservations))""", (today,))
                    if db.execute("""SELECT 1 FROM daily_question_requests
                                     WHERE identity_hash=? AND request_hash=? AND local_day=?""",
                                  (identity, request_hash, today)).fetchone():
                        raise DuplicateQuestion()
                row = db.execute("""SELECT used_questions FROM daily_question_usage
                                    WHERE identity_hash=? AND local_day=?""",
                                 (identity, today)).fetchone()
                used = int(row[0]) if row else 0
                pending = db.execute("""SELECT COUNT(*) FROM daily_question_reservations
                                        WHERE identity_hash=? AND local_day=?""",
                                     (identity, today)).fetchone()[0]
                if used + int(pending) >= self.daily_limit:
                    db.commit()
                    return None
                reservation = uuid.uuid4().hex
                db.execute("""INSERT INTO daily_question_reservations
                              (reservation_id, identity_hash, local_day, expires_at)
                              VALUES (?, ?, ?, ?)""",
                           (reservation, identity, today, now + RESERVATION_TTL_SECONDS))
                if request_id:
                    db.execute("""INSERT INTO daily_question_requests
                                  (identity_hash, request_hash, local_day, reservation_id)
                                  VALUES (?, ?, ?, ?)""", (identity, request_hash, today, reservation))
                db.commit()
                return reservation
            except Exception:
                db.rollback()
                raise

    def finish(self, reservation: str, reported_tokens: int = 0, *, successful: bool) -> int:
        """Consume one question for a successful answer; otherwise release the slot.

        The optional token argument is ignored for backward call-site compatibility.
        Double completion is harmless and never charges the same question twice.
        """
        with self._connection() as db:
            db.execute("BEGIN IMMEDIATE")
            try:
                row = db.execute("""SELECT identity_hash, local_day
                                    FROM daily_question_reservations
                                    WHERE reservation_id=?""", (reservation,)).fetchone()
                if row is None:
                    db.commit()
                    return 0
                db.execute("DELETE FROM daily_question_reservations WHERE reservation_id=?", (reservation,))
                if successful:
                    db.execute("UPDATE daily_question_requests SET completed=1 WHERE reservation_id=?", (reservation,))
                    db.execute("""INSERT INTO daily_question_usage
                                  (identity_hash, local_day, used_questions) VALUES (?, ?, 1)
                                  ON CONFLICT(identity_hash, local_day)
                                  DO UPDATE SET used_questions=used_questions+1""", row)
                else:
                    db.execute("DELETE FROM daily_question_requests WHERE reservation_id=?", (reservation,))
                db.commit()
                return 1 if successful else 0
            except Exception:
                db.rollback()
                raise

    def status(self, user_id: str) -> tuple[int, int]:
        """(number of questions used today, daily limit)."""
        with self._connection() as db:
            row = db.execute("""SELECT used_questions FROM daily_question_usage
                                WHERE identity_hash=? AND local_day=?""",
                             (self._identity(user_id), self._day())).fetchone()
            return (int(row[0]) if row else 0, self.daily_limit)

    def remaining(self, user_id: str) -> int:
        used, maximum = self.status(user_id)
        return max(0, maximum - used)

    def is_exhausted(self, user_id: str) -> bool:
        return self.remaining(user_id) == 0


@lru_cache(maxsize=16)
def get_trial_store(db_path: str, daily_limit: int = 10,
                    timezone_name: str = "Africa/Cairo") -> TrialStore:
    return TrialStore(db_path, daily_limit, timezone_name)
