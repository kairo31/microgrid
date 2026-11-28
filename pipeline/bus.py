"""Bus pesan: broker in-memory (uji), pembungkus injeksi gangguan, adapter Kafka/Redpanda,
dan buffer uplink store-and-forward di edge.

Semantik: pengiriman at-least-once (buffer mengirim ulang sampai berhasil), penerimaan
idempoten di silver (kunci unik device_id + ts) sehingga efeknya exactly-once.
"""
from __future__ import annotations

import sqlite3
from dataclasses import dataclass
from datetime import datetime, timedelta

import numpy as np


@dataclass(frozen=True)
class Message:
    topic: str
    partition: int
    offset: int
    key: str
    value: str
    timestamp: datetime


class SimClock:
    """Jam simulasi deterministik (dipakai bersama oleh plant, bus, dan worker)."""

    def __init__(self, start: datetime):
        self._t = start

    def now(self) -> datetime:
        return self._t

    def set(self, t: datetime) -> None:
        self._t = t

    def advance(self, td: timedelta) -> None:
        self._t = self._t + td


class InMemoryBus:
    """Broker satu partisi per topik; offset konsumen di-commit per grup."""

    def __init__(self, clock: SimClock):
        self.clock = clock
        self._log: dict[str, list[Message]] = {}
        self._committed: dict[tuple[str, str], int] = {}

    def publish(self, topic: str, key: str, value: str) -> int:
        log = self._log.setdefault(topic, [])
        log.append(Message(topic, 0, len(log), key, value, self.clock.now()))
        return len(log) - 1

    def poll(self, topic: str, group: str, max_messages: int = 500) -> list[Message]:
        start = self._committed.get((group, topic), 0)
        return self._log.get(topic, [])[start:start + max_messages]

    def commit(self, group: str, topic: str, next_offset: int) -> None:
        self._committed[(group, topic)] = next_offset

    def unread(self, topic: str, group: str) -> int:
        return len(self._log.get(topic, [])) - self._committed.get((group, topic), 0)

    def messages(self, topic: str) -> list[Message]:
        return list(self._log.get(topic, []))


class FaultyBus:
    """Pembungkus yang menyuntikkan gangguan pada jalur uplink (edge -> broker).

    outages            : daftar (mulai, selesai) datetime; publish gagal dengan ConnectionError.
    visible_fail_prob  : publish gagal terlihat (ConnectionError) -> buffer mengirim ulang.
    silent_loss_prob   : pesan hilang tanpa error (mis. acks=0) -> terdeteksi lewat audit.
    dup_prob           : pesan terkirim dua kali.
    max_delay_steps    : pesan bisa tertunda hingga N slot (urutan kedatangan berubah).
    """

    def __init__(self, inner: InMemoryBus, clock: SimClock, seed: int = 0, outages=(),
                 visible_fail_prob: float = 0.0, silent_loss_prob: float = 0.0,
                 dup_prob: float = 0.0, max_delay_steps: int = 0,
                 step: timedelta = timedelta(minutes=10)):
        self.inner, self.clock = inner, clock
        self.rng = np.random.default_rng(seed)
        self.outages = list(outages)
        self.visible_fail_prob, self.silent_loss_prob = visible_fail_prob, silent_loss_prob
        self.dup_prob, self.max_delay_steps, self.step = dup_prob, max_delay_steps, step
        self._pending: list[tuple[datetime, str, str, str]] = []
        self.counters = {"published": 0, "visible_fail": 0, "silent_loss": 0, "dup": 0,
                         "delayed": 0, "outage_reject": 0}

    def _release(self) -> None:
        now = self.clock.now()
        due = [p for p in self._pending if p[0] <= now]
        self._pending = [p for p in self._pending if p[0] > now]
        for _, topic, key, value in sorted(due, key=lambda p: p[0]):
            self.inner.publish(topic, key, value)

    def pending_count(self) -> int:
        self._release()
        return len(self._pending)

    def in_outage(self) -> bool:
        now = self.clock.now()
        return any(a <= now < b for a, b in self.outages)

    def publish(self, topic: str, key: str, value: str) -> int:
        self._release()
        if self.in_outage():
            self.counters["outage_reject"] += 1
            raise ConnectionError("uplink terputus (outage)")
        if self.rng.random() < self.visible_fail_prob:
            self.counters["visible_fail"] += 1
            raise ConnectionError("publish gagal")
        if self.rng.random() < self.silent_loss_prob:
            self.counters["silent_loss"] += 1
            return -1
        copies = 2 if self.rng.random() < self.dup_prob else 1
        self.counters["dup"] += copies - 1
        offset = -1
        for _ in range(copies):
            if self.max_delay_steps > 0 and self.rng.random() < 0.5:
                delay = self.step * int(self.rng.integers(1, self.max_delay_steps + 1))
                self._pending.append((self.clock.now() + delay, topic, key, value))
                self.counters["delayed"] += 1
            else:
                offset = self.inner.publish(topic, key, value)
            self.counters["published"] += 1
        return offset

    def poll(self, *a, **k):
        self._release()
        return self.inner.poll(*a, **k)

    def commit(self, *a, **k):
        return self.inner.commit(*a, **k)


class KafkaBus:
    """Adapter Kafka/Redpanda (confluent-kafka). TIDAK diuji terhadap broker hidup di sandbox.

    API sama dengan InMemoryBus. Offset di-commit manual SETELAH transaksi DB selesai.
    """

    def __init__(self, bootstrap: str, client_id: str = "microgrid"):
        from confluent_kafka import Producer  # impor tunda: opsional
        self._bootstrap, self._client_id = bootstrap, client_id
        self._producer = Producer({"bootstrap.servers": bootstrap, "client.id": client_id,
                                   "enable.idempotence": True, "acks": "all"})
        self._consumers: dict[tuple[str, str], object] = {}

    def publish(self, topic: str, key: str, value: str) -> int:
        err = []
        self._producer.produce(topic, key=key, value=value,
                               on_delivery=lambda e, m: err.append(e) if e else None)
        if self._producer.flush(10) > 0 or err:
            raise ConnectionError(f"publish ke {topic} gagal: {err[0] if err else 'timeout'}")
        return 0

    def _consumer(self, topic: str, group: str):
        from confluent_kafka import Consumer
        if (group, topic) not in self._consumers:
            c = Consumer({"bootstrap.servers": self._bootstrap, "group.id": group,
                          "enable.auto.commit": False, "auto.offset.reset": "earliest"})
            c.subscribe([topic])
            self._consumers[(group, topic)] = c
        return self._consumers[(group, topic)]

    def poll(self, topic: str, group: str, max_messages: int = 500) -> list[Message]:
        c = self._consumer(topic, group)
        out = []
        for m in c.consume(num_messages=max_messages, timeout=1.0):
            if m.error():
                continue
            out.append(Message(m.topic(), m.partition(), m.offset(),
                               (m.key() or b"").decode(), m.value().decode(),
                               datetime.fromtimestamp(m.timestamp()[1] / 1000)))
        return out

    def commit(self, group: str, topic: str, next_offset: int) -> None:
        self._consumer(topic, group).commit(asynchronous=False)


class UplinkBuffer:
    """Outbox persisten (SQLite) untuk store-and-forward di edge.

    flush() mengirim berurutan; berhenti pada ConnectionError pertama dan menyimpan sisanya.
    Pesan dihapus SETELAH publish sukses (at-least-once).
    """

    def __init__(self, path: str = ":memory:"):
        self.conn = sqlite3.connect(path)
        self.conn.execute("CREATE TABLE IF NOT EXISTS outbox(seq INTEGER PRIMARY KEY AUTOINCREMENT,"
                          " topic TEXT NOT NULL, key TEXT NOT NULL, value TEXT NOT NULL)")
        self.conn.commit()

    def enqueue(self, topic: str, key: str, value: str) -> int:
        cur = self.conn.execute("INSERT INTO outbox(topic, key, value) VALUES (?,?,?)",
                                (topic, key, value))
        self.conn.commit()
        return cur.lastrowid

    def pending(self) -> int:
        return self.conn.execute("SELECT COUNT(*) FROM outbox").fetchone()[0]

    def flush(self, bus, max_batch: int = 10_000) -> int:
        sent = 0
        rows = self.conn.execute("SELECT seq, topic, key, value FROM outbox ORDER BY seq LIMIT ?",
                                 (max_batch,)).fetchall()
        for seq, topic, key, value in rows:
            try:
                bus.publish(topic, key, value)
            except ConnectionError:
                break
            self.conn.execute("DELETE FROM outbox WHERE seq = ?", (seq,))
            self.conn.commit()
            sent += 1
        return sent
