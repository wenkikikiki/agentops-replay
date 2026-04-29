from __future__ import annotations

import fcntl
import os
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from uuid import UUID, uuid4

from agentops.runs.records import JsonValue, TraceEvent

_TRACE_LOCKS_GUARD = threading.Lock()
_TRACE_LOCKS: dict[Path, threading.Lock] = {}


class DuplicateTraceEventSequenceError(ValueError):
    def __init__(self, event_seq: int) -> None:
        super().__init__(f"trace event sequence already exists: {event_seq}")
        self.event_seq = event_seq


class OutOfOrderTraceEventSequenceError(ValueError):
    def __init__(self, event_seq: int, expected_event_seq: int) -> None:
        super().__init__(
            f"trace event sequence must be contiguous: got {event_seq}, "
            f"expected {expected_event_seq}"
        )
        self.event_seq = event_seq
        self.expected_event_seq = expected_event_seq


class CorruptTraceFileError(ValueError):
    def __init__(self, message: str) -> None:
        super().__init__(message)


def _thread_lock_for_path(lock_path: Path) -> threading.Lock:
    resolved_path = lock_path.resolve()
    with _TRACE_LOCKS_GUARD:
        existing_lock = _TRACE_LOCKS.get(resolved_path)
        if existing_lock is not None:
            return existing_lock
        new_lock = threading.Lock()
        _TRACE_LOCKS[resolved_path] = new_lock
        return new_lock


class TraceRecorder:
    def __init__(self, trace_path: Path, run_id: UUID) -> None:
        self.trace_path = trace_path
        self.lock_path = trace_path.with_name(f".{trace_path.name}.lock")
        self.run_id = run_id
        self.trace_path.parent.mkdir(parents=True, exist_ok=True)
        self.trace_path.touch(exist_ok=True)

    def append(self, event: TraceEvent) -> TraceEvent:
        if event.run_id != self.run_id:
            msg = f"trace event run_id {event.run_id} does not match recorder run_id {self.run_id}"
            raise ValueError(msg)
        with self._exclusive_lock():
            return self._append_unlocked(event)

    def append_event(
        self,
        *,
        event_kind: str,
        payload: dict[str, JsonValue],
        checkpoint_id: UUID | None = None,
        event_id: UUID | None = None,
    ) -> TraceEvent:
        with self._exclusive_lock():
            event = TraceEvent(
                event_id=event_id if event_id is not None else uuid4(),
                run_id=self.run_id,
                checkpoint_id=checkpoint_id,
                event_seq=self._next_event_seq_unlocked(),
                event_kind=event_kind,
                payload=payload,
            )
            return self._append_unlocked(event)

    def read_events(self) -> list[TraceEvent]:
        with self._exclusive_lock():
            return self._read_events_unlocked()

    def next_event_seq(self) -> int:
        with self._exclusive_lock():
            return self._next_event_seq_unlocked()

    @contextmanager
    def _exclusive_lock(self) -> Iterator[None]:
        self.lock_path.parent.mkdir(parents=True, exist_ok=True)
        thread_lock = _thread_lock_for_path(self.lock_path)
        with thread_lock, self.lock_path.open("a+", encoding="utf-8") as lock_file:
            fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)

    def _append_unlocked(self, event: TraceEvent) -> TraceEvent:
        existing_events = self._read_events_unlocked()
        existing_sequences = {existing.event_seq for existing in existing_events}
        if event.event_seq in existing_sequences:
            raise DuplicateTraceEventSequenceError(event.event_seq)
        expected_event_seq = self._next_event_seq_from_events(existing_events)
        if event.event_seq != expected_event_seq:
            raise OutOfOrderTraceEventSequenceError(event.event_seq, expected_event_seq)
        event_to_write = TraceEvent.model_validate(event.model_dump(mode="python"))
        with self.trace_path.open("a", encoding="utf-8") as trace_file:
            trace_file.write(f"{event_to_write.model_dump_json()}\n")
            trace_file.flush()
            os.fsync(trace_file.fileno())
        return event_to_write

    def _read_events_unlocked(self) -> list[TraceEvent]:
        events = [
            TraceEvent.model_validate_json(raw_line)
            for raw_line in self.trace_path.read_text(encoding="utf-8").splitlines()
            if raw_line
        ]
        self._validate_existing_events(events)
        return events

    def _next_event_seq_unlocked(self) -> int:
        return self._next_event_seq_from_events(self._read_events_unlocked())

    @staticmethod
    def _next_event_seq_from_events(events: list[TraceEvent]) -> int:
        if not events:
            return 0
        return max(event.event_seq for event in events) + 1

    def _validate_existing_events(self, events: list[TraceEvent]) -> None:
        for expected_event_seq, event in enumerate(events):
            if event.run_id != self.run_id:
                msg = (
                    f"trace event run_id {event.run_id} does not match recorder "
                    f"run_id {self.run_id}"
                )
                raise CorruptTraceFileError(msg)
            if event.event_seq != expected_event_seq:
                msg = (
                    f"trace file is not contiguous at line {expected_event_seq + 1}: "
                    f"got event_seq {event.event_seq}, expected {expected_event_seq}"
                )
                raise CorruptTraceFileError(msg)
