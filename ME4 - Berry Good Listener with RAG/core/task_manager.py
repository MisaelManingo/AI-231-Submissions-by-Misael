#!/usr/bin/env python3
"""
Background Task Manager & Safe Non-Interrupting Voice Announcement Queue (ME4).

Guarantees (Section 9):
- Tracks all background jobs (search, coding, image/audio gen, RAG indexing, GitHub, GPIO)
  with states: PENDING, RUNNING, DONE, FAILED, CANCELLED.
- Supports cancellation via cooperative threading.Event / asyncio cancellation.
- On completion:
    1. GPIO buzzer ALWAYS sounds immediately (isolated from USB audio).
    2. Spoken announcement is queued and delivered ONLY when neither user nor Berry
       is actively speaking (never cuts off user speech or Berry's current sentence).
- Publishes live task summaries to GUI IPC and LCD dashboard page 2.
"""

from __future__ import annotations

import asyncio
import enum
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Callable, Optional


class TaskStatus(str, enum.Enum):
    PENDING = "PENDING"
    RUNNING = "RUNNING"
    DONE = "DONE"
    FAILED = "FAILED"
    CANCELLED = "CANCELLED"


@dataclass
class ManagedTask:
    id: str
    name: str
    kind: str
    status: TaskStatus = TaskStatus.PENDING
    step: str = "Queued"
    started_at: float = field(default_factory=time.time)
    finished_at: Optional[float] = None
    result: str = ""
    error: str = ""
    cancel_event: threading.Event = field(default_factory=threading.Event)

    @property
    def elapsed_s(self) -> float:
        end = self.finished_at if self.finished_at is not None else time.time()
        return max(0.0, end - self.started_at)

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "name": self.name,
            "kind": self.kind,
            "status": self.status.value,
            "step": self.step,
            "elapsed_s": round(self.elapsed_s, 1),
            "result": self.result[:240],
            "error": self.error[:200],
        }


class TaskManager:
    """Thread-safe background job orchestrator with buzzer & polite voice announcements."""

    def __init__(
        self,
        hw_mgr=None,
        ipc_server=None,
        is_busy_speaking: Optional[Callable[[], bool]] = None,
        speak_announcement: Optional[Callable[[str], Any]] = None,
    ):
        self.hw_mgr = hw_mgr
        self.ipc = ipc_server
        self.is_busy_speaking = is_busy_speaking or (lambda: False)
        self.speak_announcement = speak_announcement

        self._lock = threading.Lock()
        self._tasks: dict[str, ManagedTask] = {}
        self._seq = 0
        self._announcements: deque[str] = deque(maxlen=32)
        self._running = False
        self._announce_task: Optional[asyncio.Task] = None

    def start(self, loop: asyncio.AbstractEventLoop) -> None:
        if self._running:
            return
        self._running = True
        self._announce_task = loop.create_task(self._announcement_loop())

    def stop(self) -> None:
        self._running = False
        if self._announce_task and not self._announce_task.done():
            self._announce_task.cancel()
        with self._lock:
            for t in self._tasks.values():
                if t.status in (TaskStatus.PENDING, TaskStatus.RUNNING):
                    t.cancel_event.set()

    def _publish(self) -> None:
        if self.ipc is not None:
            self.ipc.publish_event("tasks", {"tasks": self.list_tasks()})

    def submit(
        self,
        name: str,
        kind: str,
        fn: Callable[[ManagedTask], str],
        announce: bool = True,
    ) -> ManagedTask:
        """Submits a blocking/long-running callable on a background daemon thread."""
        with self._lock:
            self._seq += 1
            tid = f"t{self._seq}_{int(time.time())}"
            task = ManagedTask(id=tid, name=name, kind=kind, status=TaskStatus.RUNNING, step="Starting")
            self._tasks[tid] = task
        self._publish()

        def _worker():
            try:
                out = fn(task)
                with self._lock:
                    if task.cancel_event.is_set() or task.status == TaskStatus.CANCELLED:
                        task.status = TaskStatus.CANCELLED
                        task.step = "Cancelled"
                    else:
                        task.status = TaskStatus.DONE
                        task.step = "Done"
                        task.result = str(out or "Completed")
                    task.finished_at = time.time()
            except Exception as exc:
                with self._lock:
                    if task.cancel_event.is_set():
                        task.status = TaskStatus.CANCELLED
                        task.step = "Cancelled"
                    else:
                        task.status = TaskStatus.FAILED
                        task.step = "Failed"
                        task.error = str(exc)
                    task.finished_at = time.time()
            finally:
                self._publish()
                if task.status in (TaskStatus.DONE, TaskStatus.FAILED):
                    self._on_task_finished(task, announce=announce)

        threading.Thread(target=_worker, name=f"berry-task-{tid}", daemon=True).start()
        return task

    def update_step(self, task_id: str, step: str) -> None:
        with self._lock:
            t = self._tasks.get(task_id)
            if t and t.status == TaskStatus.RUNNING:
                t.step = step
        self._publish()

    def _on_task_finished(self, task: ManagedTask, announce: bool = True) -> None:
        # 1. Always sound GPIO buzzer immediately (never interferes with USB audio)
        if self.hw_mgr is not None:
            try:
                dur = 0.22 if task.status == TaskStatus.DONE else 0.40
                threading.Thread(
                    target=self.hw_mgr.alarm_timer.buzzer.beep,
                    kwargs={"duration": dur},
                    daemon=True,
                ).start()
            except Exception:
                pass

        # 2. Queue polite voice announcement (spoken only when both user and Berry are silent)
        if announce:
            if task.status == TaskStatus.DONE:
                summary = task.result.strip().splitlines()[0][:140] if task.result else "finished"
                msg = f"Task '{task.name}' is done: {summary}"
            else:
                msg = f"Task '{task.name}' failed: {task.error[:120]}"
            self._announcements.append(msg)

    async def _announcement_loop(self) -> None:
        """Waits for a quiet window (neither user nor Berry speaking) before speaking queued notices."""
        quiet_streak = 0
        while self._running:
            try:
                if not self._announcements:
                    quiet_streak = 0
                    await asyncio.sleep(0.25)
                    continue
                if self.is_busy_speaking():
                    quiet_streak = 0
                    await asyncio.sleep(0.25)
                    continue
                quiet_streak += 1
                # Require ~0.75 s of uninterrupted silence so we never step on a natural pause
                if quiet_streak < 3:
                    await asyncio.sleep(0.25)
                    continue

                msg = self._announcements.popleft()
                quiet_streak = 0
                if self.speak_announcement is not None:
                    res = self.speak_announcement(msg)
                    if asyncio.iscoroutine(res):
                        await res
                else:
                    print(f"🔔 [ANNOUNCE]: {msg}", flush=True)
                await asyncio.sleep(0.5)
            except asyncio.CancelledError:
                break
            except Exception as exc:
                print(f"⚠️ [ANNOUNCE ERROR]: {exc}", flush=True)
                await asyncio.sleep(0.5)

    @staticmethod
    def _matches_query(task_name: str, task_id: str, q: str) -> bool:
        if not q:
            return True
        tl = (task_name or "").lower()
        if q == (task_id or "").lower() or q in tl:
            return True
        # Handle truncated task names (e.g. 'Code: long_project_name_websit' vs 'long_project_name_website')
        bare = tl.removeprefix("code:").strip()
        return len(bare) >= 5 and (bare in q or q.startswith(bare))

    def cancel(self, task_id_or_name: str = "") -> str:
        """Cancels a matching running task (or the most recent running task if empty)."""
        q = (task_id_or_name or "").strip().lower()
        target: Optional[ManagedTask] = None
        with self._lock:
            running = [t for t in self._tasks.values() if t.status in (TaskStatus.PENDING, TaskStatus.RUNNING)]
            if not running:
                return "No running background tasks to cancel."
            if not q:
                target = running[-1]
            else:
                for t in reversed(running):
                    if self._matches_query(t.name, t.id, q):
                        target = t
                        break
            if target is None:
                return f"No running task matched '{task_id_or_name}'."
            target.cancel_event.set()
            target.status = TaskStatus.CANCELLED
            target.step = "Cancelling..."
            target.finished_at = time.time()
        self._publish()
        return f"Cancelled task '{target.name}'."

    def list_tasks(self) -> list[dict]:
        with self._lock:
            return [t.to_dict() for t in list(self._tasks.values())[-20:]]

    def active_task(self) -> Optional[dict]:
        with self._lock:
            for t in reversed(list(self._tasks.values())):
                if t.status in (TaskStatus.PENDING, TaskStatus.RUNNING):
                    return t.to_dict()
        return None

    def format_status_speech(self, query: str = "") -> str:
        q = (query or "").strip().lower()
        tasks = self.list_tasks()
        if not tasks:
            return "There are no background tasks yet."
        matched = [t for t in tasks if self._matches_query(t["name"], t["id"], q)]
        if not matched:
            return f"No task found matching '{query}'."
        lines = []
        for t in matched[-4:]:
            lines.append(f"{t['name']}: {t['status']} ({t['step']}, {t['elapsed_s']:.0f}s)")
        return "; ".join(lines) + "."
