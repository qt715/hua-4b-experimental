"""Zero-Plugin Autonomous Self-Improvement Loop for `WarpQwen35Engine`.

Runs natively inside `warp_engine/server.py` + `quic_transport.py` — works automatically across
`pi`, `omp`, Atomic Chat, or ANY OpenAI/QUIC client with ZERO client-side plugins!

How it works passively on every live conversation turn:
  1. **Passive Observation (`observe_conversation`):**
     Scans incoming `messages` (O(1) regex/structural check, `< 0.5 ms` CPU, zero GPU touch!) for
     two high-signal learning triggers:
       a) **Explicit User Correction / Shortcut / Habit:** User corrects the previous assistant
          turn or states a durable preference/shortcut (`"remember that..."`, `"from now on..."`,
          `"actually, use..."`, `"no, don't..."`, `"when I say X, ..."`, `"always..."`).
       b) **Tool-Error Recovery Post-Mortem:** In multi-turn coding harnesses (`pi`/`omp`), when a
          `tool` message reports a failure (`error[E...]`, `Validation failed`, `Traceback`,
          `exit code 1/2`) and a subsequent assistant tool call succeeds, harvests the
          `(failed_action -> error -> winning_recovery)` lesson!
  2. **Two-Speed KL-Guarded Consolidation (background idle worker, never blocks user streaming!):**
       a) **Fast Path (`< 60 ms` via `T2LHypernetwork`):** Compiles the plain-English lesson
          directly into live Coda `LoRA-FA` weights in 1 forward pass with strict KL-guard rollback.
       b) **Deep Idle Path (when GPU is idle `>= idle_seconds`):** Refines concrete `(prompt, chosen,
          rejected)` episodes with KL-anchored DPO-KL (`LaptopContinualLearner`, `kl_cap=0.15`) and
          persists cleanly to `laptop_continual_adapter.safetensors` + SQLite!
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import re
import sqlite3
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional


_CORRECTION_PATTERNS = [
    re.compile(r"\b(remember\s+that|from\s+now\s+on|always\s+use|never\s+use|my\s+shortcut|when\s+i\s+say)\b", re.I),
    re.compile(r"^\s*(no[,!.\s]+|nope[,!.\s]+|actually[,!.\s]+|don'?t\s+|stop\s+doing|instead\s+of|prefer\s+)", re.I),
    re.compile(r"\b(use\s+.+\s+instead\s+of|i\s+prefer|keep\s+in\s+mind|note\s+that\s+i)\b", re.I),
]

_TOOL_ERR_PATTERNS = [
    re.compile(r"(error\[E\d+\]|Validation failed|Traceback \(most recent|exited with code [1-9]|command not found|No such file)", re.I),
]


@dataclass
class HarvestedLesson:
    lesson_hash: str
    kind: str  # "user_correction" | "tool_recovery" | "explicit_rule"
    lesson_text: str
    prompt: str
    chosen: str
    rejected: Optional[str]
    created_ts: float
    status: str = "queued"  # "queued" | "t2l_compiled" | "consolidated" | "rolled_back"
    kl_drift: float = 0.0


def _flat_text(content: Any) -> str:
    if isinstance(content, str):
        txt = content.strip()
    elif isinstance(content, list):
        parts = []
        for p in content:
            if isinstance(p, dict) and p.get("type") == "text":
                parts.append(str(p.get("text", "")))
        txt = "\n".join(parts).strip()
    else:
        txt = str(content or "").strip()
    # Strip any server-injected `Remembered user preferences:` header so lessons stay 100% pure user speech!
    if txt.startswith("Remembered user preferences:"):
        parts = txt.split("\n\n", 1)
        if len(parts) == 2:
            txt = parts[1].strip()
    return txt


class AutonomousSelfImprover:
    """Zero-plugin passive observer + two-speed T2L & DPO-KL background consolidator."""

    def __init__(
        self,
        engine: Any,
        learner: Any,
        gpu_lock: Any,
        t2l_compiler: Optional[Any] = None,
        enabled: bool = True,
        idle_seconds: float = 12.0,
        kl_cap: float = 0.15,
    ) -> None:
        self.engine = engine
        self.learner = learner
        self.gpu_lock = gpu_lock
        self.t2l = t2l_compiler
        self.enabled = enabled
        self.idle_seconds = float(idle_seconds)
        self.kl_cap = float(kl_cap)
        # Strict combined-norm ceiling: permanent MOPD LoRA already carries fro~7.5, so cap live continual
        # adapter at <=2.5 when MOPD is active (prevents combined norm >10 triggering repetition loops!).
        self.max_adapter_fro = 2.5 if getattr(engine, "mopd_enabled", False) else 4.5
        self.last_request_ts = time.time()
        self.db_path = Path(learner.state_dir) / "autonomous_lessons.sqlite"
        self._init_db()
        self._queue: List[HarvestedLesson] = []
        self._seen_hashes: set[str] = self._load_seen_hashes()
        self._worker_task: Optional[asyncio.Task] = None
        self._stats: Dict[str, Any] = {
            "turns_observed": 0,
            "lessons_harvested": 0,
            "t2l_compiled": 0,
            "dpo_consolidated": 0,
            "rolled_back": 0,
            "last_action_ts": 0.0,
        }

    def _init_db(self) -> None:
        con = sqlite3.connect(self.db_path)
        con.execute(
            """
            CREATE TABLE IF NOT EXISTS autonomous_lessons (
                lesson_hash TEXT PRIMARY KEY,
                kind TEXT NOT NULL,
                lesson_text TEXT NOT NULL,
                prompt TEXT NOT NULL,
                chosen TEXT NOT NULL,
                rejected TEXT,
                created_ts REAL NOT NULL,
                status TEXT NOT NULL,
                kl_drift REAL DEFAULT 0.0
            )
            """
        )
        con.commit()
        con.close()

    def _load_seen_hashes(self) -> set[str]:
        con = sqlite3.connect(self.db_path)
        rows = con.execute("SELECT lesson_hash FROM autonomous_lessons").fetchall()
        con.close()
        return {r[0] for r in rows}

    def _save_lesson_db(self, les: HarvestedLesson) -> None:
        con = sqlite3.connect(self.db_path)
        con.execute(
            """
            INSERT OR REPLACE INTO autonomous_lessons
            (lesson_hash, kind, lesson_text, prompt, chosen, rejected, created_ts, status, kl_drift)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                les.lesson_hash,
                les.kind,
                les.lesson_text,
                les.prompt,
                les.chosen,
                les.rejected,
                les.created_ts,
                les.status,
                les.kl_drift,
            ),
        )
        con.commit()
        con.close()

    def mark_request_active(self) -> None:
        self.last_request_ts = time.time()

    def start_background_worker(self) -> None:
        if self._worker_task is None or self._worker_task.done():
            self._worker_task = asyncio.create_task(self._idle_loop())

    def stop_background_worker(self) -> None:
        if self._worker_task is not None and not self._worker_task.done():
            self._worker_task.cancel()

    def observe_conversation(self, messages: List[Dict[str, Any]], assistant_reply: str = "") -> Optional[HarvestedLesson]:
        """Passively scan a live conversation turn (`< 0.5 ms` CPU) and queue any new lesson!"""
        self.mark_request_active()
        self._stats["turns_observed"] += 1
        if not self.enabled or not messages:
            return None

        # Filter out system messages for turn-pair inspection
        turns = [m for m in messages if m.get("role") in ("user", "assistant", "tool")]
        if not turns:
            return None

        candidate: Optional[HarvestedLesson] = None

        # 1. Explicit User Correction / Shortcut / Habit Rule in the latest user turn!
        last_user_idx = -1
        for i in range(len(turns) - 1, -1, -1):
            if turns[i].get("role") == "user":
                last_user_idx = i
                break

        if last_user_idx >= 0:
            u_txt = _flat_text(turns[last_user_idx].get("content"))
            if 12 <= len(u_txt) <= 600 and any(p.search(u_txt) for p in _CORRECTION_PATTERNS):
                # Look for previous assistant mistake (rejected) + previous user prompt
                prev_asst = ""
                prev_user = ""
                for j in range(last_user_idx - 1, -1, -1):
                    r = turns[j].get("role")
                    if r == "assistant" and not prev_asst:
                        prev_asst = _flat_text(turns[j].get("content"))[:400]
                    elif r == "user" and not prev_user:
                        prev_user = _flat_text(turns[j].get("content"))[:400]
                        break

                # Convert user correction into a crisp, direct actionable rule (avoiding generic "Understood..." filler!)
                clean_rule = re.sub(
                    r"^\s*(no[,!.\s]+|nope[,!.\s]+|actually[,!.\s]+|remember\s+that\s+|from\s+now\s+on[,!.\s]+)",
                    "",
                    u_txt,
                    flags=re.I,
                ).strip()
                if clean_rule:
                    clean_rule = clean_rule[0].upper() + clean_rule[1:]
                # Convert first-person "my" -> second-person "your" for natural assistant phrasing
                clean_rule = re.sub(r"\bmy\b", "your", clean_rule, flags=re.I)

                if prev_user and prev_asst:
                    kind = "user_correction"
                    prompt = prev_user
                    chosen = clean_rule or (assistant_reply.strip()[:400] if assistant_reply.strip() else u_txt)
                    rejected = prev_asst
                    lesson_text = f"User corrected previous response on '{prev_user[:120]}': {u_txt}"
                else:
                    kind = "explicit_rule"
                    prompt = u_txt
                    chosen = clean_rule or (assistant_reply.strip()[:400] if assistant_reply.strip() else u_txt)
                    rejected = "I cannot remember personal rules or custom commands across sessions."
                    lesson_text = f"Durable user preference/shortcut: {u_txt}"

                h = hashlib.sha256(f"{kind}|{prompt}|{u_txt}".encode("utf-8")).hexdigest()[:24]
                if h not in self._seen_hashes:
                    candidate = HarvestedLesson(
                        lesson_hash=h,
                        kind=kind,
                        lesson_text=lesson_text,
                        prompt=prompt,
                        chosen=chosen,
                        rejected=rejected,
                        created_ts=time.time(),
                    )

        # 2. Tool-Error Recovery Post-Mortem in multi-turn coding harnesses (`pi`/`omp`)!
        # Strict guard: only harvest when the SAME tool failed and then succeeded (never bash(build error) -> write(ok)!),
        # strip volatile call IDs before hashing, and never DPO-consolidate raw truncated JSON tool-call blobs.
        if candidate is None and len(turns) >= 4:
            # Pattern: assistant(bad_call) -> tool(error) -> assistant(good_call) -> tool(success)
            tail = turns[-4:]
            if (
                tail[0].get("role") == "assistant"
                and tail[1].get("role") == "tool"
                and tail[2].get("role") == "assistant"
                and tail[3].get("role") == "tool"
            ):
                tc0 = tail[0].get("tool_calls") or []
                tc2 = tail[2].get("tool_calls") or []
                tname0 = (tc0[0].get("function", {}) if isinstance(tc0, list) and tc0 and isinstance(tc0[0], dict) else {}).get("name", "")
                tname2 = (tc2[0].get("function", {}) if isinstance(tc2, list) and tc2 and isinstance(tc2[0], dict) else {}).get("name", "")
                err_txt = _flat_text(tail[1].get("content"))
                ok_txt = _flat_text(tail[3].get("content"))
                is_err = any(p.search(err_txt) for p in _TOOL_ERR_PATTERNS)
                is_ok = (len(ok_txt.strip()) > 0) and not any(p.search(ok_txt) for p in _TOOL_ERR_PATTERNS)
                if is_err and is_ok and tname0 and (tname0 == tname2):
                    def _strip_call_ids(tc: Any) -> str:
                        if isinstance(tc, list):
                            cleaned = [
                                {"name": x.get("function", {}).get("name"), "arguments": x.get("function", {}).get("arguments")}
                                for x in tc if isinstance(x, dict)
                            ]
                            return json.dumps(cleaned, sort_keys=True)
                        return json.dumps(tc)
                    bad_call = _strip_call_ids(tc0)[:280]
                    good_call = _strip_call_ids(tc2)[:280]
                    if bad_call != good_call:
                        # Skip noisy progress-bar lines (tqdm / diffusers) so we harvest real error lines
                        err_lines = [
                            ln.strip() for ln in err_txt.splitlines()
                            if ln.strip() and "%|" not in ln and "it/s]" not in ln and "Loading pipeline components" not in ln
                        ]
                        err_short = (err_lines[0] if err_lines else err_txt.splitlines()[0])[:180]
                        if not err_lines:
                            err_short = ""
                        if err_short:
                            lesson_text = f"Tool '{tname0}' error '{err_short}' after {bad_call[:100]} -> fixed by {good_call[:120]}"
                            h = hashlib.sha256(f"tool|{tname0}|{err_short}|{good_call}".encode("utf-8")).hexdigest()[:24]
                            if h not in self._seen_hashes:
                                candidate = HarvestedLesson(
                                    lesson_hash=h,
                                    kind="tool_recovery",
                                    lesson_text=lesson_text,
                                    prompt="",  # Fast-path T2L only; do NOT DPO-train raw truncated JSON call payloads!
                                    chosen="",
                                    rejected="",
                                    created_ts=time.time(),
                                )

        if candidate is not None:
            self._seen_hashes.add(candidate.lesson_hash)
            self._save_lesson_db(candidate)
            self._queue.append(candidate)
            self._stats["lessons_harvested"] += 1
        return candidate

    def process_one_lesson_sync(self, les: HarvestedLesson, deep_refine: bool = True) -> Dict[str, Any]:
        """Run Fast-Path T2L (`< 60 ms`) + optional Deep-Path KL-guarded DPO-KL under `gpu_lock`."""
        result: Dict[str, Any] = {"lesson_hash": les.lesson_hash, "kind": les.kind}
        with self.gpu_lock:
            # 1. Instant Zero-Backprop Text-to-LoRA compilation if hypernet loaded!
            if self.t2l is not None:
                t2l_rep = self.t2l.compile_lesson_live(
                    les.lesson_text, alpha=0.45 if deep_refine else 0.85, kl_cap=self.kl_cap, num_loops=3, persist=not deep_refine
                )
                result["t2l"] = asdict(t2l_rep)
                if not t2l_rep.rolled_back:
                    les.status = "t2l_compiled"
                    les.kl_drift = t2l_rep.kl_drift
                    self._stats["t2l_compiled"] += 1
                else:
                    les.status = "rolled_back"
                    les.kl_drift = t2l_rep.kl_drift
                    self._stats["rolled_back"] += 1

            # 2. Deep Idle Micro-Consolidation (8 steps DPO-KL -> exact verbatim habit lock-in!)
            if deep_refine and les.prompt and les.chosen:
                dpo_rep = self.learner.learn_episode(
                    prompt=les.prompt,
                    chosen=les.chosen,
                    rejected=les.rejected,
                    steps=14,
                    lr=1.5e-3,
                    lambda_kl=2.0,
                    beta=2.0,
                    num_loops=3,
                    tag=f"auto_{les.kind}",
                )
                result["dpo"] = asdict(dpo_rep)
                if not dpo_rep.rolled_back:
                    les.status = "consolidated"
                    les.kl_drift = dpo_rep.kl_drift
                    self._stats["dpo_consolidated"] += 1
                else:
                    les.status = "rolled_back"
                    les.kl_drift = dpo_rep.kl_drift
                    self._stats["rolled_back"] += 1

            # Enforce combined MOPD+T2L Frobenius norm ceiling so live continual learning never triggers stutter!
            if hasattr(self.learner, "clamp_adapter_norm"):
                clamped_norm = self.learner.clamp_adapter_norm(self.max_adapter_fro)
                result["adapter_fro_norm"] = clamped_norm

            self._stats["last_action_ts"] = time.time()
            self._save_lesson_db(les)
        return result

    async def _idle_loop(self) -> None:
        """Background idle consolidator: waits for `idle_seconds` of quiet GPU time, then consolidates."""
        loop = asyncio.get_running_loop()
        while True:
            try:
                await asyncio.sleep(2.0)
                if not self.enabled or not self._queue:
                    continue
                idle_for = time.time() - self.last_request_ts
                if idle_for < self.idle_seconds:
                    continue
                les = self._queue.pop(0)
                rep = await loop.run_in_executor(None, self.process_one_lesson_sync, les, True)
                print(
                    f"[AutonomousSelfImprover] Consolidated {les.kind} ({les.status}, kl={les.kl_drift:.4f}): "
                    f"{les.lesson_text[:90]!r}",
                    flush=True,
                )
            except asyncio.CancelledError:
                break
            except Exception as exc:
                print(f"[AutonomousSelfImprover] Background error: {exc}", flush=True)

    def list_lessons(self, limit: int = 20) -> List[Dict[str, Any]]:
        con = sqlite3.connect(self.db_path)
        rows = con.execute(
            "SELECT lesson_hash, kind, lesson_text, status, kl_drift, created_ts "
            "FROM autonomous_lessons ORDER BY created_ts DESC LIMIT ?",
            (limit,),
        ).fetchall()
        con.close()
        return [
            {
                "lesson_hash": r[0],
                "kind": r[1],
                "lesson_text": r[2],
                "status": r[3],
                "kl_drift": round(float(r[4]), 5),
                "created_ts": r[5],
            }
            for r in rows
        ]

    def status(self) -> Dict[str, Any]:
        return {
            "enabled": self.enabled,
            "t2l_hypernet_loaded": self.t2l is not None,
            "idle_seconds": self.idle_seconds,
            "kl_cap": self.kl_cap,
            "max_adapter_fro": self.max_adapter_fro,
            "queued_lessons": len(self._queue),
            "stats": dict(self._stats),
            "adapter_fro_norm": self.learner.adapter_fro_norm(),
        }


__all__ = ["AutonomousSelfImprover", "HarvestedLesson"]
