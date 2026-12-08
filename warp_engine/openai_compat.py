"""Shared OpenAI / Atomic Chat Compatibility Layer for Warp Engine (SSE, Binary QUIC, and HTTP/3).

Handles:
  - Model & `reasoning_effort` -> loop depth (`T=1`, `T=2`, `T=3`) mapping.
  - Extracting multimodal OpenAI messages (`data:image/...;base64,...` -> raw binary bytes for
    `CHUNK_VISION`, `input_audio` -> raw binary bytes for `CHUNK_AUDIO`, plus tool call history).
  - Incremental streaming parser (`ThinkAndToolStreamParser`) splitting Qwen3.5 `<think>...</think>`
    into OpenAI `delta.reasoning_content` vs `delta.content`, and `<tool_call>...</tool_call>` into
    OpenAI `delta.tool_calls` (with `finish_reason="tool_calls"`).
  - llama.cpp-compatible `timings` block so Atomic Chat displays real live tok/s and TTFT.
"""

from __future__ import annotations

import base64
import io
import json
import re
import uuid
from typing import Any, Dict, List, Optional, Tuple


MODEL_ALIASES: List[Dict[str, Any]] = [
    {
        "id": "hua-4b-preview",
        "name": "Hua-4B-preview Looped T=3 + FLM + MOPD (4090M QUIC)",
        "loops": 3,
        "context_window": 262144,
    },
    {
        "id": "hua-4b-preview-t1",
        "name": "Hua-4B-preview Fast T=1 (4090M QUIC)",
        "loops": 1,
        "context_window": 262144,
    },
    {
        "id": "qwen35-4b-loop-t3",
        "name": "Hua-4B-preview (alias: qwen35-4b-loop-t3)",
        "loops": 3,
        "context_window": 262144,
    },
    {
        "id": "qwen35-4b-loop-t1",
        "name": "Hua-4B-preview Fast T=1 (alias: qwen35-4b-loop-t1)",
        "loops": 1,
        "context_window": 262144,
    },
    {
        "id": "qwen35-4b-loop-run7",
        "name": "Hua-4B-preview (alias: run7)",
        "loops": 3,
        "context_window": 262144,
    },
]


def resolve_loop_depth(
    model_name: str,
    reasoning_effort: Optional[str] = None,
    explicit_loops: Optional[int] = None,
    default_loops: int = 3,
) -> int:
    """Resolve loop depth `T` from explicit `num_loops`, `reasoning_effort`, or model slug."""
    if explicit_loops is not None:
        return max(1, min(5, int(explicit_loops)))
    if reasoning_effort:
        eff = str(reasoning_effort).strip().lower()
        if eff in ("none", "off", "minimal"):
            return 1
        if eff == "low":
            return 2
        if eff in ("medium", "high", "xhigh"):
            return 3
    m = (model_name or "").strip().lower()
    if m.endswith("-t1") or "fast" in m:
        return 1
    if m.endswith("-t2"):
        return 2
    if m.endswith("-t3"):
        return 3
    return max(1, min(5, int(default_loops)))


def _decode_data_url(url: str) -> Tuple[str, bytes]:
    """Decode `data:<mime>;base64,...` (image, video, or audio) -> `(fmt, raw_bytes)`."""
    if url.startswith("data:"):
        header, _, b64 = url.partition(",")
        fmt = "bin"
        m = re.search(r"(?:image|video|audio)/([a-zA-Z0-9.+-]+)", header)
        if m:
            fmt = m.group(1).lower().replace("jpeg", "jpg")
        return fmt, base64.b64decode(b64)
    raise ValueError(f"Unsupported non-data URL: {url[:64]}")


def _extract_video_audio_16k_pcm(raw_video: bytes, max_seconds: float = 30.0) -> Optional[bytes]:
    """Extract synchronized 16 kHz mono PCM16 audio track from video bytes via ffmpeg (returns None if silent/no audio)."""
    import subprocess, tempfile, os

    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as tf:
            tf.write(raw_video)
            tmp_path = tf.name
        proc = subprocess.run(
            [
                "ffmpeg", "-hide_banner", "-loglevel", "error",
                "-i", tmp_path, "-vn", "-t", str(max_seconds),
                "-ac", "1", "-ar", "16000", "-f", "s16le", "pipe:1",
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=20,
        )
        if proc.returncode == 0 and len(proc.stdout) >= 3200:
            return proc.stdout
    except Exception:
        pass
    finally:
        if tmp_path and os.path.exists(tmp_path):
            try:
                os.unlink(tmp_path)
            except Exception:
                pass
    return None


def extract_multimodal_messages(
    raw_messages: List[Dict[str, Any]],
) -> Tuple[List[Dict[str, Any]], List[Tuple[Dict[str, Any], bytes]], List[Tuple[Dict[str, Any], bytes]]]:
    """Split OpenAI `messages` into `(normalized_messages, vision_frames, audio_chunks)`.

    Normalized messages preserve `{"type": "image"}` markers inside multimodal user turns so Qwen3.5's
    `AutoProcessor` splices each decoded binary image at the exact position in the conversation!
    """
    norm_msgs: List[Dict[str, Any]] = []
    vision_frames: List[Tuple[Dict[str, Any], bytes]] = []
    audio_chunks: List[Tuple[Dict[str, Any], bytes]] = []

    for msg in raw_messages:
        role = str(msg.get("role", "user"))
        content = msg.get("content", "")
        entry: Dict[str, Any] = {"role": role}

        # Preserve assistant tool_calls & tool responses for agentic chat UIs (Atomic Chat / dsh web)
        # Convert OpenAI JSON-string `arguments` -> dict so Qwen3.5's Jinja `|items` never fails!
        if role == "developer":
            entry["role"] = "system"
        if msg.get("tool_calls"):
            norm_tcs = []
            for tc in msg["tool_calls"]:
                tc_c = dict(tc)
                fn = dict(tc_c.get("function") or {})
                args = fn.get("arguments", {})
                if isinstance(args, str):
                    try:
                        parsed = json.loads(args)
                        if isinstance(parsed, dict):
                            fn["arguments"] = {k: v for k, v in parsed.items() if v is not None}
                        else:
                            fn["arguments"] = {"value": parsed}
                    except Exception:
                        fn["arguments"] = {"raw": args} if args.strip() else {}
                elif isinstance(args, dict):
                    fn["arguments"] = {k: v for k, v in args.items() if v is not None}
                else:
                    fn["arguments"] = {}
                tc_c["function"] = fn
                norm_tcs.append(tc_c)
            entry["tool_calls"] = norm_tcs
        if msg.get("tool_call_id"):
            entry["tool_call_id"] = msg["tool_call_id"]
        if msg.get("name"):
            entry["name"] = msg["name"]

        if isinstance(content, str) or content is None:
            entry["content"] = content or ""
            norm_msgs.append(entry)
            continue

        if isinstance(content, list):
            parts: List[Dict[str, Any]] = []
            text_only_parts: List[str] = []
            has_vision = False
            for item in content:
                if not isinstance(item, dict):
                    s = str(item)
                    parts.append({"type": "text", "text": s})
                    text_only_parts.append(s)
                    continue
                itype = item.get("type", "")
                if itype == "text":
                    t = str(item.get("text", ""))
                    parts.append({"type": "text", "text": t})
                    text_only_parts.append(t)
                elif itype in ("image_url", "image"):
                    raw_url = ""
                    if isinstance(item.get("image_url"), dict):
                        raw_url = str(item["image_url"].get("url", ""))
                    elif isinstance(item.get("image_url"), str):
                        raw_url = item["image_url"]
                    elif isinstance(item.get("url"), str):
                        raw_url = item["url"]
                    if raw_url.startswith("data:"):
                        try:
                            fmt, raw_b = _decode_data_url(raw_url)
                            w, h = 0, 0
                            try:
                                from PIL import Image

                                with Image.open(io.BytesIO(raw_b)) as im:
                                    w, h = im.size
                            except Exception:
                                pass
                            vision_frames.append(({"format": fmt, "width": w, "height": h}, raw_b))
                            parts.append({"type": "image"})
                            has_vision = True
                        except Exception:
                            parts.append({"type": "text", "text": "[vision_image_decode_failed]"})
                            text_only_parts.append("[vision_image_decode_failed]")
                    else:
                        parts.append({"type": "text", "text": "[vision_image_attached]"})
                        text_only_parts.append("[vision_image_attached]")
                elif itype in ("video_url", "video", "input_video"):
                    raw_url = ""
                    if isinstance(item.get("video_url"), dict):
                        raw_url = str(item["video_url"].get("url", ""))
                    elif isinstance(item.get("video_url"), str):
                        raw_url = item["video_url"]
                    elif isinstance(item.get("input_video"), dict):
                        raw_url = str(item["input_video"].get("data", "") or item["input_video"].get("url", ""))
                    elif isinstance(item.get("url"), str):
                        raw_url = item["url"]
                    raw_v: Optional[bytes] = None
                    fmt = "mp4"
                    try:
                        if raw_url.startswith("data:"):
                            fmt, raw_v = _decode_data_url(raw_url)
                        elif raw_url and not raw_url.startswith("http"):
                            raw_v = base64.b64decode(raw_url)
                    except Exception:
                        raw_v = None
                    if raw_v:
                        vision_frames.append(({"format": fmt, "is_video": True}, raw_v))
                        parts.append({"type": "image"})
                        has_vision = True
                        # Automatically extract synchronized audio track so Hua SEES & HEARS the video!
                        pcm_a = _extract_video_audio_16k_pcm(raw_v)
                        if pcm_a:
                            audio_chunks.append(({"codec": "pcm16", "sample_rate": 16000, "channels": 1}, pcm_a))
                            parts.append({"type": "text", "text": "<|audio_start|><|audio_pad|><|audio_end|>"})
                            text_only_parts.append("<|audio_start|><|audio_pad|><|audio_end|>")
                    else:
                        parts.append({"type": "text", "text": "[video_decode_failed]"})
                        text_only_parts.append("[video_decode_failed]")
                elif itype in ("input_audio", "audio", "audio_url"):
                    aud = item.get("input_audio") if isinstance(item.get("input_audio"), dict) else item
                    b64 = str(aud.get("data", ""))
                    raw_url = str(aud.get("url", "") or (item.get("audio_url", {}).get("url", "") if isinstance(item.get("audio_url"), dict) else ""))
                    fmt = str(aud.get("format", "wav"))
                    sr = int(aud.get("sample_rate", 16000))
                    raw_a: Optional[bytes] = None
                    if b64:
                        try:
                            raw_a = base64.b64decode(b64)
                        except Exception:
                            raw_a = None
                    elif raw_url.startswith("data:"):
                        try:
                            fmt, raw_a = _decode_data_url(raw_url)
                        except Exception:
                            raw_a = None
                    if raw_a:
                        audio_chunks.append(({"codec": fmt, "sample_rate": sr, "channels": 1}, raw_a))
                    # Native Qwen3.5 audio marker replaced in-place by 13 Hz Qwen3-Omni AuT embeddings!
                    parts.append({"type": "text", "text": "<|audio_start|><|audio_pad|><|audio_end|>"})
                    text_only_parts.append("<|audio_start|><|audio_pad|><|audio_end|>")

            entry["content"] = parts if has_vision else "\n".join(text_only_parts)
            norm_msgs.append(entry)
        else:
            entry["content"] = str(content)
            norm_msgs.append(entry)

    return norm_msgs, vision_frames, audio_chunks


def parse_qwen_tool_calls(text: str) -> Tuple[str, List[Dict[str, Any]]]:
    """Extract `<tool_call>...</tool_call>` blocks into OpenAI `tool_calls` list."""
    tool_calls: List[Dict[str, Any]] = []

    def _handle_match(m: re.Match[str]) -> str:
        raw = m.group(1).strip()
        name = ""
        args: Any = {}
        _RAW_TEXT_PARAMS = frozenset({"content", "text", "input", "code", "body", "command", "query", "message"})
        # 1. JSON format: {"name": "...", "arguments": {...}}
        try:
            obj = json.loads(raw)
            if isinstance(obj, dict) and "name" in obj:
                name = str(obj["name"])
                raw_args = obj.get("arguments", {})
                if isinstance(raw_args, dict):
                    args = {
                        k: v for k, v in raw_args.items()
                        if v is not None and not (k not in _RAW_TEXT_PARAMS and v == "None")
                    }
                else:
                    args = raw_args
        except Exception:
            # 2. Qwen3.5 XML function format: <function=foo><parameter=bar>val</parameter></function>
            # Tolerate missing closing </parameter> or </function> before end of tool_call!
            fm = re.search(r"<function=([^>]+)>([\s\S]*?)(?:</function>|$)", raw)
            if fm:
                name = fm.group(1).strip()
                body = fm.group(2)
                parsed_args: Dict[str, Any] = {}
                for pm in re.finditer(r"<parameter=([^>]+)>([\s\S]*?)(?:</parameter>|(?=<parameter=)|$)", body):
                    k = pm.group(1).strip()
                    v = pm.group(2)
                    # Strip a single leading/trailing newline added by Qwen3.5 XML formatting while preserving body indentation
                    if v.startswith("\n"):
                        v = v[1:]
                    if v.endswith("\n"):
                        v = v[:-1]
                    # Qwen3.5 Jinja renders Python None as literal "None" (or JSON "null") for unset optional params;
                    # omit them so strict schema validators (e.g. omp todo) never reject `"None"` as a string.
                    if k not in _RAW_TEXT_PARAMS and v.strip() in ("None", "null"):
                        continue
                    try:
                        val = json.loads(v)
                    except Exception:
                        val = v
                    if val is None and k not in _RAW_TEXT_PARAMS:
                        continue
                    parsed_args[k] = val
                args = parsed_args
        if name:
            arg_str = args if isinstance(args, str) else json.dumps(args, ensure_ascii=False)
            tool_calls.append(
                {
                    "id": f"call_{uuid.uuid4().hex[:10]}",
                    "type": "function",
                    "function": {"name": name, "arguments": arg_str},
                }
            )
            return ""
        return m.group(0)

    cleaned = re.sub(r"<tool_call>([\s\S]*?)</tool_call>", _handle_match, text).strip()
    return cleaned, tool_calls


def _strip_special_stops(s: str) -> str:
    return s.replace("<|im_end|>", "").replace("<|endoftext|>", "")


def split_think_and_content(text: str) -> Tuple[str, str]:
    """Split `<think>...</think>` reasoning from final assistant text for non-streaming responses."""
    text = _strip_special_stops(text)
    # Qwen3.5 chat template often opens `<think>\n` in the prompt or emits `<think>...</think>` in output
    m = re.search(r"^(?:<think>)?([\s\S]*?)</think>\s*([\s\S]*)$", text)
    if m and ("<think>" in text or "</think>" in text):
        return m.group(1).strip(), m.group(2).strip()
    # If model started in `<think>` and emitted `<tool_call>` without closing `</think>`, rescue the tool call!
    if text.startswith("<think>") and "<tool_call>" in text:
        idx = text.find("<tool_call>")
        return text[len("<think>") : idx].strip(), text[idx:].strip()
    return "", text.strip()


class ThinkAndToolStreamParser:
    """Incremental parser turning raw Qwen3.5 token text into OpenAI `reasoning_content`, `content`, & `tool_calls`."""

    def __init__(self, starts_in_think: bool = False) -> None:
        self.in_think = starts_in_think
        self.in_tool = False
        self._buf = ""
        self._tool_buf = ""
        self.emitted_tool_calls: List[Dict[str, Any]] = []

    def feed(self, piece: str) -> List[Dict[str, Any]]:
        """Feed one decoded piece; returns a list of OpenAI `delta` dicts to stream immediately."""
        deltas: List[Dict[str, Any]] = []
        piece = _strip_special_stops(piece)
        if not piece:
            return deltas
        self._buf += piece

        while self._buf:
            if self.in_think:
                end_i = self._buf.find("</think>")
                tci = self._buf.find("<tool_call>")
                # If model jumped straight into `<tool_call>` without emitting `</think>`, auto-close think & rescue tool call!
                if tci >= 0 and (end_i < 0 or tci < end_i):
                    r_part = self._buf[:tci]
                    if r_part:
                        deltas.append({"reasoning_content": r_part})
                    self._buf = self._buf[tci + len("<tool_call>") :]
                    self.in_think = False
                    self.in_tool = True
                    self._tool_buf = ""
                    continue
                if end_i >= 0:
                    r_part = self._buf[:end_i]
                    if r_part:
                        deltas.append({"reasoning_content": r_part})
                    self._buf = self._buf[end_i + len("</think>") :].lstrip("\n")
                    self.in_think = False
                    continue
                # Hold back up to 11 chars in case `</think>` or `<tool_call>` spans token boundary
                if len(self._buf) > 11:
                    emit = self._buf[:-11]
                    self._buf = self._buf[-11:]
                    deltas.append({"reasoning_content": emit})
                break

            if self.in_tool:
                end_t = self._buf.find("</tool_call>")
                if end_t >= 0:
                    self._tool_buf += self._buf[:end_t]
                    self._buf = self._buf[end_t + len("</tool_call>") :].lstrip("\n")
                    self.in_tool = False
                    _, tcs = parse_qwen_tool_calls(f"<tool_call>{self._tool_buf}</tool_call>")
                    self._tool_buf = ""
                    for tc in tcs:
                        idx = len(self.emitted_tool_calls)
                        self.emitted_tool_calls.append(tc)
                        deltas.append({"tool_calls": [{"index": idx, **tc}]})
                    continue
                break

            # Normal content mode: watch for `<think>`, `<tool_call>`, or bare `<function=`
            ti = self._buf.find("<think>")
            tci = self._buf.find("<tool_call>")
            bfi = self._buf.find("<function=")
            if ti >= 0 and (tci < 0 or ti < tci) and (bfi < 0 or ti < bfi):
                if ti > 0:
                    deltas.append({"content": self._buf[:ti]})
                self._buf = self._buf[ti + len("<think>") :]
                self.in_think = True
                continue
            if tci >= 0 and (bfi < 0 or tci < bfi):
                if tci > 0:
                    deltas.append({"content": self._buf[:tci]})
                self._buf = self._buf[tci + len("<tool_call>") :]
                self.in_tool = True
                self._tool_buf = ""
                continue
            if bfi >= 0:
                if bfi > 0:
                    deltas.append({"content": self._buf[:bfi]})
                # Keep `<function=` inside `_tool_buf` so parse_qwen_tool_calls extracts it cleanly
                self._buf = self._buf[bfi:]
                self.in_tool = True
                self._tool_buf = ""
                continue

            # Hold back tail if it could be a partial `<think>` / `<tool_call>` / `<function=` tag
            hold = 0
            for tag in ("<think>", "<tool_call>", "</think>", "<function="):
                for k in range(min(len(self._buf), len(tag) - 1), 0, -1):
                    if self._buf.endswith(tag[:k]):
                        hold = max(hold, k)
                        break
            if hold > 0:
                emit = self._buf[:-hold]
                self._buf = self._buf[-hold:]
                if emit:
                    deltas.append({"content": emit})
                break
            deltas.append({"content": self._buf})
            self._buf = ""
            break

        return deltas

    def flush(self) -> List[Dict[str, Any]]:
        deltas: List[Dict[str, Any]] = []
        if self.in_tool and (self._tool_buf or self._buf):
            _, tcs = parse_qwen_tool_calls(f"<tool_call>{self._tool_buf}{self._buf}</tool_call>")
            for tc in tcs:
                idx = len(self.emitted_tool_calls)
                self.emitted_tool_calls.append(tc)
                deltas.append({"tool_calls": [{"index": idx, **tc}]})
            self._tool_buf = ""
            self._buf = ""
            self.in_tool = False
            return deltas
        if self._buf:
            if self.in_think:
                deltas.append({"reasoning_content": self._buf})
            else:
                deltas.append({"content": self._buf})
            self._buf = ""
        return deltas


def format_timings(
    prompt_tokens: int,
    completion_tokens: int,
    ttft_ms: float,
    decode_tok_s: float,
    prefill_tok_s: float,
    cached_tokens: int = 0,
) -> Dict[str, Any]:
    """Emit llama.cpp-compatible `timings` so Atomic Chat displays real TPS & TTFT."""
    pred_ms = (max(1, completion_tokens - 1) / max(1e-3, decode_tok_s)) * 1000.0 if completion_tokens > 1 else 0.0
    return {
        "prompt_n": max(0, prompt_tokens - cached_tokens),
        "prompt_ms": round(ttft_ms, 2),
        "prompt_per_second": round(prefill_tok_s, 2),
        "predicted_n": completion_tokens,
        "predicted_ms": round(pred_ms, 2),
        "predicted_per_second": round(decode_tok_s, 2),
        "cache_n": cached_tokens,
    }
