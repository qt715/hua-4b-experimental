"""Native Binary Multimodal QUIC (`warp-v1`) + HTTP/3 (`h3`) Server & Persistent Client (`aioquic`).

Multiplexes TWO protocols on the same UDP `:8443` TLS 1.3 QUIC socket:
  1. `ALPN: warp-v1` (WarpProto v1 Binary Multimodal):
     - Zero base64 overhead for desktop screenshots (`CHUNK_VISION`) & audio (`CHUNK_AUDIO`).
     - Real `Qwen3_5VisionModel` GPU patch encoding + multi-turn messages + OpenAI `tools` +
       `reasoning_effort` -> loop depth (`T=1..3`) + instant `CONTROL_CANCEL` GPU barge-in.
  2. `ALPN: h3` (Standard HTTP/3 over QUIC):
     - Direct OpenAI-compatible `GET /health`, `GET /v1/models`, `POST /v1/chat/completions`
       (JSON & streaming SSE with `reasoning_content`, `tool_calls`, and `timings`) over QUIC!
"""

from __future__ import annotations

import asyncio
import datetime
import json
import os
import ssl
import threading
import time
import uuid
from pathlib import Path
from typing import Any, AsyncIterator, Dict, List, Optional, Tuple

from aioquic.asyncio import QuicConnectionProtocol, connect, serve
from aioquic.h3.connection import H3Connection
from aioquic.h3.events import DataReceived, HeadersReceived
from aioquic.quic.configuration import QuicConfiguration
from aioquic.quic.events import ConnectionTerminated, HandshakeCompleted, QuicEvent, StreamDataReceived
from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.x509.oid import NameOID

from warp_engine.openai_compat import (
    MODEL_ALIASES,
    ThinkAndToolStreamParser,
    extract_multimodal_messages,
    format_timings,
    parse_qwen_tool_calls,
    resolve_loop_depth,
    split_think_and_content,
)
from warp_engine.protocol import (
    AudioChunkSpec,
    AudioFrontEndAdapter,
    FrameFlags,
    FrameType,
    WarpFrame,
)

ALPN = ["warp-v1", "h3"]


def ensure_quic_certs(cert_dir: Path) -> Tuple[Path, Path]:
    """Ensure self-signed ECDSA TLS 1.3 cert/key exist for QUIC/HTTP3 over Tailscale."""
    cert_dir.mkdir(parents=True, exist_ok=True)
    cert_path = cert_dir / "warp_quic_cert.pem"
    key_path = cert_dir / "warp_quic_key.pem"
    if cert_path.exists() and key_path.exists():
        return cert_path, key_path

    key = ec.generate_private_key(ec.SECP256R1())
    subject = issuer = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "warp-engine.ts.net")])
    now = datetime.datetime.now(datetime.timezone.utc)
    cert = (
        x509.CertificateBuilder()
        .subject_name(subject)
        .issuer_name(issuer)
        .public_key(key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - datetime.timedelta(minutes=5))
        .not_valid_after(now + datetime.timedelta(days=365))
        .add_extension(
            x509.SubjectAlternativeName(
                [x509.DNSName("localhost"), x509.DNSName("warp-engine.ts.net"), x509.DNSName("laptop.tail9a8c0e.ts.net")]
            ),
            critical=False,
        )
        .sign(key, hashes.SHA256())
    )
    key_path.write_bytes(
        key.private_bytes(
            serialization.Encoding.PEM,
            serialization.PrivateFormat.PKCS8,
            serialization.NoEncryption(),
        )
    )
    os.chmod(key_path, 0o600)
    cert_path.write_bytes(cert.public_bytes(serialization.Encoding.PEM))
    return cert_path, key_path


class WarpQuicServerProtocol(QuicConnectionProtocol):
    """Handles multiplexed `warp-v1` binary streams AND `h3` HTTP/3 streams on a single QUIC port."""

    def __init__(
        self,
        *args: Any,
        engine: Any = None,
        audio_adapter: Optional[AudioFrontEndAdapter] = None,
        gpu_lock: Optional[threading.Lock] = None,
        prefs_db: Optional[Any] = None,
        default_loops: int = 3,
        autonomous: Optional[Any] = None,
        batcher: Optional[Any] = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(*args, **kwargs)
        self.engine = engine
        self.audio_adapter = audio_adapter
        self.gpu_lock = gpu_lock or threading.Lock()
        self.prefs_db = prefs_db
        self.default_loops = default_loops
        self.autonomous = autonomous
        self.batcher = batcher

        # Protocol mode negotiated by ALPN ("warp-v1" or "h3")
        self._is_h3: bool = False
        self._h3: Optional[H3Connection] = None
        self._h3_reqs: Dict[int, Dict[str, Any]] = {}

        # WarpProto v1 per-stream state
        self._buffers: Dict[int, bytearray] = {}
        self._reqs: Dict[int, Dict[str, Any]] = {}
        self._cancelled: set[int] = set()

    def quic_event_received(self, event: QuicEvent) -> None:
        if isinstance(event, HandshakeCompleted):
            if event.alpn_protocol == "h3":
                self._is_h3 = True
                self._h3 = H3Connection(self._quic)
            return

        if self._is_h3 and self._h3 is not None:
            for h3_ev in self._h3.handle_event(event):
                self._handle_h3_event(h3_ev)
            return

        if isinstance(event, StreamDataReceived):
            sid = event.stream_id
            buf = self._buffers.setdefault(sid, bytearray())
            buf.extend(event.data)
            while True:
                frame = WarpFrame.decode_from_buffer(buf)
                if frame is None:
                    break
                self._handle_frame(sid, frame)

    # ------------------------------------------------------------------
    # WarpProto v1 Binary Multimodal Handler
    # ------------------------------------------------------------------

    def _send_frame(self, sid: int, frame: WarpFrame, end_stream: bool = False) -> None:
        self._quic.send_stream_data(sid, frame.encode(), end_stream=end_stream)
        self.transmit()

    def _handle_frame(self, sid: int, frame: WarpFrame) -> None:
        if frame.frame_type == FrameType.PING:
            self._send_frame(
                sid,
                WarpFrame(
                    FrameType.PONG,
                    meta={
                        "client_ts_us": frame.meta.get("ts_us", 0),
                        "server_ts_us": time.time_ns() // 1000,
                        "vision_enabled": self.engine.vision_model is not None,
                        "precision": self.engine.precision,
                    },
                ),
                end_stream=True,
            )
            return

        if frame.frame_type == FrameType.CONTROL_CANCEL:
            target_sid = int(frame.meta.get("stream_id", sid))
            self._cancelled.add(sid)
            self._cancelled.add(target_sid)
            return

        if frame.frame_type == FrameType.REQ_START:
            self._reqs[sid] = {
                "params": frame.meta,
                "messages": list(frame.meta.get("messages", [])),
                "vision_frames": [],
                "audio_chunks": [],
            }
            return

        req = self._reqs.setdefault(
            sid, {"params": {}, "messages": [], "vision_frames": [], "audio_chunks": []}
        )

        if frame.frame_type == FrameType.CHUNK_TEXT:
            req["messages"].append(
                {"role": frame.meta.get("role", "user"), "content": frame.payload.decode("utf-8", "replace")}
            )
        elif frame.frame_type == FrameType.CHUNK_VISION:
            req["vision_frames"].append((frame.meta, frame.payload))
        elif frame.frame_type == FrameType.CHUNK_AUDIO:
            spec = AudioChunkSpec(
                codec=str(frame.meta.get("codec", "pcm16")),
                sample_rate=int(frame.meta.get("sample_rate", 16000)),
                channels=int(frame.meta.get("channels", 1)),
                timestamp_us=int(frame.meta.get("timestamp_us", 0)),
            )
            req["audio_chunks"].append((frame.payload, spec))
        elif frame.frame_type == FrameType.REQ_END:
            asyncio.create_task(self._run_generation(sid, req))

    def _inject_prefs(self, msgs: List[Dict[str, Any]]) -> None:
        if self.prefs_db is None or not msgs:
            return
        last = msgs[-1]
        # NEVER mutate `role == "tool"` outputs (breaks prefix cache on every subsequent turn!)
        if last.get("role") != "user":
            return
        c = last.get("content", "")
        text_probe = c if isinstance(c, str) else " ".join(
            str(p.get("text", "")) for p in c if isinstance(p, dict) and p.get("type") == "text"
        )
        matched = [
            p for p in self.prefs_db.match_preferences(text_probe)
            if p.pattern and p.pattern.lower() in text_probe.lower()
        ]
        if not matched:
            return
        pref_block = "Remembered user preferences:\n" + "\n".join(
            f"- [{p.policy}] {p.pattern}: {p.note}" for p in matched
        )
        if isinstance(c, str):
            last["content"] = pref_block + "\n\n" + c
        elif isinstance(c, list):
            last["content"] = [{"type": "text", "text": pref_block}] + list(c)

    async def _run_generation(self, sid: int, req: Dict[str, Any]) -> None:
        try:
            params = req["params"]
            msgs = req["messages"] or [{"role": "user", "content": ""}]
            self._inject_prefs(msgs)

            # Audio metadata notes (vision frames go straight to real Qwen3_5VisionModel when loaded!)
            vision_bytes = [vp for _, vp in req["vision_frames"]]
            has_vision_model = getattr(self.engine, "vision_model", None) is not None
            extra_notes = []
            if vision_bytes and not has_vision_model:
                for vm, vp in req["vision_frames"]:
                    extra_notes.append(
                        f"[vision_frame format={vm.get('format','png')} {vm.get('width',0)}x{vm.get('height',0)} bytes={len(vp)}]"
                    )
            has_native_audio = getattr(self.engine, "audio_tower", None) is not None
            audio_chunks_raw = list(req["audio_chunks"])
            if audio_chunks_raw and not has_native_audio:
                total_audio_bytes = sum(len(p) for p, _ in audio_chunks_raw)
                if self.audio_adapter is not None:
                    a_emb = self.audio_adapter.encode_audio_chunks(audio_chunks_raw, self.engine.device)
                    extra_notes.append(f"[audio_stream bytes={total_audio_bytes} tokens={a_emb.shape[0]}]")
                else:
                    extra_notes.append(f"[audio_stream bytes={total_audio_bytes}]")
            if extra_notes:
                last_c = msgs[-1].get("content", "")
                if isinstance(last_c, str):
                    msgs[-1]["content"] = "\n".join(extra_notes) + "\n" + last_c
                elif isinstance(last_c, list):
                    msgs[-1]["content"] = [{"type": "text", "text": "\n".join(extra_notes)}] + list(last_c)

            ct_kw = dict(params.get("chat_template_kwargs") or {})
            if "enable_thinking" in params and "enable_thinking" not in ct_kw:
                ct_kw["enable_thinking"] = bool(params["enable_thinking"])
            tools = params.get("tools")

            num_loops = resolve_loop_depth(
                str(params.get("model", "")),
                reasoning_effort=params.get("reasoning_effort"),
                explicit_loops=params.get("num_loops"),
                default_loops=self.default_loops,
            )
            max_tokens = int(params.get("max_tokens", 1024))
            temperature = float(params.get("temperature", 0.0))
            top_p = float(params.get("top_p", 0.9))
            use_mmflash = params.get("use_mmflash", None)
            block_size = int(params.get("block_size", 16))

            loop = asyncio.get_running_loop()
            seq = 0
            tok_queue: asyncio.Queue[Optional[Tuple[str, Any]]] = asyncio.Queue()

            def _on_tok(tid: int) -> None:
                if sid not in self._cancelled:
                    loop.call_soon_threadsafe(tok_queue.put_nowait, ("tok", tid))

            if self.batcher is not None:
                def _prep_inputs():
                    need_gpu = bool(vision_bytes or (audio_chunks_raw and has_native_audio))
                    if need_gpu:
                        with self.gpu_lock:
                            return self.engine.prepare_multimodal_inputs(
                                msgs,
                                vision_bytes_list=vision_bytes if vision_bytes else None,
                                audio_chunks_list=audio_chunks_raw if (audio_chunks_raw and has_native_audio) else None,
                                tools=tools,
                                chat_template_kwargs=ct_kw,
                            )
                    if hasattr(self.engine, "prepare_multimodal_inputs"):
                        return self.engine.prepare_multimodal_inputs(
                            msgs,
                            vision_bytes_list=None,
                            audio_chunks_list=None,
                            tools=tools,
                            chat_template_kwargs=ct_kw,
                        )
                    chat = self.engine.tokenizer.apply_chat_template(
                        msgs, tokenize=False, add_generation_prompt=True
                    )
                    return self.engine.tokenizer.encode(chat), None, False

                async def _run_batched():
                    try:
                        prompt_ids, inputs_embeds, starts_in_think = await loop.run_in_executor(None, _prep_inputs)
                        tok_queue.put_nowait(("meta", {"starts_in_think": starts_in_think, "prompt_tokens": len(prompt_ids)}))
                        res = await self.batcher.generate_async(
                            prompt_ids,
                            inputs_embeds=inputs_embeds,
                            starts_in_think=starts_in_think,
                            num_loops=num_loops,
                            max_new_tokens=max_tokens,
                            temperature=temperature,
                            top_p=top_p,
                            on_token=_on_tok,
                            cancel_check=lambda: sid in self._cancelled,
                        )
                        return res
                    finally:
                        tok_queue.put_nowait(None)

                fut = asyncio.create_task(_run_batched())
            else:
                def _worker():
                    with self.gpu_lock:
                        if hasattr(self.engine, "prepare_multimodal_inputs"):
                            prompt_ids, inputs_embeds, starts_in_think = self.engine.prepare_multimodal_inputs(
                                msgs,
                                vision_bytes_list=vision_bytes if vision_bytes else None,
                                audio_chunks_list=audio_chunks_raw if (audio_chunks_raw and has_native_audio) else None,
                                tools=tools,
                                chat_template_kwargs=ct_kw,
                            )
                        else:
                            chat = self.engine.tokenizer.apply_chat_template(
                                msgs, tokenize=False, add_generation_prompt=True
                            )
                            prompt_ids, inputs_embeds, starts_in_think = self.engine.tokenizer.encode(chat), None, False
                        loop.call_soon_threadsafe(
                            tok_queue.put_nowait,
                            ("meta", {"starts_in_think": starts_in_think, "prompt_tokens": len(prompt_ids)}),
                        )
                        eng_mmf = bool(getattr(self.engine, "enable_mmflash", False))
                        do_spec = (
                            bool(use_mmflash)
                            if use_mmflash is not None
                            else (eng_mmf and len(prompt_ids) < 16384)
                        )
                        res = self.engine.generate(
                            prompt_ids,
                            max_new_tokens=max_tokens,
                            num_loops=num_loops,
                            temperature=temperature,
                            top_p=top_p,
                            use_mmflash=do_spec,
                            block_size=block_size,
                            on_token=_on_tok,
                            inputs_embeds=inputs_embeds,
                            cancel_check=lambda: sid in self._cancelled,
                            starts_in_think=starts_in_think,
                        )
                    loop.call_soon_threadsafe(tok_queue.put_nowait, None)
                    return res

                fut = loop.run_in_executor(None, _worker)
            starts_in_think_flag = False
            stop_ids = getattr(self.engine, "stop_token_ids", {getattr(self.engine, "eos_token_id", -1)})
            while True:
                item = await tok_queue.get()
                if item is None:
                    break
                kind, val = item
                if kind == "meta":
                    starts_in_think_flag = bool(val.get("starts_in_think", False))
                    continue
                tid = int(val)
                if tid in stop_ids:
                    continue
                piece = self.engine.tokenizer.decode([tid], skip_special_tokens=False)
                self._send_frame(
                    sid,
                    WarpFrame(
                        FrameType.DELTA_TOKEN,
                        meta={"token_id": tid, "loop_depth": num_loops, "starts_in_think": starts_in_think_flag},
                        payload=piece.encode("utf-8"),
                        stream_seq=seq,
                    ),
                )
                seq += 1

            res = await fut
            if self.autonomous is not None:
                try:
                    self.autonomous.observe_conversation(msgs, assistant_reply=res.text)
                except Exception:
                    pass
            self._send_frame(
                sid,
                WarpFrame(
                    FrameType.STREAM_DONE,
                    meta={
                        "prompt_tokens": res.prompt_tokens,
                        "completion_tokens": res.completion_tokens,
                        "cached_tokens": getattr(res, "cached_tokens", 0),
                        "new_prompt_tokens": getattr(res, "new_prompt_tokens", res.prompt_tokens),
                        "loops_executed": res.loops_executed,
                        "ttft_ms": round(res.ttft_s * 1000.0, 2),
                        "decode_tok_s": round(res.decode_tok_s, 2),
                        "prefill_tok_s": round(res.prefill_tok_s, 2),
                        "mean_accepted": round(res.mean_accepted, 2),
                        "vision_frames_rx": len(req["vision_frames"]),
                        "vision_encoded": has_vision_model and len(req["vision_frames"]) > 0,
                        "audio_chunks_rx": len(req["audio_chunks"]),
                        "audio_encoded": has_native_audio and len(req["audio_chunks"]) > 0,
                        "active_concepts": getattr(res, "active_concepts", []),
                        "latent_thoughts_run": getattr(res, "latent_thoughts_run", 0),
                        "thinking_route": getattr(res, "thinking_route", "direct"),
                        "think_tokens_used": getattr(res, "think_tokens_used", 0),
                        "think_budget_hit": getattr(res, "think_budget_hit", False),
                        "prob_uncertainty": getattr(res, "prob_uncertainty", 0.0),
                        "prob_logit_uncertainty": getattr(res, "prob_logit_uncertainty", 0.0),
                        "prob_entropy": getattr(res, "prob_entropy", 0.0),
                        "final_loop_mixture_active": getattr(res, "final_loop_mixture_active", False),
                        "mopd_enabled": bool(getattr(self.engine, "mopd_enabled", False)),
                        "starts_in_think": starts_in_think_flag,
                        "cancelled": sid in self._cancelled,
                    },
                    flags=int(FrameFlags.END_OF_STREAM),
                    stream_seq=seq,
                ),
                end_stream=True,
            )
        except Exception as exc:
            self._send_frame(
                sid,
                WarpFrame(FrameType.ERROR, meta={"message": repr(exc)}, flags=int(FrameFlags.END_OF_STREAM)),
                end_stream=True,
            )
        finally:
            self._reqs.pop(sid, None)
            self._buffers.pop(sid, None)
            self._cancelled.discard(sid)

    # ------------------------------------------------------------------
    # Standard HTTP/3 (`ALPN: h3`) Handler on Same UDP :8443 Port!
    # ------------------------------------------------------------------

    def _h3_send_json(self, sid: int, status: int, obj: Any) -> None:
        assert self._h3 is not None
        body = json.dumps(obj).encode("utf-8")
        self._h3.send_headers(
            sid,
            [
                (b":status", str(status).encode()),
                (b"content-type", b"application/json"),
                (b"content-length", str(len(body)).encode()),
                (b"access-control-allow-origin", b"*"),
            ],
        )
        self._h3.send_data(sid, body, end_stream=True)
        self.transmit()

    def _handle_h3_event(self, event: Any) -> None:
        if isinstance(event, HeadersReceived):
            hdrs = {k.decode("latin1").lower(): v.decode("latin1") for k, v in event.headers}
            self._h3_reqs[event.stream_id] = {
                "method": hdrs.get(":method", "GET"),
                "path": hdrs.get(":path", "/"),
                "body": bytearray(),
            }
            if event.stream_ended:
                asyncio.create_task(self._dispatch_h3(event.stream_id))
        elif isinstance(event, DataReceived):
            st = self._h3_reqs.get(event.stream_id)
            if st is not None:
                st["body"].extend(event.data)
                if event.stream_ended:
                    asyncio.create_task(self._dispatch_h3(event.stream_id))

    async def _dispatch_h3(self, sid: int) -> None:
        req = self._h3_reqs.pop(sid, None)
        if req is None or self._h3 is None:
            return
        method = req["method"]
        path = req["path"].split("?")[0]
        try:
            if method == "OPTIONS":
                self._h3.send_headers(
                    sid,
                    [
                        (b":status", b"204"),
                        (b"access-control-allow-origin", b"*"),
                        (b"access-control-allow-methods", b"GET, POST, OPTIONS"),
                        (b"access-control-allow-headers", b"*"),
                    ],
                    end_stream=True,
                )
                self.transmit()
                return

            if path == "/health":
                self._h3_send_json(
                    sid,
                    200,
                    {
                        "status": "ok",
                        "transport": "http3-quic",
                        "precision": self.engine.precision,
                        "kv_dtype": self.engine.kv_dtype,
                        "vision_enabled": self.engine.vision_model is not None,
                    },
                )
                return

            if path == "/v1/models":
                now = int(time.time())
                self._h3_send_json(
                    sid,
                    200,
                    {
                        "object": "list",
                        "data": [
                            {"id": m["id"], "object": "model", "created": now, "owned_by": "warp-engine-h3"}
                            for m in MODEL_ALIASES
                        ],
                    },
                )
                return

            if method == "POST" and path == "/v1/chat/completions":
                payload = json.loads(req["body"].decode("utf-8"))
                await self._handle_h3_chat(sid, payload)
                return

            self._h3_send_json(sid, 404, {"error": f"Unknown HTTP/3 path: {path}"})
        except Exception as exc:
            self._h3_send_json(sid, 500, {"error": repr(exc)})

    async def _handle_h3_chat(self, sid: int, payload: Dict[str, Any]) -> None:
        assert self._h3 is not None
        model_id = str(payload.get("model", "qwen35-4b-loop-t3"))
        norm_msgs, vision_frames, audio_chunks = extract_multimodal_messages(payload.get("messages", []))
        self._inject_prefs(norm_msgs)
        vision_bytes = [vp for _, vp in vision_frames]
        ct_kw = dict(payload.get("chat_template_kwargs") or {})
        tools = payload.get("tools")
        n_loops = resolve_loop_depth(
            model_id,
            reasoning_effort=payload.get("reasoning_effort"),
            explicit_loops=payload.get("num_loops"),
            default_loops=self.default_loops,
        )
        max_tokens = int(payload.get("max_tokens") or payload.get("max_completion_tokens") or 1024)
        temperature = float(payload.get("temperature", 0.0))
        top_p = float(payload.get("top_p", 0.9))
        stream = bool(payload.get("stream", False))
        req_id = f"chatcmpl-h3-{uuid.uuid4().hex[:10]}"
        created = int(time.time())
        loop = asyncio.get_running_loop()

        if not stream:
            def _sync():
                with self.gpu_lock:
                    pids, embeds, starts_in_think = self.engine.prepare_multimodal_inputs(
                        norm_msgs,
                        vision_bytes_list=vision_bytes or None,
                        audio_chunks_list=audio_chunks or None,
                        tools=tools,
                        chat_template_kwargs=ct_kw,
                    )
                    res = self.engine.generate(
                        pids,
                        max_new_tokens=max_tokens,
                        num_loops=n_loops,
                        temperature=temperature,
                        top_p=top_p,
                        use_mmflash=False,
                        inputs_embeds=embeds,
                    )
                    return res, starts_in_think

            res, starts_in_think = await loop.run_in_executor(None, _sync)
            raw_txt = ("<think>" + res.text) if (starts_in_think and "</think>" in res.text and not res.text.startswith("<think>")) else res.text
            rc, content = split_think_and_content(raw_txt)
            content, tcs = parse_qwen_tool_calls(content)
            msg_out: Dict[str, Any] = {"role": "assistant", "content": content}
            if rc:
                msg_out["reasoning_content"] = rc
            if tcs:
                msg_out["tool_calls"] = tcs
            self._h3_send_json(
                sid,
                200,
                {
                    "id": req_id,
                    "object": "chat.completion",
                    "created": created,
                    "model": model_id,
                    "choices": [{"index": 0, "message": msg_out, "finish_reason": "tool_calls" if tcs else "stop"}],
                    "usage": {
                        "prompt_tokens": res.prompt_tokens,
                        "completion_tokens": res.completion_tokens,
                        "total_tokens": res.prompt_tokens + res.completion_tokens,
                    },
                    "timings": format_timings(
                        res.prompt_tokens, res.completion_tokens, res.ttft_s * 1000.0, res.decode_tok_s, res.prefill_tok_s, res.cached_tokens
                    ),
                },
            )
            return

        # Real HTTP/3 streaming SSE over QUIC!
        self._h3.send_headers(
            sid,
            [
                (b":status", b"200"),
                (b"content-type", b"text/event-stream"),
                (b"cache-control", b"no-cache"),
                (b"access-control-allow-origin", b"*"),
            ],
        )
        self.transmit()

        q: asyncio.Queue[Any] = asyncio.Queue()

        def _worker():
            try:
                with self.gpu_lock:
                    pids, embeds, starts_in_think = self.engine.prepare_multimodal_inputs(
                        norm_msgs,
                        vision_bytes_list=vision_bytes or None,
                        audio_chunks_list=audio_chunks or None,
                        tools=tools,
                        chat_template_kwargs=ct_kw,
                    )
                    loop.call_soon_threadsafe(q.put_nowait, ("init", starts_in_think))
                    res = self.engine.generate(
                        pids,
                        max_new_tokens=max_tokens,
                        num_loops=n_loops,
                        temperature=temperature,
                        top_p=top_p,
                        use_mmflash=False,
                        on_token=lambda tid: loop.call_soon_threadsafe(q.put_nowait, ("tok", tid)),
                        inputs_embeds=embeds,
                    )
                    loop.call_soon_threadsafe(q.put_nowait, ("done", res))
            except Exception as exc:
                loop.call_soon_threadsafe(q.put_nowait, ("err", repr(exc)))

        loop.run_in_executor(None, _worker)
        parser = ThinkAndToolStreamParser(starts_in_think=False)
        while True:
            kind, val = await q.get()
            if kind == "init":
                parser = ThinkAndToolStreamParser(starts_in_think=bool(val))
            elif kind == "tok":
                if val in getattr(self.engine, "stop_token_ids", {self.engine.eos_token_id}):
                    continue
                piece = self.engine.tokenizer.decode([val], skip_special_tokens=False)
                for d in parser.feed(piece):
                    ev = {"id": req_id, "object": "chat.completion.chunk", "created": created, "model": model_id,
                          "choices": [{"index": 0, "delta": d, "finish_reason": None}]}
                    self._h3.send_data(sid, f"data: {json.dumps(ev)}\n\n".encode(), end_stream=False)
                    self.transmit()
            elif kind == "done":
                for d in parser.flush():
                    ev = {"id": req_id, "object": "chat.completion.chunk", "created": created, "model": model_id,
                          "choices": [{"index": 0, "delta": d, "finish_reason": None}]}
                    self._h3.send_data(sid, f"data: {json.dumps(ev)}\n\n".encode(), end_stream=False)
                res = val
                end_ev = {
                    "id": req_id,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": model_id,
                    "choices": [{"index": 0, "delta": {}, "finish_reason": "tool_calls" if parser.emitted_tool_calls else "stop"}],
                    "usage": {
                        "prompt_tokens": res.prompt_tokens,
                        "completion_tokens": res.completion_tokens,
                        "total_tokens": res.prompt_tokens + res.completion_tokens,
                    },
                    "timings": format_timings(
                        res.prompt_tokens, res.completion_tokens, res.ttft_s * 1000.0, res.decode_tok_s, res.prefill_tok_s, res.cached_tokens
                    ),
                }
                self._h3.send_data(sid, f"data: {json.dumps(end_ev)}\n\ndata: [DONE]\n\n".encode(), end_stream=True)
                self.transmit()
                break
            else:
                self._h3.send_data(sid, f"data: {json.dumps({'error': val})}\n\ndata: [DONE]\n\n".encode(), end_stream=True)
                self.transmit()
                break


async def start_quic_server(
    engine: Any,
    host: str = "0.0.0.0",
    port: int = 8443,
    cert_dir: str = "./certs",
    gpu_lock: Optional[threading.Lock] = None,
    prefs_db: Optional[Any] = None,
    default_loops: int = 3,
    autonomous: Optional[Any] = None,
    batcher: Optional[Any] = None,
) -> Any:
    cert_path, key_path = ensure_quic_certs(Path(cert_dir))
    qcfg = QuicConfiguration(
        is_client=False,
        alpn_protocols=ALPN,
        max_datagram_frame_size=65536,
        idle_timeout=3600.0,
    )
    qcfg.load_cert_chain(str(cert_path), str(key_path))
    audio_adapter = AudioFrontEndAdapter(hidden_size=engine.hidden_size).to(engine.device)

    return await serve(
        host,
        port,
        configuration=qcfg,
        create_protocol=lambda *a, **kw: WarpQuicServerProtocol(
            *a,
            engine=engine,
            audio_adapter=audio_adapter,
            gpu_lock=gpu_lock,
            prefs_db=prefs_db,
            default_loops=default_loops,
            autonomous=autonomous,
            batcher=batcher,
            **kw,
        ),
    )


# ---------------------------------------------------------------------------
# Persistent 0-RTT Multiplexed WarpProto v1 Client Pool + HTTP/3 Test Helper
# ---------------------------------------------------------------------------

class _MultiplexedWarpClientProto(QuicConnectionProtocol):
    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._bufs: Dict[int, bytearray] = {}
        self._queues: Dict[int, asyncio.Queue[Tuple[str, Any]]] = {}
        self.closed = False

    def register_stream(self, sid: int) -> asyncio.Queue[Tuple[str, Any]]:
        q: asyncio.Queue[Tuple[str, Any]] = asyncio.Queue()
        self._queues[sid] = q
        self._bufs[sid] = bytearray()
        return q

    def unregister_stream(self, sid: int) -> None:
        self._queues.pop(sid, None)
        self._bufs.pop(sid, None)

    def quic_event_received(self, event: QuicEvent) -> None:
        if isinstance(event, ConnectionTerminated):
            self.closed = True
            for q in list(self._queues.values()):
                q.put_nowait(("error", "QUIC connection terminated"))
            return
        if isinstance(event, StreamDataReceived):
            sid = event.stream_id
            buf = self._bufs.get(sid)
            q = self._queues.get(sid)
            if buf is None or q is None:
                return
            buf.extend(event.data)
            while True:
                fr = WarpFrame.decode_from_buffer(buf)
                if fr is None:
                    break
                if fr.frame_type == FrameType.DELTA_TOKEN:
                    q.put_nowait(("token", (fr.payload.decode("utf-8", "replace"), fr.meta)))
                elif fr.frame_type == FrameType.STREAM_DONE:
                    q.put_nowait(("done", fr.meta))
                elif fr.frame_type == FrameType.PONG:
                    q.put_nowait(("pong", fr.meta))
                elif fr.frame_type == FrameType.ERROR:
                    q.put_nowait(("error", fr.meta.get("message", "Unknown QUIC error")))


class WarpQuicPool:
    """Maintains a persistent TLS 1.3 QUIC (`warp-v1`) connection with keepalive pings, auto-reconnect, & retry."""

    def __init__(self, host: str, port: int = 8443, verify_mode: bool = False, keepalive_s: float = 20.0) -> None:
        self.host = host
        self.port = port
        self.keepalive_s = keepalive_s
        self.qcfg = QuicConfiguration(
            is_client=True,
            alpn_protocols=["warp-v1"],
            max_datagram_frame_size=65536,
            idle_timeout=3600.0,
        )
        if not verify_mode:
            self.qcfg.verify_mode = ssl.CERT_NONE
        self._cm: Optional[Any] = None
        self._proto: Optional[_MultiplexedWarpClientProto] = None
        self._conn_lock = asyncio.Lock()
        self._keepalive_task: Optional[asyncio.Task[Any]] = None

    async def _ensure_proto(self) -> _MultiplexedWarpClientProto:
        async with self._conn_lock:
            if self._proto is not None and not self._proto.closed:
                return self._proto
            await self._close_unlocked()
            cm = connect(self.host, self.port, configuration=self.qcfg, create_protocol=_MultiplexedWarpClientProto)
            proto = await cm.__aenter__()
            self._cm = cm
            self._proto = proto
            if self.keepalive_s > 0 and (self._keepalive_task is None or self._keepalive_task.done()):
                self._keepalive_task = asyncio.create_task(self._keepalive_loop())
            return proto

    async def _keepalive_loop(self) -> None:
        try:
            while True:
                await asyncio.sleep(self.keepalive_s)
                if self._proto is None or self._proto.closed:
                    continue
                try:
                    await self.ping(timeout=5.0)
                except Exception:
                    await self.close()
        except asyncio.CancelledError:
            pass

    async def _close_unlocked(self) -> None:
        if self._cm is not None:
            try:
                await self._cm.__aexit__(None, None, None)
            except Exception:
                pass
        self._cm = None
        self._proto = None

    async def close(self) -> None:
        if self._keepalive_task is not None:
            self._keepalive_task.cancel()
            self._keepalive_task = None
        async with self._conn_lock:
            await self._close_unlocked()

    async def ping(self, timeout: float = 5.0) -> Dict[str, Any]:
        proto = await self._ensure_proto()
        sid = proto._quic.get_next_available_stream_id()
        q = proto.register_stream(sid)
        try:
            t0 = time.perf_counter()
            fr = WarpFrame(FrameType.PING, meta={"ts_us": time.time_ns() // 1000})
            proto._quic.send_stream_data(sid, fr.encode(), end_stream=True)
            proto.transmit()
            kind, meta = await asyncio.wait_for(q.get(), timeout=timeout)
            if kind != "pong":
                raise RuntimeError(f"QUIC ping failed: {meta}")
            meta["rtt_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
            return meta
        finally:
            proto.unregister_stream(sid)

    async def stream_chat(
        self,
        messages: List[Dict[str, Any]],
        vision_frames: Optional[List[Tuple[Dict[str, Any], bytes]]] = None,
        audio_chunks: Optional[List[Tuple[Dict[str, Any], bytes]]] = None,
        params: Optional[Dict[str, Any]] = None,
        cancel_event: Optional[asyncio.Event] = None,
    ) -> AsyncIterator[Tuple[str, Any]]:
        """Stream `(kind, payload)` over a persistent multiplexed QUIC connection with transparent reconnect retry."""
        for attempt in range(2):
            emitted_any = False
            try:
                proto = await self._ensure_proto()
            except Exception:
                await self.close()
                if attempt == 0:
                    continue
                raise

            sid = proto._quic.get_next_available_stream_id()
            q = proto.register_stream(sid)
            cancel_sent = False
            retry_conn = False
            try:
                start_meta = dict(params or {})
                start_meta["messages"] = messages
                frames = [WarpFrame(FrameType.REQ_START, meta=start_meta)]
                for vm, vp in (vision_frames or []):
                    frames.append(WarpFrame(FrameType.CHUNK_VISION, meta=vm, payload=vp))
                for am, ap in (audio_chunks or []):
                    frames.append(WarpFrame(FrameType.CHUNK_AUDIO, meta=am, payload=ap))
                frames.append(WarpFrame(FrameType.REQ_END, flags=int(FrameFlags.END_OF_STREAM)))

                proto._quic.send_stream_data(sid, b"".join(f.encode() for f in frames), end_stream=False)
                proto.transmit()

                while True:
                    if cancel_event is not None and cancel_event.is_set() and not cancel_sent:
                        cfr = WarpFrame(FrameType.CONTROL_CANCEL, meta={"stream_id": sid})
                        proto._quic.send_stream_data(sid, cfr.encode(), end_stream=True)
                        proto.transmit()
                        cancel_sent = True

                    try:
                        kind, val = await asyncio.wait_for(q.get(), timeout=0.25)
                    except asyncio.TimeoutError:
                        if proto.closed:
                            if not emitted_any and attempt == 0:
                                retry_conn = True
                                break
                            yield ("error", "QUIC connection terminated")
                            break
                        continue

                    if kind == "error" and "terminated" in str(val).lower() and not emitted_any and attempt == 0:
                        retry_conn = True
                        break

                    if kind == "token":
                        emitted_any = True
                    yield (kind, val)
                    if kind in ("done", "error"):
                        break
            except asyncio.CancelledError:
                if not proto.closed and not cancel_sent:
                    cfr = WarpFrame(FrameType.CONTROL_CANCEL, meta={"stream_id": sid})
                    proto._quic.send_stream_data(sid, cfr.encode(), end_stream=True)
                    proto.transmit()
                raise
            finally:
                proto.unregister_stream(sid)

            if retry_conn:
                await self.close()
                continue
            break


class WarpQuicClient:
    """Async QUIC binary multimodal client (compatible with tests & direct scripts)."""

    def __init__(self, host: str, port: int = 8443, verify_mode: bool = False) -> None:
        self.host = host
        self.port = port
        self.qcfg = QuicConfiguration(is_client=True, alpn_protocols=["warp-v1"], max_datagram_frame_size=65536)
        if not verify_mode:
            self.qcfg.verify_mode = ssl.CERT_NONE

    async def generate_stream(
        self,
        text: str,
        vision_frames: Optional[List[Tuple[Dict[str, Any], bytes]]] = None,
        audio_chunks: Optional[List[Tuple[Dict[str, Any], bytes]]] = None,
        num_loops: int = 3,
        max_tokens: int = 256,
        temperature: float = 0.0,
        use_mmflash: bool = True,
        block_size: int = 8,
    ) -> Tuple[str, Dict[str, Any]]:
        pool = WarpQuicPool(self.host, self.port)
        pieces: List[str] = []
        stats: Dict[str, Any] = {}
        try:
            async for kind, val in pool.stream_chat(
                messages=[{"role": "user", "content": text}],
                vision_frames=vision_frames,
                audio_chunks=audio_chunks,
                params={
                    "num_loops": num_loops,
                    "max_tokens": max_tokens,
                    "temperature": temperature,
                    "use_mmflash": use_mmflash,
                    "block_size": block_size,
                },
            ):
                if kind == "token":
                    pieces.append(val[0])
                elif kind == "done":
                    stats.update(val)
                elif kind == "error":
                    stats["error"] = val
        finally:
            await pool.close()
        return "".join(pieces), stats


async def h3_request(
    host: str,
    port: int,
    method: str,
    path: str,
    body: Optional[bytes] = None,
    headers: Optional[Dict[str, str]] = None,
) -> Tuple[int, bytes]:
    """Direct HTTP/3 (`ALPN: h3`) client request over QUIC UDP."""
    qcfg = QuicConfiguration(is_client=True, alpn_protocols=["h3"], max_datagram_frame_size=65536)
    qcfg.verify_mode = ssl.CERT_NONE
    done = asyncio.Event()
    status_out = [0]
    data_out = bytearray()

    class _H3Client(QuicConnectionProtocol):
        def __init__(self, *a: Any, **kw: Any) -> None:
            super().__init__(*a, **kw)
            self._h3 = H3Connection(self._quic)

        def quic_event_received(self, event: QuicEvent) -> None:
            for ev in self._h3.handle_event(event):
                if isinstance(ev, HeadersReceived):
                    for k, v in ev.headers:
                        if k == b":status":
                            status_out[0] = int(v.decode())
                    if ev.stream_ended:
                        done.set()
                elif isinstance(ev, DataReceived):
                    data_out.extend(ev.data)
                    if ev.stream_ended:
                        done.set()

    async with connect(host, port, configuration=qcfg, create_protocol=_H3Client) as proto:
        sid = proto._quic.get_next_available_stream_id()
        req_hdrs = [
            (b":method", method.encode()),
            (b":scheme", b"https"),
            (b":authority", f"{host}:{port}".encode()),
            (b":path", path.encode()),
        ]
        for k, v in (headers or {}).items():
            req_hdrs.append((k.lower().encode(), v.encode()))
        proto._h3.send_headers(sid, req_hdrs, end_stream=(body is None))
        if body is not None:
            proto._h3.send_data(sid, body, end_stream=True)
        proto.transmit()
        await asyncio.wait_for(done.wait(), timeout=60.0)
    return status_out[0], bytes(data_out)
