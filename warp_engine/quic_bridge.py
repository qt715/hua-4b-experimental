"""Local QUIC-to-OpenAI Bridge Daemon (`warp-quic-bridge`) for Atomic Chat, dsh web, and omp.

Runs locally at `http://127.0.0.1:18085/v1` and keeps a persistent 0-RTT TLS 1.3 QUIC
(`WarpProto v1`) connection open to the RTX 4090 Mobile (`udp://127.0.0.1:8443`):
  - Decodes OpenAI `data:image/...;base64,...` screenshots & `input_audio` locally into raw binary
    `CHUNK_VISION` / `CHUNK_AUDIO` frames before sending over Tailscale QUIC (33% smaller wire payload).
  - Translates UI Stop / HTTP disconnect directly into a QUIC `CONTROL_CANCEL` barge-in frame.
  - Exposes `qwen35-4b-loop-t3` (`T=3` looped reasoning) and `qwen35-4b-loop-t1` (`T=1` warp fast)
    plus `reasoning_effort`, OpenAI `tools` / `tool_calls`, `reasoning_content`, and `timings` (TPS/TTFT).
"""

from __future__ import annotations

import argparse
import asyncio
import json
import time
import uuid
from contextlib import asynccontextmanager
from typing import Any, Dict, List, Optional

import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse

from warp_engine.openai_compat import (
    MODEL_ALIASES,
    ThinkAndToolStreamParser,
    extract_multimodal_messages,
    format_timings,
    parse_qwen_tool_calls,
    resolve_loop_depth,
    split_think_and_content,
)
from warp_engine.quic_transport import WarpQuicPool


def create_quic_bridge_app(remote_host: str = "127.0.0.1", remote_port: int = 8443) -> FastAPI:
    pool = WarpQuicPool(host=remote_host, port=remote_port)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        try:
            pong = await pool.ping(timeout=5.0)
            print(
                f"[WarpQuicBridge] Connected persistent QUIC (warp-v1) -> {remote_host}:{remote_port} "
                f"(rtt={pong.get('rtt_ms')}ms, precision={pong.get('precision')}, vision={pong.get('vision_enabled')})",
                flush=True,
            )
        except Exception as exc:
            print(f"[WarpQuicBridge] Initial QUIC ping deferred ({exc}); will auto-connect on first request.", flush=True)
        try:
            yield
        finally:
            await pool.close()

    app = FastAPI(title="Warp QUIC-to-OpenAI Bridge (Atomic Chat / dsh / omp)", lifespan=lifespan)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.get("/health")
    async def health() -> Dict[str, Any]:
        try:
            pong = await pool.ping(timeout=5.0)
            return {
                "status": "ok",
                "transport": "warp-v1-quic",
                "remote": f"udp://{remote_host}:{remote_port}",
                **pong,
            }
        except Exception as exc:
            raise HTTPException(status_code=503, detail=f"QUIC backend unreachable: {exc}")

    @app.get("/v1/models")
    async def list_models() -> Dict[str, Any]:
        now = int(time.time())
        return {
            "object": "list",
            "data": [
                {
                    "id": m["id"],
                    "object": "model",
                    "created": now,
                    "owned_by": "warp-quic-4090m",
                    "context_window": m["context_window"],
                    "meta": {"n_ctx_train": m["context_window"]},
                }
                for m in MODEL_ALIASES
            ],
        }

    @app.post("/v1/chat/completions")
    async def chat_completions(request: Request):
        body = await request.json()
        model_id = str(body.get("model", "qwen35-4b-loop-t3"))
        raw_msgs = body.get("messages", [])
        norm_msgs, vision_frames, audio_chunks = extract_multimodal_messages(raw_msgs)

        n_loops = resolve_loop_depth(
            model_id,
            reasoning_effort=body.get("reasoning_effort"),
            explicit_loops=body.get("num_loops"),
            default_loops=3,
        )
        max_tokens = int(body.get("max_tokens") or body.get("max_completion_tokens") or 4096)
        # Honor explicit temperature=0.0, but default omitted temperature to Qwen3.5's 0.6 to avoid greedy loops in agents!
        temperature = float(body["temperature"]) if body.get("temperature") is not None else 0.6
        top_p = float(body["top_p"]) if body.get("top_p") is not None else 0.95
        stream = bool(body.get("stream", False))
        ct_kw = dict(body.get("chat_template_kwargs") or {})
        if "enable_thinking" in body and "enable_thinking" not in ct_kw:
            ct_kw["enable_thinking"] = bool(body["enable_thinking"])

        params: Dict[str, Any] = {
            "model": model_id,
            "num_loops": n_loops,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "top_p": top_p,
            "chat_template_kwargs": ct_kw,
        }
        if body.get("tools"):
            params["tools"] = body["tools"]
        if body.get("reasoning_effort"):
            params["reasoning_effort"] = body["reasoning_effort"]

        req_id = f"chatcmpl-q-{uuid.uuid4().hex[:10]}"
        created = int(time.time())

        if not stream:
            pieces: List[str] = []
            stats: Dict[str, Any] = {}
            async for kind, val in pool.stream_chat(
                messages=norm_msgs,
                vision_frames=vision_frames,
                audio_chunks=audio_chunks,
                params=params,
            ):
                if kind == "token":
                    pieces.append(val[0])
                elif kind == "done":
                    stats.update(val)
                elif kind == "error":
                    raise HTTPException(status_code=502, detail=str(val))

            raw_txt = "".join(pieces)
            if stats.get("starts_in_think") and "</think>" in raw_txt and not raw_txt.startswith("<think>"):
                raw_txt = "<think>" + raw_txt
            rc, content = split_think_and_content(raw_txt)
            content, tcs = parse_qwen_tool_calls(content)
            msg_out: Dict[str, Any] = {"role": "assistant", "content": content}
            if rc:
                msg_out["reasoning_content"] = rc
            if tcs:
                msg_out["tool_calls"] = tcs

            p_tok = int(stats.get("prompt_tokens", 0))
            c_tok = int(stats.get("completion_tokens", 0))
            return {
                "id": req_id,
                "object": "chat.completion",
                "created": created,
                "model": model_id,
                "choices": [{"index": 0, "message": msg_out, "finish_reason": "tool_calls" if tcs else "stop"}],
                "usage": {
                    "prompt_tokens": p_tok,
                    "completion_tokens": c_tok,
                    "total_tokens": p_tok + c_tok,
                    "prompt_tokens_details": {"cached_tokens": int(stats.get("cached_tokens", 0))},
                },
                "timings": format_timings(
                    p_tok,
                    c_tok,
                    float(stats.get("ttft_ms", 0.0)),
                    float(stats.get("decode_tok_s", 0.0)),
                    float(stats.get("prefill_tok_s", 0.0)),
                    int(stats.get("cached_tokens", 0)),
                ),
                "warp_metrics": stats,
            }

        # Streaming SSE with instant HTTP-disconnect -> QUIC CONTROL_CANCEL barge-in!
        cancel_evt = asyncio.Event()

        async def _disconnect_watcher():
            try:
                while not cancel_evt.is_set():
                    if await request.is_disconnected():
                        cancel_evt.set()
                        break
                    await asyncio.sleep(0.15)
            except asyncio.CancelledError:
                pass

        async def _sse_gen():
            watcher = asyncio.create_task(_disconnect_watcher())
            parser: Optional[ThinkAndToolStreamParser] = None
            sent_role = False
            last_sse_ts = time.monotonic()
            try:
                async for kind, val in pool.stream_chat(
                    messages=norm_msgs,
                    vision_frames=vision_frames,
                    audio_chunks=audio_chunks,
                    params=params,
                    cancel_event=cancel_evt,
                ):
                    if kind == "token":
                        piece, meta = val
                        if parser is None:
                            parser = ThinkAndToolStreamParser(starts_in_think=bool(meta.get("starts_in_think", False)))
                        emitted_any = False
                        for d in parser.feed(piece):
                            if not sent_role:
                                d = {"role": "assistant", **d}
                                sent_role = True
                            chunk = {
                                "id": req_id,
                                "object": "chat.completion.chunk",
                                "created": created,
                                "model": model_id,
                                "choices": [{"index": 0, "delta": d, "finish_reason": None}],
                            }
                            yield f"data: {json.dumps(chunk)}\n\n"
                            emitted_any = True
                            last_sse_ts = time.monotonic()
                        # Keep SSE stream alive while buffering large `<tool_call>` payloads (e.g. full-file `write`)!
                        if not emitted_any and (time.monotonic() - last_sse_ts) >= 1.0:
                            hb = {
                                "id": req_id,
                                "object": "chat.completion.chunk",
                                "created": created,
                                "model": model_id,
                                "choices": [{"index": 0, "delta": {}, "finish_reason": None}],
                            }
                            yield f"data: {json.dumps(hb)}\n\n"
                            last_sse_ts = time.monotonic()
                    elif kind == "done":
                        if parser is not None:
                            for d in parser.flush():
                                if not sent_role:
                                    d = {"role": "assistant", **d}
                                    sent_role = True
                                chunk = {
                                    "id": req_id,
                                    "object": "chat.completion.chunk",
                                    "created": created,
                                    "model": model_id,
                                    "choices": [{"index": 0, "delta": d, "finish_reason": None}],
                                }
                                yield f"data: {json.dumps(chunk)}\n\n"
                        p_tok = int(val.get("prompt_tokens", 0))
                        c_tok = int(val.get("completion_tokens", 0))
                        finish = "tool_calls" if (parser and parser.emitted_tool_calls) else "stop"
                        end_chunk = {
                            "id": req_id,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": model_id,
                            "choices": [{"index": 0, "delta": {}, "finish_reason": finish}],
                            "usage": {
                                "prompt_tokens": p_tok,
                                "completion_tokens": c_tok,
                                "total_tokens": p_tok + c_tok,
                                "prompt_tokens_details": {"cached_tokens": int(val.get("cached_tokens", 0))},
                            },
                            "timings": format_timings(
                                p_tok,
                                c_tok,
                                float(val.get("ttft_ms", 0.0)),
                                float(val.get("decode_tok_s", 0.0)),
                                float(val.get("prefill_tok_s", 0.0)),
                                int(val.get("cached_tokens", 0)),
                            ),
                            "warp_metrics": val,
                        }
                        yield f"data: {json.dumps(end_chunk)}\n\n"
                        yield "data: [DONE]\n\n"
                        break
                    elif kind == "error":
                        yield f"data: {json.dumps({'error': {'message': str(val)}})}\n\n"
                        yield "data: [DONE]\n\n"
                        break
            finally:
                cancel_evt.set()
                watcher.cancel()

        return StreamingResponse(_sse_gen(), media_type="text/event-stream")

    async def _proxy_http(method: str, path: str, body: Optional[bytes] = None) -> Dict[str, Any]:
        import urllib.request
        url = f"http://{remote_host}:8085{path}"
        req = urllib.request.Request(
            url,
            data=body,
            headers={"Content-Type": "application/json"} if body is not None else {},
            method=method,
        )
        def _do() -> Dict[str, Any]:
            with urllib.request.urlopen(req, timeout=120) as resp:
                return json.loads(resp.read().decode("utf-8"))
        return await asyncio.get_running_loop().run_in_executor(None, _do)

    @app.get("/v1/learn/status")
    async def learn_status() -> Dict[str, Any]:
        return await _proxy_http("GET", "/v1/learn/status")

    @app.post("/v1/learn")
    async def learn_episode(request: Request) -> Dict[str, Any]:
        return await _proxy_http("POST", "/v1/learn", await request.body())

    @app.post("/v1/learn/reset")
    async def learn_reset() -> Dict[str, Any]:
        return await _proxy_http("POST", "/v1/learn/reset", b"{}")

    @app.get("/v1/wsp/inspect")
    async def wsp_inspect() -> Dict[str, Any]:
        return await _proxy_http("GET", "/v1/wsp/inspect")

    @app.post("/v1/wsp/steer")
    async def wsp_steer(request: Request) -> Dict[str, Any]:
        return await _proxy_http("POST", "/v1/wsp/steer", await request.body())

    @app.post("/v1/wsp/ablate")
    async def wsp_ablate(request: Request) -> Dict[str, Any]:
        return await _proxy_http("POST", "/v1/wsp/ablate", await request.body())

    @app.post("/v1/wsp/reset")
    async def wsp_reset() -> Dict[str, Any]:
        return await _proxy_http("POST", "/v1/wsp/reset", b"{}")

    @app.post("/v1/t2l/compile")
    async def t2l_compile(request: Request) -> Dict[str, Any]:
        return await _proxy_http("POST", "/v1/t2l/compile", await request.body())

    @app.get("/v1/autonomous/status")
    async def autonomous_status() -> Dict[str, Any]:
        return await _proxy_http("GET", "/v1/autonomous/status")

    @app.get("/v1/autonomous/lessons")
    async def autonomous_lessons() -> Dict[str, Any]:
        return await _proxy_http("GET", "/v1/autonomous/lessons")

    @app.post("/v1/autonomous/toggle")
    async def autonomous_toggle(request: Request) -> Dict[str, Any]:
        return await _proxy_http("POST", "/v1/autonomous/toggle", await request.body())

    @app.post("/v1/autonomous/flush")
    async def autonomous_flush() -> Dict[str, Any]:
        return await _proxy_http("POST", "/v1/autonomous/flush", b"{}")

    return app


def main() -> None:
    ap = argparse.ArgumentParser(description="Warp Local QUIC-to-OpenAI Bridge (127.0.0.1:18085 -> laptop:8443)")
    ap.add_argument("--remote-host", default="127.0.0.1")
    ap.add_argument("--remote-port", type=int, default=8443)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=18085)
    args = ap.parse_args()
    app = create_quic_bridge_app(remote_host=args.remote_host, remote_port=args.remote_port)
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
