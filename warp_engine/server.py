"""Dual-Transport Production Server for WarpQwen35Engine:
  1. OpenAI-Compatible HTTP + SSE (`/v1/chat/completions`, `/v1/models`, `/health`, `/preferences`)
     -> Plugs directly into OMP and `/inference-optimisation` `bench.py`!
  2. Native Binary Multimodal QUIC (`warp-v1` over UDP `:8443`, TLS 1.3)
     -> Zero-base64 binary Vision frames (`CHUNK_VISION`) + streaming Audio chunks (`CHUNK_AUDIO`)
        + Text (`CHUNK_TEXT`) + instant barge-in (`CONTROL_CANCEL`) over Tailscale!
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import threading
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch
import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from lfm3_loop.harness.preferences import UserPreferenceDB
from warp_engine.model import WarpQwen35Engine
from warp_engine.openai_compat import (
    MODEL_ALIASES,
    ThinkAndToolStreamParser,
    extract_multimodal_messages,
    format_timings,
    parse_qwen_tool_calls,
    resolve_loop_depth,
    split_think_and_content,
)
from warp_engine.sampling import SamplingParams


class ChatMessage(BaseModel):
    role: str
    content: Any = ""
    tool_calls: Optional[List[Dict[str, Any]]] = None
    tool_call_id: Optional[str] = None
    name: Optional[str] = None


class ChatCompletionRequest(BaseModel):
    model: str = "qwen35-4b-loop-run7"
    messages: List[ChatMessage]
    max_tokens: int = Field(default=4096, ge=1, le=32768)
    max_completion_tokens: Optional[int] = Field(default=None, ge=1, le=32768)
    temperature: Optional[float] = Field(default=None, ge=0.0, le=2.0)
    code_temperature: Optional[float] = Field(default=None, ge=0.0, le=2.0)
    top_p: Optional[float] = Field(default=None, gt=0.0, le=1.0)
    top_k: Optional[int] = Field(default=None, ge=0, le=250000)
    min_p: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    top_n_sigma: Optional[float] = Field(default=None, ge=-1.0, le=20.0)
    adaptive_target: Optional[float] = Field(default=None, ge=-1.0, le=1.0)
    adaptive_decay: Optional[float] = Field(default=None, ge=0.0, le=0.999)
    presence_penalty: Optional[float] = Field(default=None, ge=-2.0, le=2.0)
    frequency_penalty: Optional[float] = Field(default=None, ge=-2.0, le=2.0)
    repetition_penalty: Optional[float] = Field(default=None, ge=0.5, le=2.0)
    dry_multiplier: Optional[float] = Field(default=None, ge=0.0, le=5.0)
    dry_base: Optional[float] = Field(default=None, ge=1.0, le=4.0)
    dry_allowed_length: Optional[int] = Field(default=None, ge=1, le=16)
    dry_penalty_last_n: Optional[int] = Field(default=None, ge=0, le=8192)
    thinking_budget: Optional[int] = Field(default=None, ge=0, le=32768)
    strict_tools: Optional[bool] = None
    stream: bool = False
    stream_options: Optional[Dict[str, Any]] = None
    tools: Optional[List[Dict[str, Any]]] = None
    reasoning_effort: Optional[str] = None
    # Custom Warp Engine & bench.py controls
    num_loops: Optional[int] = Field(default=None, ge=1, le=5)
    use_mmflash: Optional[bool] = None
    block_size: Optional[int] = Field(default=None, ge=4, le=16)
    enable_overrefusal: Optional[bool] = None
    chat_template_kwargs: Optional[Dict[str, Any]] = None


class PreferenceCreateRequest(BaseModel):
    category: str = "workflow"
    pattern: str
    policy: str = "allow"
    note: str = ""


class PrewarmRequest(BaseModel):
    messages: List[ChatMessage]
    num_loops: Optional[int] = Field(default=None, ge=1, le=5)
    chat_template_kwargs: Optional[Dict[str, Any]] = None


class LearnEpisodeRequest(BaseModel):
    prompt: str
    chosen: str
    rejected: Optional[str] = None
    paraphrases: Optional[List[str]] = None
    steps: int = Field(default=12, ge=1, le=32)
    lr: float = Field(default=1.5e-3, gt=0.0, le=5e-3)
    lambda_kl: float = Field(default=2.0, ge=0.0, le=20.0)
    beta: float = Field(default=2.0, gt=0.0, le=10.0)
    num_loops: int = Field(default=3, ge=1, le=5)
    tag: str = "user_feedback"


class WspEditRequest(BaseModel):
    prompt: str
    positive: str
    negative: str
    strength: float = Field(default=0.35, gt=0.0, le=2.0)
    slot: Optional[int] = Field(default=None, ge=0, le=3)
    kl_cap: float = Field(default=0.15, gt=0.0, le=1.0)
    num_loops: int = Field(default=3, ge=1, le=5)
    tag: str = "wsp_edit"


class T2LCompileRequest(BaseModel):
    lesson: str
    alpha: float = Field(default=1.0, gt=0.0, le=3.0)
    kl_cap: float = Field(default=0.15, gt=0.0, le=1.0)
    num_loops: int = Field(default=3, ge=1, le=5)
    persist: bool = True


class AutonomousToggleRequest(BaseModel):
    enabled: bool
    idle_seconds: Optional[float] = Field(default=None, ge=1.0, le=600.0)


def _render_stable_prefix(tokenizer: Any, msgs: List[Dict[str, str]], ct_kw: Dict[str, Any]) -> str:
    """Render chat prefix so Qwen3.5's <think> stripping matches future turns token-for-token."""
    sentinel = "__WARP_PREFIX_SENTINEL_9f3a__"
    probe_msgs = list(msgs) + [{"role": "user", "content": sentinel}]
    try:
        rendered = tokenizer.apply_chat_template(probe_msgs, tokenize=False, add_generation_prompt=False, **ct_kw)
    except TypeError:
        rendered = tokenizer.apply_chat_template(probe_msgs, tokenize=False, add_generation_prompt=False)
    marker = "<|im_start|>user\n" + sentinel
    idx = rendered.rfind(marker)
    return rendered[:idx] if idx >= 0 else rendered


def _flatten_content(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, dict):
                if item.get("type") == "text":
                    parts.append(str(item.get("text", "")))
                elif item.get("type") in ("image_url", "image"):
                    parts.append("[vision_image_attached]")
                elif item.get("type") in ("video_url", "video", "input_video"):
                    parts.append("[video_clip_attached]")
                elif item.get("type") in ("input_audio", "audio", "audio_url"):
                    parts.append("[audio_clip_attached]")
            else:
                parts.append(str(item))
        return "\n".join(parts)
    return str(content)


def create_warp_app(
    bundle_dir: str = "./bundle",
    precision: str = "fp8",
    kv_dtype: str = "q8",
    max_ctx: int = 32768,
    default_loops: int = 3,
    use_cuda_graph: bool = True,
    use_mmflash: bool = True,
    block_size: int = 12,
    cpu_embed: bool = False,
    quic_host: Optional[str] = "0.0.0.0",
    quic_port: int = 8443,
    prefs_db_path: str = "",
    model_name: str = "qwen35-4b-loop-run7",
    continual_dir: Optional[str] = None,
) -> FastAPI:
    engine_holder: Dict[str, Any] = {}
    gpu_lock = threading.Lock()
    prefs_db = UserPreferenceDB(prefs_db_path)
    # Prefix string -> token ID cache: eliminates ~200-400ms CPU re-tokenization on 100K-200K warm turns!
    # Safe because Qwen3.5 chat turns end on special token `<|im_end|>\n` (zero cross-boundary BPE merge).
    tok_prefix_cache: List[Tuple[str, List[int]]] = []

    def _fast_encode_with_prefix_cache(eng: WarpQwen35Engine, text: str) -> List[int]:
        best_s = ""
        best_ids: Optional[List[int]] = None
        for ps, pids in tok_prefix_cache:
            if len(ps) > len(best_s) and text.startswith(ps):
                best_s = ps
                best_ids = pids
        if best_ids is not None:
            tail = text[len(best_s):]
            if not tail:
                return list(best_ids)
            return best_ids + eng.tokenizer.encode(tail, add_special_tokens=False)
        return eng.tokenizer.encode(text)

    def _remember_tok_prefix(text: str, ids: List[int]) -> None:
        if len(ids) < 256:
            return
        for i, (ps, _) in enumerate(tok_prefix_cache):
            if ps == text:
                return
        while len(tok_prefix_cache) >= 3:
            tok_prefix_cache.pop(0)
        tok_prefix_cache.append((text, list(ids)))

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        enable_swarm = (kv_dtype == "q4") and (os.environ.get("WARP_SWARM_BATCHER", "1") != "0")
        max_batch = int(os.environ.get("WARP_MAX_BATCH", "16"))
        pool_toks_env = os.environ.get("WARP_SWARM_POOL_TOKENS")
        pool_tokens = int(pool_toks_env) if pool_toks_env else None
        # When PagedSwarmPool is active, keep legacy linear cache tiny (2048) so the full Q4 KV pool serves all C=1..16 agents!
        legacy_ctx = 2048 if enable_swarm else max_ctx
        eng = WarpQwen35Engine(
            bundle_dir=bundle_dir,
            precision=precision,
            kv_dtype=kv_dtype,
            max_ctx=legacy_ctx,
            max_loops=max(3, default_loops),
            use_cuda_graph=use_cuda_graph,
            enable_mmflash=use_mmflash,
            cpu_embed=cpu_embed,
        )
        # Attach on-laptop continual LoRA-FA + WSP learner BEFORE CUDA graph capture so live updates stay graph-safe!
        if continual_dir:
            from warp_engine.autonomous_improver import AutonomousSelfImprover
            from warp_engine.laptop_learner import LaptopContinualLearner
            from warp_engine.wsp_runtime import LiveWspProgrammer

            learner = LaptopContinualLearner(eng, state_dir=continual_dir)
            engine_holder["learner"] = learner
            engine_holder["wsp"] = LiveWspProgrammer(eng, learner)

            t2l_compiler = None
            t2l_path = Path(bundle_dir) / "t2l_hypernet.safetensors"
            if t2l_path.exists():
                from warp_engine.text_to_lora import LiveTextToLoraCompiler

                t2l_compiler = LiveTextToLoraCompiler(eng, learner, t2l_path)
                engine_holder["t2l"] = t2l_compiler

            auto_imp = AutonomousSelfImprover(
                eng, learner, gpu_lock=gpu_lock, t2l_compiler=t2l_compiler, enabled=True, idle_seconds=12.0
            )
            engine_holder["autonomous"] = auto_imp
            print(
                f"[WarpServer] On-laptop continual learning + Zero-Backprop WSP + AutonomousSelfImprover READY "
                f"(t2l={t2l_compiler is not None}, episodes={learner.total_episodes()}, norm={learner.adapter_fro_norm()})",
                flush=True,
            )

        batcher = None
        if enable_swarm:
            from warp_engine.swarm_batcher import WarpContinuousBatcher

            batcher = WarpContinuousBatcher(
                eng,
                gpu_lock=gpu_lock,
                max_seqs=max_batch,
                pool_tokens=pool_tokens,
                prefill_chunk=512,
                use_cuda_graph=use_cuda_graph,
            )
            batcher.pool.max_seq_len = max_ctx
            engine_holder["batcher"] = batcher
            if "learner" in engine_holder:
                engine_holder["learner"]._on_weights_updated = lambda: batcher.pool.clear_radix_cache()
                if "autonomous" in engine_holder:
                    engine_holder["learner"].clamp_adapter_norm(engine_holder["autonomous"].max_adapter_fro)
            # Warmup B=1 CUDA graph on startup so first user turn has minimal TTFT!
            warm_ids = eng.tokenizer.encode("Hello")
            _ = await batcher.generate_async(warm_ids, num_loops=default_loops, max_new_tokens=4, temperature=0.0)
            print(
                f"[WarpServer] WARP-Swarm C={max_batch} Continuous Batcher READY "
                f"(pool_tokens={batcher.pool.pool_tokens}, blocks={batcher.pool.num_blocks}, max_ctx={max_ctx})",
                flush=True,
            )
        else:
            # Warmup legacy C=1 CUDA graphs on startup so first user request has minimal TTFT!
            warm_ids = eng.tokenizer.encode("Hello")
            _ = eng.generate(warm_ids, max_new_tokens=4, num_loops=default_loops, use_mmflash=False)
            if use_mmflash:
                _ = eng.generate(
                    warm_ids, max_new_tokens=4, num_loops=default_loops, use_mmflash=True, block_size=block_size
                )
        engine_holder["engine"] = eng
        if "autonomous" in engine_holder:
            engine_holder["autonomous"].start_background_worker()

        quic_srv = None
        if quic_host and quic_port > 0:
            from warp_engine.quic_transport import start_quic_server
            quic_srv = await start_quic_server(
                eng,
                host=quic_host,
                port=quic_port,
                gpu_lock=gpu_lock,
                prefs_db=prefs_db,
                default_loops=default_loops,
                autonomous=engine_holder.get("autonomous"),
                batcher=batcher,
            )
            engine_holder["quic"] = quic_srv
            print(f"[WarpServer] Binary QUIC (warp-v1) + HTTP/3 (h3) listening on udp://{quic_host}:{quic_port}", flush=True)
        try:
            yield
        finally:
            if batcher is not None:
                batcher.stop()
            if "autonomous" in engine_holder:
                engine_holder["autonomous"].stop_background_worker()
            if quic_srv is not None:
                quic_srv.close()

    app = FastAPI(title="WarpQwen35Engine (OpenAI HTTP/SSE + Binary QUIC/H3)", lifespan=lifespan)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.get("/health")
    def health() -> Dict[str, Any]:
        eng: Optional[WarpQwen35Engine] = engine_holder.get("engine")
        if eng is None:
            raise HTTPException(status_code=503, detail="Engine loading")
        return {
            "status": "ok",
            "model": model_name,
            "precision": eng.precision,
            "kv_dtype": eng.kv_dtype,
            "max_ctx": max_ctx,
            "default_loops": default_loops,
            "swarm_batcher": engine_holder["batcher"].stats() if "batcher" in engine_holder else {"enabled": False},
            "mmflash": eng.enable_mmflash,
            "vision_enabled": eng.vision_model is not None,
            "audio_enabled": eng.audio_tower is not None,
            "ncm_enabled": eng.enable_ncm,
            "final_loop_mixture_enabled": eng.enable_final_loop_mixture,
            "mopd_enabled": eng.mopd_enabled,
            "qsa_enabled": eng.qsa_enabled,
            "qsa_top_k_blocks": eng.qsa_top_k_blocks if eng.qsa_enabled else 0,
            "qsa_min_ctx": eng.qsa_min_ctx if eng.qsa_enabled else 0,
            "strict_tools_xgrammar": bool(getattr(eng, "tool_grammar_registry", None) and eng.tool_grammar_registry.available),
            "sampler_defaults": {
                "top_k": int(os.environ.get("WARP_DEFAULT_TOP_K", "20")),
                "min_p": float(os.environ.get("WARP_DEFAULT_MIN_P", "0.0")),
                "top_n_sigma": float(os.environ.get("WARP_DEFAULT_TOP_N_SIGMA", "-1.0")),
                "dry_multiplier": float(os.environ.get("WARP_DEFAULT_DRY_MULTIPLIER", "0.8")),
                "rep_penalty": float(os.environ.get("WARP_DEFAULT_REP_PENALTY", "1.0")),
                "presence_penalty": float(os.environ.get("WARP_DEFAULT_PRESENCE_PENALTY", "0.15")),
                "code_temperature": os.environ.get("WARP_DEFAULT_CODE_TEMP", "0.35"),
                "strict_tools": os.environ.get("WARP_STRICT_TOOLS", "1"),
            },
            "probformer_enabled": True,
            "latent_thinking_default": eng.default_latent_thinking,
            "continual_learning": engine_holder.get("learner") is not None,
            "quic_port": quic_port if quic_host else None,
            "quic_alpn": ["warp-v1", "h3"] if quic_host else [],
            "vram_allocated_gib": round(torch.cuda.memory_allocated() / (1024**3), 2),
            "vram_peak_gib": round(torch.cuda.max_memory_allocated() / (1024**3), 2),
        }

    @app.get("/v1/models")
    def list_models() -> Dict[str, Any]:
        now = int(time.time())
        ids = [m["id"] for m in MODEL_ALIASES]
        if model_name not in ids:
            ids.insert(0, model_name)
        return {
            "object": "list",
            "data": [
                {
                    "id": mid,
                    "object": "model",
                    "created": now,
                    "owned_by": "warp-engine-run7",
                }
                for mid in ids
            ],
        }

    @app.get("/preferences")
    def get_preferences() -> Dict[str, Any]:
        return {"preferences": [p.__dict__ for p in prefs_db.list_all()]}

    @app.post("/preferences")
    def add_preference(req: PreferenceCreateRequest) -> Dict[str, Any]:
        pid = prefs_db.record_preference(req.category, req.pattern, req.policy, req.note)
        return {"id": pid, "ok": True}

    @app.get("/v1/learn/status")
    def learn_status() -> Dict[str, Any]:
        learner = engine_holder.get("learner")
        if learner is None:
            return {"enabled": False}
        return learner.status()

    @app.post("/v1/learn")
    async def learn_episode(req: LearnEpisodeRequest) -> Dict[str, Any]:
        learner = engine_holder.get("learner")
        if learner is None:
            raise HTTPException(status_code=400, detail="On-laptop continual learning not enabled (--continual-dir)")
        from dataclasses import asdict

        def _run_learn():
            with gpu_lock:
                return asdict(
                    learner.learn_episode(
                        prompt=req.prompt,
                        chosen=req.chosen,
                        rejected=req.rejected,
                        paraphrases=req.paraphrases,
                        steps=req.steps,
                        lr=req.lr,
                        lambda_kl=req.lambda_kl,
                        beta=req.beta,
                        num_loops=req.num_loops,
                        tag=req.tag,
                    )
                )

        return await asyncio.get_running_loop().run_in_executor(None, _run_learn)

    @app.post("/v1/learn/reset")
    async def learn_reset() -> Dict[str, Any]:
        learner = engine_holder.get("learner")
        if learner is None:
            raise HTTPException(status_code=400, detail="On-laptop continual learning not enabled")

        def _run_reset():
            with gpu_lock:
                return learner.reset_adapter()

        return await asyncio.get_running_loop().run_in_executor(None, _run_reset)

    @app.get("/v1/wsp/inspect")
    async def wsp_inspect() -> Dict[str, Any]:
        wsp = engine_holder.get("wsp")
        if wsp is None:
            raise HTTPException(status_code=400, detail="WSP runtime not enabled (--continual-dir)")

        def _do():
            with gpu_lock:
                return wsp.inspect()

        return await asyncio.get_running_loop().run_in_executor(None, _do)

    @app.post("/v1/wsp/steer")
    async def wsp_steer(req: WspEditRequest) -> Dict[str, Any]:
        wsp = engine_holder.get("wsp")
        if wsp is None:
            raise HTTPException(status_code=400, detail="WSP runtime not enabled (--continual-dir)")
        from dataclasses import asdict

        def _do():
            with gpu_lock:
                return asdict(
                    wsp.apply_zero_backprop_edit(
                        action="steer",
                        prompt=req.prompt,
                        positive=req.positive,
                        negative=req.negative,
                        strength=req.strength,
                        slot=req.slot,
                        kl_cap=req.kl_cap,
                        num_loops=req.num_loops,
                        tag=req.tag,
                    )
                )

        return await asyncio.get_running_loop().run_in_executor(None, _do)

    @app.post("/v1/wsp/ablate")
    async def wsp_ablate(req: WspEditRequest) -> Dict[str, Any]:
        wsp = engine_holder.get("wsp")
        if wsp is None:
            raise HTTPException(status_code=400, detail="WSP runtime not enabled (--continual-dir)")
        from dataclasses import asdict

        def _do():
            with gpu_lock:
                return asdict(
                    wsp.apply_zero_backprop_edit(
                        action="ablate",
                        prompt=req.prompt,
                        positive=req.positive,
                        negative=req.negative,
                        strength=req.strength,
                        slot=req.slot,
                        kl_cap=req.kl_cap,
                        num_loops=req.num_loops,
                        tag=req.tag,
                    )
                )

        return await asyncio.get_running_loop().run_in_executor(None, _do)

    @app.post("/v1/wsp/reset")
    async def wsp_reset() -> Dict[str, Any]:
        wsp = engine_holder.get("wsp")
        if wsp is None:
            raise HTTPException(status_code=400, detail="WSP runtime not enabled (--continual-dir)")

        def _do():
            with gpu_lock:
                return wsp.clear_wsp_slots()

        return await asyncio.get_running_loop().run_in_executor(None, _do)

    @app.post("/v1/t2l/compile")
    async def t2l_compile(req: T2LCompileRequest) -> Dict[str, Any]:
        t2l = engine_holder.get("t2l")
        if t2l is None:
            raise HTTPException(status_code=400, detail="T2LHypernetwork not loaded (missing t2l_hypernet.safetensors)")
        from dataclasses import asdict

        def _do():
            with gpu_lock:
                return asdict(
                    t2l.compile_lesson_live(
                        req.lesson,
                        alpha=req.alpha,
                        kl_cap=req.kl_cap,
                        num_loops=req.num_loops,
                        persist=req.persist,
                    )
                )

        return await asyncio.get_running_loop().run_in_executor(None, _do)

    @app.get("/v1/autonomous/status")
    def autonomous_status() -> Dict[str, Any]:
        auto = engine_holder.get("autonomous")
        if auto is None:
            return {"enabled": False, "t2l_hypernet_loaded": False}
        return auto.status()

    @app.get("/v1/autonomous/lessons")
    def autonomous_lessons(limit: int = 20) -> Dict[str, Any]:
        auto = engine_holder.get("autonomous")
        if auto is None:
            return {"lessons": []}
        return {"lessons": auto.list_lessons(limit=limit)}

    @app.post("/v1/autonomous/toggle")
    def autonomous_toggle(req: AutonomousToggleRequest) -> Dict[str, Any]:
        auto = engine_holder.get("autonomous")
        if auto is None:
            raise HTTPException(status_code=400, detail="AutonomousSelfImprover not enabled")
        auto.enabled = bool(req.enabled)
        if req.idle_seconds is not None:
            auto.idle_seconds = float(req.idle_seconds)
        return auto.status()

    @app.post("/v1/autonomous/flush")
    async def autonomous_flush(deep_refine: bool = True) -> Dict[str, Any]:
        auto = engine_holder.get("autonomous")
        if auto is None:
            raise HTTPException(status_code=400, detail="AutonomousSelfImprover not enabled")
        results = []
        loop = asyncio.get_running_loop()
        while auto._queue:
            les = auto._queue.pop(0)
            results.append(await loop.run_in_executor(None, auto.process_one_lesson_sync, les, deep_refine))
        return {"processed": len(results), "results": results, "status": auto.status()}

    @app.post("/v1/prewarm")
    async def prewarm(req: PrewarmRequest) -> Dict[str, Any]:
        """Prewarm and pin Hybrid Shared-KV + DeltaNet + Conv1d + CRAM prefix cache for fast cached TTFT."""
        eng: Optional[WarpQwen35Engine] = engine_holder.get("engine")
        if eng is None:
            raise HTTPException(status_code=503, detail="Engine not ready")
        msgs = [{"role": m.role, "content": _flatten_content(m.content)} for m in req.messages]
        ct_kw = dict(req.chat_template_kwargs or {})
        chat = _render_stable_prefix(eng.tokenizer, msgs, ct_kw)
        prefix_ids = _fast_encode_with_prefix_cache(eng, chat)
        _remember_tok_prefix(chat, prefix_ids)
        if len(prefix_ids) >= eng.max_ctx - 16:
            raise HTTPException(status_code=400, detail=f"Prefix length {len(prefix_ids)} exceeds max_ctx {eng.max_ctx}")
        n_loops = req.num_loops if req.num_loops is not None else default_loops

        def _run_prewarm():
            with gpu_lock:
                return eng.prewarm_prefix(prefix_ids, num_loops=n_loops)

        stats = await asyncio.get_running_loop().run_in_executor(None, _run_prewarm)
        return {"ok": True, **stats}

    @app.post("/v1/chat/completions")
    async def chat_completions(req: ChatCompletionRequest, request: Request):
        eng: Optional[WarpQwen35Engine] = engine_holder.get("engine")
        if eng is None:
            raise HTTPException(status_code=503, detail="Engine not ready")

        raw_msgs = [m.model_dump(exclude_none=True) for m in req.messages]
        norm_msgs, vision_frames, audio_chunks = extract_multimodal_messages(raw_msgs)
        vision_bytes = [vp for _, vp in vision_frames]

        # Inject matched persistent user preferences onto the final USER turn only (never mutate `tool` outputs!)
        if norm_msgs and norm_msgs[-1].get("role") == "user":
            last_c = norm_msgs[-1].get("content", "")
            probe = last_c if isinstance(last_c, str) else " ".join(
                str(p.get("text", "")) for p in last_c if isinstance(p, dict) and p.get("type") == "text"
            )
            matched = prefs_db.match_preferences(probe)
            if matched:
                pref_block = "Remembered user preferences:\n" + "\n".join(
                    f"- [{p.policy}] {p.pattern}: {p.note}" for p in matched
                )
                if isinstance(last_c, str):
                    norm_msgs[-1]["content"] = pref_block + "\n\n" + last_c
                elif isinstance(last_c, list):
                    norm_msgs[-1]["content"] = [{"type": "text", "text": pref_block}] + list(last_c)

        ct_kw = dict(req.chat_template_kwargs or {})
        max_toks = req.max_completion_tokens if req.max_completion_tokens is not None else req.max_tokens
        sp = SamplingParams.from_env_defaults(
            temperature=req.temperature,
            code_temperature=req.code_temperature,
            top_p=req.top_p,
            top_k=req.top_k,
            min_p=req.min_p,
            top_n_sigma=req.top_n_sigma,
            adaptive_target=req.adaptive_target,
            adaptive_decay=req.adaptive_decay,
            repetition_penalty=req.repetition_penalty,
            presence_penalty=req.presence_penalty,
            frequency_penalty=req.frequency_penalty,
            dry_multiplier=req.dry_multiplier,
            dry_base=req.dry_base,
            dry_allowed_length=req.dry_allowed_length,
            dry_penalty_last_n=req.dry_penalty_last_n,
            thinking_budget=req.thinking_budget,
            strict_tools=req.strict_tools,
            has_tools=bool(req.tools),
        )
        req_temp = sp.temperature
        req_rp = sp.repetition_penalty
        req_pp = sp.presence_penalty
        tool_matcher = (
            eng.tool_grammar_registry.get_matcher(req.tools)
            if (sp.strict_tools and req.tools and getattr(eng, "tool_grammar_registry", None) is not None)
            else None
        )
        n_loops = resolve_loop_depth(
            req.model,
            reasoning_effort=req.reasoning_effort,
            explicit_loops=req.num_loops,
            default_loops=default_loops,
        )
        blk_k = req.block_size if req.block_size is not None else block_size
        req_id = f"chatcmpl-{uuid.uuid4().hex[:12]}"
        created = int(time.time())

        def _prepare_inputs():
            if vision_bytes or audio_chunks or req.tools or eng.default_latent_thinking or any(m.get("tool_calls") for m in norm_msgs):
                return eng.prepare_multimodal_inputs(
                    norm_msgs,
                    vision_bytes_list=vision_bytes or None,
                    audio_chunks_list=audio_chunks or None,
                    tools=req.tools,
                    chat_template_kwargs=ct_kw,
                )
            # Fast prefix-cached text-only path (zero overhead on 100K-200K cached turns!)
            try:
                chat = eng.tokenizer.apply_chat_template(
                    norm_msgs, tokenize=False, add_generation_prompt=True, **ct_kw
                )
            except TypeError:
                chat = eng.tokenizer.apply_chat_template(norm_msgs, tokenize=False, add_generation_prompt=True)
            pids = _fast_encode_with_prefix_cache(eng, chat)
            return pids, None, chat.rstrip().endswith("<think>")

        batcher = engine_holder.get("batcher")

        if not req.stream:
            if batcher is not None:
                if vision_bytes or audio_chunks:
                    def _prep_mm():
                        with gpu_lock:
                            return _prepare_inputs()
                    pids, embeds, starts_in_think = await asyncio.get_running_loop().run_in_executor(None, _prep_mm)
                else:
                    pids, embeds, starts_in_think = await asyncio.get_running_loop().run_in_executor(None, _prepare_inputs)
                if len(pids) >= max_ctx - 16:
                    raise HTTPException(status_code=400, detail=f"Prompt length {len(pids)} exceeds max_ctx {max_ctx}")
                res = await batcher.generate_async(
                    pids,
                    inputs_embeds=embeds,
                    starts_in_think=starts_in_think,
                    num_loops=n_loops,
                    max_new_tokens=max_toks,
                    temperature=req_temp,
                    top_p=sp.top_p,
                    repetition_penalty=req_rp,
                    presence_penalty=req_pp,
                    sampling_params=sp,
                    tool_matcher=tool_matcher,
                )
            else:
                def _run_sync():
                    with gpu_lock:
                        if req.enable_overrefusal is not None:
                            eng.enable_overrefusal = req.enable_overrefusal
                        pids, embeds, starts_in_think = _prepare_inputs()
                        if len(pids) >= max_ctx - 16:
                            raise ValueError(f"Prompt length {len(pids)} exceeds max_ctx {max_ctx}")
                        do_spec = req.use_mmflash if req.use_mmflash is not None else (use_mmflash and len(pids) < 16384)
                        res = eng.generate(
                            pids,
                            max_new_tokens=max_toks,
                            num_loops=n_loops,
                            temperature=req_temp,
                            top_p=sp.top_p,
                            use_mmflash=do_spec,
                            block_size=blk_k,
                            inputs_embeds=embeds,
                        )
                        return res, starts_in_think

                try:
                    res, starts_in_think = await asyncio.get_running_loop().run_in_executor(None, _run_sync)
                except ValueError as ve:
                    raise HTTPException(status_code=400, detail=str(ve))

            raw_txt = ("<think>" + res.text) if (starts_in_think and "</think>" in res.text and not res.text.startswith("<think>")) else res.text
            rc, content = split_think_and_content(raw_txt)
            content, tcs = parse_qwen_tool_calls(content)
            msg_out: Dict[str, Any] = {"role": "assistant", "content": content}
            if rc:
                msg_out["reasoning_content"] = rc
            if tcs:
                msg_out["tool_calls"] = tcs
            auto = engine_holder.get("autonomous")
            if auto is not None:
                try:
                    auto.observe_conversation(norm_msgs, assistant_reply=content)
                except Exception:
                    pass

            return {
                "id": req_id,
                "object": "chat.completion",
                "created": created,
                "model": req.model,
                "choices": [
                    {
                        "index": 0,
                        "message": msg_out,
                        "finish_reason": "tool_calls" if tcs else "stop",
                    }
                ],
                "usage": {
                    "prompt_tokens": res.prompt_tokens,
                    "completion_tokens": res.completion_tokens,
                    "total_tokens": res.prompt_tokens + res.completion_tokens,
                    "prompt_tokens_details": {"cached_tokens": res.cached_tokens},
                },
                "timings": format_timings(
                    res.prompt_tokens,
                    res.completion_tokens,
                    res.ttft_s * 1000.0,
                    res.decode_tok_s,
                    res.prefill_tok_s,
                    res.cached_tokens,
                ),
                "warp_metrics": {
                    "loops_executed": res.loops_executed,
                    "active_concepts": res.active_concepts,
                    "latent_thoughts_run": res.latent_thoughts_run,
                    "thinking_route": res.thinking_route,
                    "think_tokens_used": res.think_tokens_used,
                    "think_budget_hit": res.think_budget_hit,
                    "prob_uncertainty": res.prob_uncertainty,
                    "prob_logit_uncertainty": res.prob_logit_uncertainty,
                    "prob_entropy": res.prob_entropy,
                    "final_loop_mixture_active": res.final_loop_mixture_active,
                    "mopd_enabled": eng.mopd_enabled,
                    "ttft_ms": round(res.ttft_s * 1000.0, 2),
                    "decode_tok_s": round(res.decode_tok_s, 2),
                    "prefill_tok_s": round(res.prefill_tok_s, 2),
                    "mean_accepted": round(res.mean_accepted, 2),
                    "cached_tokens": res.cached_tokens,
                    "new_prompt_tokens": res.new_prompt_tokens,
                    "vision_encoded": eng.vision_model is not None and len(vision_bytes) > 0,
                },
            }

        # Streaming SSE (exact OpenAI schema compatible with Atomic Chat, dsh web, OMP, and bench.py!)
        loop = asyncio.get_running_loop()
        q: asyncio.Queue[Any] = asyncio.Queue()
        cancel_flag = threading.Event()

        if batcher is not None:
            async def _stream_batched():
                try:
                    if vision_bytes or audio_chunks:
                        def _prep_mm():
                            with gpu_lock:
                                return _prepare_inputs()
                        pids, embeds, starts_in_think = await loop.run_in_executor(None, _prep_mm)
                    else:
                        pids, embeds, starts_in_think = await loop.run_in_executor(None, _prepare_inputs)
                    if len(pids) >= max_ctx - 16:
                        raise ValueError(f"Prompt length {len(pids)} exceeds max_ctx {max_ctx}")
                    q.put_nowait(("init", starts_in_think))
                    res = await batcher.generate_async(
                        pids,
                        inputs_embeds=embeds,
                        starts_in_think=starts_in_think,
                        num_loops=n_loops,
                        max_new_tokens=max_toks,
                        temperature=req_temp,
                        top_p=sp.top_p,
                        repetition_penalty=req_rp,
                        presence_penalty=req_pp,
                        sampling_params=sp,
                        tool_matcher=tool_matcher,
                        on_token=lambda tid: loop.call_soon_threadsafe(q.put_nowait, ("tok", tid)),
                        cancel_check=cancel_flag.is_set,
                    )
                    q.put_nowait(("done", res))
                except Exception as exc:
                    q.put_nowait(("err", repr(exc)))

            asyncio.create_task(_stream_batched())
        else:
            def _stream_worker():
                try:
                    with gpu_lock:
                        if req.enable_overrefusal is not None:
                            eng.enable_overrefusal = req.enable_overrefusal
                        pids, embeds, starts_in_think = _prepare_inputs()
                        if len(pids) >= max_ctx - 16:
                            raise ValueError(f"Prompt length {len(pids)} exceeds max_ctx {max_ctx}")
                        loop.call_soon_threadsafe(q.put_nowait, ("init", starts_in_think))
                        do_spec = req.use_mmflash if req.use_mmflash is not None else (use_mmflash and len(pids) < 16384)
                        res = eng.generate(
                            pids,
                            max_new_tokens=max_toks,
                            num_loops=n_loops,
                            temperature=req_temp,
                            top_p=sp.top_p,
                            use_mmflash=do_spec,
                            block_size=blk_k,
                            on_token=lambda tid: loop.call_soon_threadsafe(q.put_nowait, ("tok", tid)),
                            inputs_embeds=embeds,
                            cancel_check=cancel_flag.is_set,
                        )
                        loop.call_soon_threadsafe(q.put_nowait, ("done", res))
                except Exception as exc:
                    loop.call_soon_threadsafe(q.put_nowait, ("err", repr(exc)))

            loop.run_in_executor(None, _stream_worker)

        async def _disconnect_watcher():
            try:
                while not cancel_flag.is_set():
                    if await request.is_disconnected():
                        cancel_flag.set()
                        break
                    await asyncio.sleep(0.15)
            except asyncio.CancelledError:
                pass

        async def _event_gen():
            watcher = asyncio.create_task(_disconnect_watcher())
            parser = ThinkAndToolStreamParser(starts_in_think=False)
            sent_role = False
            last_emit_ts = time.monotonic()
            try:
                while True:
                    try:
                        kind, val = await asyncio.wait_for(q.get(), timeout=1.0)
                    except asyncio.TimeoutError:
                        # Periodic SSE heartbeat keeps omp/HTTP clients alive during long prefills or buffered tool calls!
                        yield ": keepalive\n\n"
                        last_emit_ts = time.monotonic()
                        continue
                    if kind == "init":
                        parser = ThinkAndToolStreamParser(starts_in_think=bool(val))
                    elif kind == "tok":
                        if val in getattr(eng, "stop_token_ids", {eng.eos_token_id}):
                            continue
                        piece = eng.tokenizer.decode([val], skip_special_tokens=False)
                        emitted_any = False
                        for d in parser.feed(piece):
                            emitted_any = True
                            if not sent_role:
                                d = {"role": "assistant", **d}
                                sent_role = True
                            chunk = {
                                "id": req_id,
                                "object": "chat.completion.chunk",
                                "created": created,
                                "model": req.model,
                                "choices": [{"index": 0, "delta": d, "finish_reason": None}],
                            }
                            yield f"data: {json.dumps(chunk)}\n\n"
                        if emitted_any:
                            last_emit_ts = time.monotonic()
                        elif (time.monotonic() - last_emit_ts) >= 1.0:
                            yield ": keepalive\n\n"
                            last_emit_ts = time.monotonic()
                    elif kind == "done":
                        for d in parser.flush():
                            if not sent_role:
                                d = {"role": "assistant", **d}
                                sent_role = True
                            chunk = {
                                "id": req_id,
                                "object": "chat.completion.chunk",
                                "created": created,
                                "model": req.model,
                                "choices": [{"index": 0, "delta": d, "finish_reason": None}],
                            }
                            yield f"data: {json.dumps(chunk)}\n\n"
                        res = val
                        auto = engine_holder.get("autonomous")
                        if auto is not None:
                            try:
                                auto.observe_conversation(norm_msgs, assistant_reply=res.text)
                            except Exception:
                                pass
                        end_chunk = {
                            "id": req_id,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": req.model,
                            "choices": [
                                {
                                    "index": 0,
                                    "delta": {},
                                    "finish_reason": "tool_calls" if parser.emitted_tool_calls else "stop",
                                }
                            ],
                            "usage": {
                                "prompt_tokens": res.prompt_tokens,
                                "completion_tokens": res.completion_tokens,
                                "total_tokens": res.prompt_tokens + res.completion_tokens,
                                "prompt_tokens_details": {"cached_tokens": res.cached_tokens},
                            },
                            "timings": format_timings(
                                res.prompt_tokens,
                                res.completion_tokens,
                                res.ttft_s * 1000.0,
                                res.decode_tok_s,
                                res.prefill_tok_s,
                                res.cached_tokens,
                            ),
                            "warp_metrics": {
                                "loops_executed": res.loops_executed,
                                "ttft_ms": round(res.ttft_s * 1000.0, 2),
                                "decode_tok_s": round(res.decode_tok_s, 2),
                                "mean_accepted": round(res.mean_accepted, 2),
                                "cached_tokens": res.cached_tokens,
                                "new_prompt_tokens": res.new_prompt_tokens,
                            },
                        }
                        yield f"data: {json.dumps(end_chunk)}\n\n"
                        yield "data: [DONE]\n\n"
                        break
                    else:
                        yield f"data: {json.dumps({'error': {'message': str(val)}})}\n\n"
                        yield "data: [DONE]\n\n"
                        break
            finally:
                cancel_flag.set()
                watcher.cancel()

        return StreamingResponse(_event_gen(), media_type="text/event-stream")

    return app


def main() -> None:
    ap = argparse.ArgumentParser(description="WarpQwen35Engine Dual-Transport Server (OpenAI SSE + Binary QUIC)")
    ap.add_argument("--bundle-dir", default="./bundle")
    ap.add_argument("--precision", choices=["bf16", "fp8", "w4a16", "w34"], default="fp8")
    ap.add_argument("--kv-dtype", choices=["bf16", "q8", "q4"], default="q8")
    ap.add_argument("--max-ctx", type=int, default=32768)
    ap.add_argument("--default-loops", type=int, default=3)
    ap.add_argument("--block-size", type=int, default=12)
    ap.add_argument("--no-mmflash", action="store_true")
    ap.add_argument("--no-cuda-graph", action="store_true")
    ap.add_argument("--cpu-embed", action="store_true", help="Keep 1.27 GB embed table in pinned CPU RAM (16 GB laptop mode)")
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--ssl-certfile", default="", help="TLS certificate PEM path for native HTTPS (e.g. Tailscale Let's Encrypt cert)")
    ap.add_argument("--ssl-keyfile", default="", help="TLS private key PEM path for native HTTPS")
    ap.add_argument("--quic-port", type=int, default=0, help="Optional UDP port for binary QUIC (default 0 = disabled, clean HTTPS/HTTP SSE)")
    ap.add_argument("--prefs-db", default="")
    ap.add_argument("--model-name", default="qwen35-4b-loop-run7")
    ap.add_argument("--continual-dir", default="", help="Enable live on-laptop KL-anchored LoRA-FA+WSP continual learning persisted in this dir")
    args = ap.parse_args()

    app = create_warp_app(
        bundle_dir=args.bundle_dir,
        precision=args.precision,
        kv_dtype=args.kv_dtype,
        max_ctx=args.max_ctx,
        default_loops=args.default_loops,
        use_cuda_graph=not args.no_cuda_graph,
        use_mmflash=not args.no_mmflash,
        block_size=args.block_size,
        cpu_embed=args.cpu_embed,
        quic_host=args.host if args.quic_port > 0 else None,
        quic_port=args.quic_port,
        prefs_db_path=args.prefs_db,
        model_name=args.model_name,
        continual_dir=args.continual_dir or None,
    )
    uv_kw: Dict[str, Any] = {"host": args.host, "port": args.port, "log_level": "info"}
    if args.ssl_certfile and args.ssl_keyfile:
        uv_kw["ssl_certfile"] = args.ssl_certfile
        uv_kw["ssl_keyfile"] = args.ssl_keyfile
    uvicorn.run(app, **uv_kw)


if __name__ == "__main__":
    main()
