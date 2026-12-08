"""Advanced Sampling, DRY Anti-Repetition, Phase-Aware Decoding & Two-Phase XGrammar Tool Constraints.

Adapts proven mechanisms from `llama.cpp`, `ik_llama.cpp`, `vLLM`, and `SGLang` into a low-overhead
`sm_120`-safe PyTorch + XGrammar pipeline for `warp_engine`:
  - `top_k` (Qwen3.5 coding default: 20), `min_p`, and `top_p` truncation.
  - Pre-softmax temperature-invariant `top_n_sigma` (`llama.cpp` PR #13264 / `ik_llama.cpp` PR #489).
  - `adaptive_p` EMA probability-target sampler (`llama.cpp` PR #17927).
  - DRY (Don't Repeat Yourself) n-gram sequence penalty (`llama.cpp` / `ik_llama.cpp`) replacing
    blunt multiplicative single-token `repetition_penalty` so long Rust/GLSL/JS code stays crisp
    while multi-token loops are suppressed proactively.
  - Phase-aware split sampling (`<think>` exploration vs post-`</think>` / `<tool_call>` crisp code)
    and hard `thinking_budget` (`SGLang` PR #6089 / `vLLM` PR #34668).
  - Two-phase lazy XGrammar tool-call constraints (`SGLang` PR #21722/#23953, `vLLM` PR #17085/#46149,
    `llama.cpp` PR #12034) with single-token jump-forward fast path (`vLLM` PR #15490): dormant during
    thinking/prose (0 ms overhead), activates strictly inside `<tool_call>...</tool_call>` to enforce
    declared tool names and exact parameter schemas (`additionalProperties: false`).
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import threading
from dataclasses import dataclass, field
from typing import Any, Dict, FrozenSet, List, Optional, Sequence, Set, Tuple

import torch
import torch.nn.functional as F

try:
    import xgrammar as xgr  # type: ignore
except Exception:  # pragma: no cover - optional fallback when xgrammar unavailable
    xgr = None


@dataclass(frozen=True)
class SpecialTokenIds:
    think_start: int = -1
    think_end: int = -1
    tool_call_start: int = -1
    tool_call_end: int = -1
    im_end: int = -1
    dry_breakers: FrozenSet[int] = frozenset()

    @classmethod
    def from_tokenizer(cls, tokenizer: Any) -> "SpecialTokenIds":
        def _single(tok_str: str) -> int:
            try:
                tid = tokenizer.convert_tokens_to_ids(tok_str)
                if isinstance(tid, int) and tid >= 0:
                    return tid
            except Exception:
                pass
            try:
                ids = tokenizer.encode(tok_str, add_special_tokens=False)
                if len(ids) == 1:
                    return int(ids[0])
            except Exception:
                pass
            return -1

        breakers: Set[int] = set()
        for ch in ("\n", ":", '"', "*"):
            try:
                ids = tokenizer.encode(ch, add_special_tokens=False)
                if len(ids) == 1:
                    breakers.add(int(ids[0]))
            except Exception:
                pass
        for s in ("<think>", "</think>", "<tool_call>", "</tool_call>"):
            tid = _single(s)
            if tid >= 0:
                breakers.add(tid)

        return cls(
            think_start=_single("<think>"),
            think_end=_single("</think>"),
            tool_call_start=_single("<tool_call>"),
            tool_call_end=_single("</tool_call>"),
            im_end=_single("<|im_end|>"),
            dry_breakers=frozenset(breakers),
        )


@dataclass
class SamplingParams:
    temperature: float = 0.6
    code_temperature: Optional[float] = None  # Split coding/tool temperature after </think>
    top_p: float = 0.95
    top_k: int = 20
    min_p: float = 0.0
    top_n_sigma: float = -1.0  # > 0 enables pre-softmax top-n-sigma
    adaptive_target: float = -1.0  # in (0, 1) enables llama.cpp PR #17927 adaptive-p
    adaptive_decay: float = 0.9
    repetition_penalty: float = 1.0  # Default OFF when DRY is active (code-safe!)
    presence_penalty: float = 0.15
    frequency_penalty: float = 0.0
    penalty_window: int = 256
    # DRY (Don't Repeat Yourself) n-gram sequence penalty
    dry_multiplier: float = 0.8
    dry_base: float = 1.75
    dry_allowed_length: int = 2
    dry_penalty_last_n: int = 1024
    # Thinking budget (0 = unlimited)
    thinking_budget: int = 0
    # Constrained tool calling & no-tools safety
    strict_tools: bool = True
    block_tools_when_none: bool = True
    has_tools: bool = False

    @classmethod
    def from_env_defaults(
        cls,
        *,
        temperature: Optional[float] = None,
        top_p: Optional[float] = None,
        top_k: Optional[int] = None,
        min_p: Optional[float] = None,
        top_n_sigma: Optional[float] = None,
        adaptive_target: Optional[float] = None,
        adaptive_decay: Optional[float] = None,
        repetition_penalty: Optional[float] = None,
        presence_penalty: Optional[float] = None,
        frequency_penalty: Optional[float] = None,
        dry_multiplier: Optional[float] = None,
        dry_base: Optional[float] = None,
        dry_allowed_length: Optional[int] = None,
        dry_penalty_last_n: Optional[int] = None,
        code_temperature: Optional[float] = None,
        thinking_budget: Optional[int] = None,
        strict_tools: Optional[bool] = None,
        has_tools: bool = False,
    ) -> "SamplingParams":
        req_temp = float(temperature) if temperature is not None else float(os.environ.get("WARP_DEFAULT_TEMPERATURE", "0.6"))
        sampled = req_temp > 0.0

        def _env_f(name: str, default: float) -> float:
            return float(os.environ.get(name, str(default)))

        def _env_i(name: str, default: int) -> int:
            return int(os.environ.get(name, str(default)))

        env_code_t_raw = os.environ.get("WARP_DEFAULT_CODE_TEMP", "0.35")
        if code_temperature is not None:
            resolved_code_t: Optional[float] = float(code_temperature)
        elif sampled and env_code_t_raw.strip() not in ("", "none", "off", "-1"):
            resolved_code_t = min(req_temp, float(env_code_t_raw))
        else:
            resolved_code_t = None

        return cls(
            temperature=req_temp,
            code_temperature=resolved_code_t,
            top_p=float(top_p) if top_p is not None else _env_f("WARP_DEFAULT_TOP_P", 0.95),
            top_k=int(top_k) if top_k is not None else (_env_i("WARP_DEFAULT_TOP_K", 20) if sampled else 0),
            min_p=float(min_p) if min_p is not None else (_env_f("WARP_DEFAULT_MIN_P", 0.0) if sampled else 0.0),
            top_n_sigma=float(top_n_sigma) if top_n_sigma is not None else (_env_f("WARP_DEFAULT_TOP_N_SIGMA", -1.0) if sampled else -1.0),
            adaptive_target=float(adaptive_target) if adaptive_target is not None else _env_f("WARP_DEFAULT_ADAPTIVE_TARGET", -1.0),
            adaptive_decay=float(adaptive_decay) if adaptive_decay is not None else _env_f("WARP_DEFAULT_ADAPTIVE_DECAY", 0.9),
            repetition_penalty=float(repetition_penalty) if repetition_penalty is not None else (_env_f("WARP_DEFAULT_REP_PENALTY", 1.0) if sampled else 1.0),
            presence_penalty=float(presence_penalty) if presence_penalty is not None else (_env_f("WARP_DEFAULT_PRESENCE_PENALTY", 0.15) if sampled else 0.0),
            frequency_penalty=float(frequency_penalty) if frequency_penalty is not None else (_env_f("WARP_DEFAULT_FREQ_PENALTY", 0.0) if sampled else 0.0),
            dry_multiplier=float(dry_multiplier) if dry_multiplier is not None else (_env_f("WARP_DEFAULT_DRY_MULTIPLIER", 0.8) if sampled else 0.0),
            dry_base=float(dry_base) if dry_base is not None else _env_f("WARP_DEFAULT_DRY_BASE", 1.75),
            dry_allowed_length=int(dry_allowed_length) if dry_allowed_length is not None else _env_i("WARP_DEFAULT_DRY_ALLOWED_LEN", 2),
            dry_penalty_last_n=int(dry_penalty_last_n) if dry_penalty_last_n is not None else _env_i("WARP_DEFAULT_DRY_LAST_N", 1024),
            thinking_budget=int(thinking_budget) if thinking_budget is not None else _env_i("WARP_DEFAULT_THINKING_BUDGET", 0),
            strict_tools=bool(strict_tools) if strict_tools is not None else (os.environ.get("WARP_STRICT_TOOLS", "1").strip().lower() not in ("0", "false", "no")),
            block_tools_when_none=(os.environ.get("WARP_BLOCK_TOOLS_WHEN_NONE", "1").strip().lower() not in ("0", "false", "no")),
            has_tools=bool(has_tools),
        )


def _ebnf_escape_str(s: str) -> str:
    return s.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n").replace("\r", "\\r").replace("\t", "\\t")


def _ebnf_ident(prefix: str, idx: int) -> str:
    return f"{prefix}_{idx}"


def build_qwen_xml_tools_ebnf(tools: Sequence[Dict[str, Any]]) -> str:
    """Compile OpenAI tool definitions into an exact Qwen3.5 `<function=...><parameter=...>` EBNF grammar.

    Enforces:
      - Only declared tool names can follow `<function=` (eliminates nonexistent tools like `yield`).
      - Only declared `parameters.properties` keys can follow `<parameter=` (eliminates unknown keys like `"i"`).
      - Enum string parameters (e.g. `todo.op`) are constrained strictly to their allowed literal values.
      - Multi-line source code inside `<parameter=content>` / `<parameter=command>` / etc. is completely free
        (can contain `<div ...>`, `Vec<f32>`, `<script>`, comparisons `a < b`), stopping only at `</parameter>`.
    """
    rules: List[str] = []
    fn_alts: List[str] = []

    for ti, tool in enumerate(tools):
        fn = tool.get("function") if isinstance(tool, dict) else None
        if not isinstance(fn, dict):
            continue
        name = str(fn.get("name") or "").strip()
        if not name:
            continue
        fn_rule = _ebnf_ident("fn", ti)
        fn_alts.append(fn_rule)
        params_schema = fn.get("parameters") or {}
        props = params_schema.get("properties") if isinstance(params_schema, dict) else None
        if not isinstance(props, dict) or not props:
            rules.append(f'{fn_rule} ::= "<function={_ebnf_escape_str(name)}>\\n</function>"')
            continue

        param_alts: List[str] = []
        for pi, (pname, pspec) in enumerate(props.items()):
            p_rule = f"p_{ti}_{pi}"
            param_alts.append(p_rule)
            val_rule = "safe_text"
            if isinstance(pspec, dict):
                enum_vals = pspec.get("enum")
                ptype = pspec.get("type")
                if isinstance(enum_vals, list) and enum_vals and all(isinstance(v, str) for v in enum_vals):
                    enum_expr = " | ".join(f'"{_ebnf_escape_str(v)}"' for v in enum_vals)
                    val_rule = f"({enum_expr})"
                elif ptype == "boolean":
                    val_rule = '("true" | "false")'
                elif ptype == "integer":
                    val_rule = '"-"? [0-9]+'
                elif ptype == "number":
                    val_rule = '"-"? [0-9]+ ("." [0-9]+)?'
            # Allow optional leading/trailing newline inside parameter tags to match Qwen3.5 training parity
            rules.append(
                f'{p_rule} ::= "<parameter={_ebnf_escape_str(str(pname))}>" "\\n"? {val_rule} "\\n"? "</parameter>\\n"'
            )

        required = set(params_schema.get("required") or []) if isinstance(params_schema, dict) else set()
        params_seq = "(" + " | ".join(param_alts) + ")"
        quant = "+" if required else "*"
        rules.append(f'{fn_rule} ::= "<function={_ebnf_escape_str(name)}>\\n" {params_seq}{quant} "</function>"')

    if not fn_alts:
        return 'root ::= "\\n"'

    # Content inside `<parameter=...>...</parameter>` permits arbitrary HTML/Rust/GLSL `<...>` except `</parameter>`!
    safe_text = (
        'safe_text ::= ([^<] | "<" [^/] | "</" [^p] | "</p" [^a] | "</pa" [^r] | '
        '"</par" [^a] | "</para" [^m] | "</param" [^e] | "</parame" [^t] | '
        '"</paramet" [^e] | "</paramete" [^r] | "</parameter" [^>])*'
    )
    root_rule = 'root ::= "\\n"? (' + " | ".join(fn_alts) + ') "\\n"?'
    return "\n".join([root_rule, *rules, safe_text]) + "\n"


class ToolGrammarRegistry:
    """Thread-safe cache of compiled XGrammar XML tool-call grammars keyed by tool-schema hash."""

    def __init__(self, tokenizer: Any, vocab_size: Optional[int] = None, stop_token_id: Optional[int] = None) -> None:
        self.available = xgr is not None
        self.vocab_size = int(vocab_size) if vocab_size is not None else len(tokenizer)
        self._lock = threading.Lock()
        self._cache: Dict[str, Any] = {}
        self._compiler = None
        self._tokenizer_info = None
        if self.available:
            try:
                sp = SpecialTokenIds.from_tokenizer(tokenizer)
                stop_id = stop_token_id if stop_token_id is not None else sp.tool_call_end
                stop_ids = [int(stop_id)] if (stop_id is not None and int(stop_id) >= 0) else None
                self._tokenizer_info = xgr.TokenizerInfo.from_huggingface(
                    tokenizer, vocab_size=self.vocab_size, stop_token_ids=stop_ids
                )
                self._compiler = xgr.GrammarCompiler(self._tokenizer_info)
            except Exception:
                self.available = False
    def _schema_key(self, tools: Sequence[Dict[str, Any]]) -> str:
        # Canonical lightweight fingerprint of declared tool names + property schemas
        canon = []
        for t in tools:
            fn = t.get("function") if isinstance(t, dict) else None
            if not isinstance(fn, dict):
                continue
            params = fn.get("parameters") or {}
            canon.append((fn.get("name"), params.get("required"), params.get("properties")))
        raw = json.dumps(canon, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()

    def get_matcher(self, tools: Optional[Sequence[Dict[str, Any]]]) -> Optional["ToolCallMatcher"]:
        if not self.available or not tools or self._compiler is None:
            return None
        key = self._schema_key(tools)
        with self._lock:
            cg = self._cache.get(key)
        if cg is None:
            ebnf = build_qwen_xml_tools_ebnf(tools)
            cg = self._compiler.compile_grammar(ebnf)
            with self._lock:
                # Bounded LRU-style cap to prevent unbounded RAM growth across dynamic tool sets
                if len(self._cache) >= 64:
                    self._cache.pop(next(iter(self._cache)))
                self._cache[key] = cg
        return ToolCallMatcher(cg, self.vocab_size)


class ToolCallMatcher:
    """Per-request lazy XGrammar matcher activated strictly inside `<tool_call>...</tool_call>`."""

    def __init__(self, compiled_grammar: Any, vocab_size: int) -> None:
        self.vocab_size = int(vocab_size)
        self._matcher = xgr.GrammarMatcher(compiled_grammar)
        self._bitmask = xgr.allocate_token_bitmask(1, self.vocab_size)
        self.active = False
        self.terminated_ready_for_close = False
        self.forced_jump_tokens = 0

    def activate(self) -> None:
        self._matcher.reset()
        self.active = True
        self.terminated_ready_for_close = False

    def deactivate(self) -> None:
        self.active = False
        self.terminated_ready_for_close = False

    def apply_mask_and_check_jump(
        self, logits: torch.Tensor, tool_call_end_id: int
    ) -> Tuple[torch.Tensor, Optional[int]]:
        """Mask invalid tokens in-place on `logits`; returns `(logits, forced_single_token_or_None)`.

        If the grammar is terminated (`</function>\n` complete), forces `</tool_call>` immediately.
        If the bitmask allows exactly 1 token (deterministic XML wrapper token), returns that token
        for zero-overhead jump-forward without running softmax/DRY/multinomial!
        """
        if not self.active:
            return logits, None
        if self._matcher.is_terminated():
            self.terminated_ready_for_close = True
            if 0 <= tool_call_end_id < logits.shape[-1]:
                self.forced_jump_tokens += 1
                return logits, tool_call_end_id
            return logits, None

        self._matcher.fill_next_token_bitmask(self._bitmask, 0)
        bm = self._bitmask[0]  # CPU int32 packed bitmask [ceil(vocab/32)]
        # Fast single-token jump-forward check via bitmask scan (only when few words nonzero)
        nz_words = torch.nonzero(bm, as_tuple=False).flatten()
        if nz_words.numel() == 0:
            # Grammar dead-end fallback: gracefully close tool_call instead of hanging
            self.deactivate()
            if 0 <= tool_call_end_id < logits.shape[-1]:
                return logits, tool_call_end_id
            return logits, None
        if nz_words.numel() == 1:
            w_idx = int(nz_words[0].item())
            word = int(bm[w_idx].item()) & 0xFFFFFFFF
            # Exact power-of-two test: only 1 bit set in the entire vocab!
            if word != 0 and (word & (word - 1)) == 0:
                bit_pos = word.bit_length() - 1
                forced_tid = w_idx * 32 + bit_pos
                if 0 <= forced_tid < logits.shape[-1]:
                    self.forced_jump_tokens += 1
                    return logits, forced_tid

        # Apply packed bitmask directly on logits (supports CUDA or CPU tensor cleanly)
        lf = logits.float().clone().unsqueeze(0)
        bm_dev = self._bitmask.to(lf.device, non_blocking=True) if lf.is_cuda else self._bitmask
        xgr.apply_token_bitmask_inplace(lf, bm_dev)
        out = lf.squeeze(0)
        # If grammar also accepts stop right here (e.g. optional trailing newline before </tool_call>),
        # allow `</tool_call>` cleanly so the model can close the tag immediately after `</function>`.
        if 0 <= tool_call_end_id < out.shape[-1] and self._matcher.is_terminated():
            out[tool_call_end_id] = logits[tool_call_end_id].float()
        return out, None

    def on_token_sampled(self, tid: int, tool_call_start_id: int, tool_call_end_id: int) -> None:
        if tid == tool_call_start_id and tool_call_start_id >= 0:
            self.activate()
            return
        if not self.active:
            return
        if tid == tool_call_end_id and tool_call_end_id >= 0:
            self.deactivate()
            return
        if not self._matcher.is_terminated():
            ok = self._matcher.accept_token(int(tid))
            if not ok:
                # Defensive: if an unmasked edge token ever slips through, deactivate rather than crashing
                self.deactivate()


@dataclass
class SamplingState:
    in_think: bool = False
    think_tokens: int = 0
    in_tool_call: bool = False
    adaptive_ema: float = 0.5
    adaptive_initialized: bool = False
    tool_matcher: Optional[ToolCallMatcher] = None
    dry_penalized_steps: int = 0
    thinking_budget_forced: bool = False


def compute_dry_penalties(
    recent_tokens: Sequence[int],
    *,
    dry_multiplier: float,
    dry_base: float,
    dry_allowed_length: int,
    dry_penalty_last_n: int,
    breakers: FrozenSet[int],
) -> Dict[int, float]:
    """O(W) llama.cpp / ik_llama.cpp DRY sequence-extension penalty map `{next_tok: logit_penalty}`.

    Scans the last `dry_penalty_last_n` tokens for prior occurrences of the current tail token
    `recent_tokens[-1]`, measures how far backwards the sequence matches (stopping at any sequence
    breaker), and records the maximum match length `L` per candidate next token. If `L >= dry_allowed_length`,
    applies `dry_multiplier * (dry_base ** (L - dry_allowed_length))`.
    """
    if dry_multiplier <= 0.0 or len(recent_tokens) < max(2, dry_allowed_length):
        return {}
    win = recent_tokens[-dry_penalty_last_n:] if dry_penalty_last_n > 0 else recent_tokens
    n = len(win)
    last_tok = win[-1]
    if last_tok in breakers:
        return {}

    max_match: Dict[int, int] = {}
    # Scan backwards for prior occurrences of `last_tok` at index `i` (followed by candidate `win[i+1]`)
    for i in range(n - 2, -1, -1):
        if win[i] != last_tok:
            continue
        cand = win[i + 1]
        if cand in breakers:
            continue
        # Extend match backwards while tokens agree and neither is a sequence breaker
        match_len = 1
        j = i - 1
        k = n - 2
        while j >= 0 and k >= 0 and win[j] == win[k] and win[j] not in breakers:
            match_len += 1
            j -= 1
            k -= 1
            if match_len >= 20:
                break
        if match_len >= dry_allowed_length:
            prev = max_match.get(cand, 0)
            if match_len > prev:
                max_match[cand] = match_len

    if not max_match:
        return {}
    penalties: Dict[int, float] = {}
    for tok_id, mlen in max_match.items():
        exp = min(mlen - dry_allowed_length, 12)
        penalties[tok_id] = dry_multiplier * (dry_base ** exp)
    return penalties


def sample_next_token(
    logits: torch.Tensor,
    params: SamplingParams,
    state: SamplingState,
    specials: SpecialTokenIds,
    recent_tokens: Optional[Sequence[int]] = None,
) -> int:
    """Run the full llama.cpp/ik_llama.cpp/vLLM/SGLang sampling pipeline for one decode step."""
    V = logits.shape[-1]

    # 1. Hard thinking budget (`SGLang` PR #6089 / `vLLM` PR #34668): cleanly close </think>
    if (
        params.thinking_budget > 0
        and state.in_think
        and state.think_tokens >= params.thinking_budget
        and 0 <= specials.think_end < V
    ):
        tid = specials.think_end
        state.thinking_budget_forced = True
        _advance_state(state, tid, specials)
        return tid

    # 2. Active two-phase lazy XGrammar tool-call constraint + single-token jump-forward fast path
    work_logits = logits
    if state.tool_matcher is not None and state.tool_matcher.active:
        work_logits, forced_tid = state.tool_matcher.apply_mask_and_check_jump(work_logits, specials.tool_call_end)
        if forced_tid is not None:
            _advance_state(state, forced_tid, specials)
            return forced_tid

    # 3. No-tools safety guard: mask `<tool_call>` when no tools are declared!
    if (
        not params.has_tools
        and params.block_tools_when_none
        and 0 <= specials.tool_call_start < V
    ):
        if work_logits is logits:
            work_logits = logits.float().clone()
        work_logits[specials.tool_call_start] = float("-inf")

    # 4. Effective phase-aware temperature & min_p (`<think>` vs post-`</think>` / `<tool_call>` code phase)
    eff_temp = params.temperature
    eff_min_p = params.min_p
    if params.code_temperature is not None and (not state.in_think or state.in_tool_call) and eff_temp > 0.0:
        eff_temp = params.code_temperature
        if eff_min_p <= 0.0:
            eff_min_p = 0.03

    # 5. Proactive DRY n-gram penalty + optional presence/frequency/repetition penalties (sm_120-safe gather/scatter_)
    if recent_tokens:
        dry_pens = (
            compute_dry_penalties(
                recent_tokens,
                dry_multiplier=params.dry_multiplier,
                dry_base=params.dry_base,
                dry_allowed_length=params.dry_allowed_length,
                dry_penalty_last_n=params.dry_penalty_last_n,
                breakers=specials.dry_breakers,
            )
            if (eff_temp > 0.0 and params.dry_multiplier > 0.0)
            else {}
        )
        need_tok_pen = params.repetition_penalty != 1.0 or params.presence_penalty != 0.0 or params.frequency_penalty != 0.0
        if dry_pens or need_tok_pen:
            if work_logits is logits:
                work_logits = logits.float().clone()
            elif work_logits.dtype != torch.float32:
                work_logits = work_logits.float()

            if need_tok_pen:
                tail = recent_tokens[-params.penalty_window :]
                counts: Dict[int, int] = {}
                for t in tail:
                    if 0 <= t < V:
                        counts[t] = counts.get(t, 0) + 1
                if counts:
                    tids = list(counts.keys())
                    idx_t = torch.tensor(tids, device=work_logits.device, dtype=torch.long)
                    vals = work_logits.gather(0, idx_t)
                    if params.presence_penalty != 0.0:
                        vals = vals - float(params.presence_penalty)
                    if params.frequency_penalty != 0.0:
                        cnt_t = torch.tensor([counts[t] for t in tids], device=work_logits.device, dtype=torch.float32)
                        vals = vals - float(params.frequency_penalty) * cnt_t
                    if params.repetition_penalty != 1.0:
                        rp = float(params.repetition_penalty)
                        vals = torch.where(vals > 0, vals / rp, vals * rp)
                    work_logits.scatter_(0, idx_t, vals)

            if dry_pens:
                state.dry_penalized_steps += 1
                d_tids = [t for t in dry_pens.keys() if 0 <= t < V]
                if d_tids:
                    d_idx = torch.tensor(d_tids, device=work_logits.device, dtype=torch.long)
                    d_pen = torch.tensor([dry_pens[t] for t in d_tids], device=work_logits.device, dtype=torch.float32)
                    work_logits.scatter_(0, d_idx, work_logits.gather(0, d_idx) - d_pen)

    # 6. Greedy fast path
    if eff_temp <= 0.0:
        tid = int(work_logits.argmax(dim=-1).item())
        _advance_state(state, tid, specials)
        return tid

    lf = work_logits.float() if work_logits.dtype != torch.float32 else work_logits

    # 7. Pre-softmax Top-n-sigma (`llama.cpp` PR #13264 / `ik_llama.cpp` PR #489)
    if params.top_n_sigma > 0.0:
        finite_mask = torch.isfinite(lf)
        if finite_mask.any():
            valid_vals = lf[finite_mask]
            l_max = valid_vals.max()
            l_std = valid_vals.std(unbiased=False)
            if float(l_std.item()) > 1e-6:
                thresh = l_max - float(params.top_n_sigma) * l_std
                lf = lf.masked_fill(lf < thresh, float("-inf"))

    # 8. Top-k pre-filter (O(V) topk -> tiny K tensor for softmax/min_p/top_p/adaptive_p!)
    k_use = int(params.top_k)
    if 0 < k_use < V:
        top_vals, top_idx = torch.topk(lf, k=k_use, dim=-1)
        probs = F.softmax(top_vals / eff_temp, dim=-1)
        orig_probs = probs
        cand_idx = top_idx
    else:
        probs = F.softmax(lf / eff_temp, dim=-1)
        orig_probs = probs
        cand_idx = None

    # 9. Min-p truncation (`p_i >= min_p * p_max`)
    if eff_min_p > 0.0:
        p_max = probs.max()
        keep = probs >= (eff_min_p * p_max)
        if keep.any():
            probs = probs.masked_fill(~keep, 0.0)

    # 10. Top-p (nucleus) truncation
    if params.top_p < 1.0:
        if cand_idx is None:
            sp, si = torch.sort(probs, descending=True)
            cdf = torch.cumsum(sp, dim=-1)
            sp = sp.masked_fill((cdf - sp) > params.top_p, 0.0)
            probs = sp
            cand_idx = si
            orig_probs = orig_probs.gather(0, si)
        else:
            # `torch.topk` already returns sorted descending!
            cdf = torch.cumsum(probs, dim=-1)
            probs = probs.masked_fill((cdf - probs) > params.top_p, 0.0)

    # 11. Adaptive-p (`llama.cpp` PR #17927): warp distribution toward target probability EMA
    if 0.0 < params.adaptive_target < 1.0:
        tgt = float(params.adaptive_target)
        # Compute adapted target from EMA error so long-run average probability tracks `target`
        ema = state.adaptive_ema if state.adaptive_initialized else tgt
        adj_tgt = max(0.01, min(0.99, 2.0 * tgt - ema))
        # Quadratic closeness weighting in probability space (zero allocation on small top-k slice)
        active = probs > 0.0
        if active.any():
            dist = (probs - adj_tgt).abs()
            w = torch.exp(-4.0 * dist) * active.float()
            probs = probs * w

    s = probs.sum()
    if not torch.isfinite(s) or float(s.item()) <= 1e-12:
        tid = int(lf.argmax(dim=-1).item())
    else:
        probs = probs / s
        pick = int(torch.multinomial(probs, 1).item())
        tid = int(cand_idx[pick].item()) if cand_idx is not None else pick
        if 0.0 < params.adaptive_target < 1.0:
            p_orig = float(orig_probs[pick].item())
            if not state.adaptive_initialized:
                state.adaptive_ema = p_orig
                state.adaptive_initialized = True
            else:
                d = float(params.adaptive_decay)
                state.adaptive_ema = d * state.adaptive_ema + (1.0 - d) * p_orig

    _advance_state(state, tid, specials)
    return tid


def _advance_state(state: SamplingState, tid: int, specials: SpecialTokenIds) -> None:
    if tid == specials.think_start and specials.think_start >= 0:
        state.in_think = True
        state.think_tokens = 0
    elif tid == specials.think_end and specials.think_end >= 0:
        state.in_think = False
    elif state.in_think:
        state.think_tokens += 1

    if tid == specials.tool_call_start and specials.tool_call_start >= 0:
        state.in_tool_call = True
    elif tid == specials.tool_call_end and specials.tool_call_end >= 0:
        state.in_tool_call = False

    if state.tool_matcher is not None:
        state.tool_matcher.on_token_sampled(tid, specials.tool_call_start, specials.tool_call_end)
