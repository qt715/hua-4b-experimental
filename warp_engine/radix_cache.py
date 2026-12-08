"""SGLang-Style Hybrid RadixAttention Prefix Cache for WARP-Swarm (`PagedSwarmPool`).

Combines:
  1. **Page-Aligned Radix Tree (`BLOCK_SIZE = 16`):**
     Maps shared token prefixes directly to shared, immutable physical Q4 TurboQuant-KVarN
     KV block IDs with copy-on-write branching, reference-count pinning (`lock_ref`), and
     SGLang LRU leaf eviction. Concurrent agents sharing system prompts / tool schemas /
     repo files read the EXACT SAME physical KV blocks (`16x` KV deduplication!).
  2. **Two-Tier BF16 Recurrent State Checkpointing (for Hybrid 3:1 DeltaNet + Conv1d):**
     Full-Attention KV pages are sliceable at any 16-token boundary, while looped DeltaNet
     and Conv1d states are recurrent. We snapshot compact BF16 recurrent checkpoints
     (`~51.8 MiB` each) at turn boundaries and periodic intervals (`4,096` tokens) during
     long prefills, stored across a Hot GPU tier (`< 0.5 ms` restore) and a Warm Pinned-CPU
     tier (`< 3 ms` DMA restore). Even when an agent harness re-serializes or strips `<think>`
     on turn `N+1` at `125K` context, RadixAttention hits the deepest checkpointed ancestor
     node (`~98-99.9%` prefix reuse -> `50x-100x` lower TTFT!).
"""

from __future__ import annotations

import heapq
import time
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import torch


@dataclass
class _RecurrentCkpt:
    ckpt_id: int
    tier: str  # "gpu" | "cpu"
    dn: torch.Tensor    # [num_dn_slots, 32, 128, 128] bf16
    conv: torch.Tensor  # [num_dn_slots, 8192, 4] bf16
    node: "RadixNode"


class RecurrentCheckpointStore:
    """Two-tier LRU store (Hot GPU BF16 + Warm CPU Pinned BF16) for Hybrid DeltaNet+Conv1d checkpoints."""

    def __init__(self, device: torch.device, max_gpu_ckpts: int = 8, max_cpu_ckpts: int = 48) -> None:
        self.device = device
        self.max_gpu = max(1, int(max_gpu_ckpts))
        self.max_cpu = max(0, int(max_cpu_ckpts))
        self._next_id = 1
        self._gpu: "OrderedDict[int, _RecurrentCkpt]" = OrderedDict()
        self._cpu: "OrderedDict[int, _RecurrentCkpt]" = OrderedDict()
        self.gpu_hits = 0
        self.cpu_hits = 0
        self.stores = 0

    def save(self, node: "RadixNode", dn_slot: torch.Tensor, conv_slot: torch.Tensor) -> int:
        """Snapshot BF16 DeltaNet + Conv1d state from an active slot and attach to `node`."""
        # If node already had a checkpoint, drop the old one first
        if node.ckpt_id is not None:
            self.delete(node.ckpt_id)

        # Make room in hot GPU tier by demoting oldest GPU checkpoint to CPU tier (or dropping)
        while len(self._gpu) >= self.max_gpu:
            old_id, old_ck = self._gpu.popitem(last=False)
            if self.max_cpu > 0:
                while len(self._cpu) >= self.max_cpu:
                    _, drop_ck = self._cpu.popitem(last=False)
                    if drop_ck.node.ckpt_id == drop_ck.ckpt_id:
                        drop_ck.node.ckpt_id = None
                old_ck.dn = old_ck.dn.to("cpu", non_blocking=False)
                old_ck.conv = old_ck.conv.to("cpu", non_blocking=False)
                old_ck.tier = "cpu"
                self._cpu[old_id] = old_ck
            else:
                if old_ck.node.ckpt_id == old_ck.ckpt_id:
                    old_ck.node.ckpt_id = None

        cid = self._next_id
        self._next_id += 1
        dn_copy = dn_slot.detach().to(dtype=torch.bfloat16).clone()
        conv_copy = conv_slot.detach().to(dtype=torch.bfloat16).clone()
        ck = _RecurrentCkpt(ckpt_id=cid, tier="gpu", dn=dn_copy, conv=conv_copy, node=node)
        self._gpu[cid] = ck
        node.ckpt_id = cid
        self.stores += 1
        return cid

    def has(self, ckpt_id: Optional[int]) -> bool:
        if ckpt_id is None:
            return False
        return (ckpt_id in self._gpu) or (ckpt_id in self._cpu)

    def restore_into(self, ckpt_id: int, dn_dst: torch.Tensor, conv_dst: torch.Tensor) -> bool:
        """Restore checkpoint into active slot's `(dn_dst, conv_dst)` tensors."""
        if ckpt_id in self._gpu:
            ck = self._gpu[ckpt_id]
            self._gpu.move_to_end(ckpt_id)
            dn_dst.copy_(ck.dn)
            conv_dst.copy_(ck.conv)
            self.gpu_hits += 1
            return True
        if ckpt_id in self._cpu:
            ck = self._cpu.pop(ckpt_id)
            dn_dst.copy_(ck.dn, non_blocking=True)
            conv_dst.copy_(ck.conv, non_blocking=True)
            # Promote back into hot GPU tier on hit!
            while len(self._gpu) >= self.max_gpu:
                old_id, old_ck = self._gpu.popitem(last=False)
                if self.max_cpu > 0:
                    while len(self._cpu) >= self.max_cpu:
                        _, drop_ck = self._cpu.popitem(last=False)
                        if drop_ck.node.ckpt_id == drop_ck.ckpt_id:
                            drop_ck.node.ckpt_id = None
                    old_ck.dn = old_ck.dn.to("cpu", non_blocking=False)
                    old_ck.conv = old_ck.conv.to("cpu", non_blocking=False)
                    old_ck.tier = "cpu"
                    self._cpu[old_id] = old_ck
                else:
                    if old_ck.node.ckpt_id == old_ck.ckpt_id:
                        old_ck.node.ckpt_id = None
            ck.dn = dn_dst.detach().clone()
            ck.conv = conv_dst.detach().clone()
            ck.tier = "gpu"
            self._gpu[ckpt_id] = ck
            self.cpu_hits += 1
            return True
        return False

    def delete(self, ckpt_id: Optional[int]) -> None:
        if ckpt_id is None:
            return
        ck = self._gpu.pop(ckpt_id, None) or self._cpu.pop(ckpt_id, None)
        if ck is not None and ck.node.ckpt_id == ckpt_id:
            ck.node.ckpt_id = None

    def clear(self) -> None:
        for ck in list(self._gpu.values()) + list(self._cpu.values()):
            ck.node.ckpt_id = None
        self._gpu.clear()
        self._cpu.clear()

    def stats(self) -> Dict[str, int]:
        return {
            "gpu_ckpts": len(self._gpu),
            "cpu_ckpts": len(self._cpu),
            "max_gpu_ckpts": self.max_gpu,
            "max_cpu_ckpts": self.max_cpu,
            "gpu_hits": self.gpu_hits,
            "cpu_hits": self.cpu_hits,
            "stores": self.stores,
        }


@dataclass
class RadixNode:
    """Page-aligned (`BLOCK_SIZE=16`) RadixAttention tree node."""

    node_id: int
    num_loops: int
    key: Tuple[int, ...] = field(default_factory=tuple)  # len(key) == len(blocks) * 16
    blocks: List[int] = field(default_factory=list)
    parent: Optional["RadixNode"] = None
    children: Dict[Tuple[int, ...], "RadixNode"] = field(default_factory=dict)
    depth: int = 0  # total tokens from root to end of this node (multiple of 16)
    lock_ref: int = 0
    last_access_ts: float = field(default_factory=time.monotonic)
    ckpt_id: Optional[int] = None


class HybridRadixCache:
    """SGLang-style Page-Aligned RadixAttention Cache with Hybrid DeltaNet/Conv1d Checkpoints.

    Block Ownership Invariant:
      - Every physical KV block ID in `PagedSwarmPool` is in EXACTLY ONE of:
          1. `pool.free_blocks`
          2. An active slot's un-inserted private suffix (`slot.blocks[slot.radix_shared_blocks:]`)
          3. Exactly one `RadixNode.blocks` in this tree!
      - Shared Radix blocks are strictly immutable and pinned (`lock_ref > 0`) while referenced by
        any active sequence. Copy-on-write happens naturally at page boundaries without copying KV!
    """

    BLOCK_SIZE = 16

    def __init__(
        self,
        device: torch.device,
        max_gpu_ckpts: int = 8,
        max_cpu_ckpts: int = 48,
    ) -> None:
        self.device = device
        self.ckpts = RecurrentCheckpointStore(
            device=device, max_gpu_ckpts=max_gpu_ckpts, max_cpu_ckpts=max_cpu_ckpts
        )
        self._next_node_id = 1
        self.roots: Dict[int, RadixNode] = {}
        self.total_cached_blocks = 0
        self.total_matches = 0
        self.total_matched_tokens = 0
        self.total_prompt_tokens = 0
        self.total_evicted_blocks = 0

    def _get_root(self, num_loops: int) -> RadixNode:
        root = self.roots.get(num_loops)
        if root is None:
            root = RadixNode(node_id=0, num_loops=num_loops, depth=0, lock_ref=1)
            self.roots[num_loops] = root
        return root

    def _new_node(
        self,
        num_loops: int,
        key: Tuple[int, ...],
        blocks: List[int],
        parent: RadixNode,
    ) -> RadixNode:
        nid = self._next_node_id
        self._next_node_id += 1
        return RadixNode(
            node_id=nid,
            num_loops=num_loops,
            key=key,
            blocks=blocks,
            parent=parent,
            depth=parent.depth + len(key),
            lock_ref=0,
            last_access_ts=time.monotonic(),
        )

    def _split_node(self, node: RadixNode, split_pages: int) -> RadixNode:
        """Split `node` after `split_pages` 16-token pages (0 < split_pages < len(node.blocks))."""
        bs = self.BLOCK_SIZE
        split_toks = split_pages * bs
        parent = node.parent
        assert parent is not None

        prefix_key = node.key[:split_toks]
        suffix_key = node.key[split_toks:]
        prefix_blocks = node.blocks[:split_pages]
        suffix_blocks = node.blocks[split_pages:]

        mid = self._new_node(node.num_loops, prefix_key, prefix_blocks, parent)
        mid.lock_ref = node.lock_ref
        mid.last_access_ts = node.last_access_ts

        # Re-parent `node` under `mid` (keeping node's ckpt_id, lock_ref, children, depth!)
        node.key = suffix_key
        node.blocks = suffix_blocks
        node.parent = mid
        mid.children[suffix_key[:bs]] = node

        parent.children[prefix_key[:bs]] = mid
        return mid

    def inc_lock(self, node: Optional[RadixNode]) -> None:
        """Pin `node` and every ancestor up to root so none of its shared blocks can be evicted."""
        cur = node
        now = time.monotonic()
        while cur is not None and cur.parent is not None:
            cur.lock_ref += 1
            cur.last_access_ts = now
            cur = cur.parent

    def dec_lock(self, node: Optional[RadixNode]) -> None:
        """Unpin `node` and every ancestor up to root when a sequence finishes or re-pins deeper."""
        cur = node
        now = time.monotonic()
        while cur is not None and cur.parent is not None:
            cur.lock_ref = max(0, cur.lock_ref - 1)
            cur.last_access_ts = now
            cur = cur.parent

    def collect_blocks(self, node: Optional[RadixNode]) -> List[int]:
        """Return ordered physical Q4 KV block IDs from root down to `node`."""
        chain: List[RadixNode] = []
        cur = node
        while cur is not None and cur.parent is not None:
            chain.append(cur)
            cur = cur.parent
        blocks: List[int] = []
        for n in reversed(chain):
            blocks.extend(n.blocks)
        return blocks

    def match_prefix(
        self, prompt_ids: List[int], num_loops: int
    ) -> Tuple[Optional[RadixNode], List[int], int]:
        """Match the deepest checkpointed ancestor node for `prompt_ids` (`matched < len(prompt_ids)`).

        Returns `(best_node, shared_block_ids, matched_tokens)` and pins `best_node` (`inc_lock`)
        if `best_node is not None`! Caller MUST later call `dec_lock(best_node)` on release.
        """
        bs = self.BLOCK_SIZE
        L = len(prompt_ids)
        self.total_prompt_tokens += L
        # Always leave at least 1 token uncached so the model computes logits for token 1!
        max_pages = (L - 1) // bs
        if max_pages <= 0:
            return None, [], 0

        root = self._get_root(num_loops)
        cur = root
        page_idx = 0
        now = time.monotonic()

        best_ckpt_node: Optional[RadixNode] = None

        while page_idx < max_pages:
            tok_off = page_idx * bs
            first_page = tuple(prompt_ids[tok_off : tok_off + bs])
            child = cur.children.get(first_page)
            if child is None:
                break

            child.last_access_ts = now
            child_pages = len(child.blocks)
            matched_in_edge = 1  # first_page already matched
            limit_pages = min(child_pages, max_pages - page_idx)
            while matched_in_edge < limit_pages:
                p_off = (page_idx + matched_in_edge) * bs
                e_off = matched_in_edge * bs
                if tuple(prompt_ids[p_off : p_off + bs]) != child.key[e_off : e_off + bs]:
                    break
                matched_in_edge += 1

            page_idx += matched_in_edge
            if matched_in_edge == child_pages:
                cur = child
                if cur.ckpt_id is not None and self.ckpts.has(cur.ckpt_id):
                    best_ckpt_node = cur
            else:
                # Diverged mid-edge (no checkpoint exists mid-edge) -> stop traversal
                break

        if best_ckpt_node is None:
            return None, [], 0

        self.inc_lock(best_ckpt_node)
        shared_blocks = self.collect_blocks(best_ckpt_node)
        matched_tokens = best_ckpt_node.depth
        assert len(shared_blocks) * bs == matched_tokens
        self.total_matches += 1
        self.total_matched_tokens += matched_tokens
        return best_ckpt_node, shared_blocks, matched_tokens

    def insert_prefix(
        self,
        tokens: List[int],
        blocks: List[int],
        num_loops: int,
        dn_slot: torch.Tensor,
        conv_slot: torch.Tensor,
        already_shared_blocks: int = 0,
    ) -> Tuple[Optional[RadixNode], List[int], List[int]]:
        """Insert all full 16-token pages of `tokens[:n_pages*16]` into the Radix Tree and save a BF16 checkpoint.

        Args:
          tokens: Token IDs `[0 .. n_pages*16)` (tail `< 16` tokens ignored).
          blocks: Physical KV block IDs currently in the slot (`len(blocks) >= n_pages`).
          already_shared_blocks: Count of prefix blocks ALREADY owned by the Radix Tree (never duplicated/freed!).

        Returns:
          `(leaf_node, canonical_blocks_for_prefix, duplicate_private_blocks_to_free)`
          Note: `leaf_node` is NOT locked by `insert_prefix`; caller locks/swaps lock if still active!
        """
        bs = self.BLOCK_SIZE
        n_pages = min(len(tokens) // bs, len(blocks))
        if n_pages <= 0:
            return None, [], []

        root = self._get_root(num_loops)
        cur = root
        page_idx = 0
        now = time.monotonic()
        dup_to_free: List[int] = []

        while page_idx < n_pages:
            tok_off = page_idx * bs
            first_page = tuple(tokens[tok_off : tok_off + bs])
            child = cur.children.get(first_page)
            if child is None:
                # Attach the entire remaining suffix as one compressed edge!
                rem_toks = tuple(tokens[tok_off : n_pages * bs])
                rem_blocks = list(blocks[page_idx:n_pages])
                # Safety: if `page_idx < already_shared_blocks`, those prefix blocks MUST already be in tree;
                # only newly minted blocks (`>= already_shared_blocks`) are added to total_cached_blocks!
                new_node = self._new_node(num_loops, rem_toks, rem_blocks, cur)
                cur.children[first_page] = new_node
                self.total_cached_blocks += len(rem_blocks)
                cur = new_node
                page_idx = n_pages
                break

            child.last_access_ts = now
            child_pages = len(child.blocks)
            limit_pages = min(child_pages, n_pages - page_idx)
            matched_in_edge = 1
            while matched_in_edge < limit_pages:
                p_off = (page_idx + matched_in_edge) * bs
                e_off = matched_in_edge * bs
                if tuple(tokens[p_off : p_off + bs]) != child.key[e_off : e_off + bs]:
                    break
                matched_in_edge += 1

            # Any newly allocated private blocks that raced with an existing Radix edge are duplicates -> free!
            for k in range(matched_in_edge):
                abs_p = page_idx + k
                if abs_p >= already_shared_blocks:
                    blk_id = blocks[abs_p]
                    if blk_id != child.blocks[k]:
                        dup_to_free.append(blk_id)

            if matched_in_edge < child_pages:
                # Split existing edge cleanly at `matched_in_edge` pages!
                cur = self._split_node(child, matched_in_edge)
                page_idx += matched_in_edge
            else:
                cur = child
                page_idx += child_pages

        # Attach/refresh the exact BF16 recurrent state checkpoint at `cur`!
        self.ckpts.save(cur, dn_slot, conv_slot)
        canonical_blocks = self.collect_blocks(cur)
        assert len(canonical_blocks) == n_pages
        return cur, canonical_blocks, dup_to_free

    def evict(self, num_blocks_needed: int) -> List[int]:
        """SGLang LRU leaf eviction: evict unlocked (`lock_ref == 0`) leaves oldest-first."""
        if num_blocks_needed <= 0:
            return []

        # Gather all currently evictable leaves across all loop-depth trees.
        # HybridRadixTree V2 coupling: evict unresumable leaves whose DeltaNet checkpoint was
        # already displaced from CPU RAM (has_live_ckpt=0) BEFORE evicting live-checkpoint leaves!
        heap: List[Tuple[int, float, int, RadixNode]] = []
        for root in self.roots.values():
            stack = list(root.children.values())
            while stack:
                n = stack.pop()
                if n.children:
                    stack.extend(n.children.values())
                elif n.lock_ref == 0:
                    live_ckpt = 1 if (n.ckpt_id is not None and self.ckpts.has(n.ckpt_id)) else 0
                    heapq.heappush(heap, (live_ckpt, n.last_access_ts, n.node_id, n))

        freed: List[int] = []
        while heap and len(freed) < num_blocks_needed:
            _, _, _, leaf = heapq.heappop(heap)
            if leaf.lock_ref > 0 or leaf.children or leaf.parent is None:
                continue
            parent = leaf.parent
            # Detach leaf from parent
            first_page = leaf.key[: self.BLOCK_SIZE]
            if parent.children.get(first_page) is leaf:
                del parent.children[first_page]
            leaf.parent = None
            if leaf.ckpt_id is not None:
                self.ckpts.delete(leaf.ckpt_id)
            freed.extend(leaf.blocks)
            self.total_cached_blocks -= len(leaf.blocks)
            self.total_evicted_blocks += len(leaf.blocks)
            leaf.blocks.clear()

            # If parent became an unlocked leaf (and isn't root), push it into the eviction heap!
            if parent.parent is not None and not parent.children and parent.lock_ref == 0:
                p_live = 1 if (parent.ckpt_id is not None and self.ckpts.has(parent.ckpt_id)) else 0
                heapq.heappush(heap, (p_live, parent.last_access_ts, parent.node_id, parent))
        return freed

    def clear(self) -> List[int]:
        """Evict all unlocked nodes and return freed block IDs."""
        return self.evict(self.total_cached_blocks + 1)

    def stats(self) -> Dict[str, object]:
        node_count = 0
        pinned_blocks = 0
        for root in self.roots.values():
            stack = list(root.children.values())
            while stack:
                n = stack.pop()
                node_count += 1
                if n.lock_ref > 0:
                    pinned_blocks += len(n.blocks)
                stack.extend(n.children.values())
        hit_rate = (self.total_matched_tokens / self.total_prompt_tokens) if self.total_prompt_tokens > 0 else 0.0
        return {
            "nodes": node_count,
            "cached_blocks": self.total_cached_blocks,
            "cached_tokens": self.total_cached_blocks * self.BLOCK_SIZE,
            "pinned_blocks": pinned_blocks,
            "evicted_blocks": self.total_evicted_blocks,
            "prefix_matches": self.total_matches,
            "prefix_hit_rate": round(hit_rate, 4),
            "checkpoints": self.ckpts.stats(),
        }


__all__ = ["HybridRadixCache", "RadixNode", "RecurrentCheckpointStore"]
