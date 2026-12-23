# Copyright (c) 2025-2026 SandAI. All Rights Reserved.
# Apache-2.0.
"""Regression tests for bit-exact deterministic scatter in Flash-MH-MoE."""

from __future__ import annotations

import torch
import triton

from inference.flash_mh_moe.route import (
    compute_topk_probs_and_indices,
    flash_mh_moe_global_sort,
)
from inference.flash_mh_moe.triton.mh_moe_fwd import _scatter_back, mh_moe_fwd_func


def _reference_scatter_back_fp32(
    y_sorted: torch.Tensor,
    ref_y: torch.Tensor,
    gather_ids: torch.Tensor,
    expert_offsets: torch.Tensor,
    num_flatten_experts: int,
    num_heads: int,
) -> torch.Tensor:
    S, H, D = ref_y.shape
    experts_per_head = num_flatten_experts // num_heads
    head_values = torch.arange(num_flatten_experts, device=gather_ids.device) // experts_per_head
    head_ids = torch.repeat_interleave(head_values, expert_offsets.diff())
    out = torch.zeros((S, H, D), device=y_sorted.device, dtype=torch.float32)
    for t in range(y_sorted.size(0)):
        out[gather_ids[t], head_ids[t]] += y_sorted[t].float()
    return out.to(ref_y.dtype)


def test_scatter_back_uniform_and_nonuniform_parity() -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(42)

    # 1. Empty input (T == 0)
    ref_y = torch.empty((4, 2, 16), device=device, dtype=torch.bfloat16)
    empty_out = _scatter_back(
        y_sorted=torch.empty((0, 16), device=device, dtype=torch.bfloat16),
        ref_y=ref_y,
        gather_ids=torch.empty((0,), device=device, dtype=torch.int32),
        expert_offsets=torch.zeros((9,), device=device, dtype=torch.long),
        num_flatten_experts=8,
        num_heads=2,
    )
    assert empty_out.shape == ref_y.shape and torch.equal(empty_out, torch.zeros_like(ref_y))

    # 2. Uniform routing for num_heads == 1 and num_heads > 1
    for H in (1, 3):
        S, E, K, D = 32, 8, 4, 32
        logits = torch.randn(H, S, E, device=device)
        probs, indices = compute_topk_probs_and_indices(logits, top_k=K, score_func="sigmoid")
        gather_ids, _, expert_offsets = flash_mh_moe_global_sort(probs, indices, E)
        y_sorted = torch.randn(gather_ids.size(0), D, device=device, dtype=torch.bfloat16)
        ref_y = torch.empty((S, H, D), device=device, dtype=torch.bfloat16)

        actual = _scatter_back(y_sorted, ref_y, gather_ids, expert_offsets, H * E, H)
        expected = _reference_scatter_back_fp32(y_sorted, ref_y, gather_ids, expert_offsets, H * E, H)
        assert torch.equal(actual, expected), f"Mismatch for H={H}"

    # 3. Non-uniform routing where T happens to be divisible by S * H (guards fast-path check)
    S, H, E, D = 4, 2, 4, 16  # S * H = 8
    gather_ids = torch.tensor([0, 0, 0, 0, 2, 2, 3, 3, 0, 1, 1, 2, 2, 3, 3, 3], device=device, dtype=torch.int32)
    expert_offsets = torch.arange(0, 17, 2, device=device, dtype=torch.long)
    y_sorted = torch.randn(16, D, device=device, dtype=torch.bfloat16)
    ref_y = torch.empty((S, H, D), device=device, dtype=torch.bfloat16)

    prev_det = torch.are_deterministic_algorithms_enabled()
    try:
        for global_det in (False, True):
            torch.use_deterministic_algorithms(global_det)
            actual = _scatter_back(y_sorted, ref_y, gather_ids, expert_offsets, H * E, H)
            expected = _reference_scatter_back_fp32(y_sorted, ref_y, gather_ids, expert_offsets, H * E, H)
            assert torch.equal(actual, expected), f"Mismatch on non-uniform fallback (global_det={global_det})"
    finally:
        torch.use_deterministic_algorithms(prev_det)


def test_scatter_back_bit_exact_production_shape() -> None:
    if not torch.cuda.is_available():
        return

    torch.manual_seed(0)
    device = "cuda"
    S, H, E, K, D = 4096, 3, 256, 6, 256
    logits = torch.randn(H, S, E, device=device, dtype=torch.float32)
    probs, indices = compute_topk_probs_and_indices(logits, top_k=K, score_func="sigmoid")
    gather_ids, _, expert_offsets = flash_mh_moe_global_sort(probs, indices, E)
    y_sorted = torch.randn(gather_ids.size(0), D, device=device, dtype=torch.bfloat16)
    ref_y = torch.empty((S, H, D), device=device, dtype=torch.bfloat16)

    prev_det = torch.are_deterministic_algorithms_enabled()
    try:
        for global_det in (False, True):
            torch.use_deterministic_algorithms(global_det)
            ref = _scatter_back(y_sorted, ref_y, gather_ids, expert_offsets, H * E, H)
            for run in range(1, 5):
                out = _scatter_back(y_sorted, ref_y, gather_ids, expert_offsets, H * E, H)
                assert torch.equal(out, ref), (
                    f"Non-deterministic _scatter_back on run {run} (global_det={global_det})"
                )
    finally:
        torch.use_deterministic_algorithms(prev_det)


def test_mh_moe_fwd_bit_exact_standalone_and_global_det() -> None:
    if not torch.cuda.is_available():
        return

    torch.manual_seed(0)
    device = "cuda"
    S, H, E, K, D, D_EXP = 1024, 3, 64, 6, 256, 256

    x = torch.randn(S, H, D, device=device, dtype=torch.bfloat16)
    W_gate = torch.randn(H * E, D, D_EXP, device=device, dtype=torch.bfloat16) * 0.02
    W_up = torch.randn(H * E, D, D_EXP, device=device, dtype=torch.bfloat16) * 0.02
    W_down = torch.randn(H * E, D_EXP, D, device=device, dtype=torch.bfloat16) * 0.02
    logits = torch.randn(H, S, E, device=device, dtype=torch.float32)

    probs, indices = compute_topk_probs_and_indices(logits, top_k=K, score_func="sigmoid")
    gather_ids, sorted_probs, expert_offsets = flash_mh_moe_global_sort(probs, indices, E)

    prev_det = torch.are_deterministic_algorithms_enabled()
    try:
        for global_det in (False, True):
            torch.use_deterministic_algorithms(global_det)
            try:
                ref = mh_moe_fwd_func(
                    x, gather_ids, sorted_probs, expert_offsets, W_gate, W_up, W_down, deterministic=True
                )
            except triton.runtime.errors.OutOfResources:
                # Default (128, 64, 32, 2, 8) tile requires 120 KiB shared memory (Hopper/B200);
                # consumer GPUs with <120 KiB shared memory skip the kernel launch test.
                print("Skipped full Triton kernel launch (GPU shared memory < 120 KiB).")
                return
            for run in range(1, 5):
                out = mh_moe_fwd_func(
                    x, gather_ids, sorted_probs, expert_offsets, W_gate, W_up, W_down, deterministic=True
                )
                assert torch.equal(out, ref), (
                    f"Non-deterministic output on run {run} (use_deterministic_algorithms={global_det})"
                )
    finally:
        torch.use_deterministic_algorithms(prev_det)


if __name__ == "__main__":
    test_scatter_back_uniform_and_nonuniform_parity()
    test_scatter_back_bit_exact_production_shape()
    test_mh_moe_fwd_bit_exact_standalone_and_global_det()
    print("All deterministic MH-MoE tests passed.")
