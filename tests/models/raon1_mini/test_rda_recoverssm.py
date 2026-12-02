# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""RecoverSSM must reproduce the native RDA speculative decode.

Two verify steps with a partial acceptance in between: the native path keeps
one state slot per verified token and resumes from the accepted one, RecoverSSM
keeps one checkpoint and folds the accepted tokens in after the step.
"""

from types import SimpleNamespace

import pytest
import torch

from vllm.model_executor.layers.mamba.mamba_utils import (
    MambaStateShapeCalculator,
    is_conv_state_dim_first,
)
from vllm.model_executor.layers.mamba.ops.causal_conv1d import causal_conv1d_update
from vllm.models.kimi_k3.nvidia.ops.recoverssm import (
    KDARecoverSSMCommitContext,
    kda_recoverssm_verify,
)
from vllm.models.raon1_mini.rda_recurrent import fused_recurrent_rda

H, D, W, NUM_SPEC = 4, 128, 4, 7
Q = NUM_SPEC + 1
NUM_BLOCKS = 64
LOWER_BOUND = -5.0


def _conv_view(conv_state: torch.Tensor) -> torch.Tensor:
    # The convolution kernels consume (..., dim, state_len).
    return conv_state if is_conv_state_dim_first() else conv_state.transpose(-1, -2)


def _step(x, raw_g, raw_beta, ratio, conv_w, conv_state, conv_idx, accepted, qsl):
    """Short convolution and RDA value scale of one verify step."""
    mixed = causal_conv1d_update(
        x,
        _conv_view(conv_state),
        conv_w,
        None,
        activation="silu",
        conv_state_indices=conv_idx,
        num_accepted_tokens=accepted,
        query_start_loc=qsl,
        max_query_len=Q,
        validate_data=False,
        out=torch.empty_like(x),
    )
    q, k, v = (t.reshape(1, -1, H, D) for t in mixed.split(H * D, dim=-1))
    v = (v.float() * ratio.unsqueeze(-1)).to(v.dtype)
    return q.contiguous(), k.contiguous(), v.contiguous()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
@pytest.mark.parametrize("accepted", [[1, 1, 1], [8, 3, 5], [2, 8, 1]])
def test_recoverssm_matches_native_spec_decode(accepted: list[int]):
    torch.manual_seed(0)
    dev, act = torch.device("cuda"), torch.bfloat16
    batch = len(accepted)
    num_tokens = batch * Q
    conv_shape, state_shape = MambaStateShapeCalculator.kda_state_shape(
        1, H, D, conv_kernel_size=W, num_spec=NUM_SPEC
    )
    _, _, corr_shape, kg_shape = MambaStateShapeCalculator.append_kda_recoverssm_record(
        (conv_shape, state_shape), H, D, tp_world_size=1, spec_query_len=Q
    )

    conv0 = torch.randn((NUM_BLOCKS, *conv_shape), device=dev, dtype=act)
    state0 = torch.randn((NUM_BLOCKS, *state_shape), device=dev) * 0.1
    conv_w = (torch.randn(3 * H * D, W, device=dev) * 0.5).to(act)
    A_log = torch.randn(H, device=dev) * 0.1
    dt_bias = torch.randn(H * D, device=dev) * 0.1
    qsl = torch.arange(0, num_tokens + 1, Q, device=dev, dtype=torch.int32)
    ones = torch.ones(batch, device=dev, dtype=torch.int32)
    accepted_t = torch.tensor(accepted, device=dev, dtype=torch.int32)

    def inputs():
        return (
            torch.randn(num_tokens, 3 * H * D, device=dev, dtype=act),
            torch.randn(1, num_tokens, H, D, device=dev, dtype=act),
            torch.randn(1, num_tokens, H, device=dev, dtype=act),
            torch.rand(1, num_tokens, H, device=dev) + 0.5,
        )

    steps = [inputs(), inputs()]

    # Native: one state slot per verified token, resume from the accepted one.
    conv_n, state_n = conv0.clone(), state0.clone()
    slots = 1 + torch.arange(batch * Q, device=dev, dtype=torch.int32).view(batch, Q)
    native, native_states = [], []
    for (x, raw_g, raw_beta, ratio), acc in zip(steps, (ones, accepted_t)):
        q, k, v = _step(
            x, raw_g, raw_beta, ratio[0], conv_w, conv_n, slots[:, 0], acc, qsl
        )
        out, _ = fused_recurrent_rda(
            q=q,
            k=k,
            v=v,
            raw_g=raw_g,
            raw_beta=raw_beta,
            A_log=A_log,
            dt_bias=dt_bias,
            lower_bound=LOWER_BOUND,
            initial_state=state_n,
            cu_seqlens=qsl,
            ssm_state_indices=slots,
            num_accepted_tokens=acc,
        )
        native.append(out.float().clone())
        native_states.append(state_n.clone())

    # RecoverSSM: one checkpoint slot, the accepted tokens folded in afterwards.
    conv_r, state_r = conv0.clone(), state0.clone()
    corr = torch.zeros((NUM_BLOCKS, *corr_shape), device=dev)
    kg = torch.zeros((NUM_BLOCKS, *kg_shape), device=dev, dtype=act)
    blocks = slots[:, 0].contiguous()
    layer = SimpleNamespace(
        kv_cache=(conv_r, state_r, corr, kg),
        A_log=A_log,
        dt_bias=dt_bias,
        local_num_heads=H,
        head_dim=D,
        gate_lower_bound=LOWER_BOUND,
    )
    context = KDARecoverSSMCommitContext.create(
        [layer], spec_query_len=Q, max_num_reqs=batch
    )
    recovered = []
    for step, (x, raw_g, raw_beta, ratio) in enumerate(steps):
        q, k, v = _step(x, raw_g, raw_beta, ratio[0], conv_w, conv_r, blocks, ones, qsl)
        out = kda_recoverssm_verify(
            q=q,
            k=k,
            v=v,
            raw_g=raw_g,
            raw_beta=raw_beta,
            A_log=A_log,
            dt_bias=dt_bias,
            lower_bound=LOWER_BOUND,
            checkpoint_state=state_r,
            correction_cache=corr,
            kg_cache=kg,
            query_start_loc=qsl,
            state_indices=blocks,
            spec_query_len=Q,
        )
        recovered.append(out.float().clone())
        if step == 0:
            context.commit(accepted_t, blocks, qsl)
            # The committed checkpoint is the native state after the accepted token.
            for b, a in enumerate(accepted):
                want = native_states[0][slots[b, a - 1]]
                diff = (want - state_r[blocks[b]]).abs().max().item()
                assert diff <= 1e-3 * max(want.abs().max().item(), 1.0), (b, diff)

    for step, (a, b) in enumerate(zip(native, recovered)):
        diff = (a - b).abs().max().item()
        scale = a.abs().max().item()
        print(
            f"accepted={accepted} step={step} max_abs_diff={diff:.4g} scale={scale:.4g}"
        )
        assert diff <= 2e-2 * max(scale, 1.0), (step, diff, scale)


if __name__ == "__main__":
    for case in ([1, 1, 1], [8, 3, 5], [2, 8, 1]):
        test_recoverssm_matches_native_spec_decode(case)
    print("OK")
