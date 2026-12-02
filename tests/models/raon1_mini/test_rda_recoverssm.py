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
    KDARecoverSSMRecords,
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
    records = KDARecoverSSMRecords.allocate(batch, H, Q, D, act, dev)
    blocks = slots[:, 0].contiguous()
    layer = SimpleNamespace(
        kv_cache=(conv_r, state_r),
        recoverssm_records=records,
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
            records=records,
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
        assert diff <= 2e-2 * max(scale, 1.0), (step, diff, scale)


def _fused_spec_kernel():
    if not torch.cuda.is_available():
        pytest.skip("needs CUDA")
    capability = torch.cuda.get_device_capability()
    if capability < (9, 0) or is_conv_state_dim_first():
        pytest.skip("the fused verify kernel needs SM90+ and a time-major conv pool")
    from vllm.models.raon1_mini import kda_sgl_fused_spec

    return kda_sgl_fused_spec._load_module()


@pytest.mark.parametrize("split", [1, 2, 4])
def test_fused_spec_kernel_recoverssm_matches_its_native_path(split: int):
    """With RecoverSSM the one-kernel verify must leave the checkpoint alone,
    return what its native path returns, and write records that commit to the
    state its native path stores, in the format the Triton verify writes."""
    fused = _fused_spec_kernel()
    torch.manual_seed(0)
    dev, act = torch.device("cuda"), torch.bfloat16
    lengths, accepted = [Q, 1, 3], [2, 1, 3]
    batch, num_tokens = len(lengths), sum(lengths)
    conv_shape, state_shape = MambaStateShapeCalculator.kda_state_shape(
        1, H, D, conv_kernel_size=W, num_spec=NUM_SPEC
    )
    conv0 = torch.randn((NUM_BLOCKS, *conv_shape), device=dev, dtype=act)
    state0 = torch.randn((NUM_BLOCKS, *state_shape), device=dev) * 0.1
    conv_w = (torch.randn(3 * H * D, W, device=dev) * 0.5).to(act)
    A_log = torch.randn(H, device=dev) * 0.1
    dt_bias = torch.randn(H * D, device=dev) * 0.1
    qsl = torch.tensor([0, Q, Q + 1, Q + 4], device=dev, dtype=torch.int32)
    ones = torch.ones(batch, device=dev, dtype=torch.int32)
    slots = 1 + torch.arange(batch * Q, device=dev, dtype=torch.int32).view(batch, Q)
    blocks = slots[:, 0].contiguous()
    x = torch.randn(num_tokens, 3 * H * D, device=dev, dtype=act)
    raw_g = torch.randn(1, num_tokens, H, D, device=dev, dtype=act)
    raw_beta = torch.randn(1, num_tokens, H, device=dev, dtype=act)
    ratio = torch.rand(1, num_tokens, H, device=dev) + 0.5
    norm_gate = torch.randn(num_tokens, H, D, device=dev, dtype=act)

    def run_fused(conv, state, idx, records):
        out = torch.empty(num_tokens, H, D, device=dev, dtype=act)
        no_records = torch.empty(0)
        fused.run(
            x,
            conv_w.float().contiguous(),
            torch.empty(0, device=dev),
            conv,
            raw_g[0],
            A_log,
            dt_bias,
            raw_beta[0],
            ratio[0],
            0,
            norm_gate,
            torch.ones(D, device=dev),
            state,
            idx,
            qsl,
            ones,
            out,
            no_records if records is None else records.correction,
            no_records if records is None else records.key_gate,
            batch,
            D**-0.5,
            LOWER_BOUND,
            1e-5,
            split,
        )
        return out

    conv_n, state_n = conv0.clone(), state0.clone()
    out_native = run_fused(conv_n, state_n, slots, None)

    conv_f, state_f = conv0.clone(), state0.clone()
    records = KDARecoverSSMRecords.allocate(batch, H, Q, D, act, dev)
    out = run_fused(conv_f, state_f, blocks.view(batch, 1), records)
    assert torch.equal(state_f, state0)
    assert torch.equal(conv_f, conv_n)
    assert torch.equal(out, out_native)

    conv_t = conv0.clone()
    triton_records = KDARecoverSSMRecords.allocate(batch, H, Q, D, act, dev)
    q, k, v = _step(x, raw_g, raw_beta, ratio[0], conv_w, conv_t, blocks, ones, qsl)
    kda_recoverssm_verify(
        q=q,
        k=k,
        v=v,
        raw_g=raw_g,
        raw_beta=raw_beta,
        A_log=A_log,
        dt_bias=dt_bias,
        lower_bound=LOWER_BOUND,
        checkpoint_state=state0,
        records=triton_records,
        query_start_loc=qsl,
        state_indices=blocks,
        spec_query_len=Q,
    )
    # The fused front end rounds differently, so only the gate is exact.
    for b, length in enumerate(lengths):
        got_kg = records.key_gate[b, :, :length].float()
        want_kg = triton_records.key_gate[b, :, :length].float()
        assert torch.equal(got_kg[..., D:], want_kg[..., D:])
        for got, want in (
            (got_kg[..., :D], want_kg[..., :D]),
            (
                records.correction[b, :, :length],
                triton_records.correction[b, :, :length],
            ),
        ):
            assert (got - want).abs().max() <= 2e-2 * want.abs().max()

    layer = SimpleNamespace(
        kv_cache=(conv_f, state_f),
        recoverssm_records=records,
        A_log=A_log,
        dt_bias=dt_bias,
        local_num_heads=H,
        head_dim=D,
        gate_lower_bound=LOWER_BOUND,
    )
    KDARecoverSSMCommitContext.create(
        [layer], spec_query_len=Q, max_num_reqs=batch
    ).commit(torch.tensor(accepted, device=dev, dtype=torch.int32), blocks, qsl)
    for b, a in enumerate(accepted):
        want = state_n[slots[b, a - 1]]
        diff = (state_f[blocks[b]] - want).abs().max().item()
        assert diff <= 1e-5 * want.abs().max().item(), (b, diff)


if __name__ == "__main__":
    for case in ([1, 1, 1], [8, 3, 5], [2, 8, 1]):
        test_recoverssm_matches_native_spec_decode(case)
    for split in (1, 2, 4):
        test_fused_spec_kernel_recoverssm_matches_its_native_path(split)
    print("OK")
