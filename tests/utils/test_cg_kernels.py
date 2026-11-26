"""Shape-neutral CG kernels: a ``(n, k)`` block equals the kernel applied column by column."""

from __future__ import annotations

import torch

from torchalg.utils.cg_kernels import cg_update, inner, two_term_direction


def test_inner_on_vectors_is_torch_dot(cg_kernel_block: tuple[torch.Tensor, ...]) -> None:
    u, v = cg_kernel_block[0][:, 0], cg_kernel_block[1][:, 0]

    assert torch.equal(inner(u, v), torch.dot(u, v))


def test_inner_on_block_is_per_column_dot(cg_kernel_block: tuple[torch.Tensor, ...]) -> None:
    u, v = cg_kernel_block[0], cg_kernel_block[1]
    per_column = torch.stack([torch.dot(u[:, j], v[:, j]) for j in range(u.shape[1])])

    torch.testing.assert_close(inner(u, v), per_column, rtol=1e-15, atol=1e-15)


def test_two_term_direction_on_block_is_per_column(
    cg_kernel_block: tuple[torch.Tensor, ...],
    cg_kernel_scalars: tuple[torch.Tensor, torch.Tensor],
) -> None:
    w, d_prev = cg_kernel_block[4], cg_kernel_block[5]
    rw, rw_prev = cg_kernel_scalars
    per_column = torch.stack(
        [two_term_direction(w[:, j], d_prev[:, j], rw[j], rw_prev[j]) for j in range(w.shape[1])],
        dim=1,
    )

    assert torch.equal(two_term_direction(w, d_prev, rw, rw_prev), per_column)


def test_two_term_direction_on_vector_is_fused_recurrence(
    cg_kernel_block: tuple[torch.Tensor, ...],
    cg_kernel_scalars: tuple[torch.Tensor, torch.Tensor],
) -> None:
    w, d_prev = cg_kernel_block[4][:, 0], cg_kernel_block[5][:, 0]
    rw, rw_prev = cg_kernel_scalars[0][0], cg_kernel_scalars[1][0]

    assert torch.equal(
        two_term_direction(w, d_prev, rw, rw_prev), torch.addcmul(w, rw / rw_prev, d_prev)
    )


def test_cg_update_on_block_is_per_column(
    cg_kernel_block: tuple[torch.Tensor, ...],
    cg_kernel_scalars: tuple[torch.Tensor, torch.Tensor],
) -> None:
    u, r, d, q, _, _ = cg_kernel_block
    rw, curvature = cg_kernel_scalars
    block = cg_update(u, r, d, q, rw, curvature)
    columns = [
        cg_update(u[:, j], r[:, j], d[:, j], q[:, j], rw[j], curvature[j])
        for j in range(u.shape[1])
    ]

    assert torch.equal(block.alpha, torch.stack([c.alpha for c in columns]))
    assert torch.equal(block.u, torch.stack([c.u for c in columns], dim=1))
    assert torch.equal(block.r, torch.stack([c.r for c in columns], dim=1))


def test_cg_update_on_vector_is_cg_step(
    cg_kernel_block: tuple[torch.Tensor, ...],
    cg_kernel_scalars: tuple[torch.Tensor, torch.Tensor],
) -> None:
    u, r, d, q = (block[:, 0] for block in cg_kernel_block[:4])
    rw, curvature = cg_kernel_scalars[0][0], cg_kernel_scalars[1][0]
    alpha = rw / curvature

    update = cg_update(u, r, d, q, rw, curvature)

    assert torch.equal(update.alpha, alpha)
    assert torch.equal(update.u, torch.addcmul(u, alpha, d))
    assert torch.equal(update.r, torch.addcmul(r, alpha, q, value=-1))
