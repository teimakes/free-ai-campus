import torch
import torch.nn.functional as F
from torch.distributed.tensor import DTensor
from torch.nn.attention import SDPBackend, sdpa_kernel

__all__ = [
    "ScaledDotProductAttentionWrapper",
]


class ScaledDotProductAttentionWrapper(torch.nn.Module):
    """Wrapper around `F.scaled_dot_product_attention` to make it CP compatible.

    This wrapper is needed because `F.scaled_dot_product_attention` is not a torch.nn.Module, and thus cannot be applied with _ContextParallel.
    We need to wrap it into a torch.nn.Module.

    Note:
        The forward function must have q, k, v as the first three arguments to be compatible with _ContextParallel.
    """

    def __init__(self) -> None:
        super().__init__()

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        *,
        scale: float | None = None,
    ) -> torch.Tensor:
        v_head_dim = v.shape[-1]
        q_head_dim = q.shape[-1]

        # TP와 CP를 함께 사용하면 q, k, v가 TP 메시의 DTensor로 들어옵니다.
        # CP 입력 훅이 링 어텐션용 CP 메시로 감쌀 수 있도록 먼저 로컬 텐서로 바꿉니다.
        # 그렇지 않으면 링 어텐션이 CP 대신 TP 프로세스 그룹에서 통신하게 됩니다.
        # F.pad에는 등록된 분할 전략이 없습니다. 로컬 변환은 V의 배치가 달라져 CP SDPA 처리기가 재분배 오류를 내는 문제도 피합니다.
        tp_spec = None
        if isinstance(q, DTensor):
            assert isinstance(k, DTensor) and isinstance(v, DTensor)
            tp_spec = (q.device_mesh, q.placements)
            q = q.to_local()
            k = k.to_local()
            v = v.to_local()

        if v_head_dim < q_head_dim:
            # Flash Attention은 Q, K, V의 헤드 차원이 같아야 하지만 MLA에서는 v_head_dim이 더 작습니다. V에 0을 채워 Flash Attention을 사용할 수 있게 합니다.
            # 이 패딩은 수학적 결과를 보존합니다.
            # softmax(QK^T/s) @ [V | 0] = [softmax(QK^T/s) @ V | 0]이므로 출력의 패딩을 잘라내면 원래 결과를 얻습니다.
            v = F.pad(v, (0, q_head_dim - v_head_dim))

        with sdpa_kernel(
            [
                SDPBackend.FLASH_ATTENTION,
                SDPBackend.EFFICIENT_ATTENTION,
                SDPBackend.CUDNN_ATTENTION,
            ],
            set_priority=True,
        ):
            out = F.scaled_dot_product_attention(q, k, v, scale=scale, is_causal=True)

        if out.shape[-1] != v_head_dim:
            out = out[..., :v_head_dim]

        # 다음 층(예를 들어 RowwiseParallel 출력 투영 wo)이 올바른 분할을 받도록 TP 메시의 DTensor로 다시 감쌉니다.
        if tp_spec is not None:
            out = DTensor.from_local(out, tp_spec[0], tp_spec[1], run_check=False)

        return out
