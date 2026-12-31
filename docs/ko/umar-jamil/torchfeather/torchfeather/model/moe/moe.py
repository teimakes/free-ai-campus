from dataclasses import dataclass
from typing import Literal

import torch
import torch.nn.functional as F
from torch import nn
from torch.distributed.tensor import DTensor


@dataclass
class MoEArgs:
    num_experts: int = 8
    num_shared_experts: int = 1

    # 라우터
    score_func: Literal["softmax", "sigmoid"] = "sigmoid"
    route_norm: bool = False
    route_scale: float = 1.0
    score_before_experts: bool = True

    # 토큰이 전문가를 선택하는 방식
    top_k: int = 1
    load_balance_coeff: float | None = 1e-3


class FeedForward(nn.Module):
    def __init__(
        self,
        dim: int,
        hidden_dim: int,
    ):
        super().__init__()
        self.w1 = nn.Linear(dim, hidden_dim, bias=False)
        self.w2 = nn.Linear(hidden_dim, dim, bias=False)
        self.w3 = nn.Linear(dim, hidden_dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Llama 계열의 SwiGLU 활성화 함수
        return self.w2(F.silu(self.w1(x)) * self.w3(x))

    def init_weights(
        self,
        init_std: float,
        buffer_device: torch.device | None = None,
    ):
        nn.init.trunc_normal_(self.w1.weight, mean=0.0, std=0.02)
        for linear in (self.w2, self.w3):
            nn.init.trunc_normal_(linear.weight, mean=0.0, std=init_std)


def _run_experts_grouped_mm(
    w1: torch.Tensor,  # [num_experts, hidden_dim, dim]
    w2: torch.Tensor,  # [num_experts, dim, hidden_dim]
    w3: torch.Tensor,  # [num_experts, hidden_dim, dim]
    routed_input: torch.Tensor,  # [batch_size * seq_len * top_k, dim]
    num_tokens_per_expert: torch.Tensor,
) -> torch.Tensor:
    # num_tokens_per_expert = tensor([
    #     2., 3., 3., 2., 3., 3., 3., 4., 3., 2., 2., 2.
    # ])
    # 오프셋 [2, 5, 8, 10, 13, 16, 19, 23, 26, 28, 30, 32]
    offsets = torch.cumsum(num_tokens_per_expert, dim=0, dtype=torch.int32)

    # routed_input은 이미 정렬되어 있습니다. 첫 두 행은 전문가 0에 배정된 행입니다.
    # TP만 사용할 때는 torch.gather(x, ..., token_indices_experts_sorted)로 routed_input을 얻습니다.
    # EP와 TP를 같이 사용할 때는 ExpertParallel이 all-to-all로 다른 랭크의 토큰을 모아 routed_input을 만듭니다.

    # h의 모양 [batch_size * seq_len * top_k, hidden_dim]
    h = F.silu(
        torch._grouped_mm(
            routed_input.bfloat16(), w1.bfloat16().transpose(-2, -1), offs=offsets
        )
    )

    # h의 모양 [batch_size * seq_len * top_k, hidden_dim]
    h = h * torch._grouped_mm(
        routed_input.bfloat16(), w3.bfloat16().transpose(-2, -1), offs=offsets
    )

    # out의 모양 [batch_size * seq_len * top_k, dim]
    out = torch._grouped_mm(h, w2.bfloat16().transpose(-2, -1), offs=offsets).type_as(
        routed_input
    )

    return out


class GroupedExperts(nn.Module):
    def __init__(
        self,
        dim: int,
        hidden_dim: int,
        num_experts: int,
    ):
        super().__init__()
        self.num_experts = num_experts
        self.w1 = nn.Parameter(torch.empty(num_experts, hidden_dim, dim))
        self.w2 = nn.Parameter(torch.empty(num_experts, dim, hidden_dim))
        self.w3 = nn.Parameter(torch.empty(num_experts, hidden_dim, dim))

    def forward(
        self,
        routed_input: torch.Tensor,
        num_tokens_per_expert: torch.Tensor,
    ) -> torch.Tensor:
        if isinstance(self.w1, DTensor):
            assert isinstance(self.w2, DTensor) and isinstance(self.w3, DTensor)
            # 그룹 행렬곱은 랭크별 로컬 텐서에서 실행하므로 커널을 부르기 전에 각 매개변수의 로컬 분할을 꺼냅니다.
            w1 = self.w1.to_local()
            w2 = self.w2.to_local()
            w3 = self.w3.to_local()
        else:
            w1 = self.w1
            w2 = self.w2
            w3 = self.w3

        return _run_experts_grouped_mm(w1, w2, w3, routed_input, num_tokens_per_expert)

    def init_weights(
        self,
        init_std: float,
        buffer_device: torch.device | None = None,
    ):
        nn.init.trunc_normal_(self.w1, mean=0.0, std=0.02)
        nn.init.trunc_normal_(self.w2, mean=0.0, std=init_std)
        nn.init.trunc_normal_(self.w3, mean=0.0, std=init_std)


class TokenChoiceTopKRouter(nn.Module):
    def __init__(
        self,
        dim: int,
        num_experts: int,
        top_k: int,
        score_func: Literal["softmax", "sigmoid"],
        route_norm: bool,
        route_scale: float,
    ):
        super().__init__()
        self.gate = nn.Linear(dim, num_experts, bias=False)
        self.num_experts = num_experts
        self.top_k = top_k
        self.score_func = score_func
        self.route_norm = route_norm
        self.route_scale = route_scale

    def forward(
        self, x: torch.Tensor, expert_bias: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # x: (batch_size * seq_len, dim)
        # scores: (batch_size * seq_len, num_experts)
        with torch.autocast(device_type=x.device.type, dtype=torch.float32):
            scores = self.gate(x)

        if self.score_func == "sigmoid":
            scores = torch.sigmoid(scores)
        elif self.score_func == "softmax":
            scores = F.softmax(scores, dim=1)
        else:
            raise NotImplementedError(f"Unknown score function {self.score_func}")

        if expert_bias is not None:
            # expert_bias는 라우팅에만 사용합니다.
            # selected_experts_indices: (batch_size * seq_len, top_k)
            _, selected_experts_indices = torch.topk(
                scores + expert_bias, k=self.top_k, dim=1, sorted=False
            )
            # 게이트 값 top_scores는 원래 점수에서 가져옵니다.
            # top_scores: (batch_size * seq_len, top_k)
            top_scores = scores.gather(dim=1, index=selected_experts_indices)
        else:
            # top_scores: (batch_size * seq_len, top_k)
            top_scores, selected_experts_indices = torch.topk(
                scores, k=self.top_k, dim=1, sorted=False
            )

        if self.route_norm:
            # 분모: (batch_size * seq_len, 1)
            denominator = top_scores.sum(dim=-1, keepdim=True) + 1e-20
            # top_scores: (batch_size * seq_len, top_k)
            top_scores = top_scores / denominator
        top_scores = top_scores * self.route_scale

        # num_tokens_per_expert: (num_experts,)
        num_tokens_per_expert = torch.histc(
            selected_experts_indices.view(-1),
            bins=self.num_experts,
            min=0,
            max=self.num_experts,
        )

        return top_scores, selected_experts_indices, num_tokens_per_expert

    def init_weights(
        self,
        init_std: float,
        buffer_device: torch.device | None = None,
    ):
        nn.init.trunc_normal_(self.gate.weight, mean=0.0, std=init_std)


class TokenReorderer(nn.Module):
    def __init__(self, num_experts: int, top_k: int):
        super().__init__()
        self.num_experts = num_experts
        self.top_k = top_k

    def forward(
        self,
        # 두 텐서의 모양은 보통 (batch_size * seq_len, top_k)입니다. ETP 없이 EP가 TP 축을 함께 쓰면 (batch_size * seq_len // tp_degree, top_k)입니다.
        # 이 분할은 ReordererSequenceParallel이 수행합니다.
        top_scores: torch.Tensor,
        selected_experts_indices: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # 16토큰 TP 입력에서 한 랭크가 8토큰을 받은 예입니다. 전문가 12개, top_k=4로 설정합니다.
        # selected_experts_indices = tensor([
        #     [0, 1, 4, 7],
        #     [1, 2, 5, 8],
        #     [2, 3, 6, 9],
        #     [3, 4, 7, 10],
        #     [4, 5, 8, 11],
        #     [5, 6, 9, 0],
        #     [6, 7, 10, 1],
        #     [7, 8, 11, 2],
        # ])
        # 펼친 값: [0, 1, 4, 7, 1, 2, 5, 8, 2, 3, 6, 9, 3, 4, 7, 10, 4, 5, 8, 11, 5, 6, 9, 0, 6, 7, 10, 1, 7, 8, 11, 2]

        # num_tokens_per_expert의 모양 (num_experts,)
        # TokenReorderer가 ReordererSequenceParallel로 감싸져 토큰의 일부만 처리할 수 있으므로 여기서 다시 계산합니다.
        # num_tokens_per_expert = tensor([
        #     2., 3., 3., 2., 3., 3., 3., 4., 3., 2., 2., 2.
        # ])
        num_tokens_per_expert = torch.histc(
            selected_experts_indices.view(-1),
            bins=self.num_experts,
            min=0,
            max=self.num_experts,
        )

        # token_indices_experts_sorted의 모양 (batch_size * seq_len * top_k,)
        # # token_indices_experts_sorted = tensor([
        #      0, 23,              # 전문가 0
        #      1,  4, 27,          # 전문가 1
        #      5,  8, 31,          # 전문가 2
        #      9, 12,              # 전문가 3
        #      2, 13, 16,          # 전문가 4
        #      6, 17, 20,          # 전문가 5
        #     10, 21, 24,          # 전문가 6
        #      3, 14, 25, 28,      # 전문가 7
        #      7, 18, 29,          # 전문가 8
        #     11, 22,              # 전문가 9
        #     15, 26,              # 전문가 10
        #     19, 30,              # 전문가 11
        # ])
        token_indices_experts_sorted = torch.argsort(
            selected_experts_indices.view(-1), stable=True
        )

        # top_scores: (batch_size * seq_len, top_k)
        # top_scores_experts_sorted: (batch_size * seq_len * top_k,)
        top_scores_experts_sorted = top_scores.view(-1)[token_indices_experts_sorted]

        # top_k=4로 나누면 펼친 위치가 토큰 인덱스로 바뀝니다.
        # token_indices_experts_sorted = tensor([
        #     0, 5,             # 전문가 0
        #     0, 1, 6,          # 전문가 1
        #     1, 2, 7,          # 전문가 2
        #     2, 3,             # 전문가 3
        #     0, 3, 4,          # 전문가 4
        #     1, 4, 5,          # 전문가 5
        #     2, 5, 6,          # 전문가 6
        #     0, 3, 6, 7,       # 전문가 7
        #     1, 4, 7,          # 전문가 8
        #     2, 5,             # 전문가 9
        #     3, 6,             # 전문가 10
        #     4, 7,             # 전문가 11
        # ])
        # 위에서 펼친 입력 배열의 0번과 5번 토큰에 전문가 0이 선택되었습니다.
        token_indices_experts_sorted = token_indices_experts_sorted // self.top_k

        return (
            top_scores_experts_sorted,
            token_indices_experts_sorted,
            num_tokens_per_expert,
        )

    def init_weights(
        self,
        init_std: float,
        buffer_device: torch.device | None = None,
    ):
        pass


class MoE(nn.Module):
    def __init__(self, moe_args: MoEArgs, dim: int, hidden_dim: int):
        super().__init__()

        num_experts = moe_args.num_experts
        self.experts = GroupedExperts(
            dim=dim,
            hidden_dim=hidden_dim,
            num_experts=num_experts,
        )
        self.router = TokenChoiceTopKRouter(
            dim=dim,
            num_experts=num_experts,
            top_k=moe_args.top_k,
            score_func=moe_args.score_func,
            route_norm=moe_args.route_norm,
            route_scale=moe_args.route_scale,
        )
        self.reorderer = TokenReorderer(num_experts=num_experts, top_k=moe_args.top_k)
        self.shared_experts = (
            FeedForward(dim=dim, hidden_dim=hidden_dim * moe_args.num_shared_experts)
            if moe_args.num_shared_experts > 0
            else None
        )
        self.score_before_experts = moe_args.score_before_experts

        # 보조 손실 없이 부하를 분산하기 위한 필드를 정의합니다. https://arxiv.org/abs/2408.15664
        # tokens_per_expert는 모델 순전파 중에 누적합니다.
        # 기울기 누적과 함께 사용할 수 있도록 모델 밖의 옵티마이저 단계 직전 훅에서 expert_bias를 갱신합니다.
        self.load_balance_coeff = moe_args.load_balance_coeff
        if self.load_balance_coeff is not None:
            assert self.load_balance_coeff > 0.0
            self.register_buffer(
                "expert_bias",
                torch.zeros(num_experts, dtype=torch.float32),
                persistent=True,
            )
        else:
            self.expert_bias = None
        # tokens_per_expert로 전문가 사용량을 관찰하고 부하를 분산하기 위한 편향을 갱신합니다.
        self.register_buffer(
            "tokens_per_expert",
            torch.zeros(num_experts, dtype=torch.float32),
            persistent=False,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if isinstance(x, DTensor):
            raise TypeError("A plain tensor is expected")

        batch_size, seq_len, dim = x.shape
        # (batch_size, seq_len, dim) -> (batch_size * seq_len, dim)
        x = x.view(-1, dim)

        (
            top_scores,  # (batch_size * seq_len, top_k,)
            selected_experts_indices,  # (batch_size * seq_len, top_k,)
            num_tokens_per_expert,  # (num_experts,)
        ) = self.router(x, self.expert_bias)

        # 활성값 체크포인팅을 사용하면 순전파와 역전파의 재계산에서 tokens_per_expert가 두 번 집계됩니다.
        # torch.sign() 연산을 쓰므로 이 중복 집계가 전문가 편향의 갱신 방향을 바꾸지는 않습니다.
        # 옵티마이저에서 이 개수를 절반으로 보정합니다.
        # torch.zeros로 만든 self.tokens_per_expert의 requires_grad는 기본값이 False라서 여기서 no_grad는 필수가 아닙니다.
        # 의도를 명확히 하고 PyTorch API 변경에도 대응하기 위해 유지합니다.
        with torch.no_grad():
            self.tokens_per_expert.add_(num_tokens_per_expert)

        # num_tokens_per_expert를 다시 구하는 이유는 다음과 같습니다.
        # 라우터의 첫 계산은 모든 TP 랭크에서 같은 self.tokens_per_expert를 갱신하는 데 사용합니다.
        # 재정렬기의 두 번째 계산은 실제 라우팅과 전문가 연산에 사용합니다. expert_tensor_parallel_degree==1이면 TP 랭크에 분할됩니다.
        # 두 텐서 병렬도가 같으면 ReordererSequenceParallel을 적용하지 않아 두 계산 결과도 같습니다.
        (
            top_scores_experts_sorted,  # 모양은 (batch_size * seq_len * top_k,)이며 ReordererSequenceParallel 적용 시 (batch_size * seq_len // tp_degree * top_k,)입니다.
            token_indices_experts_sorted,  # 모양은 (batch_size * seq_len * top_k,)이며 ReordererSequenceParallel 적용 시 (batch_size * seq_len // tp_degree * top_k,)입니다.
            num_tokens_per_expert,  # (num_experts,)
        ) = self.reorderer(top_scores, selected_experts_indices)

        # 모양 (batch_size * seq_len * top_k, dim)
        token_indices_experts_sorted = token_indices_experts_sorted.reshape(
            -1, 1
        ).expand(-1, dim)

        # 모양 (batch_size * seq_len * top_k, dim)
        routed_input = torch.gather(x, dim=0, index=token_indices_experts_sorted)

        if self.score_before_experts:
            routed_input = (
                routed_input.to(torch.float32)
                * top_scores_experts_sorted.reshape(-1, 1)
            ).to(x.dtype)

        # 모양 (batch_size * seq_len * top_k, dim)
        routed_output = self.experts(routed_input, num_tokens_per_expert)

        # 공유 전문가의 계산과 라우팅된 토큰을 합치는 통신이 겹치도록 점수를 곱하기 전에 공유 전문가를 실행합니다.
        if self.shared_experts is not None:
            out = self.shared_experts(x)
        else:
            out = torch.zeros_like(x)

        if not self.score_before_experts:
            routed_output = (
                routed_output.to(torch.float32)
                * top_scores_experts_sorted.reshape(-1, 1)
            ).to(x.dtype)

        # 라우팅된 전문가의 출력에 공유 전문가의 출력이 있으면 더합니다.
        out = out.scatter_add(
            dim=0, index=token_indices_experts_sorted, src=routed_output
        )
        out = out.reshape(batch_size, seq_len, dim)
        return out

    def init_weights(
        self,
        init_std: float,
        buffer_device: torch.device | None = None,
    ):
        if buffer_device is None:
            raise ValueError(
                "buffer_device must be provided for MoE weight initialization"
            )
        self.experts.init_weights(init_std)
        self.router.init_weights(init_std)
        if self.shared_experts is not None:
            self.shared_experts.init_weights(init_std)

        with torch.device(buffer_device):
            self.tokens_per_expert = torch.zeros(
                self.experts.num_experts, dtype=torch.float32
            )
            if self.load_balance_coeff is not None:
                self.expert_bias = torch.zeros(
                    self.experts.num_experts, dtype=torch.float32
                )
