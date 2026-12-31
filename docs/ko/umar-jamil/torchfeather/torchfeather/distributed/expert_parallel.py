from __future__ import annotations

from typing import Any, cast

import torch
from torch import nn
from torch.distributed._functional_collectives import (
    all_to_all_single,
    all_to_all_single_autograd,
)
from torch.distributed.device_mesh import DeviceMesh
from torch.distributed.tensor import (
    DTensor,
    Partial,
    Replicate,
    Shard,
    distribute_module,
    distribute_tensor,
)
from torch.distributed.tensor.parallel import (
    ColwiseParallel,
    ParallelStyle,
    PrepareModuleInputOutput,
    RowwiseParallel,
    parallelize_module,
)

from torchfeather.distributed import NoParallel
from torchfeather.model.moe.utils import _permute, _unpermute


class TensorParallel(ParallelStyle):
    def _prepare_input_fn(self, _mod, inputs, device_mesh):
        routed_input, num_tokens_per_expert = inputs
        # 이 왕복 변환은 순전파 값을 바꾸지 않습니다. 전문가 계산이 로컬 텐서를 사용하므로
        # 각 TP 랭크가 입력 기울기의 일부만 구한다는 점을 DTensor가 추론할 수 없습니다.
        # Partial로 표시해 역전파에서 TP 랭크의 값을 합산하고 Replicate 배치로 만듭니다.
        routed_input = DTensor.from_local(
            routed_input, device_mesh, (Replicate(),)
        ).to_local(grad_placements=(Partial(),))

        return routed_input, num_tokens_per_expert

    def _partition_fn(self, _name, module, device_mesh):
        # DTensor를 GroupedExperts.forward에서 사용할 때는 로컬 텐서로 바꿉니다.

        # w1의 모양 (experts, out_dim, in_dim)
        module.register_parameter(
            "w1", nn.Parameter(distribute_tensor(module.w1, device_mesh, [Shard(1)]))
        )  # 열 방향 분할

        # w2의 모양 (experts, in_dim, out_dim)
        module.register_parameter(
            "w2",
            nn.Parameter(distribute_tensor(module.w2, device_mesh, [Shard(2)])),
        )  # 행 방향 분할

        # w3의 모양 (experts, out_dim, in_dim)
        module.register_parameter(
            "w3",
            nn.Parameter(distribute_tensor(module.w3, device_mesh, [Shard(1)])),
        )  # 열 방향 분할

    def _apply(self, module: nn.Module, device_mesh: DeviceMesh) -> nn.Module:
        input_fn: Any = self._prepare_input_fn
        return distribute_module(
            module,
            device_mesh,
            self._partition_fn,
            input_fn,
        )


class ExpertParallel(ParallelStyle):
    def __init__(self):
        super().__init__()
        self.input_splits = None
        self.output_splits = None
        self.input_shape = None
        self.permuted_indices = None

    def _token_dispatch(self, mod, inputs, device_mesh):
        routed_input, num_tokens_per_expert = inputs

        # 예시는 DP-shard=4, TP=2, EP=4, ETP 끔, top_k=4, 데이터 병렬 좌표당 토큰 16개, 전문가 12개입니다.
        # world_size = DP-shard × TP = 4 × 2 = 8입니다. 밀집층 TP 그룹은 [0,1], [2,3], [4,5], [6,7]입니다.
        # EFSDP = DP-shard × TP / EP = 2입니다. 희소층 EP 그룹은 [0,1,2,3], [4,5,6,7]이며 EP 랭크 하나가 전문가 셋을 보유합니다.
        #
        # EP 그룹 [0,1,2,3]에서 TP 그룹 [0,1]은 16개 토큰의 입력 A를, [2,3]은 16개 토큰의 별도 입력 B를 처리합니다.
        # ReordererSequenceParallel은 랭크 0, 1, 2, 3에 각각 A0–A7, A8–A15, B0–B7, B8–B15를 배정합니다.
        # 따라서 각 routed_input에는 두 입력 전체 대신 (16 // 2 × 4, dim) = (32, dim) 크기의 로컬 텐서가 들어 있습니다.
        # 아래 토큰 표기는 정수 인덱스가 아니라 모양 (dim,)의 은닉 상태 행 하나를 의미합니다.
        #
        # 전체 전문가별로 묶은 랭크 0의 routed_input
        #     E0: A0,A5       E1: A0,A1,A6       E2: A1,A2,A7
        #     E3: A2,A3       E4: A0,A3,A4       E5: A1,A4,A5
        #     E6: A2,A5,A6    E7: A0,A3,A6,A7    E8: A1,A4,A7
        #     E9: A2,A5      E10: A3,A6          E11: A4,A7
        # 랭크 0 num_tokens_per_expert: [2, 3, 3, 2, 3, 3, 3, 4, 3, 2, 2, 2]
        #
        # 전체 전문가별로 묶은 랭크 1의 routed_input
        #     E0: A11,A14     E1: A12,A15        E2: A8,A13
        #     E3: A8,A9,A14   E4: A9,A10,A15     E5: A10,A11
        #     E6: A8,A11,A12  E7: A9,A12,A13     E8: A10,A13,A14
        #     E9: A8,A11,A14,A15    E10: A9,A12,A15    E11: A10,A13
        # 랭크 1 num_tokens_per_expert: [2, 2, 2, 3, 3, 2, 3, 3, 3, 4, 3, 2]
        #
        # 전체 전문가별로 묶은 랭크 2의 routed_input
        #     E0: B1,B4,B7    E1: B2,B5          E2: B3,B6
        #     E3: B4,B7       E4: B0,B5          E5: B0,B1,B6
        #     E6: B1,B2,B7    E7: B2,B3          E8: B0,B3,B4
        #     E9: B1,B4,B5   E10: B2,B5,B6       E11: B0,B3,B6,B7
        # 랭크 2 num_tokens_per_expert: [3, 2, 2, 2, 2, 3, 3, 2, 3, 3, 3, 4]
        #
        # 전체 전문가별로 묶은 랭크 3의 routed_input
        #     E0: B10,B13,B14     E1: B8,B11,B14,B15    E2: B9,B12,B15
        #     E3: B10,B13         E4: B11,B14            E5: B12,B15
        #     E6: B8,B13          E7: B8,B9,B14          E8: B9,B10,B15
        #     E9: B10,B11        E10: B8,B11,B12        E11: B9,B12,B13
        # 랭크 3 num_tokens_per_expert: [3, 4, 3, 2, 2, 2, 2, 3, 3, 2, 3, 3]
        #
        # 각 로컬 히스토그램의 합은 32입니다. EP 그룹 [4,5,6,7]도 자신의 두 TP 입력에 대해 같은 계산을 독립적으로 수행합니다.
        ep_degree = device_mesh.shape[0]
        # num_tokens_per_expert.shape = (num_experts,) = (12,)
        num_local_experts = num_tokens_per_expert.shape[0] // ep_degree

        # all-to-all의 송신·수신 분할 크기를 생성합니다.
        with torch.no_grad():
            # 반환된 AsyncCollectiveTensor의 연산 완료를 기다려야 합니다.

            # 균등 분할 all-to-all은 각 송신 랭크에서 전문가 소유자별 집계 세 개를 해당 EP 랭크로 보냅니다.
            # 결과는 송신 랭크 우선 순서이며 모양은 (ep_degree × num_local_experts,) = (12,)입니다.
            #
            # 랭크 0 num_tokens_per_expert_group:
            #     [2,3,3 | 2,2,2 | 3,2,2 | 3,4,3]  # 송신 랭크 0~3에서 온 전문가 E0~E2의 개수
            # 랭크 1 num_tokens_per_expert_group:
            #     [2,3,3 | 3,3,2 | 2,2,3 | 2,2,2]  # 송신 랭크 0~3에서 온 전문가 E3~E5의 개수
            # 랭크 2 num_tokens_per_expert_group:
            #     [3,4,3 | 3,3,3 | 3,2,3 | 2,3,3]  # 송신 랭크 0~3에서 온 전문가 E6~E8의 개수
            # 랭크 3 num_tokens_per_expert_group:
            #     [2,2,2 | 4,3,2 | 3,3,4 | 2,3,3]  # 송신 랭크 0~3에서 온 전문가 E9~E11의 개수
            num_tokens_per_expert_group = all_to_all_single(
                num_tokens_per_expert,
                None,
                None,
                group=device_mesh.get_group(),
            )
            # 다음 Triton 커널은 AsyncCollectiveTensor의 비동기 결과를 직접 처리할 수 없으므로 여기서 명시적으로 기다립니다.
            num_tokens_per_expert_group = torch.ops._c10d_functional.wait_tensor(
                num_tokens_per_expert_group  # ty:ignore[invalid-argument-type]
            )

            # input_splits의 모양은 (ep_degree,)입니다. d번째 원소는
            # 목적지 EP 랭크 d로 보낼 로컬 routed_input의 행 수입니다.
            # 랭크 0: [2, 3, 3, 2, 3, 3, 3, 4, 3, 2, 2, 2] → view[ep_degree,-1] → [2, 3, 3 | 2, 3, 3 | 3, 4, 3 | 2, 2, 2] → sum[dim=1] → [8, 8, 10, 6]
            # 랭크 0은 1번째 전문가 그룹을 가진 랭크로 토큰 8개를 보냅니다.
            # 랭크 0은 2번째 전문가 그룹을 가진 랭크로 토큰 8개를 보냅니다.
            # 랭크 0은 3번째 전문가 그룹을 가진 랭크로 토큰 10개를 보냅니다.
            # 랭크 0은 4번째 전문가 그룹을 가진 랭크로 토큰 6개를 보냅니다.
            # 8 + 8 + 10 + 6 = (local_batch_size / tp_degree) × top_k = (16 / 2) × 4 = 32입니다.
            # 랭크 1: [6, 8, 9, 9] → 합계 = 32
            # 랭크 2: [7, 7, 8, 10] → 합계 = 32
            # 랭크 3: [10, 6, 8, 8] → 합계 = 32
            input_splits = (
                num_tokens_per_expert.view(ep_degree, -1)
                .sum(dim=1)
                .to(torch.device("cpu"), non_blocking=True)
            )
            # 이 연산은 장치와 호스트 간 동기화를 일으킬 수 있습니다.
            # output_splits의 모양도 (ep_degree,)입니다. s번째 값은 송신 EP 랭크 s에서 받을 행 수입니다.
            # 랭크 0: [2, 3, 3, 2, 2, 2, 3, 2, 2, 3, 4, 3] → view[ep_degree,-1] → [2,3,3 | 2,2,2 | 3,2,2 | 3,4,3] → sum[dim=1] → [8, 6, 7, 10]
            # 첫 전문가 그룹을 보유한 랭크 0은 랭크 0에서 토큰 8개를 받습니다.
            # 첫 전문가 그룹을 보유한 랭크 0은 랭크 1에서 토큰 6개를 받습니다.
            # 첫 전문가 그룹을 보유한 랭크 0은 랭크 2에서 토큰 7개를 받습니다.
            # 첫 전문가 그룹을 보유한 랭크 0은 랭크 3에서 토큰 10개를 받습니다.
            # 8 + 6 + 7 + 10 = 31이므로 랭크 0은 EP 그룹 전체에서 토큰 31개를 받습니다.
            # 랭크 1: [8, 8, 7, 6] → 합계 = 29
            # 랭크 2: [10, 9, 8, 8] → 합계 = 35
            # 랭크 3: [6, 9, 10, 8] → 합계 = 33
            # 랭크별 수신 토큰 수가 다를 수 있으므로 전문가 간 부하를 고르게 배분하는 것이 중요합니다.
            output_splits = (
                num_tokens_per_expert_group.view(ep_degree, -1)
                .sum(dim=1)
                .to(torch.device("cpu"), non_blocking=False)
            )
            self.input_splits = input_splits.tolist()
            self.output_splits = output_splits.tolist()

        # all-to-all 통신을 수행합니다.
        routed_input = all_to_all_single_autograd(
            routed_input,  # (batch_size * seq_len // tp_degree * top_k, dim)
            self.output_splits,  # (ep_degree,) ← 각 랭크가 다른 랭크에서 받을 행 수
            self.input_splits,  # (ep_degree,) ← 각 랭크가 다른 랭크로 보낼 행 수
            device_mesh.get_group(),
        )

        # 예시에서 랭크 0~3은 각각 31, 29, 35, 33행을 받으며 routed_input의 모양은
        # (31, dim), (29, dim), (35, dim), (33, dim)입니다. num_tokens_per_expert_group과 같이 행은 송신 랭크 순서입니다.

        # 고정 용량으로 패딩하지 않으므로 all-to-all이 두 번 필요합니다. 먼저 수신 개수를 구하고, 다음으로 실제 데이터를 교환합니다.

        # 통신이 끝나면 라우팅된 입력은 해당 전문가가 있는 EP 랭크에 도착합니다.
        # 이때 num_tokens_per_expert_group의 배치는 다음 목표 형식과 다릅니다.
        # [로컬 전문가 0의 토큰 수, 로컬 전문가 1의 토큰 수, ...]
        # 현재 형식은 다음과 같습니다.
        # [송신 EP 랭크 0에서 온 로컬 전문가별 토큰 수, 송신 EP 랭크 1에서 온 로컬 전문가별 토큰 수, ...]
        # 아래 _permute가 전문가별로 다시 정렬하고 각 전문가의 로컬 토큰 수가 TOKEN_GROUP_ALIGN_SIZE_M의 배수가 되도록 패딩합니다.
        # GroupedExperts의 for 반복문 구현에는 패딩이 필요 없으므로 이를 감싸면 불필요한 패딩이 생깁니다.
        # 패딩을 추가하기 전 예시의 로컬 전문가별 토큰 수는 다음과 같습니다.
        # 랭크 0 num_tokens_per_expert_group = [2,3,3 | 2,2,2 | 3,2,2 | 3,4,3]
        # 다음 행들을 합산합니다. [2, 3, 3] +
        #                   [ 2,  2,  2] +
        #                   [ 3,  2,  2] +
        #                   [ 3,  4,  3] =
        #                   [10, 11, 10] ← 전문가 0, 1, 2에 각각 넣을 토큰 수

        # 랭크 0 [10, 11, 10], 랭크 1 [9, 10, 10], 랭크 2 [11, 12, 12], 랭크 3 [11, 11, 11]

        (
            self.input_shape,
            routed_input,
            self.permuted_indices,
            num_tokens_per_expert_group,
        ) = _permute(
            routed_input,  # 랭크 0은 총 31개 토큰을 받았으므로 모양은 (31, dim)입니다.
            num_tokens_per_expert_group,
            ep_degree,
            num_local_experts,
        )

        return routed_input, num_tokens_per_expert_group

    @staticmethod
    def _partition_fn(_name, mod, device_mesh):
        # 전문가 축을 분할합니다.
        for name, param in mod.named_parameters(recurse=False):
            dist_param = nn.Parameter(distribute_tensor(param, device_mesh, [Shard(0)]))
            mod.register_parameter(name, dist_param)

    # 출력에 all-to-all 결합을 적용합니다.
    def _token_combine(self, _mod, routed_output, device_mesh):
        routed_output = _unpermute(
            routed_output, self.input_shape, self.permuted_indices
        )

        routed_output = all_to_all_single_autograd(
            routed_output,
            self.input_splits,
            self.output_splits,
            device_mesh.get_group(),
        )
        return routed_output

    def _apply(self, module: nn.Module, device_mesh: DeviceMesh) -> nn.Module:
        input_fn: Any = self._token_dispatch
        output_fn: Any = self._token_combine
        return distribute_module(
            module,
            device_mesh,
            partition_fn=ExpertParallel._partition_fn,
            input_fn=input_fn,
            output_fn=output_fn,
        )


class ExpertTensorParallel(ExpertParallel):

    def __init__(self, ep_etp_mesh: DeviceMesh):
        super().__init__()
        assert ep_etp_mesh.mesh_dim_names == ("ep", "etp"), (
            ep_etp_mesh.mesh_dim_names,
        )
        self.ep_etp_mesh = ep_etp_mesh
        self.ep_mesh = ep_etp_mesh["ep"]
        self.etp_mesh = ep_etp_mesh["etp"]

    def _token_dispatch(self, mod, inputs, device_mesh):
        routed_input, num_tokens_per_expert = inputs
        # TensorParallel에서와 같은 이유로 값을 바꾸지 않고 텐서를 Partial로 표시합니다.
        routed_input = DTensor.from_local(
            routed_input, self.etp_mesh, (Replicate(),)
        ).to_local(grad_placements=(Partial(),))
        return super()._token_dispatch(
            mod, (routed_input, num_tokens_per_expert), self.ep_mesh
        )

    @staticmethod
    def _partition_fn(_name, mod, device_mesh):
        for name, param in mod.named_parameters(recurse=False):
            # 열 방향 TP는 w1과 w3의 out_dim(1번 축)을 분할합니다.
            # 행 방향 TP는 w2의 출력 쪽 텐서에서 2번 축을 분할합니다.
            _tp_shard_dims = {"w1": 1, "w2": 2, "w3": 1}
            shard_dim = _tp_shard_dims.get(name)
            placements = (
                (Shard(0), Shard(shard_dim))
                if shard_dim is not None
                else (Shard(0), Replicate())
            )
            mod.register_parameter(
                name,
                nn.Parameter(
                    distribute_tensor(
                        param,
                        device_mesh,
                        placements,
                    )
                ),
            )

    def _token_combine(self, _mod, routed_output, device_mesh):
        return super()._token_combine(
            _mod,
            routed_output,
            self.ep_mesh,
        )

    def _apply(self, module: nn.Module, device_mesh: DeviceMesh) -> nn.Module:
        assert device_mesh.mesh_dim_names == ("ep",), (device_mesh.mesh_dim_names,)
        input_fn: Any = self._token_dispatch
        output_fn: Any = self._token_combine
        return distribute_module(
            module,
            self.ep_etp_mesh,
            partition_fn=ExpertTensorParallel._partition_fn,
            input_fn=input_fn,
            output_fn=output_fn,
        )


class ReordererSequenceParallel(ParallelStyle):
    def __init__(self):
        super().__init__()

    def _prepare_input_fn(self, _mod, inputs, device_mesh):
        # 모양 (batch_size*seq_len, top_k)
        top_scores, selected_experts_indices = inputs
        num_tokens, _ = top_scores.shape

        def _split_along_first_dim(x: torch.Tensor) -> torch.Tensor:
            assert x.is_contiguous()
            if num_tokens % device_mesh.size() != 0:
                raise ValueError(
                    "Uneven split of tokens of is not supported yet. Requires TP degree dividing batch size * seq len."
                )
            local_num_tokens = num_tokens // device_mesh.size()
            local_rank = device_mesh.get_local_rank()
            offset = local_rank * local_num_tokens
            output = x[offset : offset + local_num_tokens]

            return output

        top_scores = _split_along_first_dim(top_scores)
        selected_experts_indices = _split_along_first_dim(selected_experts_indices)

        # 모양 (batch_size * seq_len // tp_degree, top_k)
        return top_scores, selected_experts_indices

    def _prepare_output_fn(self, mod, outputs, device_mesh):
        # 모양 (batch_size * seq_len * top_k // tp_degree)
        top_scores, token_indices_experts_sorted, num_tokens_per_expert = outputs

        assert hasattr(mod, "top_k")
        # 위에서 정의한 top_scores의 모양에 따라 이 값이 tokens_per_rank가 됩니다.
        tokens_per_rank = top_scores.shape[0] // mod.top_k

        local_rank = device_mesh.get_local_rank()
        # 로컬 인덱스를 전체 인덱스로 변환합니다.
        # 위 _prepare_input_fn으로 입력을 나눈 후 TokenReorderer의 출력을 확인하면 각 랭크의 token_indices_experts_sorted가 그 랭크에 배정된 토큰의 로컬 인덱스임을 알 수 있습니다.
        token_indices_experts_sorted += tokens_per_rank * local_rank

        return top_scores, token_indices_experts_sorted, num_tokens_per_expert

    def _apply(self, module: nn.Module, device_mesh: DeviceMesh) -> nn.Module:
        # device_mesh는 TP 메시입니다.
        input_fn: Any = self._prepare_input_fn
        output_fn: Any = self._prepare_output_fn
        return distribute_module(
            module,
            device_mesh,
            partition_fn=None,
            input_fn=input_fn,
            output_fn=output_fn,
        )


def apply_moe_ep_tp(
    model: nn.Module,
    tp_mesh: DeviceMesh | None,
    ep_mesh: DeviceMesh | None,
    etp_enabled: bool,
    ep_etp_mesh: DeviceMesh | None = None,
):
    assert ep_mesh is not None or tp_mesh is not None
    if ep_mesh is not None and etp_enabled:
        assert ep_etp_mesh is not None

    layers = cast(nn.ModuleDict, model.layers)

    for transformer_block in layers.values():
        if not transformer_block.moe_enabled:
            continue

        if tp_mesh is not None:
            moe = cast(Any, transformer_block).moe

            # score_before_experts=False일 때 라우터의 기울기는 전문가 출력에 의존합니다. 이 출력은 TP 랭크마다 다른 부분합입니다.
            # 보정하지 않으면 TP 랭크 간 게이트 가중치가 달라져 TP 구성의 손실이 악화됩니다.
            # 로컬 게이트 출력의 기울기를 Partial로 표시하면 DTensor가 복제 텐서와 배치를 맞출 때 각 랭크의 기여분을 합산합니다.
            #   sum_k(grad * partial_k) = grad * full_output
            gate_grad_placements: tuple[Partial] | None = (
                (Partial(),) if not moe.score_before_experts else None
            )

            moe_layer_plan: dict[str, ParallelStyle] = {
                # 시퀀스 병렬에서 기대하는 배치에 맞추기 위해 입력·출력을 시퀀스 길이 축으로 분할합니다.
                # 입력은 all-gather, 출력은 reduce-scatter를 수행합니다.
                "moe": PrepareModuleInputOutput(
                    input_layouts=(Shard(1),),  # 시퀀스 병렬 구간에서 나오므로 분할되어 있습니다.
                    desired_input_layouts=(
                        Replicate(),
                    ),  # 텐서 병렬 구간에서는 전체 시퀀스를 사용합니다.
                    use_local_input=True,  # all-gather 후 모듈은 .to_local()로 얻은 일반 로컬 텐서를 받습니다.
                    output_layouts=(
                        Partial(),
                    ),  # TP 구간을 빠져나올 때 all-reduce가 필요하므로 아직 부분합입니다.
                    desired_output_layouts=(
                        Shard(1),
                    ),  # 다음 시퀀스 병렬 구간으로 들어가므로 분할합니다.
                ),
                "moe.router.gate": NoParallel(
                    output_grad_placements=gate_grad_placements,
                ),
            }
            if ep_mesh is not None and not etp_enabled:
                # EP가 TP 축을 함께 쓰는 경우 토큰을 TP 랭크에 나누어 재정렬, all-to-all, 전문가 계산을 배치와 길이를 합친 축에서 병렬로 처리합니다.
                moe_layer_plan.update({"moe.reorderer": ReordererSequenceParallel()})
            shared_experts = moe.shared_experts
            if shared_experts is not None:
                # 입력 배치는 Replicate, 출력 배치는 Partial입니다.
                moe_layer_plan.update(
                    {
                        "moe.shared_experts.w1": ColwiseParallel(),
                        "moe.shared_experts.w2": RowwiseParallel(
                            output_layouts=Partial()
                        ),
                        "moe.shared_experts.w3": ColwiseParallel(),
                    }
                )
            parallelize_module(
                module=transformer_block,
                device_mesh=tp_mesh,
                parallelize_plan=moe_layer_plan,
            )

        experts_mesh: DeviceMesh | None = None
        experts_plan: ParallelStyle | None = None
        if ep_mesh is None:
            # TP만 사용합니다. 모든 랭크가 모든 전문가를 보유하고 각 전문가 가중치는 TP 랭크 사이에 열·행 방향으로 분할합니다.
            experts_mesh = tp_mesh
            # 입력 배치는 Replicate, 출력 배치는 Partial입니다.
            experts_plan = TensorParallel()
        elif tp_mesh is None or not etp_enabled:
            # EP만 또는 ETP 없는 EP+TP를 사용합니다. 전문가는 EP 랭크 간에 나누고 각 전문가 가중치는 통째로 둡니다.
            # 이 경우 ReordererSequenceParallel을 적용합니다.
            experts_mesh = ep_mesh
            # 입력·출력을 배치 또는 토큰 축으로 분할합니다.
            experts_plan = ExpertParallel()
        else:
            # ETP에서는 전문가를 EP 랭크에 나누고, 같은 EP 그룹의 TP 랭크 사이에 각 전문가의 가중치를 다시 열·행 방향으로 나눕니다.
            experts_mesh = ep_mesh
            assert ep_etp_mesh is not None
            experts_plan = ExpertTensorParallel(ep_etp_mesh=ep_etp_mesh)

        moe_module = cast(Any, transformer_block).moe
        assert experts_plan is not None and experts_mesh is not None
        parallelize_module(moe_module.experts, experts_mesh, experts_plan)
