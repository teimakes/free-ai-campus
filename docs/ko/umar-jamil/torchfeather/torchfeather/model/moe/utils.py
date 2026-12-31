import torch

from torchfeather.tools.utils import _round_up

from .kernels import generate_permute_indices

TOKEN_GROUP_ALIGN_SIZE_M = 8


def _permute(x, num_tokens_per_expert_group, ep_degree, num_local_experts):
    """
    Convert source-major routed rows into padded local-expert-major rows.

    The rank-0 example uses `ep_degree=4`, `num_local_experts=3`, and
    `TOKEN_GROUP_ALIGN_SIZE_M=8`. Rank 0 owns E0-E2 and receives 31 routed rows.
    """

    # x는 배분 단계에서 all-to-all로 받은 은닉 상태입니다. 먼저 송신 랭크별로 행을 묶고
    # 각 송신 랭크 구간 안에서 로컬 전문가별로 묶습니다. 표기 하나는 (dim,) 모양의 행 하나입니다.
    # x.shape = (31, dim)
    # 송신 랭크 0: [E0: A0,A5 | E1: A0,A1,A6 | E2: A1,A2,A7] ← x에 들어가는 8행 중 앞 두 행은 로컬 전문가 0에 배정됩니다. 여기서 로컬 전문가 번호가 전체 번호와 같은 것은 랭크 0에 한정됩니다.
    # 송신 랭크 1: [E0: A11,A14 | E1: A12,A15 | E2: A8,A13] ← x에 들어가는 6행입니다.
    # 송신 랭크 2: [E0: B1,B4,B7 | E1: B2,B5 | E2: B3,B6] ← x에 들어가는 7행입니다.
    # 송신 랭크 3: [E0: B10,B13,B14 | E1: B8,B11,B14,B15 | E2: B9,B12,B15] ← x에 들어가는 10행입니다.
    # num_tokens_per_expert_group.shape = (ep_degree * num_local_experts,) = (12,)
    # num_tokens_per_expert_group = [2,3,3 | 2,2,2 | 3,2,2 | 3,4,3]

    # 실제 행에 더해 로컬 전문가당 정렬 블록 하나까지 들어갈 공간을 확보합니다.
    # 토큰을 받지 않는 전문가까지 고려한 보수적인 상한입니다.
    # x_padded_per_expert는 스칼라이고 값은 31 + 3 × 8 = 55입니다.
    x_padded_per_expert = x.shape[0] + num_local_experts * TOKEN_GROUP_ALIGN_SIZE_M
    # padded_max_len은 스칼라이고 _round_up(55, 8) = 56입니다.
    padded_max_len = _round_up(x_padded_per_expert, TOKEN_GROUP_ALIGN_SIZE_M)
    with torch.no_grad():
        (
            permuted_indices,
            num_tokens_per_expert,
            _offsets,
        ) = generate_permute_indices(
            num_tokens_per_expert_group,
            num_local_experts,
            ep_degree,
            padded_max_len,
            TOKEN_GROUP_ALIGN_SIZE_M,
        )
        # generate_permute_indices의 반환값
        # permuted_indices.shape = (56,)
        # permuted_indices =
        #     E0 구간: [0,1,8,9,14,15,16,21,22,23,-1,-1,-1,-1,-1,-1]
        #     E1 구간: [2,3,4,10,11,17,18,24,25,26,27,-1,-1,-1,-1,-1]
        #     E2 구간: [5,6,7,12,13,19,20,28,29,30,-1,-1,-1,-1,-1,-1]
        #     미사용:    [-1,-1,-1,-1,-1,-1,-1,-1]
        # num_tokens_per_expert.shape = (num_local_experts,) = (3,)
        # num_tokens_per_expert = [16, 16, 16]은 패딩 후 E0, E1, E2의 그룹 행렬곱에 사용할 행 수입니다.
        # _offsets의 모양은 (3,), 값은 [16, 32, 48]입니다. 그룹 행렬곱은 [0:48] 행을 사용합니다.

    # 인덱스 31에 0으로 채운 행 하나를 추가합니다. permuted_indices의 -1은 이 패딩 행을 선택합니다.
    x = torch.vstack((x, x.new_zeros(x.shape[-1])))
    # x.shape가 (31, dim)에서 (32, dim)으로 바뀝니다.
    # _unpermute가 송신 랭크 순서의 실제 31행을 복원하고 0행을 제거할 수 있도록 이 모양을 저장합니다.
    input_shape = x.shape

    # 송신 랭크 순서였던 행들을 패딩이 있는 로컬 전문가 순서로 모읍니다.
    x = x[permuted_indices, :]
    # x.shape = (56, dim)
    # E0의 행 [0:16]:  [A0,A5,A11,A14,B1,B4,B7,B10,B13,B14, 0행 6개]
    # E1의 행 [16:32]: [A0,A1,A6,A12,A15,B2,B5,B8,B11,B14,B15, 0행 5개]
    # E2의 행 [32:48]: [A1,A2,A7,A8,A13,B3,B6,B9,B12,B15, 0행 6개]
    # [48:56]은 쓰지 않는 0행 8개입니다. num_tokens_per_expert 오프셋은 48에서 끝납니다.

    return input_shape, x, permuted_indices, num_tokens_per_expert


def _unpermute(out, input_shape, permuted_indices):
    out_unpermuted = out.new_empty(input_shape)
    out_unpermuted[permuted_indices, :] = out
    out = out_unpermuted[:-1]
    return out
