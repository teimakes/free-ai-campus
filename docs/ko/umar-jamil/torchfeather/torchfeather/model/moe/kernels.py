import torch
import triton  # pyright: ignore[reportMissingImports]
import triton.language as tl  # pyright: ignore[reportMissingImports]

__all__ = ["generate_permute_indices"]


# 병렬 커널
@triton.jit
def _fill_indices_kernel(
    tokens_per_expert_group_ptr,
    start_index_values_ptr,
    write_offsets_ptr,
    output_ptr,
    experts_per_rank: tl.constexpr,
    num_ranks: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,  # 블록당 스레드 수
):
    pid = tl.program_id(axis=0)
    num_programs = tl.num_programs(axis=0)

    # 프로그램(블록)을 전문가에 배정하고 필요하면 그리드 보폭으로 반복합니다.
    for expert_id in range(pid, experts_per_rank, num_programs):
        # 이 전문가의 쓰기 오프셋을 읽습니다.
        write_offset = tl.load(write_offsets_ptr + expert_id)

        for r in range(num_ranks):
            # tokens_per_expert_group 배열의 인덱스
            i = r * experts_per_rank + expert_id

            # 이 전문가·랭크 쌍의 시작 인덱스와 토큰 수를 읽습니다.
            start_index = tl.load(start_index_values_ptr + i)
            length = tl.load(tokens_per_expert_group_ptr + i)

            # 블록 안의 각 스레드가 토큰을 병렬로 처리합니다.
            offsets = tl.arange(0, BLOCK_SIZE)

            # 토큰은 BLOCK_SIZE개씩 처리합니다.
            for chunk_start in range(0, length, BLOCK_SIZE):
                chunk_offsets = chunk_start + offsets

                # 유효한 인덱스만 선택합니다.
                mask = chunk_offsets < length

                values = start_index + chunk_offsets

                # 목적지
                dest_indices = write_offset + chunk_offsets

                # 저장
                tl.store(output_ptr + dest_indices, values, mask=mask)

            # 다음 랭크의 쓰기 오프셋을 갱신합니다.
            write_offset += length


# ==============
# 커널 호출 함수
# ==============


def fill_indices_wrapper(
    tokens_per_expert_group: torch.Tensor,
    start_index_values: torch.Tensor,
    write_offsets: torch.Tensor,
    experts_per_rank: int,
    num_ranks: int,
    max_len: int,
    block_size: int = 128,
    max_blocks: int = 1024,  # 실행할 블록 수의 상한
):
    # 출력 공간을 미리 할당합니다.
    permuted_indices = torch.full(
        (max_len,), -1, dtype=torch.int32, device=tokens_per_expert_group.device
    )

    # 쓰기 오프셋은 로컬 전문가마다 관리합니다.
    num_blocks = min(experts_per_rank, max_blocks)
    # 전문가마다 블록 하나를 배정하되 상한에 도달하면 반복 처리합니다.
    grid = (num_blocks,)

    # 커널을 실행합니다.
    _fill_indices_kernel[grid](
        tokens_per_expert_group,
        start_index_values,
        write_offsets,
        permuted_indices,
        experts_per_rank,  # ty:ignore[invalid-argument-type]
        num_ranks,  # ty:ignore[invalid-argument-type]
        BLOCK_SIZE=block_size,  # ty:ignore[invalid-argument-type]
    )
    return permuted_indices


@torch.compiler.disable
def generate_permute_indices(
    tokens_per_expert_group: torch.Tensor,
    experts_per_rank: int,
    num_ranks: int,
    max_len: int,
    alignment: int,
):
    """
    Prepare permutation indices and aligned routed-row counts for each local expert.

    Args:
        tokens_per_expert_group: Source-major routed-row counts with shape `(num_ranks * experts_per_rank,)`.
        experts_per_rank: Number of local experts owned by this EP rank.
        num_ranks: Number of source ranks in the EP group.
        max_len: Allocated length of the output permutation vector.
        alignment: Minimum and alignment multiple for each returned element in `m_sizes`.

    Returns:
        permuted_indices: Shape `(max_len,)`. Indices that map source-major rows to padded local-expert-major rows.
        m_sizes: Shape `(experts_per_rank,)`. Aligned number of rows allocated to each local expert.
        m_offsets: Shape `(experts_per_rank,)`. Exclusive ending offset of each local expert's aligned rows.

    Explanatory details:
        The rank-0 example uses `num_ranks=4`, `experts_per_rank=3`, `max_len=56`, and `alignment=8`.
    """

    # 송신 랭크 우선 집계입니다. 값 세 개씩 묶은 한 구간이 송신 랭크 하나에서 온 E0, E1, E2의 개수입니다.
    # tokens_per_expert_group.shape = (num_ranks * experts_per_rank,) = (12,)
    # 랭크 0 tokens_per_expert_group = [2,3,3       |2,2,2      |3,2,2       |3,4,3]
    #                                   송신 0       송신 1     송신 2     송신 3

    # 누적합으로 각 전문가 데이터의 시작 인덱스를 구합니다. 추후 병렬 스캔 커널을 사용할 수 있습니다.
    start_index_values = (
        torch.cumsum(tokens_per_expert_group, 0) - tokens_per_expert_group
    )
    # start_index_values.shape = (12,)
    # start_index_values = [0,2,5 | 8,10,12 | 14,17,19 | 21,24,28]
    # 예를 들어 송신 랭크 2의 E1 행은 routed_input의 17번 행부터 두 개이므로 17, 18번 행을 차지합니다.

    # 송신 랭크 전체를 합산해 로컬 전문가별 총 행 수를 구합니다.
    total_tokens_per_expert = tokens_per_expert_group.view(num_ranks, -1).sum(0)
    # tokens_per_expert_group.view(num_ranks, -1).shape = (4,3)
    # [[2,3,3],
    #  [2,2,2],
    #  [3,2,2],
    #  [3,4,3]]
    # total_tokens_per_expert.shape = (experts_per_rank,) = (3,)
    # total_tokens_per_expert = [10,11,10]

    # 토큰이 없는 전문가도 정렬 조건을 충족하도록 공간을 채웁니다.
    total_tokens_per_expert = torch.clamp_min(total_tokens_per_expert, alignment)
    # 각 전문가는 적어도 정렬 블록 하나를 받습니다. 이 예에서는 모든 개수가 이미 8보다 커서
    # total_tokens_per_expert는 모양 (3,)과 값 [10, 11, 10]을 유지합니다.

    # 올림 나눗셈으로 각 구간의 크기를 정렬 단위에 맞춥니다.
    m_sizes = ((total_tokens_per_expert + alignment - 1) // alignment * alignment).to(
        torch.int32
    )
    # 각 전문가의 할당량을 8의 배수로 올립니다. [10, 11, 10] → [16, 16, 16]
    # m_sizes.shape = (3,), m_sizes.dtype = torch.int32

    # 누적합으로 permuted_indices에서 각 전문가가 쓰기 시작할 위치를 구합니다.
    # 쓰기 오프셋은 로컬 전문가별 값입니다.
    m_offsets = torch.cumsum(m_sizes, 0)
    write_offsets = m_offsets - m_sizes
    # m_offsets.shape = write_offsets.shape = (3,)
    # m_offsets = [16, 32, 48]은 정렬된 E0, E1, E2 구간의 끝 위치입니다. 끝 인덱스는 포함하지 않습니다.
    # write_offsets = [0, 16, 32]는 permuted_indices에서 각 구간이 시작하는 위치입니다.

    permuted_indices = fill_indices_wrapper(
        tokens_per_expert_group,
        start_index_values,
        write_offsets,
        experts_per_rank,
        num_ranks,
        max_len,
    )
    # Triton 커널이 로컬 전문가별로 송신 랭크를 순회하며 원래 행 인덱스를 정렬된 출력 구간에 씁니다. 쓰지 않은 항목은 -1입니다.
    # permuted_indices.shape = (max_len,) = (56,)
    # E0 구간 [0:16]:  [0,1, 8,9, 14,15,16, 21,22,23, -1,-1,-1,-1,-1,-1]
    # E1 구간 [16:32]: [2,3,4, 10,11, 17,18, 24,25,26,27, -1,-1,-1,-1,-1]
    # E2 구간 [32:48]: [5,6,7, 12,13, 19,20, 28,29,30, -1,-1,-1,-1,-1,-1]
    # 남은 용량 [48:56]: [-1,-1,-1,-1,-1,-1,-1,-1]
    # 유효한 인덱스는 31개, 패딩은 25개입니다. _permute가 x 끝에 0으로 채운 행 하나를 추가하므로 -1은 그 행을 가리킵니다.
    # 그룹 행렬곱은 m_offsets[-1] = 48까지 사용하므로 마지막 8개 항목은 사용하지 않습니다.

    return permuted_indices, m_sizes, m_offsets.to(torch.int32)
