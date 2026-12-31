import pickle
from abc import ABC, abstractmethod
from collections.abc import Callable, Iterator
from typing import Any

from loguru import logger
from torch.distributed.checkpoint.stateful import Stateful
from torch.utils.data import IterableDataset
from torchdata.stateful_dataloader import StatefulDataLoader


class DataloaderExhaustedError(Exception):
    pass


class BaseDataLoader(Stateful, ABC):
    @abstractmethod
    def __iter__(self) -> Iterator: ...


class ParallelAwareDataloader(StatefulDataLoader, BaseDataLoader):
    dp_rank: int
    dp_world_size: int
    batch_size: int

    def __init__(
        self,
        dataset: IterableDataset,
        dp_rank: int,
        dp_world_size: int,
        batch_size: int,
        collate_fn: Callable | None = None,
    ):
        self.dp_world_size = dp_world_size
        self.dp_rank = dp_rank
        self.batch_size = batch_size
        super().__init__(dataset, batch_size, collate_fn=collate_fn)
        self._rank_id = f"dp_rank_{dp_rank}"

    def state_dict(self) -> dict[str, Any]:
        # 다른 병렬 축에 상태를 중복 저장하지 않도록 데이터 병렬 랭크를 기준으로 저장합니다.
        return {
            # DCP가 state_dict를 직렬화할 수 있지만 이전 체크포인트와 호환되도록 pickle 형식을 유지합니다.
            self._rank_id: pickle.dumps(super().state_dict()),
            "world_size": self.dp_world_size,
        }

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        # 비어 있는 상태도 유효합니다.
        if not state_dict:
            return

        if self._rank_id not in state_dict:
            logger.warning(
                f"DataLoader state is empty for dp rank {self.dp_rank}, "
                "expected key {self._rank_id}"
            )
            return

        assert self.dp_world_size == state_dict["world_size"], (
            "dp_degree is inconsistent before and after checkpoint, "
            "dataloader resharding is not supported yet."
        )
        # DCP가 state_dict를 직렬화할 수 있지만 이전 체크포인트와 호환되도록 pickle 형식을 유지합니다.
        super().load_state_dict(pickle.loads(state_dict[self._rank_id]))
