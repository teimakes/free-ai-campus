import contextlib
import os
import signal
import time
from collections.abc import Callable, Iterable, Iterator
from datetime import timedelta
from typing import Any, cast

import torch
from loguru import logger
from torch.distributed.checkpoint.stateful import Stateful
from torch.distributed.elastic.multiprocessing.errors import record

from torchfeather.components.checkpoint import CheckpointManager
from torchfeather.components.dataloader import BaseDataLoader, DataloaderExhaustedError
from torchfeather.components.loss import (
    IGNORE_INDEX,
    LossFunction,
    build_cross_entropy_loss,
)
from torchfeather.components.lr_scheduler import (
    LRSchedulersContainer,
    build_lr_schedulers,
)
from torchfeather.components.metrics import (
    MetricsProcessor,
    collect_parameter_norm_metrics,
)
from torchfeather.components.optimizer import (
    OptimizersContainer,
    build_optimizers_with_moe_load_balancing,
)
from torchfeather.components.tokenizer import (
    DeepSeekV3Tokenizer,
)
from torchfeather.config import TORCH_DTYPE_MAP, JobConfig
from torchfeather.config.default_configs import (
    get_config,
)
from torchfeather.config.job_config import Parallelism
from torchfeather.datasets.hf_datasets import build_hf_dataloader
from torchfeather.distributed import ParallelDims
from torchfeather.distributed import utils as dist_utils
from torchfeather.distributed.pipeline_parallel import pipeline_llm
from torchfeather.model.model import DeepSeekV3Model
from torchfeather.model.parallelize import parallelize_deepseekv3
from torchfeather.tools import device_utils, utils
from torchfeather.tools.profiling import (
    maybe_enable_memory_snapshot,
    maybe_enable_profiling,
)


class Trainer(Stateful):
    job_config: JobConfig
    parallel_dims: ParallelDims

    tokenizer: DeepSeekV3Tokenizer
    dataloader: BaseDataLoader
    model_parts: list[torch.nn.Module]
    loss_fn: LossFunction
    optimizers: OptimizersContainer
    lr_schedulers: LRSchedulersContainer
    metrics_processor: MetricsProcessor
    checkpointer: CheckpointManager

    device: torch.device
    gc_handler: utils.GarbageCollection
    train_context: Callable[..., contextlib.AbstractContextManager]
    maybe_enable_amp: contextlib.AbstractContextManager
    gradient_accumulation_steps: int
    pp_has_first_stage: bool
    pp_has_last_stage: bool

    step: int
    ntokens_seen: int

    @record
    def __init__(self, job_config: JobConfig):
        self.job_config = job_config

        device_module, device_type = (
            device_utils.device_module,
            device_utils.device_type,
        )
        self.device = torch.device(f"{device_type}:{int(os.environ['LOCAL_RANK'])}")
        device_module.set_device(self.device)

        # 분산 환경을 초기화하고 메시를 구성합니다.
        torch.distributed.init_process_group(
            backend="nccl",
            timeout=timedelta(seconds=job_config.comm.init_timeout_seconds),
        )
        world_size = int(os.environ["WORLD_SIZE"])
        parallelism_config = job_config.parallelism
        self.parallel_dims = parallel_dims = self._create_parallel_dims(
            parallelism_config, world_size
        )

        _ = parallel_dims.world_mesh
        if parallel_dims.dp_enabled:
            batch_mesh = parallel_dims.get_mesh("batch")
            dp_degree, dp_rank = batch_mesh.size(), batch_mesh.get_local_rank()
        else:
            dp_degree, dp_rank = 1, 0

        # 뒤처지는 랭크가 생기는 것을 줄이기 위해 가비지 컬렉션 시점을 제어합니다.
        self.gc_handler = utils.GarbageCollection(gc_freq=job_config.training.gc_freq)

        dist_utils.set_determinism(
            parallel_dims,
            self.device,
            job_config.training.seed,
            job_config.training.deterministic,
        )

        # 토크나이저와 데이터 로더를 만듭니다.
        self.tokenizer = DeepSeekV3Tokenizer(job_config.model.hf_assets_path)

        self.dataloader = build_hf_dataloader(
            dp_world_size=dp_degree,
            dp_rank=dp_rank,
            tokenizer=self.tokenizer,
            job_config=job_config,
        )

        model_args = job_config.model.args
        model_args.max_seq_len = job_config.training.seq_len
        # 메타 장치에서 모델을 구성합니다.
        with (
            torch.device("meta"),
            device_utils.set_default_dtype(TORCH_DTYPE_MAP[job_config.training.dtype]),
        ):
            model = DeepSeekV3Model(model_args)

        self.metrics_processor = MetricsProcessor(job_config, parallel_dims)

        # 모델 크기와 토큰당 연산량을 계산합니다.
        (
            model_param_count,
            self.metrics_processor.num_flops_per_token,
        ) = model_args.get_nparams_and_flops(model, job_config.training.seq_len)

        logger.info(f"Model total parameters: {model_param_count:,}")

        self.loss_fn = build_cross_entropy_loss(job_config)

        # 배치 크기를 검사합니다.
        global_batch_size = job_config.training.global_batch_size
        if global_batch_size < 0:
            global_batch_size = job_config.training.local_batch_size * dp_degree
        assert global_batch_size > 0, global_batch_size

        # 사용자가 전체 배치 크기를 직접 지정한 경우입니다.
        # 설정값 사이의 일관성을 검사할 때 사용합니다.
        assert (
            global_batch_size % (job_config.training.local_batch_size * dp_degree) == 0
        ), (global_batch_size, (job_config.training.local_batch_size * dp_degree))

        # 기울기 누적 단계 수를 계산합니다.
        self.gradient_accumulation_steps = global_batch_size // (
            job_config.training.local_batch_size * dp_degree
        )
        assert self.gradient_accumulation_steps > 0

        init_device = device_type
        buffer_device = None

        # 병렬화와 초기화를 적용합니다.
        if parallel_dims.pp_enabled:
            (
                self.pp_schedule,
                self.model_parts,
                self.pp_has_first_stage,
                self.pp_has_last_stage,
            ) = pipeline_llm(
                model,
                parallel_dims,
                job_config,
                self.device,
                model_args.n_layers,
                parallelize_deepseekv3,
                self.loss_fn,
            )
            # PP를 사용하면 여기부터 model 대신 model_parts를 사용합니다.
            del model

            for m in self.model_parts:
                m.to_empty(device=init_device)
                with torch.no_grad():
                    m.init_weights(buffer_device=buffer_device)  # ty:ignore[call-non-callable]
                m.train()
        else:
            model = parallelize_deepseekv3(model, parallel_dims, job_config)

            model.to_empty(device=init_device)
            with torch.no_grad():
                model.init_weights(buffer_device=buffer_device)
            model.train()

            self.model_parts = [model]

        # 장치 메모리 모니터를 초기화하고 MFU 계산에 쓸 최대 연산 성능을 얻습니다.
        device_memory_monitor = self.metrics_processor.device_memory_monitor
        gpu_peak_flops = utils.get_peak_flops(device_memory_monitor.device_name)
        logger.info(f"Peak FLOPS used for computing MFU: {gpu_peak_flops:.3e}")
        device_mem_stats = device_memory_monitor.get_peak_stats()
        logger.info(
            f"{device_type.upper()} memory usage for model: "
            f"{device_mem_stats.max_reserved_gib:.2f}GiB"
            f"({device_mem_stats.max_reserved_pct:.2f}%)"
        )

        # 모델 병렬화 후 옵티마이저를 구성합니다.
        self.optimizers = build_optimizers_with_moe_load_balancing(
            self.model_parts, job_config.optimizer, parallel_dims
        )
        self.lr_schedulers = build_lr_schedulers(
            self.optimizers, job_config.lr_scheduler, job_config.training.steps
        )
        self.metrics_processor.optimizers = self.optimizers
        self.metrics_processor.model_parts = self.model_parts

        # 체크포인트에 저장할 학습 상태를 초기화합니다.
        # 체크포인트를 읽기 전에 이 속성들을 초기화해야 합니다.
        self.step = 0
        self.ntokens_seen = 0

        self.checkpointer = CheckpointManager(
            dataloader=self.dataloader,
            model_parts=self.model_parts,
            optimizers=self.optimizers,
            lr_schedulers=self.lr_schedulers,
            additional_states={"train_state": self},
            checkpoint_config=job_config.checkpoint,
            base_folder=job_config.job.dump_folder,
        )

        loss_parallel_enabled = (
            parallel_dims.tp_enabled and not parallelism_config.disable_loss_parallel
        )
        self.train_context = dist_utils.get_train_context(
            loss_parallel_enabled,
            parallelism_config.enable_compiled_autograd,
        )
        self.maybe_enable_amp = dist_utils.maybe_enable_amp(
            parallel_dims,
            job_config.training.mixed_precision_param,
            device_type,
        )

        logger.info(
            "Trainer is initialized with "
            f"local batch size {job_config.training.local_batch_size}, "
            f"global batch size {global_batch_size}, "
            f"gradient accumulation steps {self.gradient_accumulation_steps}, "
            f"sequence length {job_config.training.seq_len}, "
            f"total steps {job_config.training.steps} "
            f"(warmup {job_config.lr_scheduler.warmup_steps})"
        )

    def _create_parallel_dims(
        self, parallelism_config: Parallelism, world_size: int
    ) -> ParallelDims:
        return ParallelDims(
            dp_shard=parallelism_config.data_parallel_shard_degree,
            dp_replicate=parallelism_config.data_parallel_replicate_degree,
            cp=parallelism_config.context_parallel_degree,
            tp=parallelism_config.tensor_parallel_degree,
            pp=parallelism_config.pipeline_parallel_degree,
            ep=parallelism_config.expert_parallel_degree,
            etp=parallelism_config.expert_tensor_parallel_degree,
            world_size=world_size,
        )

    def batch_generator(
        self, data_iterable: Iterable[tuple[dict[str, torch.Tensor], torch.Tensor]]
    ) -> Iterator[tuple[dict[str, torch.Tensor], torch.Tensor]]:
        device_type = device_utils.device_type
        data_iterator = iter(data_iterable)

        while True:
            data_load_start = time.perf_counter()
            try:
                batch = next(data_iterator)
            except StopIteration as ex:
                # 기울기를 누적하던 중 데이터가 소진되면 해당 학습 단계 전체를 실행하지 않습니다.
                raise DataloaderExhaustedError() from ex
            input_dict, labels = batch
            ntokens_batch = labels.numel()
            # 모든 CP 랭크가 분할 전 전체 시퀀스를 읽으므로 dp_cp 메시에서 합산할 때 cp_degree로 나누어 중복 집계를 막습니다.
            ntokens_batch //= self.parallel_dims.cp
            self.ntokens_seen += ntokens_batch
            self.metrics_processor.ntokens_since_last_log += ntokens_batch
            self.metrics_processor.data_loading_times.append(
                time.perf_counter() - data_load_start
            )

            # 텐서를 해당 연산 장치로 옮깁니다.
            for k, v in input_dict.items():
                if isinstance(v, torch.Tensor):
                    input_dict[k] = v.to(device_type)
            labels = labels.to(device_type)

            yield input_dict, labels

    def forward_backward_step(
        self,
        input_dict: dict[str, torch.Tensor],
        labels: torch.Tensor,
        global_valid_tokens: float | torch.Tensor,
    ) -> torch.Tensor:
        model_parts = self.model_parts
        parallel_dims = self.parallel_dims

        inputs = input_dict["input"]
        extra_inputs = {k: v for k, v in input_dict.items() if k != "input"}
        # PP에서 extra_inputs는 다른 단계로 전달되지 않지만 extra_kwargs는 전달되므로 attention_masks 같은 인수는 별도의 딕셔너리에 넣습니다.
        extra_kwargs = {}

        # CP가 켜져 있으면 문맥 병렬을 적용합니다.
        # 각 PP 단계의 별도 freqs_cis 버퍼를 CP가 처리하도록 합니다.
        optional_context_parallel_ctx = (
            dist_utils.create_context_parallel_ctx(
                cp_mesh=parallel_dims.get_mesh("cp"),
                cp_buffers=cast(
                    list[torch.Tensor],
                    [inputs, labels] + [m.freqs_cis for m in model_parts],
                ),
                cp_seq_dims=[1, 1] + [0 for _ in model_parts],
                cp_no_restore_buffers={inputs, labels},
                cp_rotate_method=self.job_config.parallelism.context_parallel_rotate_method,
                cp_load_balance=self.job_config.parallelism.context_parallel_load_balance,
            )
            if parallel_dims.cp_enabled
            else None
        )

        if parallel_dims.pp_enabled:
            # step() 안에서 파이프라인 병렬 순전파와 역전파를 수행합니다.
            with self.train_context(optional_context_parallel_ctx):
                targets, losses = (
                    (labels, []) if self.pp_has_last_stage else (None, None)
                )
                if self.pp_has_first_stage:
                    self.pp_schedule.step(
                        inputs,
                        **extra_inputs,
                        **extra_kwargs,
                        target=targets,
                        losses=losses,
                        return_outputs=False,
                    )
                else:
                    self.pp_schedule.step(
                        **extra_kwargs,
                        target=targets,
                        losses=losses,
                        return_outputs=False,
                    )

            # 파이프라인 마이크로배치의 손실을 누적합니다.
            if self.pp_has_last_stage:
                loss = (torch.sum(torch.stack(losses)) / global_valid_tokens).to(
                    self.device
                )
            else:
                loss = torch.tensor([-1.0], device=self.device)
        else:
            # PP를 사용하지 않을 때의 순전파와 역전파
            with self.train_context(optional_context_parallel_ctx):
                assert len(model_parts) == 1
                with self.maybe_enable_amp:
                    pred = model_parts[0](inputs, **extra_inputs, **extra_kwargs)
                    loss_sum = self.loss_fn(pred, labels)
                    # 역전파 전에 전체 유효 토큰 수로 정규화합니다.
                    loss = loss_sum / global_valid_tokens
                # 역전파 전 최대 메모리 사용량을 줄이기 위해 pred를 해제합니다.
                del pred
                loss.backward()

        # 반환할 손실은 로컬 손실 합을 전체 유효 토큰 수로 나눈 값입니다.
        return loss

    def train_step(
        self, data_iterator: Iterator[tuple[dict[str, torch.Tensor], torch.Tensor]]
    ):
        self.optimizers.zero_grad()
        # 기록에 사용할 현재 단계의 학습률을 저장합니다.
        lr = self.lr_schedulers.schedulers[0].get_last_lr()[0]

        # 학습 반복문에서 자주 사용하는 변수는 코드가 읽기 쉽도록 지역 변수로 둡니다.
        parallel_dims = self.parallel_dims

        # 순전파와 역전파 전에 모든 마이크로배치를 모아 유효한 토큰 수를 셉니다.
        microbatches = []
        local_valid_tokens = torch.tensor(0, dtype=torch.int64, device=self.device)
        # 기울기를 누적하던 중 데이터가 소진되면 해당 학습 단계 전체를 실행하지 않습니다.
        for _microbatch in range(self.gradient_accumulation_steps):
            input_dict, labels = next(data_iterator)
            local_valid_tokens += (labels != IGNORE_INDEX).sum()
            microbatches.append((input_dict, labels))
        # 모든 CP 랭크가 분할 전 전체 시퀀스를 읽으므로 손실 메시에서 합산할 때 cp_degree로 나누어 중복 집계를 막습니다.
        local_valid_tokens //= self.parallel_dims.cp

        # DP·CP 랭크 간 all-reduce로 전체 유효 토큰 수를 구합니다.
        if parallel_dims.dp_cp_enabled:
            global_valid_tokens = dist_utils.dist_sum(
                local_valid_tokens, parallel_dims.get_mesh("loss")
            )
        else:
            global_valid_tokens = local_valid_tokens.float()

        accumulated_losses = []
        for input_dict, labels in microbatches:
            loss = self.forward_backward_step(input_dict, labels, global_valid_tokens)
            accumulated_losses.append(loss.detach())

        # PP 스케줄은 역전파가 끝난 후 손실을 반환하므로 반환값에 곱하는 것으로 역전파에 필요한 정규화를 적용할 수 없습니다.
        # PP는 합산 손실로 역전파하고, PP를 쓰지 않으면 global_valid_tokens로 나눈 뒤 역전파합니다.
        if parallel_dims.pp_enabled:
            for m in self.model_parts:
                for p in m.parameters():
                    if p.grad is not None:
                        p.grad.div_(global_valid_tokens)

        # DTensor의 노름 축약에는 집단 통신이 필요하므로 기록하는 단계에서만 매개변수별 기울기 노름과 매개변수 노름을 수집합니다.
        should_log = self.metrics_processor.should_log(self.step)
        parameter_metrics = (
            collect_parameter_norm_metrics(
                self.model_parts,
                pp_mesh=self.parallel_dims.get_optional_mesh("pp"),
            )
            if should_log
            else {}
        )

        grad_norm = dist_utils.clip_grad_norm_(
            [p for m in self.model_parts for p in m.parameters()],
            self.job_config.training.max_norm,
            foreach=True,
            pp_mesh=(parallel_dims.get_optional_mesh("pp")),
            ep_enabled=parallel_dims.ep_enabled,
        )
        self.optimizers.step()
        self.lr_schedulers.step()

        # 기울기 누적 단계에서 모은 값을 집계합니다.
        loss = torch.sum(torch.stack(accumulated_losses))

        # 지표를 기록합니다.
        if not should_log:
            return

        if parallel_dims.dp_cp_enabled:
            loss = loss.detach()
            dp_cp_mesh = parallel_dims.get_mesh("loss")
            # 각 랭크에서 loss = local_sum_loss / global_valid_tokens
            # global_avg_loss = sum(loss) = global_sum_loss / global_valid_tokens
            global_avg_loss = dist_utils.dist_sum(loss, dp_cp_mesh)
            # global_max_loss는 랭크별 토큰당 평균 손실 중 최댓값입니다.
            local_avg_loss = loss * global_valid_tokens / local_valid_tokens
            global_max_loss = dist_utils.dist_max(local_avg_loss, dp_cp_mesh)
            global_ntokens_seen = dist_utils.dist_sum(
                torch.tensor(self.ntokens_seen, dtype=torch.int64, device=self.device),
                dp_cp_mesh,
            )
        else:
            global_avg_loss = global_max_loss = loss.detach().item()
            global_ntokens_seen = self.ntokens_seen

        extra_metrics = {
            "n_tokens_seen": global_ntokens_seen,
            "lr": lr,
        }
        extra_metrics.update(parameter_metrics)
        self.metrics_processor.log(
            self.step,
            global_avg_loss,
            global_max_loss,
            grad_norm.item(),
            extra_metrics=extra_metrics,
        )

    @record
    def train(self):
        job_config = self.job_config

        self.checkpointer.load(step=job_config.checkpoint.load_step)
        logger.info(f"Training starts at step {self.step + 1}")

        with (
            maybe_enable_profiling(
                job_config.profiling,
                global_step=self.step,
                base_folder=job_config.job.dump_folder,
                leaf_folder="",
            ) as torch_profiler,
            maybe_enable_memory_snapshot(
                job_config.profiling,
                global_step=self.step,
                base_folder=job_config.job.dump_folder,
                leaf_folder="",
            ) as memory_profiler,
        ):
            data_iterator = self.batch_generator(self.dataloader)
            while self.should_continue_training():
                self.step += 1
                self.gc_handler.run(self.step)
                try:
                    self.train_step(data_iterator)
                except DataloaderExhaustedError:
                    logger.warning("Ran out of data; last step was canceled.")
                    break

                self.checkpointer.save(
                    self.step, last_step=(self.step == job_config.training.steps)
                )

                # 다음 프로파일링 단계가 시작됐음을 프로파일러에 알립니다.
                if torch_profiler:
                    torch_profiler.step()
                if memory_profiler:
                    memory_profiler.step()

                # 지연 초기화와 컴파일이 끝났다고 보고 첫 학습 단계 이후에는 제한 시간을 줄여 실패를 더 빨리 확인합니다.
                if self.step == 1:
                    dist_utils.set_pg_timeouts(
                        timeout=timedelta(
                            seconds=job_config.comm.train_timeout_seconds
                        ),
                        parallel_dims=self.parallel_dims,
                    )

        if torch.distributed.get_rank() == 0:
            logger.info("Sleeping 2 seconds for other ranks to complete")
            time.sleep(2)
            logger.info("Training completed")

    def should_continue_training(self) -> bool:
        return self.step < self.job_config.training.steps

    def state_dict(self) -> dict[str, Any]:
        return {"step": self.step, "ntokens_seen": self.ntokens_seen}

    def load_state_dict(self, state_dict: dict[str, Any]):
        self.step = state_dict["step"]
        self.ntokens_seen = state_dict["ntokens_seen"]

    def close(self) -> None:
        if hasattr(self, "checkpointer") and self.checkpointer:
            self.checkpointer.close()
        if hasattr(self, "metrics_processor") and self.metrics_processor:
            self.metrics_processor.close()


def _arm_successful_shutdown_watchdog(timeout_seconds: int = 30) -> None:
    logger.info(
        "Arming post-training shutdown watchdog (SIGALRM) for {} seconds",
        timeout_seconds,
    )
    signal.signal(signal.SIGALRM, signal.SIG_DFL)
    signal.alarm(timeout_seconds)


def _shutdown_after_successful_training(trainer: Trainer) -> None:
    # 정리 작업 전에 감시 타이머를 켭니다. 따라서
    # W&B·체크포인트 정리, 프로세스 그룹 해제, 인터프리터 종료 중 정지도 감지합니다. SIGALRM과 SIG_DFL로 GIL 또는 Python 종료 상태와 무관하게 커널이 프로세스를 종료하도록 합니다.
    # 시간 내에 정상 종료하면 커널이 남아 있는 알람을 자동 해제합니다.
    _arm_successful_shutdown_watchdog()
    trainer.close()

    if torch.distributed.is_initialized():
        torch.distributed.destroy_process_group()
        logger.info("Process group destroyed")


if __name__ == "__main__":
    # 환경 변수에서 설정 이름을 읽고 해당 설정을 불러옵니다.
    CONFIG_NAME = os.environ.get("TORCHFEATHER_CONFIG", None)
    if CONFIG_NAME is None:
        raise ValueError("TORCHFEATHER_CONFIG environment variable is not set")

    trainer: Trainer | None = None
    try:
        config = get_config(CONFIG_NAME)
        config.job.dump_folder = f"./outputs/{CONFIG_NAME}"
        trainer = Trainer(config)
        trainer.train()
    except Exception:
        if trainer:
            trainer.close()
        raise
    else:
        _shutdown_after_successful_training(trainer)
