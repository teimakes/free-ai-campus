import torch
from loguru import logger
from torch import nn
from torch.distributed.device_mesh import DeviceMesh
from torch.distributed.tensor import Replicate, Shard
from torch.distributed.tensor.parallel import (
    ColwiseParallel,
    ParallelStyle,
    PrepareModuleInput,
    RowwiseParallel,
    SequenceParallel,
    parallelize_module,
)

from torchfeather.config import TORCH_DTYPE_MAP, JobConfig
from torchfeather.config.job_config import Compile as CompileConfig
from torchfeather.distributed import NoParallel, ParallelDims
from torchfeather.distributed.activation_checkpoint import apply_ac
from torchfeather.distributed.expert_parallel import apply_moe_ep_tp
from torchfeather.distributed.model_parallel import apply_ddp, apply_fsdp


# 선택한 연산에 활성값 체크포인팅을 적용할 때 사용합니다.
def _build_op_sac_save_list() -> set:
    """Build the set of ops whose outputs should be saved during selective AC."""
    try:
        from torch._functorch.partitioners import get_default_op_list

        save_ops = {op.default for op in get_default_op_list().compute_intensive_ops}  # ty:ignore[unresolved-attribute]
    except (ImportError, AttributeError):
        save_ops = {
            torch.ops.aten.mm.default,
            torch.ops.aten._scaled_dot_product_efficient_attention.default,
            torch.ops.aten._scaled_dot_product_flash_attention.default,
        }

    extra_ops = [
        torch.ops.aten.linear.default,
        torch.ops.aten._scaled_dot_product_cudnn_attention.default,
        torch.ops.aten._scaled_dot_product_fused_attention_overrideable.default,
        torch.ops._c10d_functional.reduce_scatter_tensor.default,
        torch.ops._c10d_functional.all_to_all_single.default,
        torch.ops.aten.max.default,
    ]
    for op in extra_ops:
        if op is not None:
            save_ops.add(op)

    # FlexAttention 고차 연산. PyTorch 버전에 따라 없을 수 있습니다.
    if hasattr(torch._higher_order_ops, "flex_attention"):
        save_ops.add(torch._higher_order_ops.flex_attention)  # ty:ignore[invalid-argument-type]

    return save_ops


_op_sac_save_list = _build_op_sac_save_list()


# llama4/infra/parallelize.py를 바탕으로 작성했습니다.
def parallelize_deepseekv3(
    model: nn.Module,
    parallel_dims: ParallelDims,
    job_config: JobConfig,
):
    # DTensor와 로컬 텐서를 함께 사용합니다. 크기 10인 축을 4개 랭크에 나누면 마지막 랭크에 원소 하나만 남을 수 있습니다. 로컬 텐서의 불균등한 크기를 별도로 추적하지 않으므로 여기서 분할 조건을 검사합니다.
    assert job_config.training.seq_len % parallel_dims.seq_len_divisor == 0, f"""
        Sequence length {job_config.training.seq_len} must be divisible by the product of TP degree
        ({parallel_dims.tp}) and 2 * CP degree ({parallel_dims.cp}).
        """

    if parallel_dims.tp_enabled:
        tp = parallel_dims.tp
        n_heads = model.model_args.n_heads  # ty:ignore[unresolved-attribute]
        if n_heads % tp != 0:  # ty:ignore[unsupported-operator]
            raise ValueError(
                f"tensor_parallel_degree ({tp}) must divide n_heads ({n_heads})."
            )

        apply_non_moe_tp(
            model,
            parallel_dims.get_mesh("tp"),
            loss_parallel=not job_config.parallelism.disable_loss_parallel,
        )

    if parallel_dims.tp_enabled or parallel_dims.ep_enabled:
        ep_etp_mesh = (
            parallel_dims.get_mesh(["ep", "etp"])
            if parallel_dims.ep_enabled and parallel_dims.etp_enabled
            else None
        )
        apply_moe_ep_tp(
            model,
            tp_mesh=parallel_dims.get_optional_mesh("tp"),
            ep_mesh=parallel_dims.get_optional_mesh("ep"),
            ep_etp_mesh=ep_etp_mesh,
            etp_enabled=parallel_dims.etp_enabled,
        )

    model_compile_enabled = (
        job_config.compile.enable and "model" in job_config.compile.components
    )

    if job_config.activation_checkpoint.mode != "none":
        apply_ac(
            model,
            job_config.activation_checkpoint,
            model_compile_enabled=model_compile_enabled,
            op_sac_save_list=_op_sac_save_list,
            base_folder=job_config.job.dump_folder,
        )

    if model_compile_enabled:
        apply_compile(model, job_config.compile)

    dp_mesh: DeviceMesh | None = None
    if parallel_dims.fsdp_enabled or parallel_dims.ep_enabled:
        # 필요하면 문맥 병렬과 함께 FSDP 또는 HSDP를 적용합니다.
        if parallel_dims.dp_replicate_enabled:
            dp_mesh = parallel_dims.get_mesh(["dp_replicate", "fsdp"])
        else:
            dp_mesh = parallel_dims.get_mesh("fsdp")

        # EP 구간에서 MoE 매개변수를 FSDP로 분할할 때 사용하는 메시
        if parallel_dims.ep_enabled:
            if parallel_dims.dp_replicate_enabled:
                dp_replicate_efsdp_mesh = parallel_dims.get_mesh(
                    ["dp_replicate", "efsdp"]
                )
            else:
                dp_replicate_efsdp_mesh = parallel_dims.get_mesh("efsdp")
        else:
            dp_replicate_efsdp_mesh = None

        apply_fsdp(
            model,
            dp_mesh,
            param_dtype=TORCH_DTYPE_MAP[job_config.training.mixed_precision_param],
            reduce_dtype=TORCH_DTYPE_MAP[job_config.training.mixed_precision_reduce],
            pp_enabled=parallel_dims.pp_enabled,
            reshard_after_forward_policy=job_config.parallelism.fsdp_reshard_after_forward,
            ep_degree=parallel_dims.ep,
            dp_replicate_efsdp_mesh=dp_replicate_efsdp_mesh,
        )

        if parallel_dims.dp_replicate_enabled:
            logger.info("Applied HSDP to the model")
        else:
            logger.info("Applied FSDP to the model")

        if parallel_dims.cp_enabled:
            logger.info("Applied Context Parallel to the model")

    elif parallel_dims.dp_replicate_enabled:
        if parallel_dims.world_mesh.ndim > 1:
            raise RuntimeError("DDP has not supported > 1D parallelism")
        dp_mesh = parallel_dims.world_mesh
        apply_ddp(
            model,
            dp_mesh,
            enable_compile=model_compile_enabled,
            enable_compiled_autograd=job_config.parallelism.enable_compiled_autograd,
        )

    return model


def apply_compile(model: nn.Module, compile_config: CompileConfig):
    """
    Apply torch.compile to each TransformerBlock, which makes compilation efficient due to repeated structure. Alternatively one can compile the whole model (after applying DP).
    """
    # 토큰 선택형 MoE에서 동적 모양 때문에 torch.compile의 그래프가 끊기는 것을 방지하는 실험적 플래그입니다.
    # torch._dynamo.config.capture_scalar_outputs = True
    for layer_id, transformer_block in model.layers.named_children():  # ty:ignore[unresolved-attribute]
        fullgraph = True
        if transformer_block.moe_enabled:
            fullgraph = False
        transformer_block = torch.compile(
            transformer_block,
            backend=compile_config.backend,
            fullgraph=fullgraph,
        )
        model.layers.register_module(layer_id, transformer_block)  # ty:ignore[unresolved-attribute, invalid-argument-type]

    logger.info("Compiling each TransformerBlock with torch.compile")


def apply_non_moe_tp(
    model: nn.Module,
    tp_mesh: DeviceMesh,
    loss_parallel: bool,
):
    # parallelize_module은 계획의 패턴과 일치하는 각 모듈에 해당 계획의 _apply를 호출합니다.

    # 각 ParallelStyle의 _apply는 다음을 수행합니다.
    # 필요하면 대상 모듈의 매개변수를 분할합니다.
    # pre_forward_hook으로 실제 입력 배치를 확인하고 필요한 배치에 맞춥니다. 인수는 실제 입력의 현재 배치를 나타냅니다.
    # forward_hook은 순전파 후에 호출됩니다. 인수로 지정한 목표 출력 배치에 맞춥니다.

    parallelize_module(
        model,
        tp_mesh,
        {
            "tok_embeddings": RowwiseParallel(
                input_layouts=Replicate(),  # 입력 토큰 ID는 각 랭크에 있습니다.
                output_layouts=Shard(
                    1
                ),  # 정규화층이 기대하는 대로 출력을 시퀀스 축으로 분할합니다.
            ),
            "norm": SequenceParallel(),
            # loss_parallel에서는 로짓이 어휘 축을 따라 분할되어야 합니다.
            "output": ColwiseParallel(
                input_layouts=Shard(1),
                output_layouts=Shard(-1) if loss_parallel else Replicate(),
                use_local_output=not loss_parallel,
            ),
        },
    )

    for transformer_block in model.layers.values():  # ty:ignore[call-non-callable]
        layer_plan: dict[str, ParallelStyle] = {
            "attention_norm": SequenceParallel(),
            "attention": PrepareModuleInput(
                input_layouts=(Shard(1), Replicate()),
                desired_input_layouts=(Replicate(), Replicate()),
            ),
            "attention.wkv_a": NoParallel(
                use_local_output=False
            ),  # 헤드마다 별도인 값이 아니므로 분할할 필요가 없습니다.
            "attention.wkv_b": ColwiseParallel(
                use_local_output=False
            ),  # 헤드별 값이므로 분할할 수 있습니다.
            "attention.kv_norm": NoParallel(use_local_output=False),
            "attention.inner_attention": PrepareModuleInput(
                input_layouts=(Shard(1), Shard(1), Shard(1)),  # Q, K, V를 헤드 단위로 분할합니다.
                desired_input_layouts=(Shard(1), Shard(1), Shard(1)),
                use_local_output=False,
            ),
            "attention.wo": RowwiseParallel(output_layouts=Shard(1)),
            "ffn_norm": SequenceParallel(),
        }

        if transformer_block.attention.q_lora_rank == 0:
            layer_plan.update(
                {
                    "attention.wq": ColwiseParallel(
                        use_local_output=False
                    ),  # q_lora_rank==0인 경우에만 사용합니다.
                }
            )
        else:
            layer_plan.update(
                {
                    "attention.wq_a": NoParallel(
                        use_local_output=False
                    ),  # 위와 같이 헤드별 값이 아니므로 분할할 필요가 없습니다.
                    "attention.wq_b": ColwiseParallel(
                        use_local_output=False
                    ),  # 헤드별 값이므로 분할할 수 있습니다.
                    "attention.q_norm": NoParallel(use_local_output=False),
                }
            )

        if not transformer_block.moe_enabled:
            layer_plan.update(
                {
                    # 입력은 시퀀스 병렬인 ffn_norm에서 옵니다.
                    # SP에서 TP 구간으로 들어가므로 TP가 요구하는 전체 입력을 준비합니다.
                    "feed_forward": PrepareModuleInput(
                        input_layouts=(Shard(1),),
                        desired_input_layouts=(Replicate(),),
                    ),
                    "feed_forward.w1": ColwiseParallel(),
                    "feed_forward.w2": RowwiseParallel(output_layouts=Shard(1)),
                    "feed_forward.w3": ColwiseParallel(),
                }
            )

        parallelize_module(
            module=transformer_block,
            device_mesh=tp_mesh,
            parallelize_plan=layer_plan,
        )

    logger.info("Applied Tensor Parallelism to the model")
