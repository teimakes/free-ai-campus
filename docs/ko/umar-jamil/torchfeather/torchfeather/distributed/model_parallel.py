from typing import Any, cast

import torch
from loguru import logger
from torch import nn
from torch.distributed._composable.fsdp import FSDPModule
from torch.distributed._composable.replicate import replicate
from torch.distributed.device_mesh import DeviceMesh
from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard
from torch.distributed.tensor import Shard


def apply_ddp(
    model: nn.Module,
    dp_mesh: DeviceMesh,
    enable_compile: bool,
    enable_compiled_autograd: bool,
):
    if enable_compile:
        if enable_compiled_autograd:
            torch._dynamo.config.optimize_ddp = (
                "python_reducer_without_compiled_forward"
            )
        else:
            torch._dynamo.config.optimize_ddp = "ddp_optimizer"

    replicate(model, device_mesh=dp_mesh, bucket_cap_mb=100)

    logger.info("Applied DDP to the model")


def apply_fsdp(
    model: nn.Module,
    dp_mesh: DeviceMesh,
    param_dtype: torch.dtype,
    reduce_dtype: torch.dtype,
    pp_enabled: bool,
    reshard_after_forward_policy: str = "default",
    ep_degree: int = 1,
    dp_replicate_efsdp_mesh: DeviceMesh | None = None,
):
    mp_policy = MixedPrecisionPolicy(
        param_dtype=param_dtype,
        reduce_dtype=reduce_dtype,
        cast_forward_inputs=False,
    )
    fsdp_config: dict[str, Any] = {"mesh": dp_mesh, "mp_policy": mp_policy}

    match reshard_after_forward_policy:
        case "always":
            reshard_after_forward = True
        case "never":
            reshard_after_forward = False
        case "default":
            # 파이프라인 병렬에서는 마이크로배치마다 비싼 all-gather가 순차 실행되는 것을 피하려고 기본적으로 순전파 후 다시 분할하지 않습니다.
            reshard_after_forward = not pp_enabled
        case _:
            raise ValueError(
                f"Invalid reshard_after_forward_policy: {reshard_after_forward_policy}."
            )

    tok_embeddings: Any = model.tok_embeddings
    layers = cast(nn.ModuleDict, model.layers)
    norm: Any = model.norm
    output: Any = model.output

    if tok_embeddings is not None:
        fully_shard(
            tok_embeddings,
            **fsdp_config,
            reshard_after_forward=reshard_after_forward,
        )

    for transformer_block in layers.values():
        # EP가 켜진 MoE 층의 FSDP 적용 방식은 다음과 같습니다.
        # 라우터와 공유 전문가는 TransformerBlock과 함께 분할합니다.
        # 라우팅된 전문가는 dp_replicate_efsdp_mesh에서 분할합니다.
        if transformer_block.moe_enabled and ep_degree > 1:
            fsdp_mod_ep_config = fsdp_config.copy()
            fsdp_mod_ep_config["mesh"] = dp_replicate_efsdp_mesh

            # EP는 전문가 축을 먼저 나누므로 각 EP 랭크에 num_experts / ep_degree개의 로컬 전문가가 남습니다.
            # EFSDP 분할 수가 로컬 전문가 수보다 크면 FSDP의 기본 Shard(0)으로는 일부 랭크의 분할 텐서가 비거나 지나치게 작아집니다.
            # 모든 EFSDP 랭크가 은닉 차원을 분할하도록 1번 축을 사용합니다.
            # dp_replicate 축은 매개변수를 복제하므로 분할 수에 포함하지 않습니다.
            _experts_shard_placement_fn = None
            assert dp_replicate_efsdp_mesh is not None
            assert hasattr(transformer_block, "moe")
            moe = cast(Any, transformer_block).moe
            efsdp_degree = dp_replicate_efsdp_mesh["efsdp"].size()
            if efsdp_degree * ep_degree > moe.experts.num_experts:

                def _shard_on_dim1(_param: torch.Tensor) -> Shard:
                    return Shard(1)

                _experts_shard_placement_fn = _shard_on_dim1

            fully_shard(
                moe.experts,
                **fsdp_mod_ep_config,
                reshard_after_forward=reshard_after_forward,
                shard_placement_fn=_experts_shard_placement_fn,
            )

        fully_shard(
            transformer_block,
            **fsdp_config,
            reshard_after_forward=reshard_after_forward,
        )

    # 마지막 층은 순전파 직후 FSDP가 다시 가져오므로 기본적으로 순전파 후 재분할을 생략합니다.
    if norm is not None and output is not None:
        fully_shard(
            [norm, output],
            **fsdp_config,
            reshard_after_forward=reshard_after_forward_policy == "always",
        )

    fully_shard(model, **fsdp_config)
    disable_fsdp_gradient_division(model)

    # EP의 장치→호스트 동기화가 FSDP의 암묵적 프리페치를 방해할 수 있으므로 EP를 사용할 때는 프리페치를 명시적으로 설정합니다.
    if ep_degree == 1:
        return

    # 순전파
    transformer_blocks: list[Any] = list(layers.values())
    next_transformer_blocks = transformer_blocks[1:] + [None]

    if tok_embeddings is not None and len(layers) > 0:
        tok_embeddings.set_modules_to_forward_prefetch([transformer_blocks[0]])  # ty:ignore[call-non-callable, unresolved-attribute]

    for transformer_block, next_transformer_block in zip(
        transformer_blocks, next_transformer_blocks
    ):
        if next_transformer_block is not None:
            if next_transformer_block.moe_enabled:
                transformer_block.set_modules_to_forward_prefetch(
                    [next_transformer_block, next_transformer_block.moe.experts]
                )
            else:
                transformer_block.set_modules_to_forward_prefetch(
                    [next_transformer_block]
                )
        elif norm is not None and output is not None:
            transformer_block.set_modules_to_forward_prefetch([norm, output])

    # 역전파
    reversed_transformer_blocks: list[Any] = list(reversed(list(layers.values())))
    prev_transformer_blocks = reversed_transformer_blocks[1:] + [None]

    if norm is not None and output is not None and len(layers) > 0:
        output.set_modules_to_backward_prefetch([reversed_transformer_blocks[0]])  # ty:ignore[call-non-callable, unresolved-attribute]

    for transformer_block, prev_transformer_block in zip(
        reversed_transformer_blocks, prev_transformer_blocks
    ):
        if prev_transformer_block is not None:
            if prev_transformer_block.moe_enabled:
                transformer_block.set_modules_to_backward_prefetch(
                    [prev_transformer_block, prev_transformer_block.moe.experts]
                )
            else:
                transformer_block.set_modules_to_backward_prefetch(
                    [prev_transformer_block]
                )
        elif tok_embeddings is not None:
            transformer_block.set_modules_to_backward_prefetch([tok_embeddings])


def disable_fsdp_gradient_division(model: nn.Module) -> None:
    """Disable FSDP's automatic gradient division for all FSDP modules.

    Sets gradient_divide_factor=1.0 so gradient scaling can be handled manually (e.g., by normalizing loss with global token count).
    """
    for module in model.modules():
        if isinstance(module, FSDPModule):
            module.set_gradient_divide_factor(1.0)
