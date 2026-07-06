import math
import os
import time
import typing
import warnings
from typing import Callable, List, Optional, Union, Dict, Any
import inspect
import numpy as np
from typing import Tuple, Dict
import torch
import torch.nn.functional as F
from accelerate.utils import gather_object
# 在 import 部分之前或之后添加这些函数定义

def clip_by_value(x, min_val, max_val):
    """Clips tensor values between min and max"""
    return torch.clamp(x, min_val, max_val)

def entropy_from_logits(logits):
    """Calculate entropy from logits."""
    pd = torch.nn.functional.softmax(logits, dim=-1)
    entropy = torch.logsumexp(logits, dim=-1) - torch.sum(pd * logits, dim=-1)
    return entropy

def logprobs_from_logits(logits, labels):
    """Calculate log probabilities from logits."""
    logp = torch.nn.functional.log_softmax(logits, dim=-1)
    logpy = torch.gather(logp, dim=2, index=labels.unsqueeze(-1)).squeeze(-1)
    return logpy

def masked_mean(values, mask, axis=None):
    """Compute mean of tensor with a masked values."""
    if axis is not None:
        return (values * mask).sum(axis=axis) / mask.sum(axis=axis)
    else:
        return (values * mask).sum() / mask.sum()

def masked_var(values, mask, unbiased=True):
    """Compute variance of tensor with a masked values."""
    mean = masked_mean(values, mask)
    centered_values = values - mean
    variance = masked_mean(centered_values.pow(2), mask)
    if unbiased:
        mask_sum = mask.sum()
        if mask_sum > 1:
            variance = variance * mask_sum / (mask_sum - 1)
    return variance

def flatten_dict(nested_dict, parent_key='', sep='/'):
    """Flatten a nested dictionary."""
    items = []
    for k, v in nested_dict.items():
        new_key = parent_key + sep + k if parent_key else k
        if isinstance(v, dict):
            items.extend(flatten_dict(v, new_key, sep=sep).items())
        else:
            items.append((new_key, v))
    return dict(items)
from trl.models import PreTrainedModelWrapper
#from trl.trainer import BaseTrainer
# 修复：取消注释KL控制器导入，原版本中这些导入被注释掉了
from trl.trainer import AdaptiveKLController, FixedKLController
from trl.models import create_reference_model
from contextlib import nullcontext
from accelerate import Accelerator
from accelerate.utils import ProjectConfiguration
from transformers import DataCollatorForLanguageModeling
from torch.optim import Adam
from packaging import version


class GRPOTrainer:
    def __init__(
        self,
        config,
        model: Optional[PreTrainedModelWrapper] = None,
        ref_model: Optional[PreTrainedModelWrapper] = None,
        tokenizer: Optional[Any] = None,
        dataset: Optional[Union[torch.utils.data.Dataset, "Dataset"]] = None,
        optimizer: Optional[torch.optim.Optimizer] = None,
        data_collator: Optional[typing.Callable] = None,
        num_shared_layers: Optional[int] = None,
        lr_scheduler: Optional[torch.optim.lr_scheduler._LRScheduler] = None,
        training_data_collator: Optional[typing.Callable] = None,
    ):
        # BaseTrainer only stores config
       # super().__init__(config)
        self.config = config
        # Import inside __init__ to avoid top-level dependency issues
        from transformers import set_seed, PreTrainedTokenizerBase, PreTrainedModel
        from datasets import Dataset
        # 修复：移除SUPPORTED_ARCHITECTURES导入，因为新版本TRL中不再可用
        # from trl.models.modeling_value_head import SUPPORTED_ARCHITECTURES  
        from trl.import_utils import is_xpu_available, is_npu_available
        # 修复：只导入RunningMoments，移除不再可用的unwrap_model_for_generation
        from trl.trainer.utils import RunningMoments

        set_seed(config.seed)

        # Step 0: 参数校验
        if not isinstance(tokenizer, (PreTrainedTokenizerBase)):
            raise ValueError(f"tokenizer must be a PreTrainedTokenizerBase, got {type(tokenizer)}")
        
        # 修复：使用更灵活的模型验证，替代不再可用的SUPPORTED_ARCHITECTURES检查
        # Check if model is a valid transformer model (including TRL value head models)
        model_type = type(model).__name__
        if not (hasattr(model, 'generate') and hasattr(model, 'forward')):
            raise ValueError(f"model must have generate and forward methods, got {type(model)}")
        
        #if not isinstance(model, SUPPORTED_ARCHITECTURES):
        #    raise ValueError(f"model must be in SUPPORTED_ARCHITECTURES, got {type(model)}")
        
        # 修复：添加value head支持检查函数
        # Check if model supports value head (has the required attributes)
        def supports_value_head(model):
            return hasattr(model, 'v_head') or hasattr(model, 'value_head') or 'ValueHead' in model.__class__.__name__

        # Step 1: 初始化 Accelerator
        self.accelerator = Accelerator(
            log_with=config.log_with,
            gradient_accumulation_steps=config.gradient_accumulation_steps,
            project_config=ProjectConfiguration(**config.project_kwargs),
            **config.accelerator_kwargs,
        )

        # 运行时变量
        config.world_size = self.accelerator.num_processes
        config.global_backward_batch_size = config.backward_batch_size * config.world_size
        config.global_batch_size = config.batch_size * config.world_size

        self.model = model
        self.is_encoder_decoder = hasattr(self.model, "is_encoder_decoder")
        self.is_peft_model = getattr(self.model, "is_peft_model", False)
        config.is_encoder_decoder = self.is_encoder_decoder
        config.is_peft_model = self.is_peft_model

        # 日志追踪器
        is_using_tensorboard = config.log_with is not None and config.log_with == "tensorboard"
        self.accelerator.init_trackers(
            config.tracker_project_name,
            config=dict(trl_grpo_trainer_config=config.to_dict()) if not is_using_tensorboard else config.to_dict(),
            init_kwargs=config.tracker_kwargs,
        )
        self.is_using_text_environment = getattr(config, "use_text_environment", False)

        # Reference Model 处理
        # 修复：使用更灵活的参考模型验证，替代不再可用的SUPPORTED_ARCHITECTURES检查
        if ref_model is not None and hasattr(ref_model, 'generate') and hasattr(ref_model, 'forward'):
            self.ref_model = ref_model
            if num_shared_layers is not None:
                warnings.warn("num_shared_layers ignored when ref_model is provided.", UserWarning)
        elif ref_model is None and not self.is_peft_model:
            self.ref_model = create_reference_model(self.model, num_shared_layers=num_shared_layers)
        elif self.is_peft_model:
            self.ref_model = None
        else:
            raise ValueError(f"Invalid ref_model type: {type(ref_model)}")

        self.optional_peft_ctx = (
            self.accelerator.unwrap_model(self.model).pretrained_model.disable_adapter
            if self.is_peft_model
            else nullcontext
        )

        self.tokenizer = tokenizer

        # 数据集处理
        if dataset is not None and not (isinstance(dataset, (torch.utils.data.Dataset, Dataset))):
            raise ValueError("dataset must be a torch.utils.data.Dataset or datasets.Dataset")
        self.dataset = dataset
        if self.dataset is not None:
            self.dataloader = self.prepare_dataloader(self.dataset, data_collator)
        elif self.dataset is None and self.accelerator.num_processes > 1:
            warnings.warn("No dataset provided in multi-GPU setting...", UserWarning)
            self.dataloader = None
        else:
            self.dataloader = None

        # 数据 collator
        if training_data_collator is None:
            self.data_collator = DataCollatorForLanguageModeling(self.tokenizer, mlm=False)
        else:
            self.data_collator = training_data_collator

        # Optimizer
        if optimizer is None:
            self.optimizer = Adam(
                filter(lambda p: p.requires_grad, self.model.parameters()),
                lr=self.config.learning_rate,
            )
        else:
            self.optimizer = optimizer

        # LR Scheduler
        self.lr_scheduler = lr_scheduler
        if self.lr_scheduler is not None:
            lr_scheduler_class = (
                torch.optim.lr_scheduler._LRScheduler
                if not self._is_torch_greater_2_0()
                else torch.optim.lr_scheduler.LRScheduler
            )
            if not isinstance(self.lr_scheduler, lr_scheduler_class):
                raise ValueError("Invalid lr_scheduler type")

        # KL Controller
        if self.config.adap_kl_ctrl:
            self.kl_ctl = AdaptiveKLController(self.config.init_kl_coef, self.config.target, self.config.horizon)
        else:
            self.kl_ctl = FixedKLController(self.config.init_kl_coef)

        # 梯度检查点 & 输入梯度
        if config.gradient_checkpointing:
            self.model.gradient_checkpointing_enable()
            if hasattr(self.model, "enable_input_require_grads"):
                self.model.enable_input_require_grads()
            else:
                def make_inputs_require_grad(module, input, output):
                    output.requires_grad_(True)
                self.model.pretrained_model.get_input_embeddings().register_forward_hook(make_inputs_require_grad)

        # Prepare with Accelerator
        prepare_args = [self.model, self.optimizer]
        if self.dataloader is not None:
            prepare_args.append(self.dataloader)
        if self.lr_scheduler is not None:
            prepare_args.append(self.lr_scheduler)

        prepared = self.accelerator.prepare(*prepare_args)
        self.model = prepared[0]
        self.optimizer = prepared[1]
        idx = 2
        if self.dataloader is not None:
            self.dataloader = prepared[idx]
            idx += 1
        if self.lr_scheduler is not None:
            self.lr_scheduler = prepared[idx]

        # Reference model prepare
        is_deepspeed_used = (
            self.accelerator.distributed_type == "DEEPSPEED"
            and hasattr(self.accelerator.state, "deepspeed_plugin")
        )
        if is_deepspeed_used:
            if not self.is_peft_model and not (
                getattr(self.ref_model.pretrained_model, "is_loaded_in_8bit", False)
                or getattr(self.ref_model.pretrained_model, "is_loaded_in_4bit", False)
            ):
                self.ref_model = self._prepare_deepspeed(self.ref_model)
        else:
            if self.ref_model is not None:
                self.ref_model = self.accelerator.prepare(self.ref_model)

        # 分布式标志
        self.is_distributed = self.accelerator.num_processes > 1

        # 训练状态
        self.current_step = 0

        # Hub 推送
        if config.push_to_hub_if_best_kwargs:
            if "repo_id" not in config.push_to_hub_if_best_kwargs:
                raise ValueError("repo_id required for push_to_hub")
            self.push_to_hub_kwargs = config.push_to_hub_if_best_kwargs
            self.compare_step = 0
            self.highest_reward = torch.tensor(-float("inf"))

        # 设备设置
        if not getattr(self.model, "is_sequential_parallel", False):
            self.current_device = self.accelerator.device
        else:
            if is_xpu_available():
                self.current_device = torch.device("xpu:0")
            elif is_npu_available():
                self.current_device = torch.device("npu:0")
            else:
                self.current_device = torch.device("cuda:0")

        # 缓存优化
       # PPODecorators.optimize_device_cache = self.config.optimize_device_cache

        # RunningMoments for score scaling
        self.running = RunningMoments(self.accelerator)

        # GRPO 核心参数
        self.group_size = getattr(self.config, "group_size", 8)
        if self.group_size <= 1:
            raise ValueError("group_size must be >= 2 for GRPO")

    def _is_torch_greater_2_0(self) -> bool:
        import torch
        return version.parse(torch.__version__) >= version.parse("2.0")

    def gather_stats(self, stats):
        import torch.distributed as dist
        if not dist.is_initialized():
            return stats
        dist.barrier()
        for k, v in stats.items():
            if isinstance(v, torch.Tensor):
                dist.all_reduce(v.to(self.accelerator.device), dist.ReduceOp.SUM)
                v /= self.accelerator.num_processes
            stats[k] = v
        return stats

    def _filter_kwargs(self, kwargs, target_func):
        return {k: v for k, v in kwargs.items() if k in inspect.signature(target_func).parameters.keys()}

    def prepare_dataloader(self, dataset: Union[torch.utils.data.Dataset, "Dataset"], data_collator=None):
        dataloader = torch.utils.data.DataLoader(
            dataset,
            batch_size=self.config.batch_size,
            collate_fn=data_collator,
            shuffle=True,
            drop_last=True,
        )
        return dataloader

    def _set_signature_columns_if_needed(self):
        if self._signature_columns is None:
            signature = inspect.signature(self.model.forward)
            self._signature_columns = list(signature.parameters.keys())
            self._signature_columns += ["label", "query", "response"]

    def _remove_unused_columns(self, dataset: "Dataset"):
        if not self.config.remove_unused_columns:
            return dataset
        self._set_signature_columns_if_needed()
        signature_columns = self._signature_columns
        ignored_columns = list(set(dataset.column_names) - set(signature_columns))
        columns = [k for k in signature_columns if k in dataset.column_names]

        if version.parse(__import__("datasets").__version__) < version.parse("1.4.0"):
            dataset.set_format(
                type=dataset.format["type"],
                columns=columns,
                format_kwargs=dataset.format["format_kwargs"],
            )
            return dataset
        else:
            return dataset.remove_columns(ignored_columns)

    def prepare_model_inputs(self, queries: torch.Tensor, responses: torch.Tensor):
        if self.is_encoder_decoder:
            input_data = self.data_collator(
                [{"input_ids": q, "attention_mask": torch.ones_like(q)} for q in queries]
            ).to(self.current_device)

            decoder_inputs = self.data_collator(
                [{"input_ids": r, "attention_mask": torch.ones_like(r)} for r in responses]
            ).to(self.current_device)

            input_data["decoder_input_ids"] = decoder_inputs["input_ids"]
            input_data["decoder_attention_mask"] = decoder_inputs["attention_mask"]
        else:
            input_ids = [torch.cat([q, r]) for q, r in zip(queries, responses)]
            input_data = self.data_collator(
                [{"input_ids": ids, "attention_mask": torch.ones_like(ids)} for ids in input_ids]
            ).to(self.current_device)

        input_data.pop("labels", None)
        return input_data

    def generate(
        self,
        query_tensor: Union[torch.Tensor, List[torch.Tensor]],
        length_sampler: Optional[Callable] = None,
        batch_size: int = 4,
        return_prompt: bool = True,
        generate_ref_response: bool = False,
        group_size: int = 1,
        **generation_kwargs,
    ):
        if group_size < 1:
            raise ValueError("group_size must be >= 1")

        policy_model = self.model
        ref_model = self.model if self.is_peft_model else self.ref_model if generate_ref_response else None

        if isinstance(query_tensor, torch.Tensor):
            if len(query_tensor.shape) == 1:
                query_tensor = [query_tensor]
            elif len(query_tensor.shape) == 2:
                query_tensor = [q for q in query_tensor]
            else:
                raise ValueError("query_tensor must be 1D or 2D tensor, or list of 1D tensors.")

        all_policy_responses = []
        # print(f"generate: Starting generation with group_size={group_size}, len(query_tensor)={len(query_tensor)}")
        for i in range(group_size):
            # print(f"generate: Group {i+1}/{group_size}")
            resp = self._generate_batched(
                policy_model,
                query_tensor,
                length_sampler=length_sampler,
                batch_size=len(query_tensor),  # Use actual query tensor length
                return_prompt=return_prompt,
                **generation_kwargs,
            )
            # print(f"generate: Got {len(resp)} responses for group {i+1}")
            all_policy_responses.append(resp)

        batch_size_actual = len(query_tensor)
        # print(f"generate: About to group responses, batch_size_actual={batch_size_actual}")
        # print(f"generate: all_policy_responses length = {len(all_policy_responses)}")
        # print(f"generate: Each policy response group length = {[len(resp) for resp in all_policy_responses]}")
        policy_responses_grouped = [
            [all_policy_responses[g][b] for g in range(group_size)]
            for b in range(batch_size_actual)
        ]
        # print(f"generate: policy_responses_grouped length = {len(policy_responses_grouped)}")
        # print(f"generate: Each grouped response length = {len(policy_responses_grouped[0]) if policy_responses_grouped else 0}")

        if generate_ref_response:
            all_ref_responses = []
            for _ in range(group_size):
                resp = self._generate_batched(
                    ref_model,
                    query_tensor,
                    length_sampler=length_sampler,
                    batch_size=len(query_tensor),  # Use actual query tensor length
                    return_prompt=return_prompt,
                    **generation_kwargs,
                )
                all_ref_responses.append(resp)

            ref_responses_grouped = [
                [all_ref_responses[g][b] for g in range(group_size)]
                for b in range(batch_size_actual)
            ]
            return policy_responses_grouped, ref_responses_grouped

        return policy_responses_grouped

    def _generate_batched(
        self,
        model: PreTrainedModelWrapper,
        query_tensors: List[torch.Tensor],
        length_sampler: Optional[Callable] = None,
        batch_size: int = 4,
        return_prompt: bool = True,#包含query
        pad_to_multiple_of: Optional[int] = None,
        remove_padding: bool = True,
        **generation_kwargs,
    ):
        if not query_tensors:
            return []
        outputs = []

        padding_side_default = self.tokenizer.padding_side
        if not self.is_encoder_decoder:
            self.tokenizer.padding_side = "left"

        batch_size = min(len(query_tensors), batch_size)
        # print(f"_generate_batched: len(query_tensors)={len(query_tensors)}, batch_size param={batch_size}, final batch_size={batch_size}")

        for i in range(0, len(query_tensors), batch_size):
            if length_sampler is not None:
                generation_kwargs["max_new_tokens"] = length_sampler()

            end_index = min(len(query_tensors), i + batch_size)
            batch = query_tensors[i:end_index]
            batch_mask = [torch.ones_like(element) for element in batch]
            inputs = {"input_ids": batch, "attention_mask": batch_mask}

            padded_inputs = self.tokenizer.pad(
                inputs,
                padding=True,
                max_length=None,
                return_tensors="pt",
            ).to(self.current_device)

            # 修复：使用accelerator.unwrap_model替代不再可用的unwrap_model_for_generation
            unwrapped_model = self.accelerator.unwrap_model(model)
            # print(f"_generate_batched: About to generate, batch size = {len(batch)}")
            generations = unwrapped_model.generate(**padded_inputs, **generation_kwargs)
            # print(f"_generate_batched: Generated {len(generations)} sequences")
            unwrapped_model = self.accelerator.unwrap_model(model)
            generations = unwrapped_model.generate(**padded_inputs, **generation_kwargs)
            # print(f"_generate_batched: Second generation, got {len(generations)} sequences")

            # 确保 generations 是 tensor（处理可能返回 GenerateOutput 的情况）
            if hasattr(generations, 'sequences'):
                generations = generations.sequences


            for generation, mask in zip(generations, padded_inputs["attention_mask"]):
                if not self.is_encoder_decoder:
                    output = generation[(1 - mask).sum():]
                else:
                    output = generation

                if not return_prompt and not self.is_encoder_decoder:
                    output = output[(mask).sum():]

                if remove_padding and self.tokenizer.eos_token_id in output:
                    pad_mask = output == self.tokenizer.eos_token_id
                    pad_start = torch.nonzero(pad_mask, as_tuple=False)[0, 0].item()
                    output = output[: pad_start + 1]

                outputs.append(output)

        self.tokenizer.padding_side = padding_side_default
        return outputs

    def _step_safety_checker(
        self,
        batch_size: int,
        queries: List[torch.LongTensor],
        responses: List[torch.LongTensor],
        scores: List[torch.FloatTensor],
        masks: Optional[List[torch.LongTensor]] = None,
    ):
        for name, tensor_list in zip(["queries", "responses", "scores"], [queries, responses, scores]):
            if not isinstance(tensor_list, list):
                raise ValueError(f"{name} must be a list of tensors - got {type(tensor_list)}")
            if len(tensor_list) == 0:
                raise ValueError(f"{name} is empty")
            if not isinstance(tensor_list[0], torch.Tensor):
                raise ValueError(f"Elements in {name} must be tensors - got {type(tensor_list[0])}")
            if batch_size is not None and len(tensor_list) != batch_size:
                raise ValueError(
                    f"Batch size ({batch_size}) does not match number of examples - but got {len(tensor_list)} for: {name}"
                )

        queries = [t.to(self.current_device) for t in queries]
        responses = [t.to(self.current_device) for t in responses]
        scores = [t.to(self.current_device) for t in scores]
        masks = [t.to(self.current_device) for t in masks] if masks is not None else None

        for i, score in enumerate(scores):
            if score.dim() > 1:
                raise ValueError(f"Scores must be 1-dimensional - got {score.dim()}")
            elif score.dim() == 1:
                scores[i] = score.squeeze()

        return queries, responses, scores, masks

   # @PPODecorators.empty_device_cache()
    def step(
    self,
    queries: List[torch.LongTensor],
    responses: List[torch.LongTensor],
    scores: List[torch.FloatTensor],
    response_masks: Optional[List[torch.LongTensor]] = None,
    batch: Optional[dict] = None,
    im_config: Optional[dict] = None,
    icpo_config: Optional[dict] = None,#新增的ICPO系数
    ):
        """
        GRPO/ICPO 单步更新。

        Args:
            queries:      [B] prompt tensor 列表
            responses:    [B * group_size] 展平的回复列表
            scores:       [B * group_size] 验证奖励打分
            response_masks: 可选 response mask
            batch:        原始 batch（用于日志）
            im_config:    内在奖励配置（保留兼容）
            icpo_config:  ICPO 配置 dict，包含字段：
                          - use_icpo (bool)  是否启用，默认 False
                          - delta    (float) 温度系数，默认 0.4
                          - tau      (float) 截断系数，默认 2.0
                          - omega    (float) 当前步权重（由调用方按调度计算后传入）
        """
        batch_size = len(queries)
        total_samples = len(responses)
        group_size = self.config.group_size

        if total_samples != batch_size * group_size:
            raise ValueError(f"Total responses ({total_samples}) must equal batch_size ({batch_size}) * group_size ({group_size})")

        # Expand queries to match responses length
        queries_expanded = [q for q in queries for _ in range(group_size)]

        # Safety check
        queries_expanded, responses, scores, response_masks = self._step_safety_checker(
            total_samples, queries_expanded, responses, scores, response_masks
        )
        scores = torch.stack(scores).to(self.current_device)  # [B * group_size]

        # Optional: score scaling/clipping
        if self.config.use_score_scaling:
            scores_mean, scores_std = self.running.update(scores)
            eps = torch.finfo(scores.dtype).eps
            scale = self.running.std.to(scores.device).to(scores.dtype) + eps
            if self.config.use_score_norm:
                scores = (scores - self.running.mean.to(scores.device)) / scale
            else:
                scores = scores / scale

        if self.config.score_clip is not None:
            scores = torch.clip(scores, -self.config.score_clip, self.config.score_clip)

        timing = {}
        t0 = time.time()

        # Prepare model inputs
        model_inputs = self.prepare_model_inputs(queries_expanded, responses)

        # Distributed padding
        if self.is_distributed:
            pad_first = self.tokenizer.padding_side == "left"
            model_inputs["input_ids"] = self.accelerator.pad_across_processes(
                model_inputs["input_ids"], dim=1, pad_index=self.tokenizer.pad_token_id, pad_first=pad_first
            )
            model_inputs["attention_mask"] = self.accelerator.pad_across_processes(
                model_inputs["attention_mask"], dim=1, pad_index=0, pad_first=pad_first
            )

        # Forward pass to get logprobs (these are OLD logprobs, before any update)
        with torch.no_grad():
            all_logprobs, _, masks = self.batched_forward_pass(
                self.model, queries_expanded, responses, model_inputs, response_masks=response_masks
            )


            with self.optional_peft_ctx():
                ref_logprobs, _, _ = self.batched_forward_pass(
                    self.model if self.is_peft_model else self.ref_model,
                    queries_expanded, responses, model_inputs
                )

        # ICPO 奖励融合（在计算 advantage 之前修正 scores）
        icpo_stats = {}
        if icpo_config is not None and icpo_config.get("use_icpo", False):
            scores, icpo_stats = self.apply_icpo_rewards(
                scores=scores,
                logprobs=all_logprobs,
                masks=masks,
                delta=icpo_config.get("delta", 0.4),
                tau=icpo_config.get("tau", 2.0),
                zero_reward_floor=icpo_config.get("zero_reward_floor", 0.03),
                all_zero_group_only=icpo_config.get("all_zero_group_only", False),
                all_zero_floor_scale=icpo_config.get("all_zero_floor_scale", 1.0),
                nonzero_group_scale=icpo_config.get("nonzero_group_scale", 1.0),
                omega=icpo_config.get("omega", 1.0),
            )

        # 计算 GRPO advantage
        final_advantages, per_response_kl = self.compute_grpo_advantages(
            scores=scores,
            logprobs=all_logprobs,
            ref_logprobs=ref_logprobs,
            masks=masks
        )  # both [B * group_size]

        # --- Training Loop: Clipped PPO policy update ---
        all_stats = []
        early_stop = False

        for _ in range(self.config.ppo_epochs):
            if early_stop:
                break

            indices = np.random.permutation(total_samples)
            for start in range(0, total_samples, self.config.mini_batch_size):
                end = min(start + self.config.mini_batch_size, total_samples)
                mb_inds = indices[start:end]

                mb_queries = [queries_expanded[i] for i in mb_inds]
                mb_responses = [responses[i] for i in mb_inds]
                mb_response_masks = [response_masks[i] for i in mb_inds] if response_masks else None

                mb_model_inputs = self.prepare_model_inputs(mb_queries, mb_responses)

                # ✅ Forward current policy on MINIBATCH to get NEW logprobs AND logits
                new_logprobs, new_logits, mb_masks_out = self.batched_forward_pass(
                    self.model,
                    mb_queries,              # ✅ minibatch queries
                    mb_responses,            # ✅ minibatch responses
                    mb_model_inputs,         # ✅ minibatch inputs
                    response_masks=mb_response_masks,  # ✅ minibatch masks
                    return_logits=True       # ✅ request logits
                )

                # Get OLD logprobs and corresponding masks/advantages (already computed earlier)
                mb_old_logprobs = all_logprobs[mb_inds]      # [mb_size, T]
                #mb_masks_out = masks[mb_inds]                # [mb_size, T]
                mb_ref_logprobs = ref_logprobs[mb_inds][:, :new_logprobs.shape[1]]
                mb_advantages = final_advantages[mb_inds]    # [mb_size]
                

                # ✅ Now compute loss — but you need to update clipped_ppo_loss to accept logits!
                # print(f"DEBUG: new_logprobs shape: {new_logprobs.shape}")
                # print(f"DEBUG: old_logprobs shape: {mb_old_logprobs.shape}")
                # print(f"DEBUG: mb_masks_out shape: {mb_masks_out.shape}")
                # print(f"DEBUG: advantages shape: {mb_advantages.shape}")
                
                # Align tensor sizes if needed
                if new_logprobs.shape[1] != mb_old_logprobs.shape[1]:
                    # Truncate old_logprobs to match new_logprobs sequence length
                    mb_old_logprobs = mb_old_logprobs[:, :new_logprobs.shape[1]]
                    # print(f"DEBUG: Truncated old_logprobs to shape: {mb_old_logprobs.shape}")
                
                loss, stats_dict = self.clipped_ppo_loss(
                    new_logprobs=new_logprobs,
                    old_logprobs=mb_old_logprobs,
                    ref_logprobs=mb_ref_logprobs,
                    advantages=mb_advantages,
                    mask=mb_masks_out,
                    new_logits=new_logits,
                    eps_clip=getattr(self.config, "cliprange", 0.2),
                       # 👈 新增参数
                    #per_response_kl=per_response_kl[mb_inds],
                )
                self.accelerator.backward(loss)

                if self.config.max_grad_norm is not None:
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.config.max_grad_norm)

                self.optimizer.step()
                self.optimizer.zero_grad()
                current_step_stats = {
                    "loss": stats_dict["loss/total"],
                    "loss/policy": stats_dict["loss/policy"],
                    "loss/kl": stats_dict["loss/kl"],
                    "loss/entropy": stats_dict["loss/entropy"],
                    "logprob_mean": (new_logprobs * mb_masks_out).sum(dim=1).mean().item(),
                    "advantage_mean": mb_advantages.mean().item(),
                    "kl_mean": stats_dict["loss/kl"] / (self.kl_ctl.value + 1e-8), # 还原回 KL 值
                    "ratio_mean": stats_dict["policy/ratio_mean"],
                    "clipfrac": stats_dict["policy/clipfrac"],
                }
                all_stats.append(current_step_stats) # 只添加一次

            # Early stopping based on KL
            if self.config.early_stopping and all_stats:
                recent_stats = all_stats[-(len(indices) // self.config.mini_batch_size):]
                avg_kl = np.mean([s["kl_mean"] for s in recent_stats])
                if avg_kl > self.config.kl_threshold:
                    early_stop = True

        def mean_stat(key):
            return np.mean([s[key] for s in all_stats]) if all_stats else 0.0

        train_stats = {
            "loss/total": mean_stat("loss"),
            "objective/logprob": mean_stat("logprob_mean"),
            "objective/advantage": mean_stat("advantage_mean"),
            "objective/kl": mean_stat("kl_mean"),
            "policy/ratio_mean": mean_stat("ratio_mean"),
            "policy/clipfrac": mean_stat("clipfrac"),
        }

        # Final stats
        stats = {
            "scores/mean": scores.mean().item(),
            "scores/std": scores.std().item(),
            "advantages/mean": final_advantages.mean().item(),
            "advantages/std": final_advantages.std().item(),
            "kl/coef": self.kl_ctl.value,
            "kl/mean": per_response_kl.mean().item(),
            "timing/total": time.time() - t0,
        }
        stats.update(train_stats)
        stats.update(icpo_stats)  # ICPO 专属指标（空 dict 则无影响）

        # Update KL controller
        self.kl_ctl.update(per_response_kl.mean().item(), total_samples)

        # Step LR scheduler
        if self.lr_scheduler is not None:
            self.lr_scheduler.step()

        return stats
    #@PPODecorators.empty_device_cache()
    def batched_forward_pass(
        self,
        model: PreTrainedModelWrapper,
        queries: torch.Tensor,
        responses: torch.Tensor,
        model_inputs: dict,
        return_logits: bool = False,
        response_masks: Optional[torch.Tensor] = None,
    ):
        bs = len(queries)
        fbs = self.config.mini_batch_size
        all_logprobs = []
        all_logits = []
        all_masks = []

        model.eval()

        for i in range(math.ceil(bs / fbs)):
            input_kwargs = {key: value[i * fbs : (i + 1) * fbs] for key, value in model_inputs.items()}
            query_batch = queries[i * fbs : (i + 1) * fbs]
            response_batch = responses[i * fbs : (i + 1) * fbs]
            if response_masks is not None:
                response_masks_batch = response_masks[i * fbs : (i + 1) * fbs]

            outputs = model(**input_kwargs)
            logits = outputs.logits if hasattr(outputs, "logits") else outputs[0]

            if self.is_encoder_decoder:
                input_ids = input_kwargs["decoder_input_ids"]
                attention_mask = input_kwargs["decoder_attention_mask"]
            else:
                input_ids = input_kwargs["input_ids"]
                attention_mask = input_kwargs["attention_mask"]

            logprobs = logprobs_from_logits(logits[:, :-1, :], input_ids[:, 1:])
            masks = torch.zeros_like(attention_mask)
            masks[:, :-1] = attention_mask[:, 1:]

            for j in range(len(query_batch)):
                if self.is_encoder_decoder:
                    start = 1
                    end = attention_mask[j, :].sum() - 1
                else:
                    start = len(query_batch[j]) - 1
                    if attention_mask[j, 0] == 0:
                        start += attention_mask[j, :].nonzero()[0][0]
                    end = start + len(response_batch[j])

                masks[j, :start] = 0
                masks[j, end:] = 0
                if response_masks is not None:
                    masks[j, start:end] = masks[j, start:end] * response_masks_batch[j]

            if return_logits:
                all_logits.append(logits)
            else:
                del logits

            all_logprobs.append(logprobs)
            all_masks.append(masks)

        return (
            torch.cat(all_logprobs),
            torch.cat(all_logits)[:, :-1] if return_logits else None,
            torch.cat(all_masks)[:, :-1],
        )

    # def compute_grpo_advantages(self, scores, logprobs, ref_logprobs, masks):
    #     """
    #     scores: [B * G] - RM打分
    #     logprobs: [B * G, T] - 当前模型logprobs
    #     ref_logprobs: [B * G, T] - 参考模型logprobs
    #     masks: [B * G, T] - Mask
    #     """
    #     # 1. 计算 KL 散度 (Token 级别)
    #     # GRPO 论文建议将 KL 惩罚项放在优势计算中
    #     # KL[t] = exp(log_ref - log_new) - (log_ref - log_new) - 1
    #     kl_tokenwise = torch.exp(ref_logprobs - logprobs) - (ref_logprobs - logprobs) - 1
        
    #     # 将每条回复的 KL 求和或取均值，作为惩罚项减去 score
    #     per_token_kl = kl_tokenwise * masks
    #     per_response_kl = per_token_kl.sum(dim=1) / masks.sum(dim=1) # [B*G]
        
    #     # 2. 组内归一化 (核心逻辑)
    #     # 假设输入的 scores 顺序是 [Q1R1, Q1R2, ..., Q1RG, Q2R1, ...]
    #     bg = scores.size(0)
    #     b = bg // self.group_size
    #     g = self.group_size
        
    #     # 调整维度为 [B, G] 进行组内操作
    #     grouped_scores = (scores - self.kl_ctl.value * per_response_kl).view(b, g)
        
    #     mean = grouped_scores.mean(dim=1, keepdim=True)
    #     std = grouped_scores.std(dim=1, keepdim=True) + 1e-8
        
    #     # 优势 A = (r - mean) / std
    #     advantages = (grouped_scores - mean) / std # [B, G]
        
    #     # 展平回 [B * G] 方便后续 batch 处理
    #     return advantages.view(-1), per_response_kl
    def compute_grpo_advantages(self, scores, logprobs, ref_logprobs, masks):
            """
            符合 DeepSeek-R1 原文：仅对原始 Reward 进行组内归一化。
            同时计算初始 KL 用于训练起始阶段的监控。
            """
            # 1. 组内归一化核心逻辑
            bg = scores.size(0)
            b = bg // self.group_size
            g = self.group_size
            
            grouped_scores = scores.view(b, g)
            mean = grouped_scores.mean(dim=1, keepdim=True)
            std = grouped_scores.std(dim=1, keepdim=True) + 1e-8
            
            # 优势 A = (r - mean) / std (此处不含 KL 梯度)
            advantages = (grouped_scores - mean) / std 
            
            # 2. 计算初始 KL (仅用于监控，不参与此处的优势计算)
            with torch.no_grad():
                # 使用论文公式 (2) 的稳定版 KL: exp(ref - old) - (ref - old) - 1
                kl_tokenwise = torch.exp(ref_logprobs - logprobs) - (ref_logprobs - logprobs) - 1
                per_token_kl = kl_tokenwise * masks
                per_response_kl = per_token_kl.sum(dim=1) / (masks.sum(dim=1) + 1e-8)
                
            return advantages.view(-1).detach(), per_response_kl.detach()

    # ── ICPO：内在置信度偏好优势分 ─────────────────────────────────────────────────
    def compute_preference_scores(
        self,
        logprobs: torch.FloatTensor,  # [B*G, T]
        masks: torch.LongTensor,      # [B*G, T]
        delta: float = 0.4,
    ) -> torch.FloatTensor:           # [B*G]
        """
        基于组内生成概率的偏好优势分。       
        """
        B_G = logprobs.shape[0]
        G = self.group_size
        B = B_G // G

        # 序列级对数概率（有效长度归一化，避免长度偏差）
        eff_len = masks.sum(dim=1).clamp(min=1).float()          # [B*G]
        seq_lp = (logprobs * masks).sum(dim=1) / eff_len         # [B*G], 均为负数

        seq_lp_grouped = seq_lp.view(B, G)                       # [B, G]
        sp = torch.zeros(B, G, device=logprobs.device, dtype=logprobs.dtype)

        for b in range(B):
            lp = seq_lp_grouped[b]                               # [G]

            # 升序排列：index 0 = 最低置信度（最负的 logprob）
            order = torch.argsort(lp)                            # [G], ascending

            # o_G：最高置信度（最大 logprob，值最接近 0）
            log_p_oG = lp[order[-1]]                             # scalar，负数

            for rank_k in range(G):
                k = order[rank_k].item()
                lp_k = lp[k]                                     # 负数

                # 第一项：对所有 o_j（比 o_k 置信度高）求和
                # δ·(logπ(o_j)/logπ(o_k))  两者均为负 → 比值为正
                first = 0.0
                for rank_j in range(rank_k + 1, G):
                    j = order[rank_j].item()
                    lp_j = lp[j]                                 # 负数，但 |lp_j| < |lp_k|
                    first += delta * (lp_j.item() / lp_k.item())

                # 第二项：-δ·logπ(o_G)  log_p_oG 为负 → 第二项为正
                second = -delta * log_p_oG.item()

                sp[b, k] = first + second

        return sp.view(-1)                                       # [B*G]

    @staticmethod
    def icpo_omega_schedule(
        current_step: int,
        total_steps: int,
        max_omega: float = 1.0,
        min_omega: float = 0.0,
        warmup_ratio: float = 0.4,
    ) -> float:
        """
        ICPO 论文 §3.4 Warmup-Decay 权重调度。

        阶段一 [0, warmup_ratio)：反余弦增长，0 → max_omega
        阶段二 [warmup_ratio, 1]  ：线性衰减，max_omega → min_omega
        """
        ratio = current_step / max(total_steps, 1)
        if ratio < warmup_ratio:
            # 反余弦：从 0 到 max_omega
            t = ratio / warmup_ratio
            return max_omega * (1.0 - math.cos(math.pi * t)) / 2.0
        else:
            # 线性衰减：从 max_omega 到 min_omega
            t = (ratio - warmup_ratio) / (1.0 - warmup_ratio + 1e-8)
            return max_omega - (max_omega - min_omega) * t

    def apply_icpo_rewards(
        self,
        scores: torch.FloatTensor,   # [B*G] verifiable reward
        logprobs: torch.FloatTensor, # [B*G, T]
        masks: torch.LongTensor,     # [B*G, T]
        delta: float = 0.4,
        tau: float = 2.0,
        zero_reward_floor: float = 0.03,
        all_zero_group_only: bool = False,
        all_zero_floor_scale: float = 1.0,
        nonzero_group_scale: float = 1.0,
        omega: float = 1.0,
    ) -> tuple:
        """
        将偏好优势分融合进外部可验证奖励，返回修正后的奖励与调试信息。
        """
        sp = self.compute_preference_scores(logprobs, masks, delta=delta)  # [B*G]

        # 截断上限：基于每个 response 自身的验证奖励量级
        zero_reward_floor = torch.full_like(scores, zero_reward_floor)
        group_scale = torch.ones_like(scores)
        if all_zero_group_only:
            G = self.group_size
            B = scores.numel() // G
            grouped_scores = scores.view(B, G)
            all_zero_groups = (grouped_scores.abs().sum(dim=1) == 0).repeat_interleave(G)
            zero_reward_floor = torch.where(
                all_zero_groups,
                zero_reward_floor * all_zero_floor_scale,
                zero_reward_floor,
            )
            group_scale = torch.where(
                all_zero_groups,
                group_scale,
                group_scale * nonzero_group_scale,
            )
        clip_upper = torch.where(
            scores.abs() > 0,
            scores.abs() / (tau + 1e-8),
            zero_reward_floor,
        )                                                                  # [B*G]
        sp_clipped = torch.minimum(sp, clip_upper) * group_scale            # [B*G]

        r_final = scores + omega * sp_clipped                              # [B*G]

        icpo_stats = {
            "icpo/sp_mean": sp.mean().item(),
            "icpo/sp_max": sp.max().item(),
            "icpo/sp_min": sp.min().item(),
            "icpo/sp_clipped_mean": sp_clipped.mean().item(),
            "icpo/all_zero_group_frac": all_zero_groups.float().mean().item() if all_zero_group_only else 0.0,
            "icpo/omega": omega,
        }
        return r_final, icpo_stats

    # def clipped_ppo_loss(self, new_logprobs, old_logprobs, advantages, mask, new_logits, eps_clip=0.2):
    #     # advantages 现在是 [MB_SIZE]，我们需要广播到 [MB_SIZE, T]
    #     # 计算 Token 级别的 Ratio
    #     log_ratio = new_logprobs - old_logprobs  # [MB, T]
    #     ratio = torch.exp(log_ratio)

    #     # 优势广播：让每一个 token 都乘上这条回复的优势值
    #     adv_broadcast = advantages.unsqueeze(1) # [MB, 1]
        
    #     pg_loss1 = -adv_broadcast * ratio
    #     pg_loss2 = -adv_broadcast * torch.clamp(ratio, 1.0 - eps_clip, 1.0 + eps_clip)
        
    #     # 取 max (等价于 PPO 的 min，取决于负号)
    #     # 这里我们只针对 mask 为 1 的部分计算
    #     pg_loss = torch.max(pg_loss1, pg_loss2) 
    #     pg_loss = masked_mean(pg_loss, mask) # [scalar]

    #     # Entropy 保持 Token 级别均值
    #     entropy = masked_mean(entropy_from_logits(new_logits), mask)
    #     entropy_loss = -self.config.entropy_coef * entropy

    #     total_loss = pg_loss + entropy_loss
        
    #     # ... stats 逻辑 ...
    #     stats = {
    #          "loss/policy": pg_loss.item(),
    #          "loss/entropy": entropy_loss.item(),
    #          "loss/total": total_loss.item(),
    #          "policy/ratio_mean": ratio.mean().item(),
    #         "policy/ratio_std": ratio.std().item(),
    #         "policy/advantage_mean": advantages.mean().item(),
    #          "policy/clipfrac": ((ratio < 1 - eps_clip) | (ratio > 1 + eps_clip)).float().mean().item(),
    #     }
    #     return total_loss, stats
    def clipped_ppo_loss(self, new_logprobs, old_logprobs, ref_logprobs, advantages, mask, new_logits, eps_clip=0.2):
            """
            符合论文公式 (1)：Loss = Clipped_PG + beta * KL - Entropy
            """
            # --- 1. 计算 Policy Gradient 损失 ---
            log_ratio = new_logprobs - old_logprobs
            ratio = torch.exp(log_ratio)

            adv_broadcast = advantages.unsqueeze(1) # [MB, 1]
            
            pg_loss1 = -adv_broadcast * ratio
            pg_loss2 = -adv_broadcast * torch.clamp(ratio, 1.0 - eps_clip, 1.0 + eps_clip)
            pg_loss = torch.max(pg_loss1, pg_loss2) # Minimize Loss (Maximize objective)
            pg_loss = masked_mean(pg_loss, mask)

            # --- 2. 实时计算 KL 惩罚项 (带梯度的正则项) ---
            # 必须使用 new_logprobs 确保梯度回传
            kl_tokenwise = torch.exp(ref_logprobs - new_logprobs) - (ref_logprobs - new_logprobs) - 1
            kl_loss = masked_mean(kl_tokenwise, mask) * self.kl_ctl.value

            # --- 3. Entropy 辅助损失 ---
            entropy = entropy_from_logits(new_logits)
            entropy_loss = -self.config.entropy_coef * masked_mean(entropy, mask)

            # 最终总损失
            total_loss = pg_loss + kl_loss + entropy_loss
            
            # --- 4. 详细指标记录 ---
            with torch.no_grad():
                stats = {
                    "loss/policy": pg_loss.item(),
                    "loss/kl": kl_loss.item(),
                    "loss/entropy": entropy_loss.item(),
                    "loss/total": total_loss.item(),
                    "policy/ratio_mean": ratio.mean().item(),
                    "policy/ratio_std": ratio.std().item(),
                    "policy/advantage_mean": advantages.mean().item(),
                    "policy/clipfrac": ((ratio < 1 - eps_clip) | (ratio > 1 + eps_clip)).float().mean().item(),
                }
            return total_loss, stats
    def record_step_stats(self, kl_coef: float, **data):
        mask = data.pop("masks")
        kls = data.pop("kls")
        mean_kl = kls.mean()
        mean_entropy = (-data["logprobs"] * mask).sum(dim=-1).mean()
        mean_scores = data["scores"].mean()
        std_scores = data["scores"].std()

        stats = {
            "objective/kl": mean_kl,
            "objective/kl_coef": kl_coef,
            "objective/entropy": mean_entropy,
            "grpo/mean_scores": mean_scores,
            "grpo/std_scores": std_scores,
        }

        query_lens = torch.tensor([len(q) for q in data["queries"]], dtype=torch.float)
        response_lens = torch.tensor([len(r) for r in data["responses"]], dtype=torch.float)
        stats["tokens/queries_len_mean"] = query_lens.mean().item()
        stats["tokens/responses_len_mean"] = response_lens.mean().item()

        for k, v in data.get("train_stats", {}).items():
            stats[f"grpo/{k}"] = v.item() if torch.is_tensor(v) and v.numel() == 1 else v

        return stats

    def log_stats(
        self,
        stats: dict,
        batch: dict,
        rewards: List[torch.FloatTensor],
        columns_to_log: typing.Iterable[str] = ("query", "response"),
    ):
        if not isinstance(rewards, torch.Tensor):
            rewards = torch.tensor(rewards).to(self.current_device)
        rewards = self.accelerator.gather(rewards).flatten()

        if self.accelerator.is_main_process:
            logs = {}
            if self.config.log_with == "wandb":
                import wandb
                logs.update({"game_log": wandb.Table(columns=[*columns_to_log, "reward"], rows=[])})

            logs.update(stats)
            for k, v in logs.items():
                if isinstance(v, torch.Tensor) and v.dtype == torch.bfloat16:
                    logs[k] = v.float()

            logs["env/reward_mean"] = torch.mean(rewards).item()
            logs["env/reward_std"] = torch.std(rewards).item()

            self.accelerator.log(logs, step=getattr(self, "current_step", 0))

    def _save_pretrained(self, save_directory: str) -> None:
        self.accelerator.unwrap_model(self.model).save_pretrained(save_directory)
        self.tokenizer.save_pretrained(save_directory)

    def _prepare_deepspeed(self, model: torch.nn.Module):
        deepspeed_plugin = self.accelerator.state.deepspeed_plugin
        config_kwargs = deepspeed_plugin.deepspeed_config
        import deepspeed
        model, *_ = deepspeed.initialize(model=model, config=config_kwargs)
        model.eval()
        return model
