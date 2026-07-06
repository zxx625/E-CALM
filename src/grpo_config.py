import json
import os
import sys
import warnings
from dataclasses import dataclass, field
from typing import Literal, Optional

import numpy as np
import tyro
#from trl.core import flatten_dict
#from trl.import_utils import is_wandb_available
#from trl.trainer.utils import exact_div
from typing_extensions import Annotated
# 删除这一行：from trl.core import flatten
# 尝试从新位置导入，如果失败则尝试旧位置
try:
    from transformers.integrations import is_wandb_available
except ImportError:
    try:
        from transformers.utils.import_utils import is_wandb_available
    except ImportError:
        # 如果还是找不到，手动定义一个简单的检测函数
        import importlib
        def is_wandb_available():
            return importlib.util.find_spec("wandb") is not None

try:
    from trl.trainer.utils import exact_div
except ImportError:
    # 如果 exact_div 也找不到，手动定义这个简单的函数
    def exact_div(a, b, message):
        if a % b != 0:
            raise ValueError(message)
        return a // b
# 在代码上方定义这个函数
def flatten_dict(nested_dict, parent_key='', sep='/'):
    items = []
    for k, v in nested_dict.items():
        new_key = parent_key + sep + k if parent_key else k
        if isinstance(v, dict):
            items.extend(flatten_dict(v, new_key, sep=sep).items())
        else:
            items.append((new_key, v))
    return dict(items)

JSONDict = Annotated[Optional[dict], tyro.conf.arg(metavar="JSON", constructor=json.loads)]


@dataclass
class GRPOConfig:
    """
    Configuration class for GRPOTrainer (Group Relative Policy Optimization).
    Based on PPOConfig but removes value function (critic) related fields.
    """

    # common parameters
    exp_name: str = os.path.basename(sys.argv[0])[: -len(".py")]
    """The name of this experiment (by default is the file name without the extension)"""
    seed: int = 0
    """Seed value for reproducibility"""
    log_with: Optional[Literal["wandb", "tensorboard"]] = None
    """Log with either 'wandb' or 'tensorboard'"""
    task_name: Optional[str] = None
    """Name of task to use - used only for tracking purposes"""
    model_name: Optional[str] = "gpt2"
    """Name of model to use - used only for tracking"""
    query_dataset: Optional[str] = "imdb"
    """Name of dataset to query - used only for tracking"""
    reward_model: Optional[str] = "sentiment-analysis:lvwerra/distilbert-imdb"
    """The reward model to use - used only for tracking"""
    remove_unused_columns: bool = True
    """Remove unused columns from the dataset if `datasets.Dataset` is used"""
    tracker_kwargs: JSONDict = field(default_factory=dict)
    """Keyword arguments for the tracker (e.g. wandb entity/name)"""
    accelerator_kwargs: JSONDict = field(default_factory=dict)
    """Keyword arguments for the accelerator"""
    project_kwargs: JSONDict = field(default_factory=dict)
    """Keyword arguments for the accelerator project config (e.g. logging_dir)"""
    tracker_project_name: str = "trl"
    """Name of project to use for tracking"""
    push_to_hub_if_best_kwargs: JSONDict = field(default_factory=dict)
    """Keyword arguments for pushing model to the hub during training (e.g. repo_id)"""

    # GRPO-specific hyperparameter
    group_size: int = 8
    """Number of responses per prompt to form a comparison group (must be >= 2)"""

    # KL control
    adap_kl_ctrl: bool = True
    """Use adaptive KL control, otherwise fixed"""
    init_kl_coef: float = 0.2#调至0.5或者1.0
    """Initial KL penalty coefficient"""
    kl_penalty: Literal["kl", "abs", "mse", "full"] = "kl"
    """KL penalty type: 'kl', 'abs', 'mse', or 'full'"""
    target: float = 6.0
    """Target KL divergence for adaptive control"""
    horizon: float = 10000.0
    """Horizon for adaptive KL control"""

    # Optimization
    steps: int = 20000
    """Total number of training steps"""
    learning_rate: float = 1.41e-5
    """Adam learning rate"""
    batch_size: int = 8
    """Number of prompts per training step (each prompt generates `group_size` responses)"""
    mini_batch_size: int = 128
    """Number of samples optimized in each mini-batch (total responses = batch_size * group_size)"""
    ppo_epochs: int = 4
    """Number of optimisation epochs per batch of samples"""
    gradient_accumulation_steps: int = 1
    """Number of gradient accumulation steps"""
    max_grad_norm: Optional[float] = None
    """Maximum gradient norm for clipping"""
    optimize_device_cache: bool = False
    """Optimize device cache for memory efficiency"""
    gradient_checkpointing: bool = False
    """Enable gradient checkpointing"""

    # Reward processing
    use_score_scaling: bool = False
    """Use score scaling"""
    use_score_norm: bool = False
    """Use score normalization (only if score scaling is enabled)"""
    score_clip: Optional[float] = None
    """Clip rewards/scores to this range"""
    whiten_rewards: bool = False
    """Whiten rewards before computing relative advantages"""

    # Early stopping (optional)
    early_stopping: bool = False
    """Stop early if KL diverges too much"""
    target_kl: float = 1.0
    """Threshold for early stopping based on KL"""

    # Runtime-computed fields (hidden from CLI help)
    world_size: tyro.conf.Suppress[int] = None
    """Filled at runtime: number of processes"""
    is_encoder_decoder: tyro.conf.Suppress[bool] = None
    """Filled at runtime"""
    is_peft_model: tyro.conf.Suppress[bool] = None
    """Filled at runtime"""
    backward_batch_size: tyro.conf.Suppress[int] = None
    """Filled at runtime: mini_batch_size * gradient_accumulation_steps"""
    global_backward_batch_size: tyro.conf.Suppress[int] = None
    """Effective backward batch size across all devices"""
    global_batch_size: tyro.conf.Suppress[int] = None
    """Effective total batch size across all devices"""

    entropy_coef: float = 0.0
    """Entropy regularization coefficient (usually 0 in GRPO)"""

    def __post_init__(self):
        if self.group_size < 2:
            raise ValueError(f"group_size must be >= 2, got {self.group_size}")

        self.backward_batch_size = self.mini_batch_size * self.gradient_accumulation_steps
        exact_div(
            self.batch_size,
            self.backward_batch_size,
            "`batch_size` must be divisible by `mini_batch_size * gradient_accumulation_steps`",
        )

        # Wandb check
        if self.log_with == "wandb" and not is_wandb_available():
            raise ImportError("Please install wandb: `pip install wandb`")

        # Total epochs (for logging compatibility)
        self.total_ppo_epochs = int(np.ceil(self.steps / self.batch_size))

        # Validate KL penalty
        if self.kl_penalty not in ["kl", "abs", "mse", "full"]:
            raise ValueError(f"Invalid kl_penalty: {self.kl_penalty}")

    def to_dict(self):
        output_dict = {}
        for key, value in self.__dict__.items():
            output_dict[key] = value
        return flatten_dict(output_dict)