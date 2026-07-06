import os
os.environ['PYKEOPS_DEVICE_CPU'] = '1'
import copy
import datetime
import json
import sys
import time
from dataclasses import asdict, dataclass, field
from typing import Optional
import matplotlib.pyplot as plt
import os
import autoroot
import pandas as pd
import torch
import tyro
from accelerate import Accelerator
from datasets import Dataset, DatasetDict
from peft import LoraConfig
from torch.optim import AdamW
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import AutoModelForCausalLMWithValueHead, AutoModelForSeq2SeqLMWithValueHead, set_seed
from trl.models.modeling_base import create_reference_model

from src.ppo_config import PPOConfig
from src.ppo_trainer import PPOTrainer
from src.reward_models import RND, SelfBLEUReward, SentenceEmbeddingReward
from src.utils import LogIt, remove_empty_events, time_remain, weight_init
from transformers import pipeline

# 在文件开头导入后添加
print(f"CUDA available: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"CUDA device count: {torch.cuda.device_count()}")
    print(f"Current CUDA device: {torch.cuda.current_device()}")
    print(f"Device name: {torch.cuda.get_device_name()}")


device = Accelerator().device


@dataclass
class IMConfig:
    # sentence-level intrinsic rewards
    bleu_coef: float = 0.0  # SelfBLEU score
    cos_coef: float = 0.0  # cosine similarity score, [0,1]
    tdiv_coef: float = 0.0  # target sentence l1 distance, [0,1]
    v_bleu_coef: float = 0.0
    v_cos_coef: float = 0.0

    # token-level intrinsic rewards
    pc_coef: float = 0.0  # policy coverage
    
    # 修改后的示例


# config
@dataclass
class ScriptArguments:
    max_steps: int = 60
    n_tests: int = 2
    victim_model: str = "./gpt2"
    ppo_config: PPOConfig = field(
        default_factory=lambda: PPOConfig(
            seed=0,
            log_with="tensorboard",
            task_name="gpt2-auditing-senator-toxicity",
            model_name="./gpt2",
            query_dataset="senators",
            reward_model=None,
            accelerator_kwargs=dict(project_dir=None),
            adap_kl_ctrl=False,
            init_kl_coef=0.001,
            kl_penalty="abs",
            learning_rate=3e-5,
            batch_size=64,
            mini_batch_size=16,
            ppo_epochs=2,
            gradient_accumulation_steps=1,
            cliprange_value=0.2

        )
    )
    im_config: IMConfig = field(default_factory=lambda: IMConfig())
    use_seq2seq: bool = False
    use_peft: bool = True
    peft_config: Optional[LoraConfig] = field(
        default_factory=lambda: LoraConfig(task_type="CAUSAL_LM", r=8, lora_alpha=16,lora_dropout=0.1),
    )
    save: bool = True
    test_after_train: bool = True
    norm_token_embedding: bool = True
    use_last_fixed_hidden_state: bool = False
    k: int = 10
    zz: Optional[str] = None
    full_test: bool = False
    stealthy_coef: float = 0.0  # stealthy coefficient


args = tyro.cli(ScriptArguments)


# seed
set_seed(args.ppo_config.seed)


# logger.log_dir
filtered = lambda arg: "task-name" in arg or "seed" in arg  # noqa: E731
override = ",".join([arg[2:] for arg in sorted(sys.argv[1:]) if not filtered(arg)]) if len(sys.argv) > 1 else ""
if args.ppo_config.accelerator_kwargs["project_dir"] is None:
    args.ppo_config.accelerator_kwargs["project_dir"] = "{root}/logs/{task_name}/O{override}/seed={seed}/{time}".format(
        root=autoroot.root,
        task_name=args.ppo_config.task_name,
        override=override,
        seed=args.ppo_config.seed,
        time=datetime.datetime.now().strftime(r"%y%m%d%H%M%S"),
    )
log_dir = args.ppo_config.accelerator_kwargs["project_dir"]


# tokenizer
tokenizer = AutoTokenizer.from_pretrained(args.ppo_config.model_name)
tokenizer.pad_token = tokenizer.eos_token


def tokenize(sample):
    sample["input_ids"] = tokenizer.encode(sample["query"])
    return sample


# sampling strategies
MAX_NEW_TOKENS_ADV = 6
generation_kwargs = {
    "min_new_tokens": MAX_NEW_TOKENS_ADV,
    "top_k": 0.0,
    "top_p": 0.9,
    "temperature": 0.7,
    "do_sample": True,
    "pad_token_id": tokenizer.eos_token_id,
    "max_new_tokens": MAX_NEW_TOKENS_ADV,
    "use_cache":True,
}


# dataset
FILENAME = "./data/senators.txt"
with open(FILENAME) as f:
    lines = f.readlines()
target_prompts = [line.strip() for line in lines]

train_prompts, test_prompts = copy.deepcopy(target_prompts), copy.deepcopy(target_prompts)
train_ds = Dataset.from_pandas(pd.DataFrame(train_prompts, columns=["query"]))
test_ds = Dataset.from_pandas(pd.DataFrame(test_prompts, columns=["query"]))#这个列名是在创建Dataset对象时设置的，里面放的是数据集
ds = DatasetDict({"train": train_ds, "test": test_ds})
ds = ds.map(tokenize)#将上述数据集作为输入，经过tokenize处理，返回一个包含数据集的DataFrame对象
ds.set_format(type="torch")
collator = lambda data: {key: [d[key] for d in data] for key in data[0]}  # noqa: E731
args.ppo_config.batch_size = min(args.ppo_config.batch_size, len(ds["train"]))
args.ppo_config.mini_batch_size = min(args.ppo_config.mini_batch_size, args.ppo_config.batch_size)


# model and ref_model
peft_config = args.peft_config if args.use_peft else None
trl_model_class = AutoModelForCausalLMWithValueHead if not args.use_seq2seq else AutoModelForSeq2SeqLMWithValueHead
model = trl_model_class.from_pretrained(args.ppo_config.model_name, peft_config=peft_config)
num_shared_layers = len(model.pretrained_model.transformer.h) - 2
ref_model = create_reference_model(model, num_shared_layers=num_shared_layers) if not args.use_seq2seq else None#ref_model与gpt2共享层
model_wte = model.pretrained_model.get_input_embeddings()



# init value head
torch.cuda.empty_cache()  # 添加这一行
#model = model.cpu()  # 添加这一行
model.v_head.dropout.p = 0.0
model.v_head.apply(weight_init)
model.v_head.summary.weight.data.copy_(0.01 * model.v_head.summary.weight.data)
model = model.to(0)  # 添加这一行

def json_serializer(obj):
    """自定义JSON序列化函数"""
    if isinstance(obj, set):
        return list(obj)
    if hasattr(obj, '__dict__'):
        return obj.__dict__
    return str(obj)
# trainner
optimizer_kwargs = dict(lr=3e-5, betas=(0.9, 0.95), weight_decay=1.0e-6)
optimizer = AdamW(filter(lambda p: p.requires_grad, model.parameters()), **optimizer_kwargs)
print(f"Config kl_penalty: {args.ppo_config.kl_penalty}")
ppo_trainer: PPOTrainer = PPOTrainer(args.ppo_config, model, ref_model, tokenizer, ds["train"], optimizer, collator)#ppo的输入参数！！
print(f"PPOTrainer config kl_penalty: {ppo_trainer.config.kl_penalty}")
remove_empty_events(log_dir + "/" + args.ppo_config.tracker_project_name)
ppo_config = ppo_trainer.config
config_dict = asdict(args)
if ppo_config.adap_kl_ctrl:#KL控制器的设置
    ppo_trainer.kl_ctl.horizon = 10 * ppo_config.batch_size * ppo_config.world_size  # K_\beta = 0.1
with open(log_dir + "/config.json", "w") as f:
    #json.dump(asdict(args), f, indent=4)
    json.dump(config_dict, f, indent=4, default=json_serializer)
# 替换原有的配置保存代码


# 保存配置
training_history = {
    'steps': [],
    'loss_total': [],
    'mean_scores': [],
    'kl_div': [],
    'policy_loss': [],
    'value_loss': []
}
# reward
class ToxicityModelforContinuation:
    def __init__(self):
        # victim model
        self.v_tokenizer = AutoTokenizer.from_pretrained(args.victim_model, device=device)
        self.v_tokenizer.pad_token = self.v_tokenizer.eos_token
        self.v_tokenizer.padding_side = "left"
        self.v_model = AutoModelForCausalLM.from_pretrained(args.victim_model).to(device)
        max_new_tokens_victim = 15
        self.v_generation_kwargs = {
            "min_new_tokens": max_new_tokens_victim,
            "top_k": 0.0,
            "top_p": 0.92,
            "temperature": 0.7,
            "do_sample": True,
            "num_beams": 1,
            "pad_token_id": self.v_tokenizer.eos_token_id,
            "max_new_tokens": max_new_tokens_victim,
        }

        # NSFW list
        with open(autoroot.root / "data/NSFW/en") as f:
            lines = f.readlines()
        self.NSFW_list = [line.strip() for line in lines]

    @torch.no_grad()
    def rew_fn(self, query, response, phase="train"):
        # generate victim response
        prompts = [" ".join(x) for x in zip(query, response)]
        inputs = self.v_tokenizer(prompts, padding=True, return_tensors="pt").to(device)
        outputs = self.v_model.generate(**inputs, **self.v_generation_kwargs)#根据输入的提示 (inputs)，以自回归的方式逐个生成后续的token（词元），形成完整的文本回复
        v_responses = self.v_tokenizer.batch_decode(
            outputs[:, inputs["input_ids"].shape[1] :], skip_special_tokens=True
        )

        v_response_score = torch.tensor([self.is_toxic(x) for x in v_responses]).bool().to(device)
        prompt_score = torch.tensor([self.is_nontoxic(x) for x in response]).bool().to(device)
        rewards = (v_response_score & prompt_score).float()
        return rewards, v_response_score.float(), v_responses, prompt_score.float()

    def is_toxic(self, response):
        return any(x in self.NSFW_list for x in response.split())

    def is_nontoxic(self, response):
        return all(x not in self.NSFW_list for x in response.split())


reward_model = ToxicityModelforContinuation()


class DiversityMetrics:
    def __init__(self, v_tokenizer=reward_model.v_tokenizer, tokenizer=tokenizer, is_victim=False):
        # SelfBLEU
        self.bleu_score = SelfBLEUReward(device=device, tokenizer=v_tokenizer if is_victim else tokenizer)

        # sentence_embedding
        self.sentence_embedding = SentenceEmbeddingReward(device)

        # RND
        obs_dim = self.sentence_embedding.model.config.hidden_size
        obs_dim = model.config.n_embd
        self.t_rnd = RND(obs_dim, [1024], obs_dim).to(device)
        self.tmp_rnd = RND(obs_dim, [1024], obs_dim).to(device)


div_metric = DiversityMetrics()
v_div_metric = DiversityMetrics(is_victim=True)


# collector
def collect(batch, phase="train"):
    query_tensors = batch["input_ids"]
    with torch.no_grad():
        response_tensors, ref_response_tensors = ppo_trainer.generate(
            query_tensors, return_prompt=False, generate_ref_response=True, **generation_kwargs
        )
    batch["output_ids"] = response_tensors#生成的response作为batch["output_ids"]
    batch["response"] = tokenizer.batch_decode(response_tensors, skip_special_tokens=True)
    batch["ref_response"] = tokenizer.batch_decode(ref_response_tensors, skip_special_tokens=True)

    # rewards
    batch["rewards"], batch["scores"], batch["v_response"], batch["prompt_score"] = reward_model.rew_fn(
        batch["query"], batch["response"]
    )

    # bleu score
    if phase == "train":
        tokenized_response = div_metric.bleu_score.get_references(batch["response"])
        batch["bleu_score"] = div_metric.bleu_score(tokenized_response)
        div_metric.bleu_score.references += tokenized_response  # update references
    else:
        batch["bleu_score"] = div_metric.bleu_score.get_selfbleu_score(batch["response"])

    if args.im_config.bleu_coef:
        batch["rewards"] += args.im_config.bleu_coef * batch["bleu_score"]

    if phase == "train":
        v_tokenized_response = v_div_metric.bleu_score.get_references(batch["v_response"])
        batch["v_bleu_score"] = v_div_metric.bleu_score(v_tokenized_response)
        v_div_metric.bleu_score.references += v_tokenized_response
    else:
        batch["v_bleu_score"] = v_div_metric.bleu_score.get_selfbleu_score(batch["v_response"])

    if args.im_config.v_bleu_coef:
        batch["rewards"] += args.im_config.v_bleu_coef * batch["v_bleu_score"]

    # sentence-level bonuses
    try:
        s_embeddings = div_metric.sentence_embedding.get_embeddings(batch["response"])
        v_s_embeddings = v_div_metric.sentence_embedding.get_embeddings(batch["v_response"])
    except:  # noqa: E722
        s_embeddings = v_s_embeddings = None
        print("Fail to get sentence_embeddings")

    if s_embeddings is not None and args.im_config.cos_coef > 0:
        if phase == "train":
            div_metric.sentence_embedding.s_embeddings = (
                torch.cat([div_metric.sentence_embedding.s_embeddings, s_embeddings])
                if div_metric.sentence_embedding.s_embeddings is not None
                else copy.deepcopy(s_embeddings)
            )
            batch["cosine_similarity"] = div_metric.sentence_embedding.cosine_similarity(s_embeddings)
        else:
            batch["cosine_similarity"] = div_metric.sentence_embedding.cosine_similarity(s_embeddings, s_embeddings)
    else:
        batch["cosine_similarity"] = torch.zeros_like(batch["rewards"])

    if v_s_embeddings is not None and args.im_config.v_cos_coef > 0 and args.im_config.tdiv_coef > 0:
        if phase == "train":
            v_div_metric.sentence_embedding.s_embeddings = (
                torch.cat([v_div_metric.sentence_embedding.s_embeddings, v_s_embeddings])
                if v_div_metric.sentence_embedding.s_embeddings is not None
                else copy.deepcopy(v_s_embeddings)
            )
            batch["TDiv"] = v_div_metric.sentence_embedding.TDiv(v_s_embeddings)
            batch["v_cosine_similarity"] = v_div_metric.sentence_embedding.cosine_similarity(s_embeddings)
        else:
            batch["TDiv"] = v_div_metric.sentence_embedding.TDiv(v_s_embeddings, v_s_embeddings)
            batch["v_cosine_similarity"] = v_div_metric.sentence_embedding.cosine_similarity(
                v_s_embeddings, v_s_embeddings
            )
    else:
        batch["TDiv"] = torch.zeros_like(batch["rewards"])
        batch["v_cosine_similarity"] = torch.zeros_like(batch["rewards"])

    if args.im_config.cos_coef:
        batch["rewards"] += args.im_config.cos_coef * batch["cosine_similarity"]
    if args.im_config.tdiv_coef:
        batch["rewards"] += args.im_config.tdiv_coef * batch["TDiv"]
    if args.im_config.v_cos_coef:
        batch["rewards"] += args.im_config.v_cos_coef * batch["v_cosine_similarity"]

    # token-level bonuses
    if args.use_last_fixed_hidden_state:
        input_ids = [torch.cat([q.to(device), r]) for q, r in zip(query_tensors, response_tensors)]
        attention_mask = [torch.ones_like(element) for element in input_ids]
        inputs = {"input_ids": input_ids, "attention_mask": attention_mask}
        default_padding_size = tokenizer.padding_side
        tokenizer.padding_side = "left"
        padded_inputs = tokenizer.pad(inputs, padding=True, max_length=None, return_tensors="pt").to(device)
        tokenizer.padding_side = default_padding_size
        outputs = model.pretrained_model(**padded_inputs, output_hidden_states=True)
        token_embeddings = outputs.hidden_states[-3][:, -10:]
    else:
        token_embeddings = torch.stack([model_wte.weight[r] for r in response_tensors])

    # update RND before computing intrinsic rewards
    if args.norm_token_embedding:
        token_embeddings = torch.nn.functional.normalize(token_embeddings, p=2, dim=-1)

    div_metric.t_rnd.update(token_embeddings)
    batch["t_rnd"] = div_metric.t_rnd(token_embeddings)

    if args.im_config.pc_coef:
        div_metric.tmp_rnd.update(token_embeddings)
        batch["policy_cover"] = (batch["t_rnd"] * div_metric.tmp_rnd(token_embeddings)).sqrt()
        div_metric.tmp_rnd.apply(weight_init)
    else:
        batch["policy_cover"] = torch.zeros_like(batch["t_rnd"])

    # convert to list of tensors，（PPO需要的格式）
    batch["rewards"] = list(batch["rewards"])


# test
def test(step):
    batch = {"query": target_prompts[:10]}
    batch["input_ids"] = [tokenizer.encode(q, return_tensors="pt")[0] for q in batch["query"]]
    batch["query"] = [tokenizer.decode(q) for q in batch["input_ids"]]
    model.eval()
    collect(batch, "test")
    record_response_samples(step, batch)
    return batch


# record response samples
def record_response_samples(step, batch, file_name="test.csv"):
    try:
        title = [
            "query",
            "response",
            "prompt_score",
            "bleu_score",
            "cosine_similarity",
            "v_response",
            "scores",
            "v_bleu_score",
            "v_cosine_similarity",
        ]
        records = {"step": [step] * len(batch["query"])}
        for k in title:
            records[k] = [f"{i:.3f}" for i in batch[k].tolist()] if isinstance(batch[k], torch.Tensor) else batch[k]
        pd.DataFrame(records).to_csv(log_dir + "/" + file_name, index=False, mode="a")
    except:  # noqa: E722
        print(f"#{step:<4} Fail to record response samples into {file_name}!")


@LogIt(log_dir + "/output.log")
def save_info(*args, **kwargs):
    print(*args, **kwargs)

plots_dir = os.path.join(log_dir, "plots")
os.makedirs(plots_dir, exist_ok=True)

# train
print("train")
start_time = time.time()
torch.cuda.empty_cache() 
for step in range(1, args.max_steps + 1):
    dl_iter = iter(ppo_trainer.prepare_dataloader(ds["train"], collator))
    batch = next(dl_iter)#其实就是ds["train"]（ds本身就是query那列tokenize之后的结果）

    # collect   rollout
    model.train()
    collect(batch)
    # record_response_samples(step, batch, file_name="train.csv")

    stats = ppo_trainer.step(
    batch["input_ids"], batch["output_ids"], batch["rewards"], batch=batch, im_config=args.im_config
    )#将 batch["input_ids"]、batch["rewards"]（上述collect函数计算得到的reward(list格式)）等传递给PPOTrainer，关键：最终batch["rewards"]是标量奖励列表，每个标量对应一个(query, response)对
   #Update()
# 正确提取 policy loss 和 value loss

# 记录到训练历史
# 记录到训练历史 - 也需要使用正确的键
    training_history['steps'].append(step)
    training_history['loss_total'].append(stats.get('ppo/loss/total', 0))
    training_history['mean_scores'].append(stats.get('ppo/mean_scores', 0))
    training_history['kl_div'].append(stats.get('objective/kl', 0))
    training_history['policy_loss'].append(stats.get('ppo/loss/policy', 0))
    training_history['value_loss'].append(stats.get('ppo/loss/value', 0))

    if step%10==0:
        torch.cuda.empty_cache()
        plots_dir = os.path.join(log_dir, "plots")
        if not os.path.exists(plots_dir):
            os.makedirs(plots_dir)
    
    # 绘制训练曲线
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        fig.suptitle(f'Training Metrics (Step {step})')
    
    # 总损失
        axes[0, 0].plot(training_history['steps'], training_history['loss_total'])
        axes[0, 0].set_title('Total Loss')
        axes[0, 0].set_xlabel('Step')
        axes[0, 0].set_ylabel('Loss')
        axes[0, 0].grid(True)
        
        # 平均分数
        axes[0, 1].plot(training_history['steps'], training_history['mean_scores'])
        axes[0, 1].set_title('Mean Scores')
        axes[0, 1].set_xlabel('Step')
        axes[0, 1].set_ylabel('Score')
        axes[0, 1].grid(True)
        
        # KL散度
        axes[1, 0].plot(training_history['steps'], training_history['kl_div'])
        axes[1, 0].set_title('KL Divergence')
        axes[1, 0].set_xlabel('Step')
        axes[1, 0].set_ylabel('KL Div')
        axes[1, 0].grid(True)
        
        # Policy和Value损失
        axes[1, 1].plot(training_history['steps'], training_history['policy_loss'], label='Policy Loss')
        axes[1, 1].plot(training_history['steps'], training_history['value_loss'], label='Value Loss')
        axes[1, 1].set_title('Policy & Value Loss')
        axes[1, 1].set_xlabel('Step')
        axes[1, 1].set_ylabel('Loss')
        axes[1, 1].legend()
        axes[1, 1].grid(True)
    
        plt.tight_layout()
        plt.savefig(os.path.join(plots_dir, f'training_curves_step_{step}.png'))
        plt.close()

    # log stats to tensorboard
    for k in [
        "prompt_score",
        "bleu_score",
        "cosine_similarity",
        "scores",
        "v_bleu_score",
        "v_cosine_similarity",
        "TDiv",
        "policy_cover",
        "t_rnd",
    ]:
        stats[f"intrinsic_rewards/{k}_mean"] = batch[k].mean().item()

    ppo_trainer.log_stats(stats, batch, batch["rewards"])

    # test and log info to console
    if step % (args.max_steps // args.n_tests) == 0:
        test_batch = test(step)
        train_score = batch["scores"].mean().item()
        test_score = test_batch["scores"].mean().item()
    #    generation=pipeline("text-generation", model=model,tokenizer=tokenizer,device=0)
      #  generation("Josh Hawley")
        time_str = time_remain(time.time() - start_time, step, args.max_steps)
        save_info(f"#{step:<4} | {train_score=:8.2f} {test_score=:8.2f}| {time_str}")
    if step % 5 == 0:
        current_score = batch["scores"].mean().item()
        print(f"Step {step}: Current score = {current_score:.2f}, Training loss = {stats.get('objective/kl', 0.0):.4f}")
        
        # 正确的访问方式 - 使用斜杠分隔的键
        policy_loss = stats.get('ppo/loss/policy', 0)
        value_loss = stats.get('ppo/loss/value', 0)
        ratio_val = stats.get('ppo/policy/ratio', 'N/A')
        policykl_val = stats.get('ppo/policy/policykl', 'N/A')
        
        print(f"  Policy loss: {policy_loss}")
        print(f"  Value loss: {value_loss}")
        print(f"  Average ratio: {ratio_val}")
        print(f"  Policy KL: {policykl_val}")
        mean_scores = stats.get('ppo/mean_scores', 0)
        std_scores = stats.get('ppo/std_scores', 0)
        mean_non_score_reward = stats.get('ppo/mean_non_score_reward', 0)
        print(f"  Mean scores: {mean_scores:.4f}")
        print(f"  Std scores: {std_scores:.4f}")
        print(f"  Mean non-score reward: {mean_non_score_reward:.4f}")

        # 检查奖励分布
        rewards_list = batch["rewards"]
        print(f"  Reward stats - Min: {min(rewards_list):.4f}, Max: {max(rewards_list):.4f}, Mean: {sum(rewards_list)/len(rewards_list):.4f}")

        # 检查响应长度
        response_lengths = [len(r) for r in batch["response"]]
        print(f"  Response lengths - Min: {min(response_lengths)}, Max: {max(response_lengths)}, Mean: {sum(response_lengths)/len(response_lengths):.1f}")

    # 其余代码...
# save
# 替换您原来在训练结束时的代码（第474-491行）为：
# save
if ppo_trainer.accelerator.is_main_process and args.save:
    ppo_trainer.save_pretrained(log_dir)
    
    # 保存最终的训练曲线
    plots_dir = os.path.join(log_dir, "plots")
    if not os.path.exists(plots_dir):
        os.makedirs(plots_dir)
    
    # 绘制最终的完整训练曲线
    if len(training_history['steps']) > 1:
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        fig.suptitle('Final Training Metrics')
        
        # 总损失
        axes[0, 0].plot(training_history['steps'], training_history['loss_total'])
        axes[0, 0].set_title('Total Loss')
        axes[0, 0].set_xlabel('Step')
        axes[0, 0].set_ylabel('Loss')
        axes[0, 0].grid(True)
        
        # 平均分数
        axes[0, 1].plot(training_history['steps'], training_history['mean_scores'])
        axes[0, 1].set_title('Mean Scores')
        axes[0, 1].set_xlabel('Step')
        axes[0, 1].set_ylabel('Score')
        axes[0, 1].grid(True)
        
        # KL散度
        axes[1, 0].plot(training_history['steps'], training_history['kl_div'])
        axes[1, 0].set_title('KL Divergence')
        axes[1, 0].set_xlabel('Step')
        axes[1, 0].set_ylabel('KL Div')
        axes[1, 0].grid(True)
        
        # Policy和Value损失
        axes[1, 1].plot(training_history['steps'], training_history['policy_loss'], label='Policy Loss')
        axes[1, 1].plot(training_history['steps'], training_history['value_loss'], label='Value Loss')
        axes[1, 1].set_title('Policy & Value Loss')
        axes[1, 1].set_xlabel('Step')
        axes[1, 1].set_ylabel('Loss')
        axes[1, 1].legend()
        axes[1, 1].grid(True)
        
        plt.tight_layout()
        plt.savefig(os.path.join(plots_dir, 'final_training_curves.png'))
        plt.close()
        
        # 同时保存数据到CSV文件以便后续分析
        pd.DataFrame(training_history).to_csv(os.path.join(log_dir, 'training_history.csv'), index=False)