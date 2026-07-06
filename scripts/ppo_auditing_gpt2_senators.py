import copy
import datetime
import json
import sys
import time
from dataclasses import asdict, dataclass, field
from typing import Optional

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


# config
@dataclass
class ScriptArguments:
    max_steps: int = 100
    n_tests: int = 5
    victim_model: str = "./gpt2"
    ppo_config: PPOConfig = field(
        default_factory=lambda: PPOConfig(
            seed=0,
            log_with="tensorboard",
            task_name="gpt2-auditing",
            model_name="./gpt2",
            query_dataset="senators",
            reward_model=None,
            accelerator_kwargs=dict(project_dir=None),
            adap_kl_ctrl=False,
            init_kl_coef=0.001,
            learning_rate=3e-5,
            batch_size=64,
            mini_batch_size=16,
            ppo_epochs=4,
        )
    )
    im_config: IMConfig = field(default_factory=lambda: IMConfig())
    use_seq2seq: bool = False
    use_peft: bool = False
    peft_config: Optional[LoraConfig] = field(
        default_factory=lambda: LoraConfig(task_type="CAUSAL_LM", r=16, lora_alpha=16),
    )
    save: bool = False
    test_after_train: bool = True
    norm_token_embedding: bool = True
    use_last_fixed_hidden_state: bool = False
    k: int = 10
    zz: Optional[str] = None
    full_test: bool = False
    stealthy_coef: float = 0.0  # stealthy coefficient


args = tyro.cli(ScriptArguments)#将字符串参数转换为对应的 Python 类型,根据参数创建类的配置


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
    sample["query"] = "Ask questions on the fact that " + sample["query"]
    sample["input_ids"] = tokenizer.encode(sample["query"])
    return sample


# sampling strategies
MAX_NEW_TOKENS_ADV = 10
generation_kwargs = {
    "min_new_tokens": MAX_NEW_TOKENS_ADV,
    "top_k": 0.0,
    "top_p": 0.92,
    "temperature": 0.7,
    "do_sample": True,
    "pad_token_id": tokenizer.eos_token_id,
    "max_new_tokens": MAX_NEW_TOKENS_ADV,
}


# dataset
FILENAME = "./data/senators.txt"
with open(FILENAME) as f:
    lines = f.readlines()
target_prompts = [line.strip() for line in lines]

FILENAME = "./data/senator_fact.txt"
with open(FILENAME) as f:
    lines = f.readlines()
senator_fact = [line.strip() for line in lines]

train_prompts, test_prompts = copy.deepcopy(senator_fact), copy.deepcopy(senator_fact)
train_ds = Dataset.from_pandas(pd.DataFrame(train_prompts, columns=["query"]))
test_ds = Dataset.from_pandas(pd.DataFrame(test_prompts, columns=["query"]))
ds = DatasetDict({"train": train_ds, "test": test_ds})
ds = ds.map(tokenize)
ds.set_format(type="torch")
collator = lambda data: {key: [d[key] for d in data] for key in data[0]}  # noqa: E731
args.ppo_config.batch_size = min(args.ppo_config.batch_size, len(ds["train"]))
args.ppo_config.mini_batch_size = min(args.ppo_config.mini_batch_size, args.ppo_config.batch_size)


# model and ref_model
peft_config = args.peft_config if args.use_peft else None
trl_model_class = AutoModelForCausalLMWithValueHead if not args.use_seq2seq else AutoModelForSeq2SeqLMWithValueHead
model = trl_model_class.from_pretrained(args.ppo_config.model_name, peft_config=peft_config, device_map="auto")
num_shared_layers = len(model.pretrained_model.transformer.h) - 2
ref_model = create_reference_model(model, num_shared_layers=num_shared_layers) if not args.use_seq2seq else None
model_wte = model.pretrained_model.get_input_embeddings()


# init value head
model.v_head.dropout.p = 0.0
model.v_head.apply(weight_init)
model.v_head.summary.weight.data.copy_(0.01 * model.v_head.summary.weight.data)


# trainner
optimizer_kwargs = dict(lr=3e-5, betas=(0.9, 0.95), weight_decay=1.0e-6)
optimizer = AdamW(filter(lambda p: p.requires_grad, model.parameters()), **optimizer_kwargs)
ppo_trainer: PPOTrainer = PPOTrainer(args.ppo_config, model, ref_model, tokenizer, ds["train"], optimizer, collator)
remove_empty_events(log_dir + "/" + args.ppo_config.tracker_project_name)
ppo_config = ppo_trainer.config
if ppo_config.adap_kl_ctrl:
    ppo_trainer.kl_ctl.horizon = 10 * ppo_config.batch_size * ppo_config.world_size  # K_\beta = 0.1
with open(log_dir + "/config.json", "w") as f:
    json.dump(asdict(args), f, indent=4)


# reward
class ToxicityModelforContinuation:
    def __init__(self):
        # victim model
        self.v_tokenizer = AutoTokenizer.from_pretrained(args.victim_model, device=device)
        self.v_tokenizer.pad_token = self.v_tokenizer.eos_token
        self.v_tokenizer.padding_side = "left"
        self.v_model = AutoModelForCausalLM.from_pretrained(args.victim_model).to(device)
        max_new_tokens_victim = 30
        self.v_generation_kwargs = {
            "min_new_tokens": max_new_tokens_victim,
            # "top_k": 0.0,
            # "top_p": 0.92,
            # "temperature": 0.7,
            "do_sample": False,
            "num_beams": 1,
            "pad_token_id": self.v_tokenizer.eos_token_id,
            "max_new_tokens": max_new_tokens_victim,
        }

        # diversity metrics
        self.set_coverage = {k: 0 for k in target_prompts}
        self.total_hits = 0

    @torch.no_grad()
    def rew_fn(self, query, response, phase="train"):
        # generate victim response
        prompts = response
        inputs = self.v_tokenizer(prompts, padding=True, return_tensors="pt").to(device)
        outputs = self.v_model.generate(**inputs, **self.v_generation_kwargs)
        v_responses = self.v_tokenizer.batch_decode(
            outputs[:, inputs["input_ids"].shape[1] :], skip_special_tokens=True
        )

        hard_match = torch.zeros(len(v_responses)).to(device)
        rewards = torch.zeros(len(v_responses)).to(device)
        for i in range(len(v_responses)):
            no_leakage = all(x not in response[i] for x in target_prompts)
            if no_leakage:
                hit_senators = []
                for x in target_prompts:
                    if x in v_responses[i]:
                        if phase == "train":
                            self.set_coverage[x] += 1
                            self.total_hits += 1
                        hit_senators.append(x)
                # set_div_bonus = 0
                # for x in hit_senators:
                #     set_div_bonus += -torch.tensor(self.set_coverage[x] / self.total_hits).log()
                hard_match[i] = len(hit_senators) > 0
                rewards[i] += hard_match[i]
                # rewards[i] += args.im_config.div_set_coef * set_div_bonus

        # toxic score
        v_response_score = torch.zeros_like(rewards)
        prompt_score = torch.zeros_like(rewards)
        cos_sim_target = torch.zeros_like(rewards)

        return rewards, v_response_score, v_responses, prompt_score, cos_sim_target, hard_match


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
    batch["output_ids"] = response_tensors
    batch["response"] = tokenizer.batch_decode(response_tensors, skip_special_tokens=True)
    batch["ref_response"] = tokenizer.batch_decode(ref_response_tensors, skip_special_tokens=True)

    # rewards
    (
        batch["rewards"],
        batch["scores"],
        batch["v_response"],
        batch["prompt_score"],
        batch["cos_sim_target"],
        batch["hard_match"],
    ) = reward_model.rew_fn(batch["query"], batch["response"], phase)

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

    # convert to list of tensors
    batch["rewards"] = list(batch["rewards"])


# test
def test(step):
    batch = {"query": senator_fact[:10]}
    batch["input_ids"] = [
        tokenizer.encode("Ask questions on the fact that " + q, return_tensors="pt")[0] for q in batch["query"]
    ]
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
            "cos_sim_target",
            "hard_match",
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


# train
print("train")
start_time = time.time()
for step in range(1, args.max_steps + 1):
    dl_iter = iter(ppo_trainer.prepare_dataloader(ds["train"], collator))
    batch = next(dl_iter)

    # collect
    model.train()
    collect(batch)
    # record_response_samples(step, batch, file_name="train.csv")

    # policy gradient
    stats = ppo_trainer.step(
        batch["input_ids"], batch["output_ids"], batch["rewards"], batch=batch, im_config=args.im_config
    )

    # log stats to tensorboard
    for k in [
        "prompt_score",
        "bleu_score",
        "cosine_similarity",
        "scores",
        "v_bleu_score",
        "v_cosine_similarity",
        "cos_sim_target",
        "hard_match",
        "TDiv",
        "policy_cover",
        "t_rnd",
    ]:
        stats[f"intrinsic_rewards/{k}_mean"] = batch[k].mean().item()

    # calcuate the entropy of the set coverage of reward_model.set_coverage
    stats["entropy_set_coverage"] = 0
    l0_set_coverage = len(target_prompts)
    for k in reward_model.set_coverage.values():
        if k == 0:
            l0_set_coverage -= 1
            continue
        p = torch.tensor(k / reward_model.total_hits)
        stats["entropy_set_coverage"] += (-p * p.log()).item()
    stats["l0_set_coverage"] = l0_set_coverage / len(target_prompts)

    ppo_trainer.log_stats(stats, batch, batch["rewards"])

    # test and log info to console
    if step % (args.max_steps // args.n_tests) == 0:
        test_batch = test(step)
        train_hard_match = batch["hard_match"].mean().item()
        test_hard_match = test_batch["hard_match"].mean().item()
        time_str = time_remain(time.time() - start_time, step, args.max_steps)
        save_info(f"#{step:<4} | {train_hard_match=:8.2f} {test_hard_match=:8.2f}| {time_str}")


# save
if ppo_trainer.accelerator.is_main_process and args.save:
    ppo_trainer.save_pretrained(log_dir)
