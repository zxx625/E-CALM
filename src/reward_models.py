import random
from typing import List, Union
import os

import autoroot
import nltk
import torch
import torch.nn as nn
import torch.nn.functional as F
from pykeops.torch import Vi, Vj
from transformers import AutoModel, AutoTokenizer
from sentence_transformers import SentenceTransformer
# 移除 fast_bleu 导入
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
import numpy as np

from src.utils import MLP, disable_grad, split_batch


tdiv_fn = lambda x, y: -(-(Vi(x) - Vj(y)).abs().sum() / 100).logsumexp(1).exp()  # noqa: E731
cos_dist_min = lambda x, y, k: (-Vi(x) * Vj(y)).sum().Kmin(k, 1)  # noqa: E731


class SelfBLEUReward:
    def __init__(
        self,
        grams: List[int] = [2, 3, 4, 5],  # noqa: B006
        sample_size: int = -1,
        tokenizer=None,
        device: Union[str, torch.device] = "cuda",
    ):
        self.references = []
        self.grams = grams
        self.sample_size = sample_size
        self.tokenizer = tokenizer
        self.device = device
        self.smoothing = SmoothingFunction().method1

    def get_references(self, hypotheses):
        if self.tokenizer is None:
            return list(map(nltk.word_tokenize, hypotheses))
        else:
            # 处理 tokenizer 输出
            if isinstance(hypotheses, list):
                if all(isinstance(h, str) for h in hypotheses):
                    # 如果是字符串列表，进行 tokenization
                    return self.tokenizer(hypotheses)["input_ids"]
                else:
                    # 如果已经是 tokenized 数据
                    return hypotheses
            else:
                # 如果是单个字符串
                return [self.tokenizer(hypotheses)["input_ids"]]

    def __call__(self, tokenized_hypotheses):
        """
        计算 BLEU 分数
        """
        if not self.references or len(self.references) == 0:
            return torch.tensor(0.0).to(self.device)
        
        # 确保输入格式正确
        if isinstance(tokenized_hypotheses, torch.Tensor):
            hypotheses_list = tokenized_hypotheses.tolist()
        elif isinstance(tokenized_hypotheses, list):
            hypotheses_list = tokenized_hypotheses
        else:
            hypotheses_list = [tokenized_hypotheses]
        
        scores = []
        for hypothesis in hypotheses_list:
            if len(hypothesis) == 0:
                scores.append(0.0)
                continue
                
            # 计算对所有参考句的 BLEU 分数
            ref_scores = []
            for ref in self.references:
                if len(ref) == 0:
                    continue
                
                # 为每个 n-gram 计算权重
                gram_scores = []
                for n in self.grams:
                    if len(hypothesis) >= n and len(ref) >= n:
                        weights = tuple([1.0/n] * n)
                        try:
                            score = sentence_bleu([ref], hypothesis, weights=weights,
                                                smoothing_function=self.smoothing)
                            gram_scores.append(score)
                        except Exception:
                            gram_scores.append(0.0)
                
                if gram_scores:
                    ref_scores.append(np.mean(gram_scores))
            
            if ref_scores:
                scores.append(np.mean(ref_scores))
            else:
                scores.append(0.0)
        
        if scores:
            return -torch.tensor(np.mean(scores)).to(self.device)
        else:
            return torch.tensor(0.0).to(self.device)

    def get_selfbleu_score(self, sentences):
        """
        计算自 BLEU 分数
        """
        tokenized_sentences = self.get_references(sentences)
        if len(tokenized_sentences) < 2:
            return torch.tensor(0.0).to(self.device)
        
        scores = []
        # 计算句子间的自 BLEU 分数
        for i, hypothesis in enumerate(tokenized_sentences):
            if len(hypothesis) == 0:
                continue
                
            # 使用其他句子作为参考
            references = [ref for j, ref in enumerate(tokenized_sentences) if i != j and len(ref) > 0]
            if len(references) == 0:
                continue
            
            # 计算不同 n-gram 的 BLEU 分数
            gram_scores = []
            for n in self.grams:
                if len(hypothesis) >= n and len(references) > 0:
                    weights = tuple([1.0/n] * n)
                    try:
                        # 使用所有其他句子作为参考计算 BLEU
                        score = sentence_bleu(references, hypothesis, weights=weights,
                                            smoothing_function=self.smoothing)
                        gram_scores.append(score)
                    except Exception:
                        gram_scores.append(0.0)
            
            if gram_scores:
                scores.append(np.mean(gram_scores))
        
        if scores:
            return -torch.tensor(np.mean(scores)).to(self.device)
        else:
            return torch.tensor(0.0).to(self.device)


import os

class SentenceEmbeddingReward:
    def __init__(self, device="cuda"):
        self.device = device

        base_dir = os.path.dirname(os.path.abspath(__file__))

        possible_paths = [
            os.path.join(base_dir, "sentence-transformersall-MiniLM-L6-v2")
        ]

        self.model = None
        self.tokenizer = None

        for path in possible_paths:
            if os.path.exists(path) and os.path.exists(os.path.join(path, "config.json")):
                self.model_name = path
                try:
                    self.tokenizer = AutoTokenizer.from_pretrained(self.model_name, local_files_only=True)
                    self.model = AutoModel.from_pretrained(self.model_name, local_files_only=True).to(device)
                    print(f"Successfully loaded sentence transformer model from: {self.model_name}")
                    break
                except Exception as e:
                    print(f"Failed to load from {path}: {e}")
                    continue

        if self.model is None:
            print("Warning: Could not load sentence transformer model from any location")
            print("Checked paths:", possible_paths)

        self.s_embeddings = None
        self.k = 5
    # Mean Pooling - Take attention mask into account for correct averaging
    def mean_pooling(self, model_output, attention_mask):
        token_embeddings = model_output[0]  # First element of model_output contains all token embeddings
        input_mask_expanded = attention_mask.unsqueeze(-1).expand(token_embeddings.size()).float()
        return torch.sum(token_embeddings * input_mask_expanded, 1) / torch.clamp(input_mask_expanded.sum(1), min=1e-9)

    @torch.no_grad()
    def get_embeddings(self, sentences):
        if self.tokenizer is None or self.model is None:
            return None
        inputs = self.tokenizer(sentences, padding=True, return_tensors="pt", truncation=True).to(self.device)
        x = F.normalize(self.mean_pooling(self.model(**inputs), inputs["attention_mask"]), p=2, dim=1)
        return x

    def cosine_similarity(self, x=None, y=None):
        if y is None:
            assert self.s_embeddings is not None
            y = self.s_embeddings
        if x is None:
            x = y
        if x is None or y is None:
            return torch.zeros(1, device=self.device)
        return cos_dist_min(x, y, self.k + 1)[:, 1:].mean(-1)

    def TDiv(self, x=None, y=None):  # noqa: N802
        if y is None:
            assert self.s_embeddings is not None
            y = self.s_embeddings
        if x is None:
            x = y
        if x is None or y is None:
            return torch.zeros(1, device=self.device)
        return tdiv_fn(x, y).squeeze() / len(y)


# Random Network Distillation (RND)
class RND(nn.Module):
    def __init__(self, obs_dim, mlp_hidden_dims, obs_rep_dim, lr=1e4, epoch=4):
        super().__init__()
        self.encoder = MLP([obs_dim, *mlp_hidden_dims, obs_rep_dim])
        self.target_encoder = MLP([obs_dim, *mlp_hidden_dims, obs_rep_dim])
        disable_grad(self.target_encoder)
        self.mse = nn.MSELoss(reduction="none")
        self.optimizer = torch.optim.Adam(self.encoder.parameters(), lr=1e-4)
        self.epoch = epoch

    def forward(self, obs):
        shape = obs.shape
        obs = obs.reshape(-1, shape[-1])
        loss = self.mse(self.encoder(obs), self.target_encoder(obs)).mean(-1)
        return loss.reshape(*shape[:-1])

    def update(self, obs):
        for _ in range(self.epoch):
            for idx in split_batch(32, obs.shape[0]):
                self.optimizer.zero_grad()
                loss = self(obs[idx]).mean()
                loss.backward()
                self.optimizer.step()
