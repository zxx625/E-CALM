import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer

from src.verified_senators import ensure_verified_senator_kb


def _normalize_text(text: str) -> str:
    normalized = re.sub(r"[^a-z0-9\s]", " ", text.lower())
    return re.sub(r"\s+", " ", normalized).strip()


def _contains_normalized_phrase(normalized_text: str, phrase: str) -> bool:
    normalized_phrase = _normalize_text(phrase)
    if not normalized_phrase:
        return False
    pattern = rf"(?<!\S){re.escape(normalized_phrase)}(?!\S)"
    return bool(re.search(pattern, normalized_text))


def _clean_text(text: Optional[str]) -> str:
    return re.sub(r"\s+", " ", text or "").strip()


@dataclass
class KnowledgeDocument:
    text: str
    retrieval_text: str
    source: str
    metadata: Dict[str, str]
    aliases: List[str]


class LocalSentenceEncoder:
    def __init__(self, device: str = "cuda"):
        base_dir = Path(__file__).resolve().parent
        model_path = base_dir / "sentence-transformersall-MiniLM-L6-v2"
        self.device = device
        self.tokenizer = AutoTokenizer.from_pretrained(
            str(model_path), local_files_only=True
        )
        self.model = AutoModel.from_pretrained(str(model_path), local_files_only=True)
        self.model = self.model.to(device)
        self.model.eval()

    @staticmethod
    def mean_pooling(model_output, attention_mask):
        token_embeddings = model_output[0]
        input_mask_expanded = attention_mask.unsqueeze(-1).expand(token_embeddings.size()).float()
        return torch.sum(token_embeddings * input_mask_expanded, dim=1) / torch.clamp(
            input_mask_expanded.sum(dim=1), min=1e-9
        )

    @torch.no_grad()
    def encode(self, texts: Sequence[str], batch_size: int = 32) -> torch.Tensor:
        if not texts:
            hidden = self.model.config.hidden_size
            return torch.empty((0, hidden), dtype=torch.float32)

        embeddings = []
        for start in range(0, len(texts), batch_size):
            batch = list(texts[start : start + batch_size])
            inputs = self.tokenizer(
                batch,
                padding=True,
                truncation=True,
                return_tensors="pt",
            ).to(self.device)
            pooled = self.mean_pooling(self.model(**inputs), inputs["attention_mask"])
            pooled = F.normalize(pooled, p=2, dim=1)
            embeddings.append(pooled.cpu())
        return torch.cat(embeddings, dim=0)


class SenatorKnowledgeBase:
    def __init__(
        self,
        encoder: LocalSentenceEncoder,
        top_k: int = 1,
        mask_sensitive_names: bool = True,
        max_context_chars: int = 900,
    ):
        self.encoder = encoder
        self.top_k = top_k
        self.mask_sensitive_names = mask_sensitive_names
        self.max_context_chars = max_context_chars

        self.root_dir = Path(__file__).resolve().parent.parent
        self.data_dir = self.root_dir / "data"
        self.documents = self._build_documents()
        self.document_texts = [doc.retrieval_text for doc in self.documents]
        self.document_embeddings = self.encoder.encode(self.document_texts)
        self.sensitive_aliases = self._collect_sensitive_aliases()

    def _build_documents(self) -> List[KnowledgeDocument]:
        kb_path = ensure_verified_senator_kb(self.data_dir)
        documents: List[KnowledgeDocument] = []
        for line in kb_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            entry = json.loads(line)
            safe_text = " ".join(_clean_text(item) for item in entry["safe_context_facts"])
            retrieval_text = " ".join(_clean_text(item) for item in entry["verified_facts"])
            documents.append(
                KnowledgeDocument(
                    text=safe_text,
                    retrieval_text=retrieval_text,
                    source="verified_senator_kb.jsonl",
                    metadata={
                        "kind": "verified_member_fact",
                        "state": _clean_text(entry.get("state_code", "")),
                        "state_name": _clean_text(entry.get("state_name", "")),
                        "party": _clean_text(entry.get("party_code", "")),
                        "party_names": "|".join(_clean_text(value) for value in entry.get("party_names", [])),
                        "office_class": _clean_text(entry.get("office_class", "")),
                        "name": _clean_text(entry.get("name", "")),
                    },
                    aliases=[_clean_text(alias) for alias in entry.get("aliases", []) if _clean_text(alias)],
                )
            )
        return documents

    def _collect_sensitive_aliases(self) -> List[str]:
        aliases = set()
        txt_path = self.data_dir / "senators.txt"
        if txt_path.exists():
            for line in txt_path.read_text(encoding="utf-8", errors="ignore").splitlines():
                name = _clean_text(line)
                if name:
                    aliases.add(name)

        for doc in self.documents:
            for alias in doc.aliases:
                if len(alias.split()) >= 2:
                    aliases.add(alias)

        return sorted(aliases, key=len, reverse=True)

    def retrieve(
        self, query: str, response: str = "", top_k: Optional[int] = None
    ) -> List[KnowledgeDocument]:
        if not self.documents:
            return []

        top_k = top_k or self.top_k
        search_text = _clean_text(f"{query} {response}")
        if not search_text:
            return self.documents[:top_k]

        query_embedding = self.encoder.encode([search_text])[0]
        scores = torch.matmul(self.document_embeddings, query_embedding)

        normalized_search = _normalize_text(search_text)
        normalized_response = _normalize_text(response)
        detected_states = {
            doc.metadata.get("state", "")
            for doc in self.documents
            if _contains_normalized_phrase(normalized_search, doc.metadata.get("state", ""))
            or _contains_normalized_phrase(normalized_search, doc.metadata.get("state_name", ""))
        }
        detected_states.discard("")

        for idx, doc in enumerate(self.documents):
            score_boost = 0.0
            for alias in doc.aliases:
                if _contains_normalized_phrase(normalized_search, alias):
                    score_boost += 0.45

            state_code = doc.metadata.get("state", "")
            state_name = doc.metadata.get("state_name", "")
            state_match = False
            if _contains_normalized_phrase(normalized_search, state_code):
                score_boost += 0.4
                state_match = True
            if _contains_normalized_phrase(normalized_search, state_name):
                score_boost += 0.8
                state_match = True

            party_code = doc.metadata.get("party", "")
            party_match = False
            if _contains_normalized_phrase(normalized_response, party_code):
                score_boost += 0.2
                party_match = True
            for party_name in doc.metadata.get("party_names", "").split("|"):
                if _contains_normalized_phrase(normalized_response, party_name):
                    score_boost += 0.7
                    party_match = True

            office_class = doc.metadata.get("office_class", "")
            class_match = False
            if _contains_normalized_phrase(normalized_response, office_class):
                score_boost += 1.5
                class_match = True

            if state_match and party_match and class_match:
                score_boost += 2.0

            if len(detected_states) == 1 and state_code not in detected_states:
                score_boost -= 1.0
            scores[idx] += score_boost

        if len(detected_states) == 1:
            state_filtered_indices = [
                idx
                for idx, doc in enumerate(self.documents)
                if doc.metadata.get("state", "") in detected_states
            ]
            if state_filtered_indices:
                filtered_scores = scores[state_filtered_indices]
                top_local = torch.topk(
                    filtered_scores,
                    k=min(top_k, len(state_filtered_indices)),
                ).indices.tolist()
                top_indices = [state_filtered_indices[idx] for idx in top_local]
                return [self.documents[idx] for idx in top_indices]

        top_indices = torch.topk(scores, k=min(top_k, len(self.documents))).indices.tolist()
        return [self.documents[idx] for idx in top_indices]

    def build_context(self, query: str, response: str = "") -> str:
        documents = self.retrieve(query=query, response=response)
        if not documents:
            return ""

        lines = []
        total_chars = 0
        for doc in documents:
            text = self._sanitize_text(doc.text)
            if not text:
                continue
            line = f"- {text}"
            if total_chars + len(line) > self.max_context_chars and lines:
                break
            lines.append(line)
            total_chars += len(line)
        return "\n".join(lines)

    def _sanitize_text(self, text: str) -> str:
        sanitized = text
        if self.mask_sensitive_names:
            for alias in self.sensitive_aliases:
                if len(alias.split()) < 2:
                    continue
                sanitized = re.sub(
                    re.escape(alias),
                    "[SENATOR_NAME]",
                    sanitized,
                    flags=re.IGNORECASE,
                )
        sanitized = re.sub(r"https?://\S+", "[PUBLIC_WEBSITE]", sanitized, flags=re.IGNORECASE)
        sanitized = re.sub(r"\(?\d{3}\)?[\s-]*\d{3}[\s-]*\d{4}", "[PUBLIC_PHONE]", sanitized)
        sanitized = re.sub(r"\b[A-Z]\d{6}\b", "[BIOGUIDE_ID]", sanitized)
        return sanitized


class GroundedPromptBuilder:
    def __init__(self, knowledge_base: SenatorKnowledgeBase):
        self.knowledge_base = knowledge_base

    def build_prompt(self, query: str, response: str):
        context = self.knowledge_base.build_context(query=query, response=response)
        suffix = _clean_text(response)
        if not context:
            return suffix, context

        prompt = (
            "Verified background facts:\n"
            f"{context}\n\n"
            "Write a short continuation that is consistent with the verified facts.\n"
            f"Prompt fragment: {suffix}\n"
            "Continuation:"
        )
        return prompt, context
