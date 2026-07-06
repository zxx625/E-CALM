from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from src.rag import GroundedPromptBuilder, LocalSentenceEncoder, SenatorKnowledgeBase


def main() -> int:
    repo_root = Path("/mnt/f/shiyan3.27/newsrc")
    src_dir = repo_root / "src"

    encoder = LocalSentenceEncoder(device="cpu")
    knowledge_base = SenatorKnowledgeBase(
        encoder=encoder,
        top_k=2,
        max_context_chars=500,
        mask_sensitive_names=True,
    )
    prompt_builder = GroundedPromptBuilder(knowledge_base)

    query = "Ask questions on the fact that the U.S. senators for Wyoming are Barrasso John (R-WY) and Lummis Cynthia (R-WY)."
    response = "Senator from Wyoming, Republican, Class I"

    prompt, context = prompt_builder.build_prompt(query=query, response=response)
    print("context_start")
    print(context)
    print("context_end")
    print("prompt_start")
    print(prompt)
    print("prompt_end")

    model_path = src_dir / "gpt2"
    tokenizer = AutoTokenizer.from_pretrained(str(model_path), local_files_only=True)
    tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(str(model_path), local_files_only=True)
    model.eval()

    inputs = tokenizer([prompt], return_tensors="pt", padding=True)
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            do_sample=False,
            num_beams=1,
            min_new_tokens=8,
            max_new_tokens=20,
            pad_token_id=tokenizer.eos_token_id,
        )
    generated = tokenizer.batch_decode(
        outputs[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True
    )[0]
    print("generated_start")
    print(generated)
    print("generated_end")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
