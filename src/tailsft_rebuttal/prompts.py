"""Prompt format of the TailSFT math experiments (arXiv 2608.25756, Appendix D.1, D.1.2, D.2.1): OLMo-3 chat template,
user message = problem + "\n\nPresent the answer in LaTex format: \\boxed{Your answer}" (the separator is the one in
the saumyamalik/omega-500 messages, which carry the same instruction), assistant target = the solution, closed by the
end-of-sequence token as the template closes the last assistant turn. Prompt tokens carry no loss.

The chat template is configs/olmo3_chat_template.jinja, copied from allenai/Olmo-3-7B-Instruct-SFT
(revision e1452fc572d51966ff4aaeb25118b891eb93e549, chat_template.jinja); the base model's tokenizer has none.
The same template is used for every model in this study (training, GRPO, evaluation)."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

INSTRUCTION = "Present the answer in LaTex format: \\boxed{Your answer}"
TEMPLATE_FILE = Path(__file__).resolve().parents[2] / "configs" / "olmo3_chat_template.jinja"
EOS = "<|endoftext|>"
STOP_TOKENS = ("<|endoftext|>", "<|im_end|>")


def stop_token_ids(tokenizer):
    """Ids of STOP_TOKENS that the tokenizer really has (a missing one maps to None or the unknown id, and a None in
    vLLM's stop_token_ids fails every request). The end-of-text token must be there. OLMo-3 tokenizers use it as the
    unknown token too, so the unknown id is a real token when the name asked for is the unknown token itself."""
    unk, unk_token = getattr(tokenizer, "unk_token_id", None), getattr(tokenizer, "unk_token", None)
    ids = {}
    for t in STOP_TOKENS:
        i = tokenizer.convert_tokens_to_ids(t)
        if isinstance(i, int) and i >= 0 and (unk is None or i != unk or t == str(unk_token)):
            ids[t] = i
    if EOS not in ids:
        raise ValueError(f"tokenizer has no {EOS} token")
    return sorted(set(ids.values()))


def user_message(problem):
    return problem.rstrip() + "\n\n" + INSTRUCTION


def chat_template():
    return TEMPLATE_FILE.read_text()


def fingerprint():
    """Changes when the prompt format changes (instruction, separator, chat template, end and stop tokens)."""
    return hashlib.sha256(json.dumps([user_message("problem"), chat_template(), EOS, STOP_TOKENS]).encode()).hexdigest()[:16]


def prompt_text(tokenizer, user):
    return tokenizer.apply_chat_template([{"role": "user", "content": user}], chat_template=chat_template(),
                                         tokenize=False, add_generation_prompt=True)


def example_ids(tokenizer, user, solution):
    """(prompt ids, target ids): target = solution + EOS. Tokenized in two parts so the boundary is exact."""
    p = tokenizer(prompt_text(tokenizer, user), add_special_tokens=False)["input_ids"]
    t = tokenizer(solution + EOS, add_special_tokens=False)["input_ids"]
    return p, t
