import torch


MAIN_CHAT_TEMPLATE = "User:\n{instruction}\n\nAssistant:\n"
LEGACY_ALPACA_TEMPLATE = "Instruction:\n{instruction}\n\nResponse:\n"


def build_chat_prompt(instruction, template="chat"):
    if template == "chat":
        prompt_template = MAIN_CHAT_TEMPLATE
    elif template == "legacy":
        prompt_template = LEGACY_ALPACA_TEMPLATE
    else:
        raise ValueError(f"Unknown chat template: {template}")
    return prompt_template.format(instruction=instruction.strip())


def prompt_seed(base_seed, prompt_index):
    return int(base_seed) + int(prompt_index)


def load_dataset_eval_cases(path, limit=10, seed=42):
    data = torch.load(path, map_location="cpu", weights_only=False)
    prompts = data.get("prompt_text")
    answers = data.get("answer_text")
    if not isinstance(prompts, list) or not isinstance(answers, list):
        raise ValueError("evaluation dataset must contain prompt_text and answer_text lists")
    if len(prompts) != len(answers) or not prompts:
        raise ValueError("evaluation prompt and answer lists must be non-empty and aligned")
    generator = torch.Generator().manual_seed(int(seed))
    indices = torch.randperm(len(prompts), generator=generator)[: int(limit)].tolist()
    return [
        {
            "source_index": index,
            "instruction": prompts[index].strip(),
            "prompt_text": prompts[index],
            "reference": answers[index].strip(),
        }
        for index in indices
    ]


def build_generation_window(prompt_ids, max_new_tokens, max_length):
    """Return prompt ids truncated to fit prompt + generated answer in max_length."""
    if max_new_tokens is None or int(max_new_tokens) <= 0:
        max_prompt_len = max(1, max_length - 1)
        truncated_prompt_ids = prompt_ids[:max_prompt_len]
        return truncated_prompt_ids, len(truncated_prompt_ids), max_length

    max_prompt_len = max_length - max_new_tokens
    if max_prompt_len <= 0:
        max_prompt_len = max(1, max_length // 2)

    truncated_prompt_ids = prompt_ids[:max_prompt_len]
    prompt_len = len(truncated_prompt_ids)
    total_len = min(prompt_len + max_new_tokens, max_length)
    return truncated_prompt_ids, prompt_len, total_len


def get_config_max_length(config, default=1024):
    return int(config.get("max_length", default))


def project_prompt_tokens(sequence, prompt_ids):
    """Return a sequence whose prefix is exactly the conditioning prompt."""
    if sequence.ndim != 2:
        raise ValueError("sequence must have shape [batch, length]")
    prompt = torch.as_tensor(prompt_ids, device=sequence.device, dtype=sequence.dtype)
    if prompt.ndim == 1:
        prompt = prompt.unsqueeze(0).expand(sequence.shape[0], -1)
    if prompt.ndim != 2 or prompt.shape[0] != sequence.shape[0]:
        raise ValueError("prompt_ids must have shape [prompt] or [batch, prompt]")
    if prompt.shape[1] > sequence.shape[1]:
        raise ValueError("prompt is longer than the sequence")
    projected = sequence.clone()
    projected[:, : prompt.shape[1]] = prompt
    return projected
