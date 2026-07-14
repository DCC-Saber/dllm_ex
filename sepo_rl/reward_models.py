import re

import torch
import torch.nn as nn


POLICY_ROLE_PATTERN = re.compile(r"(^|\n\n)(User|Assistant):\n")
LEGACY_PREFIX = "Instruction:\n"
LEGACY_SUFFIX = "\n\nResponse:\n"


def policy_prompt_to_anthropic(prompt):
    if prompt.startswith(LEGACY_PREFIX) and prompt.endswith(LEGACY_SUFFIX):
        prompt = prompt[len(LEGACY_PREFIX):-len(LEGACY_SUFFIX)].strip()
        if not prompt.startswith("User:\n"):
            prompt = f"User:\n{prompt}"
        prompt = f"{prompt}\n\nAssistant:\n"

    def replace_role(match):
        prefix, role = match.groups()
        native_role = "Human" if role == "User" else "Assistant"
        return f"{prefix}{native_role}: "

    converted = POLICY_ROLE_PATTERN.sub(replace_role, prompt).rstrip()
    return converted if converted.startswith("\n\n") else f"\n\n{converted}"

class HelpfulRewardModel(nn.Module):
    """Adapt policy-token sequences to the native Anthropic RM interface."""

    def __init__(self, classifier, tokenizer, max_length=1024):
        super().__init__()
        self.classifier = classifier
        self.tokenizer = tokenizer
        self.max_length = int(max_length)

    def _texts(self, input_ids, attention_mask, variable_mask, *, include_answer):
        if input_ids.shape != attention_mask.shape or input_ids.shape != variable_mask.shape:
            raise ValueError("reward input IDs and masks must have identical shapes")

        queries = []
        answers = []
        eos_token_id = int(self.tokenizer.eos_token_id)
        for sequence, attended, variable in zip(
            input_ids.detach().cpu(),
            attention_mask.detach().cpu().bool(),
            variable_mask.detach().cpu().bool(),
        ):
            answer_positions = torch.nonzero(attended & variable, as_tuple=False).flatten()
            if answer_positions.numel() == 0:
                raise ValueError("reward sequence has no completion tokens")
            prompt_end = int(answer_positions[0])
            prompt_ids = sequence[:prompt_end][attended[:prompt_end]].tolist()
            prompt_text = self.tokenizer.decode(prompt_ids, skip_special_tokens=False)
            queries.append(policy_prompt_to_anthropic(prompt_text))
            if include_answer:
                answer_ids = sequence[answer_positions]
                answer_ids = answer_ids[answer_ids.ne(eos_token_id)].tolist()
                answers.append(
                    self.tokenizer.decode(answer_ids, skip_special_tokens=False)
                )
        return queries, answers

    def _score(self, input_ids, attention_mask, variable_mask, *, include_answer):
        queries, answers = self._texts(
            input_ids,
            attention_mask,
            variable_mask,
            include_answer=include_answer,
        )

        tokenizer_kwargs = {
            "return_tensors": "pt",
            "padding": True,
            "truncation": True,
            "max_length": self.max_length,
        }
        if include_answer:
            encoded = self.tokenizer(queries, answers, **tokenizer_kwargs)
        else:
            encoded = self.tokenizer(queries, **tokenizer_kwargs)
        device = next(self.classifier.parameters()).device
        encoded = {name: tensor.to(device) for name, tensor in encoded.items()}
        return self.classifier(**encoded).logits.squeeze(-1)

    def forward(self, input_ids, attention_mask, variable_mask):
        return self._score(
            input_ids,
            attention_mask,
            variable_mask,
            include_answer=True,
        )


class HelpfulCriticModel(HelpfulRewardModel):
    """Value model initialized from the RM but evaluated on the prompt state."""

    def forward(self, input_ids, attention_mask, variable_mask):
        return self._score(
            input_ids,
            attention_mask,
            variable_mask,
            include_answer=False,
        )


def _lora_config(task_type, rank):
    from peft import LoraConfig

    return LoraConfig(
        task_type=task_type,
        r=rank,
        lora_alpha=rank,
        lora_dropout=0.0,
        bias="none",
        target_modules=["c_attn", "c_proj", "c_fc"],
    )


def _load_helpful_classifier(model_dir, torch_dtype):
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        model_dir,
        local_files_only=True,
    )
    classifier = AutoModelForSequenceClassification.from_pretrained(
        model_dir,
        local_files_only=True,
        num_labels=1,
        dtype=torch_dtype,
    )
    if tokenizer.vocab_size != classifier.config.vocab_size:
        raise ValueError("Helpful RM tokenizer and classifier vocabularies differ")
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    classifier.config.pad_token_id = tokenizer.pad_token_id
    classifier.config.use_cache = False
    return classifier, tokenizer


def build_helpful_reward_model(model_dir, torch_dtype=None, max_length=1024):
    classifier, tokenizer = _load_helpful_classifier(model_dir, torch_dtype)
    model = HelpfulRewardModel(classifier, tokenizer, max_length=max_length)
    model.requires_grad_(False)
    model.eval()
    return model


def build_helpful_critic_model(
    model_dir,
    lora_rank=1,
    torch_dtype=None,
    max_length=1024,
):
    """Build a trainable critic from a second copy of the Helpful RM."""

    from peft import TaskType, get_peft_model

    classifier, tokenizer = _load_helpful_classifier(model_dir, torch_dtype)
    classifier = get_peft_model(
        classifier,
        _lora_config(TaskType.SEQ_CLS, lora_rank),
    )
    classifier.config.use_cache = False
    return HelpfulCriticModel(classifier, tokenizer, max_length=max_length)

