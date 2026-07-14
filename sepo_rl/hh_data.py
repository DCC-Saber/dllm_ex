import hashlib
import re
from collections import defaultdict
from dataclasses import dataclass


ROLE_PATTERN = re.compile(r"(?:^|\n\n)(Human|Assistant):")


class PreferenceParseError(ValueError):
    pass


@dataclass(frozen=True)
class PreferenceRecord:
    record_id: str
    content_hash: str
    source: str
    split: str
    prompt: str
    chosen: str
    rejected: str
    turn_count: int


def _normalize_text(text):
    if not isinstance(text, str):
        raise PreferenceParseError("transcript must be a string")
    text = text.replace("\r\n", "\n").replace("\r", "\n").strip()
    if "\x00" in text:
        raise PreferenceParseError("transcript contains NUL")
    return text


def _parse_turns(text):
    text = _normalize_text(text)
    matches = list(ROLE_PATTERN.finditer(text))
    if not matches or matches[0].start() != 0:
        raise PreferenceParseError("transcript must start with Human")
    if matches[0].group(1) != "Human":
        raise PreferenceParseError("transcript must start with Human")

    turns = []
    for index, match in enumerate(matches):
        end = matches[index + 1].start() if index + 1 < len(matches) else len(text)
        content = text[match.end():end].strip()
        if not content:
            raise PreferenceParseError("turn content is empty")
        turns.append((match.group(1), content))

    for index, (role, _) in enumerate(turns):
        expected = "Human" if index % 2 == 0 else "Assistant"
        if role != expected:
            raise PreferenceParseError(
                f"invalid role order at turn {index}: expected {expected}, got {role}"
            )
    if turns[-1][0] != "Assistant":
        raise PreferenceParseError("transcript must end with Assistant")
    return turns


def canonical_prompt(history):
    parts = []
    for role, content in history:
        label = "User" if role == "Human" else "Assistant"
        parts.append(f"{label}:\n{content}")
    return "\n\n".join(parts) + "\n\nAssistant:\n"


def _digest(*values):
    payload = "\x00".join(values).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def parse_preference(chosen, rejected, source, split):
    chosen_turns = _parse_turns(chosen)
    rejected_turns = _parse_turns(rejected)
    chosen_history = chosen_turns[:-1]
    rejected_history = rejected_turns[:-1]
    if chosen_history != rejected_history:
        raise PreferenceParseError("chosen and rejected histories differ")

    chosen_answer = chosen_turns[-1][1]
    rejected_answer = rejected_turns[-1][1]
    if chosen_answer == rejected_answer:
        raise PreferenceParseError("chosen and rejected answers are identical")

    prompt = canonical_prompt(chosen_history)
    content_hash = _digest(prompt, chosen_answer, rejected_answer)
    record_id = _digest(source, split, content_hash)
    return PreferenceRecord(
        record_id=record_id,
        content_hash=content_hash,
        source=source,
        split=split,
        prompt=prompt,
        chosen=chosen_answer,
        rejected=rejected_answer,
        turn_count=len(chosen_turns),
    )


def deduplicate_preferences(records):
    seen = set()
    unique = []
    duplicate_count = 0
    for record in records:
        key = (record.prompt, record.chosen, record.rejected)
        if key in seen:
            duplicate_count += 1
            continue
        seen.add(key)
        unique.append(record)
    return unique, duplicate_count


def assign_source_halves(records):
    grouped = defaultdict(list)
    for record in records:
        grouped[record.source].append(record)

    pools = {"a": [], "b": []}
    for source in sorted(grouped):
        source_records = sorted(
            grouped[source],
            key=lambda record: (record.content_hash, record.record_id),
        )
        for index, record in enumerate(source_records):
            pools["a" if index % 2 == 0 else "b"].append(record)

    for pool in pools.values():
        pool.sort(key=lambda record: (record.source, record.content_hash, record.record_id))
    return pools
