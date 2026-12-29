"""Bounded model context for an investigation's decisions.

Each model decision, and the final diagnosis, is asked with a context built
from the investigation's checkpointed state: the instructions, such as the tool
catalog, the problem description, the evidence collected so far, and the
investigation's progress.
The context is a pure function of that state, so a resumed investigation
rebuilds exactly the context it would have had.

The context's estimated size never exceeds the configured limit; see
``limits``. Sizes are estimated from characters, without the model's
tokenizer, at ``CHARS_PER_TOKEN`` characters per token, which overestimates
tokens for typical English and JSON text. An escaped ``<`` counts as the
``ESCAPE_TOKENS`` tokens it takes. To fit the limit:

- Identical evidence, such as the same tool result observed twice, is shown
  once, with the handles of every record it stands for.
- The problem description is truncated to at most half of the limit.
- Evidence a context requires, such as the evidence a revision request
  refers to, is shown in full first. If it does not fit, the context cannot
  be built.
- Newest evidence is shown in full next. Older evidence that no longer fits
  is summarized: its tool result is left out, and its source, outcome,
  observation time, summary, and handles are kept. The oldest evidence
  that does not fit even summarized is omitted and counted.
- Evidence is shown oldest first, whatever the order it was chosen in.

The model references evidence by short handles, such as ``E1``, instead of
evidence IDs, so it never has to copy UUIDs exactly. A record's handle is
``E`` followed by its 1-based position in the investigation's checkpointed
evidence, which only ever grows by appending, so a handle is stable across
contexts, retries, and recovery, and never names another record. Handles
never depend on how a context groups, filters, summarizes, or omits evidence.
Each context returns the handles it shows with the evidence IDs they stand
for; a handle the context does not show, such as one of omitted or excluded
evidence, is not in it. Handles are scoped to one investigation and are
neither identifiers outside it nor credentials.

Summaries exist only in the context: original evidence, in workflow state and
the evidence table, is never changed. Evidence whose data names a customer
other than the investigation's is excluded, and values of keys that name
secrets are redacted before anything reaches the model.

The problem description and evidence are untrusted. Each is shown as JSON with
its ``<`` characters escaped; see ``escape_control_markers``. This keeps
markers such as ``<|turn>`` in them from becoming chat control tokens. It is
not general protection against prompt injection: the model still reads the
text. Markers without ``<``, such as ``[INST]``, are not covered, and the
behavior was only observed, and the escaping only checked, with Gemma 4 on vLLM.
"""

import json
import math
from bisect import bisect_right
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from agentic_technical_intelligence.inference.provider import ChatMessage
from agentic_technical_intelligence.investigations.decisions import system_prompt
from agentic_technical_intelligence.redaction import redact_secrets

# Conservative: typical English and JSON text averages more characters per token.
CHARS_PER_TOKEN = 3
# How ``escape_control_markers`` writes ``<``, and the tokens that takes: one per character,
# as measured with Gemma 4.
ESCAPED_LESS_THAN = r"\u003c"
ESCAPE_TOKENS = len(ESCAPED_LESS_THAN)
# The largest share of the context the problem description may take.
DESCRIPTION_SHARE = 0.5
TRUNCATION_MARKER = "\n[Truncated to fit the context limit.]"
SUMMARIZED_NOTE = "Tool result left out to fit the context limit; the original is preserved."
# Room kept for the note about omitted evidence, whatever its count.
OMISSION_NOTE_RESERVE = 160

_CUSTOMER_KEY = "customer_id"


class ContextLimitError(Exception):
    """Raised when the context's fixed parts, or the evidence it requires, exceed its limit."""


@dataclass(frozen=True)
class ContextStats:
    """What went into a model context; safe to log.

    Attributes:
        estimated_tokens: The context's estimated size.
        max_tokens: The configured limit.
        evidence_records: Evidence records in the investigation's state.
        shown: Evidence entries shown in full.
        summarized: Evidence entries shown summarized.
        omitted: Evidence entries left out entirely.
        duplicates: Records not shown separately because identical evidence is shown.
        excluded: Records excluded because they name another customer.
        description_truncated: Whether the problem description was truncated.
    """

    estimated_tokens: int
    max_tokens: int
    evidence_records: int
    shown: int
    summarized: int
    omitted: int
    duplicates: int
    excluded: int
    description_truncated: bool


@dataclass(frozen=True)
class ModelContext:
    """The messages of one model decision, with what went into them.

    Attributes:
        messages: The messages to send, oldest first.
        stats: What the context contains; safe to log.
        evidence_handles: Every evidence handle the messages show, mapped to
            the evidence ID it stands for, in the order shown.
    """

    messages: list[ChatMessage]
    stats: ContextStats
    evidence_handles: dict[str, str]


def _size(text: str) -> int:
    """Return a text's length, counting each escaped ``<`` as ``ESCAPE_TOKENS`` tokens."""
    extra = ESCAPE_TOKENS * CHARS_PER_TOKEN - len(ESCAPED_LESS_THAN)
    return len(text) + extra * text.count(ESCAPED_LESS_THAN)


def estimate_tokens(text: str) -> int:
    """Return the estimated number of tokens of a text."""
    return math.ceil(_size(text) / CHARS_PER_TOKEN)


def escape_control_markers(json_text: str) -> str:
    r"""Return the same JSON value without text a model server could read as a control token.

    Model servers turn markers such as ``<|im_end|>`` in a message into real
    control tokens. In JSON, ``<`` occurs only inside strings, where ``\u003c``
    stands for the same character.

    Args:
        json_text: Serialized JSON, never plain text, which has no such escape.
            Escaping it again changes nothing.

    Returns:
        JSON text that decodes to the same value and contains no ``<``.
    """
    return json_text.replace("<", ESCAPED_LESS_THAN)


def evidence_handle(position: int) -> str:
    """Return the handle of the record at a 1-based position in an investigation's evidence."""
    return f"E{position}"


@dataclass
class _Entry:
    """Identical evidence records, shown once; ``latest`` is the newest of them.

    ``handles`` maps each record's handle to its evidence ID, oldest first.
    """

    latest: Mapping[str, Any]
    handles: dict[str, str] = field(default_factory=dict)


def names_other_customer(value: Any, customer_id: str) -> bool:
    """Return whether a JSON value names a customer other than ``customer_id`` at any depth."""
    if isinstance(value, Mapping):
        if _CUSTOMER_KEY in value and str(value[_CUSTOMER_KEY]) != customer_id:
            return True
        return any(names_other_customer(item, customer_id) for item in value.values())
    if isinstance(value, list):
        return any(names_other_customer(item, customer_id) for item in value)
    return False


def _fingerprint(record: Mapping[str, Any]) -> str:
    keys = ("source", "outcome", "summary", "data")
    return json.dumps([record.get(key) for key in keys], sort_keys=True, default=str)


def _entries(
    evidence: Sequence[Mapping[str, Any]], customer_id: str
) -> tuple[list[_Entry], int, int]:
    """Group identical records, ordered by their newest record, oldest first.

    Returns:
        The entries, the number of duplicate records, and the number of excluded records.
    """
    entries: dict[str, _Entry] = {}
    excluded = 0
    for position, record in enumerate(evidence, start=1):
        if names_other_customer(record.get("data"), customer_id):
            excluded += 1
            continue
        key = _fingerprint(record)
        entry = entries.pop(key, None) or _Entry(record)
        entry.latest = record
        entry.handles[evidence_handle(position)] = str(record["id"])
        # Reinserting moves the entry to the end: entries stay ordered by newest record.
        entries[key] = entry
    duplicates = sum(len(entry.handles) - 1 for entry in entries.values())
    return list(entries.values()), duplicates, excluded


def _render(entry: _Entry, *, full: bool) -> str:
    record = entry.latest
    item: dict[str, Any] = {"source": record.get("source"), "evidence_ids": list(entry.handles)}
    for key in ("outcome", "observed_at", "summary"):
        if key in record:
            item[key] = record[key]
    if "data" in record:
        if full:
            item["data"] = redact_secrets(record["data"])
        else:
            item["note"] = SUMMARIZED_NOTE
    return escape_control_markers(json.dumps(item, default=str))


@dataclass
class _Fitted:
    lines: list[str] = field(default_factory=list)
    handles: dict[str, str] = field(default_factory=dict)
    shown: int = 0
    summarized: int = 0
    omitted: int = 0


def _fit_evidence(
    entries: list[_Entry], budget_chars: int, required: Collection[str] = ()
) -> _Fitted:
    """Choose each entry's form within a character budget, shown oldest first.

    Entries with a ``required`` evidence ID are chosen first, in full; the
    others newest first.

    Raises:
        ContextLimitError: If a required evidence ID cannot be shown in full.
    """
    fitted = _Fitted()
    remaining = budget_chars
    chosen: dict[int, str] = {}
    for index, entry in enumerate(entries):
        if not set(entry.handles.values()) & set(required):
            continue
        line = _render(entry, full=True)
        if _size(line) + 1 > remaining:
            raise ContextLimitError("The evidence the context requires does not fit the limit.")
        chosen[index] = line
        fitted.shown += 1
        remaining -= _size(line) + 1
    for index in range(len(entries) - 1, -1, -1):
        if index in chosen:
            continue
        entry = entries[index]
        full = _render(entry, full=True)
        summarized = _render(entry, full=False)
        if _size(full) + 1 <= remaining:
            line = full
            fitted.shown += 1
        elif _size(summarized) + 1 <= remaining:
            line = summarized
            fitted.summarized += 1
        else:
            fitted.omitted = sum(older not in chosen for older in range(index + 1))
            break
        chosen[index] = line
        remaining -= _size(line) + 1
    shown = sorted(chosen)
    fitted.lines = [chosen[index] for index in shown]
    fitted.handles = {
        handle: id_ for index in shown for handle, id_ in entries[index].handles.items()
    }
    if not set(required) <= set(fitted.handles.values()):
        # Excluded or unknown evidence cannot be shown at all.
        raise ContextLimitError("The evidence the context requires cannot be shown.")
    return fitted


def _json_string(text: str) -> str:
    return escape_control_markers(json.dumps(text, ensure_ascii=False))


def _description(problem_description: str, max_chars: int) -> tuple[str, bool]:
    """Return the description as a JSON string within its share, and whether it was truncated."""
    limit = int(max_chars * DESCRIPTION_SHARE)
    encoded = _json_string(problem_description)
    if _size(encoded) <= limit:
        return encoded, False
    # Keep the longest start of the original text that fits, so no escape sequence is split.
    fitting = bisect_right(
        range(len(problem_description)),
        limit - len(TRUNCATION_MARKER),
        key=lambda length: _size(_json_string(problem_description[:length])),
    )
    return _json_string(problem_description[: max(fitting - 1, 0)]) + TRUNCATION_MARKER, True


def _user_message(
    description: str, evidence_lines: list[str], omitted: int, progress: list[str]
) -> str:
    evidence = "\n".join(evidence_lines) if evidence_lines else "None yet."
    if omitted:
        evidence += (
            f"\n({omitted} evidence entries were left out to fit the context limit; "
            "the original evidence is preserved.)"
        )
    parts = [
        f"Problem description (JSON string):\n{description}",
        f"Evidence collected so far (one JSON object per line, oldest first):\n{evidence}",
        *progress,
    ]
    return "\n\n".join(parts)


def build_model_context(
    problem_description: str,
    evidence: Sequence[Mapping[str, Any]],
    customer_id: str,
    tool_calls_remaining: int,
    max_tokens: int,
    feedback: str | None = None,
) -> ModelContext:
    """Build the bounded context asking the model for the investigation's next step.

    Args:
        problem_description: The engineer's description of the problem.
        evidence: The investigation's checkpointed evidence, oldest first;
            each record's position in it determines its handle.
        customer_id: The investigation's verified customer; evidence naming
            another customer is excluded.
        tool_calls_remaining: How many more tool calls the investigation may make.
        max_tokens: The most tokens the context may contain, as estimated by
            ``estimate_tokens``.
        feedback: Why the model's previous decision was rejected, if it was.

    Returns:
        The messages, within the limit, and what went into them.

    Raises:
        ContextLimitError: If the instructions and the truncated problem
            description alone do not fit the limit.
    """
    progress = [f"Tool calls remaining: {tool_calls_remaining}."]
    if feedback is not None:
        progress.append(f"Your previous response was rejected: {feedback}. Answer again.")
    progress.append("What is the next step? Answer with one JSON object.")
    return build_context(
        system_prompt(), problem_description, evidence, customer_id, progress, max_tokens
    )


def build_context(
    system: str,
    problem_description: str,
    evidence: Sequence[Mapping[str, Any]],
    customer_id: str,
    closing: list[str],
    max_tokens: int,
    required: Collection[str] = (),
) -> ModelContext:
    """Build a bounded context of instructions, problem description, and evidence.

    Args:
        system: The instructions sent as the system message.
        problem_description: The engineer's description of the problem.
        evidence: The investigation's checkpointed evidence, oldest first;
            each record's position in it determines its handle.
        customer_id: The investigation's verified customer; evidence naming
            another customer is excluded.
        closing: Paragraphs that end the user message, such as the question asked.
        max_tokens: The most tokens the context may contain, as estimated by
            ``estimate_tokens``.
        required: IDs of evidence the context must show in full, such as the
            evidence the closing paragraphs refer to.

    Returns:
        The messages, within the limit, what went into them, and the evidence
        handles they show.

    Raises:
        ContextLimitError: If the instructions, the truncated problem
            description, and the closing paragraphs alone do not fit the
            limit, or the required evidence cannot be shown in full with them,
            including because it is excluded.
    """
    max_chars = max_tokens * CHARS_PER_TOKEN
    description, truncated = _description(problem_description, max_chars)
    fixed_chars = _size(system) + _size(_user_message(description, [], 0, closing))
    budget = max_chars - fixed_chars - OMISSION_NOTE_RESERVE
    if budget < 0:
        raise ContextLimitError("The instructions and problem description exceed the limit.")
    entries, duplicates, excluded = _entries(evidence, customer_id)
    fitted = _fit_evidence(entries, budget, required)
    user = _user_message(description, fitted.lines, fitted.omitted, closing)
    estimated = estimate_tokens(system + user)
    if estimated > max_tokens:
        raise ContextLimitError("The model context exceeds the limit.")
    return ModelContext(
        messages=[ChatMessage("system", system), ChatMessage("user", user)],
        stats=ContextStats(
            estimated_tokens=estimated,
            max_tokens=max_tokens,
            evidence_records=len(evidence),
            shown=fitted.shown,
            summarized=fitted.summarized,
            omitted=fitted.omitted,
            duplicates=duplicates,
            excluded=excluded,
            description_truncated=truncated,
        ),
        evidence_handles=fitted.handles,
    )
