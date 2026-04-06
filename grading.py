from __future__ import annotations

import json
import re
from dataclasses import dataclass
from difflib import SequenceMatcher
from typing import Iterable

from rapidfuzz import fuzz

STOP_WORDS = {
    "a",
    "an",
    "and",
    "are",
    "as",
    "at",
    "be",
    "been",
    "but",
    "by",
    "for",
    "from",
    "had",
    "has",
    "have",
    "he",
    "her",
    "his",
    "i",
    "in",
    "into",
    "is",
    "it",
    "its",
    "just",
    "may",
    "more",
    "most",
    "not",
    "of",
    "on",
    "or",
    "our",
    "she",
    "so",
    "that",
    "the",
    "their",
    "them",
    "then",
    "there",
    "these",
    "they",
    "this",
    "those",
    "to",
    "up",
    "was",
    "we",
    "were",
    "what",
    "when",
    "where",
    "which",
    "who",
    "with",
    "would",
    "you",
    "your",
    "answer",
    "question",
    "paper",
    "marks",
    "mark",
}

QUESTION_PREFIX = re.compile(r"^\s*(?:q(?:uestion)?\s*)?(\d{1,3})(?:\s*[\.)\-:\]]\s*|\s+)", re.IGNORECASE)


@dataclass(slots=True)
class AnswerKeyItem:
    question: str
    answer: str
    marks: float = 1.0


@dataclass(slots=True)
class GradeResult:
    question: str
    expected_answer: str
    recognized_answer: str
    similarity: float
    max_marks: float
    awarded_marks: float
    matched_keywords: list[str]
    missing_keywords: list[str]
    matched_block_index: int | None
    match_mode: str
    notes: str


@dataclass(slots=True)
class EvaluationSummary:
    results: list[GradeResult]
    total_awarded: float
    total_max: float
    ungraded_blocks: list[int]


def normalize_text(text: str) -> str:
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def normalize_question_label(label: str | None) -> str | None:
    if not label:
        return None
    cleaned = re.sub(r"[^0-9]", "", str(label))
    return cleaned or None


def extract_keywords(text: str, limit: int = 12) -> list[str]:
    tokens = re.findall(r"[a-z0-9]+", text.lower())
    keywords: list[str] = []
    seen: set[str] = set()
    for token in tokens:
        if len(token) < 4 or token in STOP_WORDS:
            continue
        if token in seen:
            continue
        seen.add(token)
        keywords.append(token)
        if len(keywords) >= limit:
            break
    return keywords


def _split_plain_block(block_text: str) -> tuple[str | None, str]:
    match = QUESTION_PREFIX.match(block_text)
    if not match:
        return None, block_text.strip()
    question = match.group(1)
    answer = block_text[match.end() :].strip()
    return question, answer or block_text.strip()


def parse_answer_key(raw_text: str) -> list[AnswerKeyItem]:
    text = raw_text.strip()
    if not text:
        return []

    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        return _parse_plain_text_key(text)

    if isinstance(parsed, dict):
        if isinstance(parsed.get("answers"), list):
            parsed = parsed["answers"]
        elif isinstance(parsed.get("items"), list):
            parsed = parsed["items"]
        else:
            parsed = [{"question": key, "answer": value} for key, value in parsed.items()]

    if not isinstance(parsed, list):
        raise ValueError("Answer key must be a JSON list, a JSON object with answers/items, or plain text blocks.")

    items: list[AnswerKeyItem] = []
    for index, item in enumerate(parsed, start=1):
        if isinstance(item, str):
            question, answer = _split_plain_block(item)
            items.append(AnswerKeyItem(question=question or str(index), answer=answer, marks=1.0))
            continue

        if isinstance(item, dict):
            question = item.get("question") or item.get("id") or item.get("number") or index
            answer = item.get("answer") or item.get("expected") or item.get("text") or ""
            marks = item.get("marks") or item.get("score") or 1.0
            items.append(
                AnswerKeyItem(
                    question=str(question),
                    answer=str(answer).strip(),
                    marks=float(marks),
                )
            )
            continue

        raise ValueError("Each answer key item must be a string or an object.")

    return items


def _parse_plain_text_key(text: str) -> list[AnswerKeyItem]:
    blocks = [block.strip() for block in re.split(r"\n\s*\n", text) if block.strip()]
    items: list[AnswerKeyItem] = []
    for index, block in enumerate(blocks, start=1):
        question, answer = _split_plain_block(block)
        items.append(AnswerKeyItem(question=question or str(index), answer=answer, marks=1.0))
    return items


def score_answer(expected: str, recognized: str) -> tuple[float, list[str], list[str]]:
    expected_normalized = normalize_text(expected)
    recognized_normalized = normalize_text(recognized)

    if not expected_normalized and not recognized_normalized:
        return 1.0, [], []
    if not expected_normalized:
        return 0.0, [], []

    fuzzy_score = fuzz.token_sort_ratio(expected_normalized, recognized_normalized) / 100.0
    sequence_score = SequenceMatcher(None, expected_normalized, recognized_normalized).ratio()

    reference_keywords = extract_keywords(expected, limit=18)
    recognized_keywords = set(extract_keywords(recognized, limit=40))
    matched_keywords = [keyword for keyword in reference_keywords if keyword in recognized_keywords]
    missing_keywords = [keyword for keyword in reference_keywords if keyword not in recognized_keywords]
    keyword_score = len(matched_keywords) / max(1, len(reference_keywords))

    length_difference = abs(len(expected_normalized) - len(recognized_normalized))
    length_score = 1.0 - min(1.0, length_difference / max(1, max(len(expected_normalized), len(recognized_normalized))))

    final_score = 0.5 * fuzzy_score + 0.25 * sequence_score + 0.2 * keyword_score + 0.05 * length_score
    final_score = max(0.0, min(1.0, final_score))
    return final_score, matched_keywords, missing_keywords


def _block_label_key(label: str | None) -> str | None:
    return normalize_question_label(label)


def _find_next_unused_block(available_blocks: list, used_indices: set[int]):
    for block in available_blocks:
        if block.index not in used_indices:
            return block
    return None


def grade_script(answer_items: list[AnswerKeyItem], ocr_blocks: list) -> EvaluationSummary:
    if not answer_items:
        return EvaluationSummary(results=[], total_awarded=0.0, total_max=0.0, ungraded_blocks=[block.index for block in ocr_blocks])

    block_by_label = {
        _block_label_key(getattr(block, "question_label", None)): block
        for block in ocr_blocks
        if _block_label_key(getattr(block, "question_label", None)) is not None
    }

    used_blocks: set[int] = set()
    ordered_blocks = list(ocr_blocks)
    results: list[GradeResult] = []
    total_awarded = 0.0
    total_max = 0.0

    for index, answer_item in enumerate(answer_items):
        key = normalize_question_label(answer_item.question)
        block = None
        match_mode = "order"

        if key is not None and key in block_by_label and block_by_label[key].index not in used_blocks:
            block = block_by_label[key]
            match_mode = "label"
        else:
            block = _find_next_unused_block(ordered_blocks, used_blocks)

        recognized_answer = getattr(block, "text", "") if block is not None else ""
        similarity, matched_keywords, missing_keywords = score_answer(answer_item.answer, recognized_answer)
        awarded_marks = round(answer_item.marks * similarity, 2)

        if block is not None:
            used_blocks.add(block.index)

        total_awarded += awarded_marks
        total_max += answer_item.marks

        notes: list[str] = []
        if match_mode == "label":
            notes.append("Matched by question number")
        elif block is None:
            notes.append("No OCR block available")
        else:
            notes.append("Matched by page order")

        if missing_keywords:
            notes.append(f"Missing keywords: {', '.join(missing_keywords[:6])}")

        results.append(
            GradeResult(
                question=answer_item.question,
                expected_answer=answer_item.answer,
                recognized_answer=recognized_answer,
                similarity=similarity,
                max_marks=answer_item.marks,
                awarded_marks=awarded_marks,
                matched_keywords=matched_keywords,
                missing_keywords=missing_keywords,
                matched_block_index=getattr(block, "index", None),
                match_mode=match_mode,
                notes="; ".join(notes),
            )
        )

    ungraded_blocks = [block.index for block in ocr_blocks if block.index not in used_blocks]
    return EvaluationSummary(results=results, total_awarded=total_awarded, total_max=total_max, ungraded_blocks=ungraded_blocks)
