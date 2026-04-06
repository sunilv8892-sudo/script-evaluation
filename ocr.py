from __future__ import annotations

import os
import re
from dataclasses import dataclass
from functools import lru_cache
from typing import Iterable

import cv2
import numpy as np
import torch
from PIL import Image, ImageOps
from transformers import TrOCRProcessor, VisionEncoderDecoderModel

DEFAULT_TROCR_MODEL = "microsoft/trocr-large-handwritten"
FALLBACK_TROCR_MODEL = "microsoft/trocr-base-handwritten"

QUESTION_PATTERN = re.compile(
    r"^\s*(?:q(?:uestion)?\s*)?(\d{1,3})(?:\s*[\.)\-:\]]\s*|\s+)",
    re.IGNORECASE,
)


@dataclass(slots=True)
class LineCrop:
    index: int
    bbox: tuple[int, int, int, int]
    image: np.ndarray


@dataclass(slots=True)
class TextBlock:
    index: int
    bbox: tuple[int, int, int, int]
    raw_text: str
    text: str
    question_label: str | None
    line_count: int


def _as_rgb_array(image: Image.Image | np.ndarray) -> np.ndarray:
    if isinstance(image, Image.Image):
        return np.array(image.convert("RGB"))

    array = np.asarray(image)
    if array.ndim == 2:
        return cv2.cvtColor(array, cv2.COLOR_GRAY2RGB)
    if array.shape[2] == 4:
        return cv2.cvtColor(array, cv2.COLOR_RGBA2RGB)
    return array[:, :, ::-1] if array.shape[2] == 3 else array


def _limit_page_size(image: np.ndarray, max_side: int = 2200) -> np.ndarray:
    height, width = image.shape[:2]
    largest_side = max(height, width)
    if largest_side <= max_side:
        return image
    scale = max_side / float(largest_side)
    new_width = max(1, int(round(width * scale)))
    new_height = max(1, int(round(height * scale)))
    return cv2.resize(image, (new_width, new_height), interpolation=cv2.INTER_AREA)


def _deskew_image(image: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    binary = cv2.adaptiveThreshold(
        blur,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        31,
        15,
    )

    coords = np.column_stack(np.where(binary > 0))
    if coords.size == 0:
        return image

    angle = cv2.minAreaRect(coords)[-1]
    if angle < -45:
        angle = -(90 + angle)
    else:
        angle = -angle

    if abs(angle) < 0.3:
        return image

    height, width = image.shape[:2]
    center = (width // 2, height // 2)
    rotation_matrix = cv2.getRotationMatrix2D(center, angle, 1.0)
    return cv2.warpAffine(
        image,
        rotation_matrix,
        (width, height),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REPLICATE,
    )


def _binary_for_projection(image: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    blur = cv2.GaussianBlur(gray, (3, 3), 0)
    binary = cv2.adaptiveThreshold(
        blur,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        35,
        15,
    )
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
    return cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)


def _contiguous_spans(mask: np.ndarray) -> list[tuple[int, int]]:
    spans: list[tuple[int, int]] = []
    start: int | None = None
    for index, value in enumerate(mask.tolist()):
        if value and start is None:
            start = index
            continue
        if not value and start is not None:
            spans.append((start, index))
            start = None
    if start is not None:
        spans.append((start, len(mask)))
    return spans


def _merge_nearby_spans(spans: list[tuple[int, int]], max_gap: int) -> list[tuple[int, int]]:
    if not spans:
        return []

    merged = [spans[0]]
    for start, end in spans[1:]:
        previous_start, previous_end = merged[-1]
        if start - previous_end <= max_gap:
            merged[-1] = (previous_start, max(previous_end, end))
        else:
            merged.append((start, end))
    return merged


def _tight_horizontal_bounds(band: np.ndarray) -> tuple[int, int] | None:
    column_mask = np.any(band > 0, axis=0)
    columns = np.where(column_mask)[0]
    if columns.size == 0:
        return None
    return int(columns[0]), int(columns[-1] + 1)


def segment_text_lines(image: np.ndarray) -> list[LineCrop]:
    projection = _binary_for_projection(image)
    row_counts = np.sum(projection > 0, axis=1)
    row_threshold = max(10, int(image.shape[1] * 0.01))
    active_rows = row_counts > row_threshold

    row_spans = _merge_nearby_spans(_contiguous_spans(active_rows), max_gap=max(6, image.shape[0] // 250))
    if not row_spans:
        height, width = image.shape[:2]
        return [LineCrop(index=0, bbox=(0, 0, width, height), image=image)]

    line_crops: list[LineCrop] = []
    height, width = image.shape[:2]
    padding = max(8, min(width, height) // 120)

    for line_index, (top, bottom) in enumerate(row_spans):
        band = projection[top:bottom, :]
        tight_bounds = _tight_horizontal_bounds(band)
        if tight_bounds is None:
            continue

        left, right = tight_bounds
        y1 = max(0, top - padding)
        y2 = min(height, bottom + padding)
        x1 = max(0, left - padding)
        x2 = min(width, right + padding)
        crop = image[y1:y2, x1:x2]

        if crop.size == 0:
            continue

        line_crops.append(LineCrop(index=len(line_crops), bbox=(x1, y1, x2, y2), image=crop))

    if not line_crops:
        return [LineCrop(index=0, bbox=(0, 0, width, height), image=image)]

    return line_crops


@lru_cache(maxsize=4)
def load_handwriting_ocr(model_name: str = DEFAULT_TROCR_MODEL):
    candidates = [model_name]
    if FALLBACK_TROCR_MODEL not in candidates:
        candidates.append(FALLBACK_TROCR_MODEL)

    last_error: Exception | None = None
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    for candidate in candidates:
        try:
            processor = TrOCRProcessor.from_pretrained(candidate)
            model = VisionEncoderDecoderModel.from_pretrained(candidate)
            model.to(device)
            model.eval()
            return processor, model, device, candidate
        except Exception as exc:  # pragma: no cover - surfaced to the caller with context
            last_error = exc

    raise RuntimeError(f"Unable to load handwriting OCR model. Last error: {last_error}")


def _prepare_crop_for_ocr(crop: np.ndarray) -> Image.Image:
    pil = Image.fromarray(crop).convert("RGB")
    pil = ImageOps.expand(pil, border=16, fill="white")
    if pil.height < 48:
        scale = 48 / float(max(1, pil.height))
        new_width = max(32, int(round(pil.width * scale)))
        pil = pil.resize((new_width, 48), Image.Resampling.BICUBIC)
    return pil


def _batch(iterable: list, batch_size: int):
    for start in range(0, len(iterable), batch_size):
        yield iterable[start : start + batch_size]


def ocr_line_images(line_images: list[np.ndarray], model_name: str = DEFAULT_TROCR_MODEL, batch_size: int = 4) -> list[str]:
    if not line_images:
        return []

    processor, model, device, _ = load_handwriting_ocr(model_name)
    texts: list[str] = []

    for batch in _batch(line_images, max(1, batch_size)):
        prepared_batch = [_prepare_crop_for_ocr(crop) for crop in batch]
        inputs = processor(images=prepared_batch, return_tensors="pt")
        pixel_values = inputs.pixel_values.to(device)

        with torch.no_grad():
            generated_ids = model.generate(pixel_values, max_new_tokens=64)

        decoded = processor.batch_decode(generated_ids, skip_special_tokens=True)
        texts.extend(text.strip() for text in decoded)

    return texts


def _clean_question_prefix(text: str) -> tuple[str | None, str]:
    stripped = text.strip()
    if not stripped:
        return None, ""

    match = QUESTION_PATTERN.match(stripped)
    if not match:
        return None, stripped

    question = match.group(1)
    remainder = stripped[match.end() :].strip()
    return question, remainder or stripped


def _group_lines_into_blocks(line_crops: list[LineCrop], line_texts: list[str]) -> list[TextBlock]:
    if not line_crops:
        return []

    ordered = list(zip(line_crops, line_texts))
    heights = [crop.bbox[3] - crop.bbox[1] for crop, _ in ordered]
    median_height = float(np.median(heights)) if heights else 24.0
    block_gap = max(24, int(median_height * 1.8))

    blocks: list[TextBlock] = []
    current_lines: list[str] = []
    current_bbox: list[int] | None = None
    current_index = 0
    previous_bottom: int | None = None

    def flush_block() -> None:
        nonlocal current_lines, current_bbox, current_index
        if not current_lines or current_bbox is None:
            current_lines = []
            current_bbox = None
            return
        raw_text = "\n".join(line for line in current_lines if line).strip()
        question_label, cleaned_text = _clean_question_prefix(raw_text)
        blocks.append(
            TextBlock(
                index=current_index,
                bbox=(current_bbox[0], current_bbox[1], current_bbox[2], current_bbox[3]),
                raw_text=raw_text,
                text=cleaned_text,
                question_label=question_label,
                line_count=len(current_lines),
            )
        )
        current_index += 1
        current_lines = []
        current_bbox = None

    for crop, text in ordered:
        x1, y1, x2, y2 = crop.bbox
        if previous_bottom is not None and y1 - previous_bottom > block_gap:
            flush_block()

        if current_bbox is None:
            current_bbox = [x1, y1, x2, y2]
        else:
            current_bbox[0] = min(current_bbox[0], x1)
            current_bbox[1] = min(current_bbox[1], y1)
            current_bbox[2] = max(current_bbox[2], x2)
            current_bbox[3] = max(current_bbox[3], y2)

        current_lines.append(text)
        previous_bottom = y2

    flush_block()
    return blocks


def extract_text_blocks(
    image: Image.Image | np.ndarray,
    model_name: str = DEFAULT_TROCR_MODEL,
    batch_size: int = 4,
) -> list[TextBlock]:
    rgb_image = _limit_page_size(_as_rgb_array(image))
    rgb_image = _deskew_image(rgb_image)
    line_crops = segment_text_lines(rgb_image)
    line_images = [crop.image for crop in line_crops]
    line_texts = ocr_line_images(line_images, model_name=model_name, batch_size=batch_size)
    return _group_lines_into_blocks(line_crops, line_texts)


def annotate_blocks(image: Image.Image | np.ndarray, blocks: list[TextBlock]) -> Image.Image:
    rgb_image = _as_rgb_array(image).copy()
    bgr = cv2.cvtColor(rgb_image, cv2.COLOR_RGB2BGR)

    for block in blocks:
        x1, y1, x2, y2 = block.bbox
        cv2.rectangle(bgr, (x1, y1), (x2, y2), (212, 175, 55), 2)
        label = f"{block.index + 1}"
        if block.question_label:
            label = f"Q{block.question_label}"
        y_offset = max(18, y1 + 20)
        cv2.putText(
            bgr,
            label,
            (x1 + 4, y_offset),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (212, 175, 55),
            2,
            cv2.LINE_AA,
        )

    return Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
