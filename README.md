# Handwritten Paper Evaluation System

This project turns a photo of a handwritten answer sheet into an OCR and grading workflow.
It uses TrOCR large handwritten as the default recognition model, then groups the recognized text into answer blocks and compares them to the answer key you provide.

## What it does

- Upload a photo of a handwritten paper.
- Extract handwritten text from the image.
- Compare the recognized answers against your answer key.
- Show a score summary, matched keywords, missing keywords, and an annotated page preview.

## Why this model

The default OCR engine is `microsoft/trocr-large-handwritten`, which is one of the strongest local open models for handwritten text recognition.
It works best on single text-line crops, so this project adds page deskewing, line segmentation, and block grouping around it.

## Install

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## Run

```powershell
streamlit run app.py
```

The first run may download the model from Hugging Face. That is normal.

## Usage tips

- Use a flat, well-lit image.
- Keep the page upright if possible.
- Write question numbers clearly if you want the system to match answers by label.
- If the large model is too slow on your machine, switch to the base handwritten model in the sidebar.

## Answer key format

The app accepts either JSON or plain text blocks.

Example JSON:

```json
[
  {
    "question": "1",
    "answer": "Photosynthesis is the process by which green plants use sunlight to make food from carbon dioxide and water.",
    "marks": 5
  }
]
```

Example plain text:

```text
1. Photosynthesis is the process by which green plants use sunlight to make food from carbon dioxide and water.
2. The water cycle includes evaporation, condensation, precipitation, and collection.
```

## Limitations

- OCR quality depends heavily on handwriting quality and camera quality.
- The grading score is heuristic and meant for assisted evaluation, not official examination grading.
- For multi-page scripts or highly irregular layouts, you may want to process each page separately.
