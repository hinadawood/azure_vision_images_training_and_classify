# Azure Custom Vision Image Classification

Answers two separate questions about an image with Azure Custom Vision: **is this rice?** and **is this bird?** The result is `Rice`, `Bird`, `Rice, Bird` or `none`. A tag counts when it scores 0.8 or higher.

The project uses `classification_type="Multilabel"`, so each tag is scored on its own. One can be high while the other is low, or both can be high or low. With the default, multiclass, the tags compete and the scores add up to about 100%.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
cp .env.example .env
```

Fill in the values in `.env`.

## Run

Run all commands from the project root.

```bash
.venv/bin/python main.py
```

This trains a model in a new project, classifies the images in `Images/Test`, then asks (`yes`/`no`) whether to delete the project.

## Errors

If training, prediction or cleanup fails, `main.py` logs which step failed with the full traceback, and exits with code 1. A failed run can leave its project in Azure.


## Tests

No credentials or network needed.

```bash
.venv/bin/python -m pip install pytest
.venv/bin/python -m pytest tests
```
