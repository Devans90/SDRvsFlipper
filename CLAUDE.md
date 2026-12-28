# RF emitter identification

## Goal
Identify which of my own 433 MHz remotes transmitted, from raw IQ.
Include an "unknown" result. Learning project; I want to understand the code.

## Environment
- Windows, native. RTX 4070 Ti SUPER (16 GB). Python managed with uv.
- NESDR SMArt v5 (RTL-SDR), receive only.

## Conventions
- PyTorch, Pydantic for configs and metadata, Plotly for plots, MLflow local.
- Type hints, small functions, pytest for signal processing code.

## Rules
- Never write code that transmits.
- data/ is gitignored. Never commit captures (they include my car fob).
- Don't print raw IQ arrays; report shapes and summary statistics.
- Split train/test by recording session, never by burst.
- Ask before adding a dependency.

## How to work with me
- Plan before editing. Explain signal processing choices briefly.
- I write burst detection and the training loop; you review them.
- Run tests before saying a task is done, and show the output.

## Commands
- uv run pytest
