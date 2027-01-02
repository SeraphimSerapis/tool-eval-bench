**GSM8K and MCQ LaTeX boxed extraction** — GSM8K now accepts valid ``\boxed{...}`` answers wrapped
in extra grouping braces (such as ``\boxed{{42}}`` or ``\boxed{{\bf 42}}``) and additional LaTeX
font/operator commands (``\mathsf``, ``\mathit``, ``\mathtt``, ``\textit``, ``\textrm``,
``\textnormal``, ``\operatorname``, ``\mbox``, ``\emph``, and legacy font switches) using a single
shared linear-time LaTeX helper module (`plugins/_latex.py`) reused by both GSM8K and MMLU /
MMLU-Pro, and removes the unread ``boxed_re`` regex field from ``MCQCuePatterns``.
