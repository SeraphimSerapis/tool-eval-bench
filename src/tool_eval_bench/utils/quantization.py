"""GGUF / llama.cpp quantization tables and model-name quantization heuristics."""

from __future__ import annotations

import re
from typing import Any

# Non-K GGUF file types from llama.cpp's llama_ftype. The Q4_0_x_y ARM layouts
# were dropped from GGUF, but files with those names exist and are not Q4_0.
_GGUF_NATIVE_TYPES = (
    "Q1_0",
    "Q2_0",
    "Q4_0",
    "Q4_1",
    "Q5_0",
    "Q5_1",
    "Q8_0",
    "Q4_0_4_4",
    "Q4_0_4_8",
    "Q4_0_8_8",
    "IQ1_S",
    "IQ1_M",
    "IQ2_XXS",
    "IQ2_XS",
    "IQ2_S",
    "IQ2_M",
    "IQ3_XXS",
    "IQ3_XS",
    "IQ3_S",
    "IQ3_M",
    "IQ4_NL",
    "IQ4_XS",
    "TQ1_0",
    "TQ2_0",
    "MXFP4",
)
# Longest first, and never followed by "_<digit>", so an unknown suffixed
# layout returns None instead of being truncated to its base type.
_GGUF_NATIVE_TYPE = re.compile(
    r"(?<![A-Z0-9])("
    + "|".join(sorted(_GGUF_NATIVE_TYPES, key=len, reverse=True))
    + r")(?![A-Z0-9]|_\d)"
)
# K-quants with llama.cpp's S/M/L sizes and Unsloth's XL. The lookbehind keeps
# ik_llama.cpp's IQ4_K, a different type, from reading as Q4_K, and the branch
# lookaheads reject unknown suffixed variants (e.g. Q4_K_MYCUSTOM, Q4_K_XL2)
# instead of backtracking to plain Q4_K.
_GGUF_K_QUANT = re.compile(
    r"(?<![A-Z0-9])(Q\d+_K(?:_(?:XL|[SML])(?![A-Z0-9])|(?![A-Z0-9]|_[A-Z])))"
)
# Delimited MLX / bit-width / bitsandbytes tokens so names like
# "mlx-community/Qwen3-8B-4bit", "Qwen3-8B-4bit-MLX", and "…-bnb-4bit" match
# without false positives on "Airbnb-4bit" or "1bitLLM".
_MLX_WORD = re.compile(r"(?<![A-Z0-9])MLX(?![A-Z0-9])")
_BIT_WIDTH = re.compile(r"(?<![A-Z0-9])(\d+)BIT(?![A-Z0-9])")
_BNB_BIT = re.compile(r"(?<![A-Z0-9])(?:BNB[-_]([48])BIT|([48])BIT[-_]BNB)(?![A-Z0-9])")
_AUTOROUND_WORD = re.compile(r"(?<![A-Z0-9])AUTOROUND(?![A-Z0-9])")
_AUTOROUND_INT = re.compile(r"(?<![A-Z0-9])INT(\d+)(?![A-Z0-9])")

# llama_ftype_name() in llama.cpp's src/llama-model-loader.cpp, which /props
# reports as model_ftype, mapped to the labels guess_quantization produces.
# Exact matches only. "(guessed) ..." names a type inferred from tensor counts,
# which turns an unrecognized tensor type into "all F32", and anything unlisted
# falls back to the model-name heuristic rather than being stored raw.
_LLAMACPP_FTYPES: dict[str, str] = {
    "all F32": "FP32",
    "F16": "FP16",
    "BF16": "BF16",
    "Q1_0": "Q1_0",
    "Q2_0": "Q2_0",
    "Q4_0": "Q4_0",
    "Q4_1": "Q4_1",
    "Q5_0": "Q5_0",
    "Q5_1": "Q5_1",
    "Q8_0": "Q8_0",
    "MXFP4 MoE": "MXFP4",
    "NVFP4": "NVFP4",
    # llama-quantize calls the medium Q2_K preset plain "Q2_K".
    "Q2_K - Medium": "Q2_K",
    "Q2_K - Small": "Q2_K_S",
    "Q3_K - Small": "Q3_K_S",
    "Q3_K - Medium": "Q3_K_M",
    "Q3_K - Large": "Q3_K_L",
    "Q4_K - Small": "Q4_K_S",
    "Q4_K - Medium": "Q4_K_M",
    "Q5_K - Small": "Q5_K_S",
    "Q5_K - Medium": "Q5_K_M",
    "Q6_K": "Q6_K",
    "TQ1_0 - 1.69 bpw ternary": "TQ1_0",
    "TQ2_0 - 2.06 bpw ternary": "TQ2_0",
    "IQ2_XXS - 2.0625 bpw": "IQ2_XXS",
    "IQ2_XS - 2.3125 bpw": "IQ2_XS",
    "IQ2_S - 2.5 bpw": "IQ2_S",
    "IQ2_M - 2.7 bpw": "IQ2_M",
    "IQ3_XS - 3.3 bpw": "IQ3_XS",
    "IQ3_XXS - 3.0625 bpw": "IQ3_XXS",
    "IQ1_S - 1.5625 bpw": "IQ1_S",
    "IQ1_M - 1.75 bpw": "IQ1_M",
    "IQ4_NL - 4.5 bpw": "IQ4_NL",
    "IQ4_XS - 4.25 bpw": "IQ4_XS",
    "IQ3_S - 3.4375 bpw": "IQ3_S",
    # LLAMA_FTYPE_MOSTLY_IQ3_M, despite the name.
    "IQ3_S mix - 3.66 bpw": "IQ3_M",
}

_QUANT_KEYWORDS: tuple[str, ...] = (
    "AWQ",
    "GPTQ",
    "GGUF",
    "EXL3",
    "EXL2",
    "NVFP4",
    "BNBQ4",
    "BNB4",
    "INT8",
    "INT4",
    "FP8",
    "FP16",
    "BF16",
)
_QUANT_KEYWORD_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = tuple(
    (kw, re.compile(rf"(?<![A-Z0-9]){kw}(?![A-Z0-9])")) for kw in _QUANT_KEYWORDS
)


def guess_quantization(model_name: str | None) -> str | None:
    """Infer quantization from model name heuristics."""
    if not isinstance(model_name, str) or not model_name:
        return None
    upper = model_name.upper()
    # AutoRound pattern (check before generic INT4/INT8)
    if _AUTOROUND_WORD.search(upper):
        int_match = _AUTOROUND_INT.search(upper)
        return f"INT{int_match.group(1)}-AutoRound" if int_match else "AutoRound"
    # GGUF quantization levels like Q4_K_M, Q5_K_S (check before generic GGUF)
    gguf_match = _GGUF_K_QUANT.search(upper)
    if gguf_match:
        return gguf_match.group(1)
    native_gguf = _GGUF_NATIVE_TYPE.search(upper)
    if native_gguf:
        return native_gguf.group(1)
    bnb_match = _BNB_BIT.search(upper)
    if bnb_match:
        return f"BNB{bnb_match.group(1) or bnb_match.group(2)}"
    if _MLX_WORD.search(upper):
        bit_match = _BIT_WIDTH.search(upper)
        if bit_match:
            return f"MLX-{bit_match.group(1)}bit"
    for keyword, pattern in _QUANT_KEYWORD_PATTERNS:
        if pattern.search(upper):
            return keyword
    return None


def llamacpp_quantization(ftype: Any) -> str | None:
    """Return the label for a llama.cpp ``model_ftype``, or None if it is not a known name."""
    return _LLAMACPP_FTYPES.get(ftype) if isinstance(ftype, str) else None


_guess_quantization = guess_quantization
_llamacpp_quantization = llamacpp_quantization
