"""
PromptShield AI — Local Tokenizer Adapters.
==========================================
Provides local, offline token counting adapters for supported foundation models:
1. OpenAI / GPT: Uses official `tiktoken` (`o200k_base` / `cl100k_base`) via `encoding_for_model`
   or explicit family mapping for exact local counts without network calls.
2. Google Gemini: Approximate offline SentencePiece heuristic (official exact counts require `models.countTokens` API).
3. Anthropic Claude: Approximate offline BPE heuristic (official exact counts require `POST /v1/messages/count_tokens`).
4. xAI Grok: Approximate offline SentencePiece heuristic (official exact counts require `POST /v1/tokenize-text`).
5. DeepSeek: Approximate offline BPE/CJK-aware heuristic (official tokenizer via HF `AutoTokenizer` / `deepseek_tokenizer.zip`).

Strict provenance rules:
- Distinguishes exact local measurements (`tiktoken`) from offline approximations and unsupported fallbacks.
- Sets `token_count_confidence = 1.0` ONLY for un-errored exact `tiktoken` tokenization; sets
  `token_count_confidence = None` whenever counts are approximate/unvalidated or fallback occurred.
- Exposes `official_api_method`, `fallback_used`, and `error_message` on every result.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass
import re
from typing import Any, Dict, Optional


BILLING_DISCLAIMER = (
    "Raw text token count for prompt text only (estimate of input text; not an API billing quote). "
    "Production API billing varies with system prompts, tool schemas, chat wrappers, multimodal tokens, "
    "thinking tokens, and caching/long-context tiers."
)

O200K_MODEL_PREFIXES = (
    "gpt-4o",
    "gpt-4.1",
    "gpt-4.5",
    "gpt-5",
    "gpt-6",
    "o1",
    "o3",
    "o4",
)


@dataclass
class TokenCountResult:
    token_count: int
    tokenizer_name: str
    token_count_method: str  # "exact", "approximate", "unsupported"
    token_count_confidence: Optional[float]  # 1.0 when exact deterministic tiktoken; None if unvalidated offline estimate
    token_count_disclaimer: str = BILLING_DISCLAIMER
    official_api_method: str = ""
    fallback_used: bool = False
    error_message: Optional[str] = None
    method: str = ""  # Backward compatibility alias
    is_exact: bool = True  # Backward compatibility alias
    notes: Optional[str] = None
    billing_disclaimer: str = BILLING_DISCLAIMER  # Backward compatibility alias

    def __post_init__(self):
        if not self.method:
            self.method = (
                "exact"
                if self.token_count_method == "exact"
                else ("approximate" if self.token_count_method == "approximate" else "unsupported")
            )
        self.is_exact = self.token_count_method == "exact" and not self.fallback_used
        if not self.is_exact and self.token_count_method == "exact" and self.fallback_used:
            self.token_count_method = "approximate"
            self.method = "approximate"
        if not self.token_count_disclaimer:
            self.token_count_disclaimer = BILLING_DISCLAIMER
        self.billing_disclaimer = self.token_count_disclaimer


def _estimate_offline_tokens(text: str, en_char_ratio: float, word_mult: float, cjk_tokens_per_char: float = 0.70) -> int:
    """Shared CJK- and code-aware offline estimation helper for non-OpenAI adapters."""
    cjk_chars = len(re.findall(r"[\u4e00-\u9fff\u3040-\u30ff\uac00-\ud7af]", text))
    non_cjk_chars = max(0, len(text) - cjk_chars)
    words = len(text.split())
    char_est = (non_cjk_chars / en_char_ratio) + (cjk_chars * cjk_tokens_per_char)
    if cjk_chars > non_cjk_chars * 0.25:
        return max(1, int(round(char_est)))
    word_est = (words * word_mult) + (cjk_chars * cjk_tokens_per_char)
    return max(1, int(round((char_est * 0.70) + (word_est * 0.30))))


class BaseTokenizerAdapter(ABC):
    """Abstract base class for model tokenizer adapters."""

    def __init__(self, model_id: str, tokenizer_name: str):
        self.model_id = model_id
        self.tokenizer_name = tokenizer_name

    @abstractmethod
    def count_tokens(self, text: str) -> TokenCountResult:
        """Counts or estimates tokens for input text."""
        pass


_TIKTOKEN_ENCODING_CACHE: Dict[str, Any] = {}


class OpenAITokenizerAdapter(BaseTokenizerAdapter):
    """
    Offline tokenizer adapter for OpenAI GPT/reasoning models using official tiktoken.
    Provides exact local token counts when encoding loads cleanly; switches explicitly to
    `fallback_used=True` and `token_count_method='approximate'` (`confidence=None`) if any error occurs.
    """

    def __init__(self, model_id: str, encoding_name: str = "o200k_base"):
        super().__init__(model_id=model_id, tokenizer_name=encoding_name)
        self.encoding_name = encoding_name
        self._encoding = None
        self._encoding_fallback_error: Optional[str] = None
        self._resolved_encoding_name: str = encoding_name

    def _get_encoding(self):
        if self._encoding is None:
            if self.encoding_name in _TIKTOKEN_ENCODING_CACHE:
                self._encoding = _TIKTOKEN_ENCODING_CACHE[self.encoding_name]
                self._resolved_encoding_name = self.encoding_name
                return self._encoding
            import tiktoken
            try:
                enc = tiktoken.get_encoding(self.encoding_name)
                _TIKTOKEN_ENCODING_CACHE[self.encoding_name] = enc
                self._encoding = enc
                self._resolved_encoding_name = self.encoding_name
            except Exception as primary_err:
                self._encoding_fallback_error = (
                    f"Requested tiktoken encoding '{self.encoding_name}' unavailable ({primary_err}); "
                    "fell back to 'cl100k_base'."
                )
                enc = _TIKTOKEN_ENCODING_CACHE.get("cl100k_base") or tiktoken.get_encoding("cl100k_base")
                _TIKTOKEN_ENCODING_CACHE["cl100k_base"] = enc
                self._encoding = enc
                self._resolved_encoding_name = "cl100k_base"
        return self._encoding

    def count_tokens(self, text: str) -> TokenCountResult:
        official_note = f"tiktoken local encoding ({self.encoding_name}) / OpenAI Responses & Chat Completions usage billing"
        if not text or not text.strip():
            return TokenCountResult(
                token_count=0,
                tokenizer_name=self.tokenizer_name,
                token_count_method="exact",
                token_count_confidence=1.0,
                token_count_disclaimer=BILLING_DISCLAIMER,
                official_api_method=official_note,
                fallback_used=False,
                method="exact",
                is_exact=True,
                notes="Zero tokens for empty or whitespace-only input.",
            )

        try:
            encoding = self._get_encoding()
            tokens = encoding.encode(text, disallowed_special=())
            count = len(tokens)
            if self._encoding_fallback_error:
                return TokenCountResult(
                    token_count=count,
                    tokenizer_name=self._resolved_encoding_name,
                    token_count_method="approximate",
                    token_count_confidence=None,
                    token_count_disclaimer=f"{self._encoding_fallback_error} {BILLING_DISCLAIMER}",
                    official_api_method=official_note,
                    fallback_used=True,
                    error_message=self._encoding_fallback_error,
                    method="approximate",
                    is_exact=False,
                    notes=self._encoding_fallback_error,
                )
            return TokenCountResult(
                token_count=count,
                tokenizer_name=self.tokenizer_name,
                token_count_method="exact",
                token_count_confidence=1.0,
                token_count_disclaimer=BILLING_DISCLAIMER,
                official_api_method=official_note,
                fallback_used=False,
                method="exact",
                is_exact=True,
                notes=f"Exact local BPE token count using tiktoken ({self.tokenizer_name}).",
            )
        except Exception as e:
            chars = len(text)
            est = max(1, int(round(chars / 4.0)))
            err_msg = f"Local tiktoken encoding failure: {e}"
            return TokenCountResult(
                token_count=est,
                tokenizer_name="character_ratio_fallback",
                token_count_method="approximate",
                token_count_confidence=None,
                token_count_disclaimer=f"Fallback char-ratio estimation used ({err_msg}). {BILLING_DISCLAIMER}",
                official_api_method=official_note,
                fallback_used=True,
                error_message=err_msg,
                method="approximate",
                is_exact=False,
                notes=err_msg,
            )


class GeminiTokenizerAdapter(BaseTokenizerAdapter):
    """
    Offline approximation adapter for Google Gemini models.
    Official exact counts require Google's free `models.countTokens` API endpoint (not called offline).
    """

    def __init__(self, model_id: str):
        super().__init__(model_id=model_id, tokenizer_name="gemini_sentencepiece_local_approx")

    def count_tokens(self, text: str) -> TokenCountResult:
        official_note = "Google Gemini API models.countTokens / Vertex AI countTokens"
        disclaimer = (
            "Approximate offline token count (not empirically calibrated against Gemini SentencePiece weights). "
            f"Official exact counts require remote `{official_note}`. " + BILLING_DISCLAIMER
        )
        if not text or not text.strip():
            return TokenCountResult(
                token_count=0,
                tokenizer_name=self.tokenizer_name,
                token_count_method="approximate",
                token_count_confidence=None,
                token_count_disclaimer=disclaimer,
                official_api_method=official_note,
                fallback_used=False,
                method="approximate",
                is_exact=False,
                notes="Zero tokens for empty or whitespace-only input.",
            )

        is_code = bool(re.search(r"```|def |class |function|import |<[a-z]+>|SELECT |WHERE |[{};]", text))
        est = _estimate_offline_tokens(text, en_char_ratio=3.60 if is_code else 4.15, word_mult=1.25 if is_code else 1.30)

        return TokenCountResult(
            token_count=est,
            tokenizer_name=self.tokenizer_name,
            token_count_method="approximate",
            token_count_confidence=None,
            token_count_disclaimer=disclaimer,
            official_api_method=official_note,
            fallback_used=False,
            method="approximate",
            is_exact=False,
            notes=(
                "Offline heuristic estimate only (confidence unvalidated locally; exact count requires remote "
                "Google models.countTokens API)."
            ),
        )


class ClaudeTokenizerAdapter(BaseTokenizerAdapter):
    """
    Offline approximation adapter for Anthropic Claude models.
    Official exact counts require Anthropic's `POST /v1/messages/count_tokens` endpoint (not called offline).
    """

    def __init__(self, model_id: str):
        super().__init__(model_id=model_id, tokenizer_name="claude_local_approx")

    def count_tokens(self, text: str) -> TokenCountResult:
        official_note = "Anthropic API POST /v1/messages/count_tokens"
        disclaimer = (
            "Approximate offline token count (not empirically calibrated against proprietary Claude tokenizer). "
            f"Official exact counts require `{official_note}`. " + BILLING_DISCLAIMER
        )
        if not text or not text.strip():
            return TokenCountResult(
                token_count=0,
                tokenizer_name=self.tokenizer_name,
                token_count_method="approximate",
                token_count_confidence=None,
                token_count_disclaimer=disclaimer,
                official_api_method=official_note,
                fallback_used=False,
                method="approximate",
                is_exact=False,
                notes="Zero tokens for empty or whitespace-only input.",
            )

        is_code = bool(re.search(r"```|def |class |function|import |<[a-z]+>|SELECT |WHERE |[{};]", text))
        est = _estimate_offline_tokens(text, en_char_ratio=3.50 if is_code else 3.95, word_mult=1.28 if is_code else 1.32)

        return TokenCountResult(
            token_count=est,
            tokenizer_name=self.tokenizer_name,
            token_count_method="approximate",
            token_count_confidence=None,
            token_count_disclaimer=disclaimer,
            official_api_method=official_note,
            fallback_used=False,
            method="approximate",
            is_exact=False,
            notes=(
                "Offline heuristic estimate only (confidence unvalidated locally; exact count requires "
                "Anthropic count_tokens API)."
            ),
        )


class GrokTokenizerAdapter(BaseTokenizerAdapter):
    """
    Offline approximation adapter for xAI Grok models.
    Official exact counts require xAI's `POST /v1/tokenize-text` API endpoint (not called offline).
    """

    def __init__(self, model_id: str):
        super().__init__(model_id=model_id, tokenizer_name="xai_grok_local_approx")

    def count_tokens(self, text: str) -> TokenCountResult:
        official_note = "xAI API POST /v1/tokenize-text"
        disclaimer = (
            "Approximate offline token count (not empirically calibrated against xAI tokenizer). "
            f"Official exact counts require `{official_note}`. " + BILLING_DISCLAIMER
        )
        if not text or not text.strip():
            return TokenCountResult(
                token_count=0,
                tokenizer_name=self.tokenizer_name,
                token_count_method="approximate",
                token_count_confidence=None,
                token_count_disclaimer=disclaimer,
                official_api_method=official_note,
                fallback_used=False,
                method="approximate",
                is_exact=False,
                notes="Zero tokens for empty or whitespace-only input.",
            )

        is_code = bool(re.search(r"```|def |class |function|import |<[a-z]+>|SELECT |WHERE |[{};]", text))
        est = _estimate_offline_tokens(text, en_char_ratio=3.55 if is_code else 4.05, word_mult=1.26 if is_code else 1.30)

        return TokenCountResult(
            token_count=est,
            tokenizer_name=self.tokenizer_name,
            token_count_method="approximate",
            token_count_confidence=None,
            token_count_disclaimer=disclaimer,
            official_api_method=official_note,
            fallback_used=False,
            method="approximate",
            is_exact=False,
            notes=(
                "Offline heuristic estimate only (confidence unvalidated locally; exact count requires "
                "xAI /v1/tokenize-text API)."
            ),
        )


class DeepSeekTokenizerAdapter(BaseTokenizerAdapter):
    """
    Offline approximation adapter for DeepSeek models.
    Official exact local tokenization requires DeepSeek's HuggingFace AutoTokenizer or
    `deepseek_tokenizer.zip`; without those weights downloaded locally, this uses DeepSeek's
    documented conversion guidelines (~0.3 tokens/EN char, ~0.6 tokens/ZH char).
    """

    def __init__(self, model_id: str):
        super().__init__(model_id=model_id, tokenizer_name="deepseek_hf_tokenizer_local_approx")

    def count_tokens(self, text: str) -> TokenCountResult:
        official_note = "DeepSeek HuggingFace AutoTokenizer (deepseek_tokenizer.zip) / API usage payload"
        disclaimer = (
            "Approximate offline token count using DeepSeek documented char-ratio heuristics "
            "(~0.3 tokens/EN char, ~0.6 tokens/CJK char); exact local counts require downloaded HF tokenizer weights. "
            + BILLING_DISCLAIMER
        )
        if not text or not text.strip():
            return TokenCountResult(
                token_count=0,
                tokenizer_name=self.tokenizer_name,
                token_count_method="approximate",
                token_count_confidence=None,
                token_count_disclaimer=disclaimer,
                official_api_method=official_note,
                fallback_used=False,
                method="approximate",
                is_exact=False,
                notes="Zero tokens for empty or whitespace-only input.",
            )

        is_code = bool(re.search(r"```|def |class |function|import |<[a-z]+>|SELECT |WHERE |[{};]", text))
        # Docs guideline: ~0.3 tokens/EN char (~3.33 chars/tok) and ~0.6 tokens/Chinese char
        est = _estimate_offline_tokens(
            text,
            en_char_ratio=3.20 if is_code else 3.33,
            word_mult=1.25 if is_code else 1.28,
            cjk_tokens_per_char=0.60,
        )

        return TokenCountResult(
            token_count=est,
            tokenizer_name=self.tokenizer_name,
            token_count_method="approximate",
            token_count_confidence=None,
            token_count_disclaimer=disclaimer,
            official_api_method=official_note,
            fallback_used=False,
            method="approximate",
            is_exact=False,
            notes="Offline heuristic based on DeepSeek docs (~0.3 tok/EN char, ~0.6 tok/ZH char; HF weights not bundled).",
        )


class UnsupportedTokenizerAdapter(BaseTokenizerAdapter):
    """
    Fallback adapter for unknown or unsupported model architectures.
    Explicitly marks `fallback_used=True` and `token_count_confidence=None`.
    """

    def __init__(self, model_id: str):
        super().__init__(model_id=model_id, tokenizer_name="unsupported")

    def count_tokens(self, text: str) -> TokenCountResult:
        chars = len(text) if text else 0
        est = max(0, int(round(chars / 4.0))) if chars > 0 else 0
        disclaimer = (
            f"Unsupported model architecture '{self.model_id}': fallback ~4 chars/token estimate (unvalidated). "
            + BILLING_DISCLAIMER
        )
        return TokenCountResult(
            token_count=est,
            tokenizer_name=self.tokenizer_name,
            token_count_method="unsupported",
            token_count_confidence=None,
            token_count_disclaimer=disclaimer,
            official_api_method="None (unsupported model architecture)",
            fallback_used=True,
            error_message=f"No tokenizer mapping for model_id '{self.model_id}'.",
            method="unsupported",
            is_exact=False,
            notes=f"Model architecture '{self.model_id}' lacks a dedicated tokenizer adapter; char-ratio fallback used.",
        )


def _resolve_openai_encoding(model_id: str) -> str:
    """Resolves official OpenAI tiktoken encoding via tiktoken.encoding_for_model or prefix rules."""
    low = model_id.strip().lower()
    if any(low.startswith(prefix) or prefix in low for prefix in O200K_MODEL_PREFIXES):
        return "o200k_base"
    try:
        import tiktoken
        enc = tiktoken.encoding_for_model(low)
        return enc.name
    except Exception:
        pass
    return "cl100k_base"


def get_tokenizer_adapter(model_id: str) -> BaseTokenizerAdapter:
    """
    Factory resolving the appropriate tokenizer adapter for a model ID.
    Properly maps GPT-4.1, GPT-4.5, GPT-4o, GPT-5/6, and o1/o3/o4 reasoning models to `o200k_base`.
    """
    low = model_id.lower().strip()
    if any(tok in low for tok in ("gpt", "o1", "o3", "o4")):
        encoding = _resolve_openai_encoding(low)
        return OpenAITokenizerAdapter(model_id=model_id, encoding_name=encoding)
    elif "gemini" in low:
        return GeminiTokenizerAdapter(model_id=model_id)
    elif "claude" in low:
        return ClaudeTokenizerAdapter(model_id=model_id)
    elif "grok" in low:
        return GrokTokenizerAdapter(model_id=model_id)
    elif "deepseek" in low:
        return DeepSeekTokenizerAdapter(model_id=model_id)
    else:
        return UnsupportedTokenizerAdapter(model_id=model_id)
