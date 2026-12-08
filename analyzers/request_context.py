"""
Per-Request Analysis Context for PromptShield AI.
Provides thread-isolated, request-scoped caching so sensitive data scans,
feature extraction, task classification, security analysis, and tokenization
are never executed repeatedly on identical text within a single request.
"""

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Optional, Tuple


@dataclass
class RequestAnalysisContext:
    """
    Request-scoped cache container. Instantiate one per workflow or API/CLI call;
    never store or share across independent user requests.
    """

    sensitive_data_cache: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    features_cache: Dict[str, Any] = field(default_factory=dict)
    prompt_security_cache: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    token_count_cache: Dict[Tuple[str, str], Any] = field(default_factory=dict)
    task_classification_cache: Dict[Tuple[str, str], Any] = field(default_factory=dict)
    scope_prediction_cache: Dict[Tuple[str, str], Any] = field(default_factory=dict)

    def get_or_compute_sensitive_data(self, text: str, fn: Callable[[str], Dict[str, Any]]) -> Dict[str, Any]:
        if text not in self.sensitive_data_cache:
            self.sensitive_data_cache[text] = fn(text)
        return self.sensitive_data_cache[text]

    def get_or_compute_features(self, text: str, fn: Callable[[str], Any]) -> Any:
        if text not in self.features_cache:
            self.features_cache[text] = fn(text)
        return self.features_cache[text]

    def get_or_compute_prompt_security(
        self,
        text: str,
        fn: Callable[[str], Dict[str, Any]],
        version: str = "v1",
    ) -> Dict[str, Any]:
        cache_key = text if version == "v1" else f"{version}::{text}"
        if cache_key not in self.prompt_security_cache:
            self.prompt_security_cache[cache_key] = fn(text)
        return self.prompt_security_cache[cache_key]

    def get_or_compute_token_count(self, model_id: str, text: str, fn: Callable[[], Any]) -> Any:
        key = (model_id, text)
        if key not in self.token_count_cache:
            self.token_count_cache[key] = fn()
        return self.token_count_cache[key]

    def get_or_compute_task(self, version: str, text: str, fn: Callable[[str], Any]) -> Any:
        key = (version, text)
        if key not in self.task_classification_cache:
            self.task_classification_cache[key] = fn(text)
        return self.task_classification_cache[key]

    def get_or_compute_scope(self, version: str, text: str, fn: Callable[[str], Any]) -> Any:
        key = (version, text)
        if key not in self.scope_prediction_cache:
            self.scope_prediction_cache[key] = fn(text)
        return self.scope_prediction_cache[key]

