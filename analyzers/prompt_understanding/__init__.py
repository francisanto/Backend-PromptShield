"""
Prompt Understanding Subpackage for PromptShield AI.
Combines Task Classification, Prompt Feature Extraction, and Intent Parsing.
"""

from analyzers.prompt_understanding.task_classifier import (
    TaskClassificationResult,
    LocalTaskClassifier,
    get_task_classifier,
    task_classifier,
)
from analyzers.prompt_understanding.feature_extractor import (
    PromptFeatures,
    PromptFeatureExtractor,
    feature_extractor,
)
from analyzers.prompt_understanding.intent_analyzer import (
    PromptIntentType,
    IntentAnalysisResult,
    IntentAnalyzer,
    intent_analyzer,
)
from analyzers.prompt_understanding.segmentation import (
    PromptSegment,
    segment_prompt_sections,
    get_security_relevant_segments,
)

__all__ = [
    "TaskClassificationResult",
    "LocalTaskClassifier",
    "get_task_classifier",
    "task_classifier",
    "PromptFeatures",
    "PromptFeatureExtractor",
    "feature_extractor",
    "PromptIntentType",
    "IntentAnalysisResult",
    "IntentAnalyzer",
    "intent_analyzer",
    "PromptSegment",
    "segment_prompt_sections",
    "get_security_relevant_segments",
]
