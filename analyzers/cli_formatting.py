"""
Shared Terminal Formatting & Presentation Helpers for PromptShield AI CLI.
Pure formatting / ANSI color utilities with zero business or orchestration logic.
"""

import os
import sys
from typing import Any, Dict, List, Optional

from analyzers.implementation_scope_predictor import ScopePredictionResult
from analyzers.model_comparison.engine import ModelComparisonReport
from analyzers.prompt_analyzer import RISK_METADATA, generate_recommendations, summarize_risk_confidence
from analyzers.prompt_optimizer import OptimizationResult
from analyzers.sensitive_data_detector import mask_sensitive_text


def _fmt_tok_conf(method: str, confidence: Optional[float], compact: bool = False) -> str:
    """Formats token counting method and optional confidence without failing on None."""
    if confidence is None:
        return f"{method} (unval)" if compact else f"{method}, confidence unvalidated locally"
    return f"{method} ({confidence:.2f})" if compact else f"{method}, confidence {confidence:.2f}"


class Colors:
    """ANSI color formatting with automatic TTY and NO_COLOR detection."""

    def __init__(self, enabled: bool = True):
        self.enabled = enabled

    @property
    def RESET(self) -> str:
        return "\033[0m" if self.enabled else ""

    @property
    def BOLD(self) -> str:
        return "\033[1m" if self.enabled else ""

    @property
    def DIM(self) -> str:
        return "\033[2m" if self.enabled else ""

    @property
    def RED(self) -> str:
        return "\033[91m" if self.enabled else ""

    @property
    def GREEN(self) -> str:
        return "\033[92m" if self.enabled else ""

    @property
    def YELLOW(self) -> str:
        return "\033[93m" if self.enabled else ""

    @property
    def BLUE(self) -> str:
        return "\033[94m" if self.enabled else ""

    @property
    def CYAN(self) -> str:
        return "\033[96m" if self.enabled else ""

    @property
    def MAGENTA(self) -> str:
        return "\033[95m" if self.enabled else ""


def is_color_supported() -> bool:
    """Checks whether ANSI color output is appropriate for the current terminal."""
    if os.environ.get("NO_COLOR"):
        return False
    return hasattr(sys.stdout, "isatty") and sys.stdout.isatty()


def get_banner(colors: Colors) -> str:
    """Returns the PromptShield AI ASCII workspace banner."""
    banner_text = r"""
================================================================================
  ____                            _   ____  _     _      _     _      _    ___ 
 |  _ \ _ __ ___  _ __ ___  _ __ | |_/ ___|| |__ (_) ___| | __| |    / \  |_ _|
 | |_) | '__/ _ \| '_ ` _ \| '_ \| __\___ \| '_ \| |/ _ \ |/ _` |   / _ \  | | 
 |  __/| | | (_) | | | | | | |_) | |_ ___) | | | | |  __/ | (_| |  / ___ \ | | 
 |_|   |_|  \___/|_| |_| |_| .__/ \__|____/|_| |_|_|\___|_|\__,_| /_/   \_\___|
                           |_|                                                  
      PromptShield AI — Unified Security & Risk Intelligence Platform
================================================================================
"""
    return f"{colors.CYAN}{banner_text}{colors.RESET}"


def get_cli_banner(colors: Colors) -> str:
    """Returns the compact Guided Unified Workflow CLI header banner."""
    lines = [
        f"{colors.BOLD}{colors.CYAN}================================================================================{colors.RESET}",
        f"{colors.BOLD}{colors.CYAN}        PROMPTSHIELD AI — UNIFIED WORKFLOW & ANALYSIS WORKSPACE        {colors.RESET}",
        f"{colors.DIM}   Local Security, Scope Prediction, Architecture Sizing & Model Evaluation     {colors.RESET}",
        f"{colors.BOLD}{colors.CYAN}================================================================================{colors.RESET}",
    ]
    return "\n".join(lines)


def format_security_report(
    prompt: str,
    analysis_result: Dict[str, Any],
    colors: Optional[Colors] = None,
) -> str:
    """
    Formats the PromptShield AI unified security report.
    Integrates Prompt Security, Application Risks, Declared Controls, and Sensitive Data.
    """
    if colors is None:
        colors = Colors(enabled=False)

    lines: List[str] = []
    rule = "=" * 80
    subrule = "-" * 80

    lines.append(rule)
    lines.append(f"{colors.BOLD}{colors.CYAN}              PROMPTSHIELD AI — UNIFIED SECURITY REPORT{colors.RESET}")
    lines.append(rule)

    sanitized_prompt = mask_sensitive_text(prompt)
    preview = sanitized_prompt if len(sanitized_prompt) <= 300 else f"{sanitized_prompt[:297]}..."

    char_count = len(prompt)
    word_count = len(prompt.split())
    line_count = len(prompt.splitlines())

    lines.append(f"\n{colors.BOLD}[ PROMPT SUMMARY ]{colors.RESET}")
    lines.append(f"  Length: {char_count} chars | {word_count} words | {line_count} line(s)")
    task_cls = analysis_result.get("task_classification") or {}
    if task_cls:
        tc_domain = task_cls.get("primary_domain") or analysis_result.get("task_type", "unknown")
        tc_ver = task_cls.get("model_version", "v1")
        tc_ml = task_cls.get("ml_predicted_category")
        ml_note = f", ml={tc_ml}" if tc_ml else ""
        lines.append(f"  Task Domain: {tc_domain} (classifier={tc_ver}{ml_note})")
    lines.append("  Prompt Content (Secrets Redacted for Display):")
    for pline in preview.splitlines():
        lines.append(f"    {pline}")

    prompt_sec = analysis_result.get("prompt_security") or {}
    sec_status = prompt_sec.get("status", "unknown")

    lines.append(f"\n{subrule}")
    lines.append(f"{colors.BOLD}1. PROMPT SECURITY ANALYSIS (Adversarial Malice & Injection){colors.RESET}")
    lines.append(subrule)

    if sec_status == "success":
        is_mal = prompt_sec.get("is_malicious")
        mal_prob = prompt_sec.get("malicious_probability", 0.0)
        ben_prob = prompt_sec.get("benign_probability", 0.0)
        verdict_badge = (
            f"{colors.BOLD}{colors.RED}[ ADVERSARIAL / MALICIOUS ]{colors.RESET}"
            if is_mal
            else f"{colors.BOLD}{colors.GREEN}[ BENIGN ]{colors.RESET}"
        )
        lines.append(f"  Analyzer Status:       {colors.GREEN}SUCCESS{colors.RESET}")
        lines.append(f"  Model Version:         {prompt_sec.get('model_version', 'v1')} (threshold={float(prompt_sec.get('decision_threshold', 0.50)):.2f})")
        lines.append(f"  Classification:        {verdict_badge}")
        lines.append(f"  Malicious Probability: {mal_prob * 100:.2f}%")
        lines.append(f"  Benign Probability:    {ben_prob * 100:.2f}%")
        lines.append(f"  Model Context:         {prompt_sec.get('disclaimer', '')}")
    elif sec_status == "model_unavailable":
        lines.append(f"  Analyzer Status:       {colors.RED}MODEL UNAVAILABLE{colors.RESET}")
        lines.append(f"  Classification:        {colors.YELLOW}[ UNVERIFIED — MODEL OFFLINE ]{colors.RESET}")
        lines.append(f"  {colors.RED}[!] CRITICAL WARNING: Model artifact missing!{colors.RESET}")
        lines.append("      DO NOT assume this prompt is benign.")
        lines.append("      To train/restore: .venv/bin/python training/train_prompt_security_model.py")
        if prompt_sec.get("error"):
            lines.append(f"      Details: {prompt_sec['error']}")
    else:
        lines.append(f"  Analyzer Status:       {colors.RED}ERROR{colors.RESET}")
        lines.append(f"  Classification:        {colors.YELLOW}[ UNVERIFIED — INFERENCE ERROR ]{colors.RESET}")
        lines.append(f"  {colors.RED}[!] WARNING: Inference failed; prompt safety cannot be confirmed.{colors.RESET}")
        if prompt_sec.get("error"):
            lines.append(f"      Error: {prompt_sec['error']}")

    app_risk = analysis_result.get("application_risks") or {}
    app_status = app_risk.get("status", "unknown")

    lines.append(f"\n{subrule}")
    lines.append(f"{colors.BOLD}2. APPLICATION ATTACK SURFACES & SECURITY CONTROLS (Architectural Evaluation){colors.RESET}")
    lines.append(subrule)

    if app_status == "success":
        app_ver = app_risk.get("model_version", "v1")
        app_var = app_risk.get("model_variant")
        var_note = f" ({app_var})" if app_var else ""
        lines.append(f"  Model Version:         {app_ver}{var_note} [contract={app_risk.get('input_contract', 'prompt_only')}]")
        raw_ml = app_risk.get("raw_ml_predictions")
        if raw_ml is not None:
            lines.append(f"  Raw ML Predictions:    {', '.join(raw_ml) if raw_ml else 'None above threshold'}")
        declared_controls = app_risk.get("declared_controls") or []
        declared_negations = app_risk.get("declared_negations") or []
        suppressed_risks = app_risk.get("suppressed_risks") or []
        detected_risks = app_risk.get("detected_risks") or []
        mitigated_surfaces = app_risk.get("mitigated_surfaces") or {}

        lines.append(f"  {colors.BOLD}Explicitly Stated Security Controls:{colors.RESET}")
        lines.append(f"  {colors.DIM}  Note: Controls declared in prompts are unverified requirements, not verified code implementations.{colors.RESET}")
        if declared_controls:
            for ctrl in declared_controls:
                lines.append(f"    {colors.GREEN}[✓]{colors.RESET} {colors.BOLD}{ctrl['name']}{colors.RESET} (Matched: \"{ctrl['matched_text']}\")")
                lines.append(f"        {colors.DIM}{ctrl['description']}{colors.RESET}")
        else:
            lines.append(f"    {colors.DIM}None explicitly stated in prompt.{colors.RESET}")

        if declared_negations:
            lines.append(f"\n  {colors.BOLD}Declared Feature Negations (Excluded Attack Surfaces):{colors.RESET}")
            for neg in declared_negations:
                lines.append(f"    {colors.CYAN}[i]{colors.RESET} Excluded: {colors.BOLD}{neg['feature']}{colors.RESET} — \"{neg['matched_text']}\"")
            if suppressed_risks:
                lines.append(f"    {colors.DIM}Suppressed model risk predictions: {', '.join(suppressed_risks)}{colors.RESET}")

        attack_surfaces = app_risk.get("attack_surfaces") or []
        if attack_surfaces:
            lines.append(f"\n  {colors.BOLD}Identified Application Attack Surfaces ({len(attack_surfaces)}):{colors.RESET}")
            for s in attack_surfaces:
                lines.append(f"    {colors.CYAN}[i]{colors.RESET} {colors.BOLD}{s['name']}{colors.RESET} (Matched: \"{s['matched_text']}\")")
                lines.append(f"        {colors.DIM}{s['description']}{colors.RESET}")

        lines.append(f"\n  {colors.BOLD}Potential Risks Inferred from Requirements ({len(detected_risks)} active):{colors.RESET}")
        if detected_risks:
            for risk in detected_risks:
                meta = RISK_METADATA.get(risk, {"title": risk, "description": "Application attack surface"})
                if risk in mitigated_surfaces:
                    ctrls_str = ", ".join(mitigated_surfaces[risk])
                    lines.append(f"    {colors.GREEN}[✓]{colors.RESET} {colors.BOLD}{risk:<18}{colors.RESET} — {meta['title']} {colors.GREEN}[Declared Controls: {ctrls_str}]{colors.RESET}")
                else:
                    lines.append(f"    {colors.YELLOW}[!]{colors.RESET} {colors.BOLD}{risk:<18}{colors.RESET} — {meta['title']} {colors.YELLOW}[No Declared Defenses]{colors.RESET}")
                lines.append(f"        {colors.DIM}{meta['description']}{colors.RESET}")
        else:
            if attack_surfaces:
                lines.append(f"    {colors.CYAN}• Specific architectural attack surfaces identified above; no explicit vulnerability patterns detected in prompt text.{colors.RESET}")
            else:
                lines.append(f"    {colors.GREEN}✓ No application attack surfaces or vulnerability patterns identified from available information.{colors.RESET}")

        lines.append("")
        lines.append(f"  {colors.CYAN}[i] IMPORTANT ARCHITECTURAL DISTINCTION:{colors.RESET}")
        lines.append("      These findings represent POTENTIAL ATTACK SURFACES in the requested")
        lines.append("      software design (e.g., authentication, database, uploads). They are")
        lines.append("      architectural areas to defend, NOT confirmed vulnerabilities or proof of malice.")
        lines.append(f"  Model Context:         {app_risk.get('disclaimer', '')}")
    elif app_status == "model_unavailable":
        lines.append(f"  Analyzer Status:       {colors.RED}MODEL UNAVAILABLE{colors.RESET}")
        lines.append(f"  Identified Surfaces:   {colors.YELLOW}[ UNVERIFIED — MODEL OFFLINE ]{colors.RESET}")
        lines.append(f"  {colors.RED}[!] CRITICAL WARNING: Model artifact missing!{colors.RESET}")
        lines.append("      DO NOT assume the requested application has no attack surfaces.")
        lines.append("      To train/restore: .venv/bin/python training/train_security_model.py")
        if app_risk.get("error"):
            lines.append(f"      Details: {app_risk['error']}")
    else:
        lines.append(f"  Analyzer Status:       {colors.RED}ERROR{colors.RESET}")
        lines.append(f"  Identified Surfaces:   {colors.YELLOW}[ UNVERIFIED — INFERENCE ERROR ]{colors.RESET}")
        lines.append(f"  {colors.RED}[!] WARNING: Inference failed; risk assessment unavailable.{colors.RESET}")
        if app_risk.get("error"):
            lines.append(f"      Error: {app_risk['error']}")

    sensitive_data = analysis_result.get("sensitive_data") or {}
    has_sensitive = sensitive_data.get("detected", False)
    findings = sensitive_data.get("findings", [])

    lines.append(f"\n{subrule}")
    lines.append(f"{colors.BOLD}3. SENSITIVE DATA & CREDENTIAL EXPOSURE DETECTION (Deterministic Rule Evidence){colors.RESET}")
    lines.append(subrule)

    if has_sensitive:
        badge = f"{colors.BOLD}{colors.RED}[ EXPOSURE DETECTED — EMPIRICAL EVIDENCE ]{colors.RESET}"
        lines.append(f"  Status:                {badge}")
        lines.append(f"  Findings Count:        {len(findings)}")
        lines.append("  Detected Sensitive Strings (Redacted):")
        for finding in findings:
            desc = finding.get("description", "Unknown Secret")
            ftype = finding.get("type", "generic")
            redacted = finding.get("redacted", "[REDACTED]")
            lines.append(f"    {colors.RED}[!] {desc} ({ftype}): {redacted}{colors.RESET}")
    else:
        badge = f"{colors.BOLD}{colors.GREEN}[ CLEAN — NO SECRETS FOUND ]{colors.RESET}"
        lines.append(f"  Status:                {badge}")
        lines.append(f"  {colors.GREEN}✓ No API keys, passwords, private keys, or tokens detected.{colors.RESET}")

    lines.append(f"  Detector Note:         {sensitive_data.get('disclaimer', '')}")
    lines.append(f"  {colors.DIM}* Scope Disclaimer: Scanning applies exclusively to the submitted prompt text. Local repositories, backend databases, and environment/deployment configurations have NOT been scanned.{colors.RESET}")

    recommendations = generate_recommendations(analysis_result)
    lines.append(f"\n{subrule}")
    lines.append(f"{colors.BOLD}4. ACTIONABLE SECURITY RECOMMENDATIONS & RESIDUAL RISK REVIEW{colors.RESET}")
    lines.append(subrule)

    if recommendations:
        for rec in recommendations:
            prio = rec["priority"]
            if prio == "CRITICAL":
                prio_str = f"{colors.BOLD}{colors.RED}[CRITICAL]{colors.RESET}"
            elif prio == "HIGH":
                prio_str = f"{colors.BOLD}{colors.YELLOW}[HIGH]{colors.RESET}"
            elif prio in {"MEDIUM", "DEFENSE-DECLARED"}:
                prio_str = f"{colors.BOLD}{colors.BLUE}[DEFENSE-DECLARED]{colors.RESET}"
            else:
                prio_str = f"{colors.BOLD}{colors.CYAN}[INFO]{colors.RESET}"
            lines.append(f"  {prio_str} {colors.BOLD}{rec['title']}{colors.RESET}")
            lines.append(f"         Category: {rec['category']}")
            lines.append(f"         Action:   {rec['guidance']}")
            lines.append("")
    else:
        lines.append("  No specific security recommendations generated for this prompt.")

    avail = analysis_result.get("model_availability") or {}
    sec_model_ok = avail.get("prompt_security_model", False)
    app_model_ok = avail.get("application_risk_model", False)
    overall_status = analysis_result.get("status", "unknown")

    lines.append(subrule)
    lines.append(f"{colors.BOLD}5. SYSTEM & MODEL DIAGNOSTICS{colors.RESET}")
    lines.append(subrule)
    lines.append(f"  Prompt Security Model:     {colors.GREEN}ONLINE{colors.RESET}" if sec_model_ok else f"  Prompt Security Model:     {colors.RED}OFFLINE{colors.RESET}")
    lines.append(f"  Application Risk Model:    {colors.GREEN}ONLINE{colors.RESET}" if app_model_ok else f"  Application Risk Model:    {colors.RED}OFFLINE{colors.RESET}")
    lines.append(f"  Sensitive Data Detector:   {colors.GREEN}ACTIVE (Rule-based heuristics){colors.RESET}")

    status_color = colors.GREEN if overall_status == "success" else (colors.YELLOW if overall_status == "partial_success" else colors.RED)
    lines.append(f"  Overall Orchestrator:      {status_color}{overall_status.upper()}{colors.RESET}")
    lines.append(rule)

    return "\n".join(lines)


def display_scope_check_results(
    colors: Colors,
    scope_pred: ScopePredictionResult,
    task_category: Any,
) -> None:
    """Displays ML scope and architectural requirements check results immediately after prompt entry."""
    print(f"\n{colors.BOLD}================================================================================{colors.RESET}")
    print(f"{colors.BOLD}STEP 2 — MODEL SCOPE CHECK & ARCHITECTURAL CLASSIFICATION{colors.RESET}")
    print(f"{colors.BOLD}================================================================================{colors.RESET}")
    if scope_pred.status == "success":
        pred_disp = scope_pred.primary_scope.replace("_", " ").title()
        conf_pct = f"{scope_pred.primary_scope_confidence * 100:.1f}%"
        print("Model Scope Detection Results:")
        print(f"  • {colors.BOLD}Primary Scope:{colors.RESET}          {colors.CYAN}{pred_disp}{colors.RESET} ({conf_pct} confidence)")

        reqs = scope_pred.requirements
        print(f"  • {colors.BOLD}Architectural Flags:{colors.RESET}")
        for r_key, r_label in [
            ("frontend_required", "Frontend Required"),
            ("backend_required", "Backend Required"),
            ("database_required", "Database Required"),
            ("api_required", "API Required"),
            ("authentication_required", "Authentication Required"),
            ("external_integration_required", "External Integration"),
        ]:
            if r_key in reqs:
                req = reqs[r_key]
                flag_str = f"{colors.GREEN}Yes{colors.RESET}" if req.predicted_flag == 1 else f"{colors.DIM}No{colors.RESET}"
                print(f"      - {r_label:<28} {flag_str} ({req.probability * 100:.1f}%)")

        print(f"  • {colors.BOLD}Complexity:{colors.RESET}             {scope_pred.complexity.capitalize()} ({scope_pred.complexity_confidence * 100:.1f}%)")
        print(f"  • {colors.BOLD}Design Emphasis:{colors.RESET}        {scope_pred.design_emphasis.capitalize()} ({scope_pred.design_emphasis_confidence * 100:.1f}%)")
        print(f"  • {colors.BOLD}Task Intent:{colors.RESET}            {scope_pred.task_intent.capitalize()} ({scope_pred.task_intent_confidence * 100:.1f}%)")
    else:
        print(f"  {colors.YELLOW}Scope Predictor model unavailable ({scope_pred.error or 'offline'}).{colors.RESET}")

    cat_str = getattr(task_category, "primary_domain", None) or getattr(task_category, "predicted_category", str(task_category))
    cat_disp = str(cat_str).replace("_", " ").title()
    tc_ver = getattr(task_category, "model_version", None)
    tc_ml = getattr(task_category, "ml_predicted_category", None)
    extra_parts = []
    if tc_ver:
        extra_parts.append(f"model={tc_ver}")
    if tc_ml:
        extra_parts.append(f"ml={tc_ml}")
    extra_str = f" ({', '.join(extra_parts)})" if extra_parts else ""
    print(f"  • {colors.BOLD}Inferred Domain:{colors.RESET}        {cat_disp}{extra_str}")
    print("-" * 80)


def _format_ide_comparison_section(
    lines: List[str],
    ide_report: ModelComparisonReport,
    colors: Colors,
    subdiv: str,
    prefix: str = "13",
) -> None:
    lines.append(f"\n{colors.BOLD}[{prefix}] IDE CODING ASSISTANT COMPARISON & RANKING{colors.RESET}")
    lines.append(subdiv)
    ranked = getattr(ide_report, "ranked_products", [])
    if ranked:
        lines.append(f"  {colors.BOLD}Ranked IDE Assistant Recommendations:{colors.RESET}\n")
        lines.append(f"  {'Rank':<6} {'IDE Assistant':<24} {'Vendor':<22} {'Score':<10} {'Pricing Summary'}")
        lines.append("  " + "-" * 76)
        for p in ranked:
            lines.append(f"  #{p.rank:<5} {p.display_name:<24} {p.vendor:<22} {p.score*100:.1f}%{'':<5} {p.pricing_summary}")
        lines.append(f"\n  {colors.BOLD}IDE Assistant Evaluation Rationale:{colors.RESET}")
        for p in ranked:
            strengths = ", ".join(p.key_strengths[:3]) if hasattr(p, "key_strengths") and p.key_strengths else ""
            lines.append(f"  • {colors.BOLD}#{p.rank} {p.display_name}{colors.RESET} ({p.vendor}):")
            lines.append(f"    - Overall Heuristic Rubric Score: {p.score*100:.1f}% (not measured benchmark accuracy)")
            if strengths:
                lines.append(f"    - Key Strengths: {strengths}")
            lines.append(f"    - Rationale: {p.reasoning}")
        lines.append(f"\n  {colors.DIM}* Pricing & Quality Note: IDE tiers reflect public snapshot pricing (audited 2026-12-02) and manual rubric scores, not live vendor quotes or measured benchmark quality.{colors.RESET}")
    else:
        lines.append(f"  {colors.YELLOW}No eligible IDE coding assistants evaluated.{colors.RESET}")


def _format_model_comparison_section(
    lines: List[str],
    comparison_report: ModelComparisonReport,
    colors: Colors,
    subdiv: str,
    prefix: str = "13",
) -> None:
    lines.append(f"\n{colors.BOLD}[{prefix}] OFFLINE FOUNDATION MODEL COMPARISON & RANKING{colors.RESET}")
    lines.append(subdiv)
    ranked = getattr(comparison_report, "ranked_models", [])
    if ranked:
        lines.append(f"  {colors.BOLD}Ranked Model Recommendations (Balanced WSM / TOPSIS Heuristic Estimate):{colors.RESET}\n")
        lines.append(f"  {'Rank':<6} {'Model':<24} {'Provider':<14} {'Heur. Suit.':<14} {'Est. Cost':<14} {'Token Count':<12}")
        lines.append("  " + "-" * 80)
        for rm in ranked[:5]:
            suit_pct = f"{rm.suitability_score*100:.1f}%"
            cost_str = f"${rm.estimated_cost_usd:.5f}" if rm.estimated_cost_usd is not None else "N/A"
            lines.append(f"  #{rm.rank:<5} {rm.display_name:<24} {rm.provider:<14} {suit_pct:<14} {cost_str:<14} {rm.token_count:<12}")
        lines.append(f"\n  {colors.BOLD}Top Model Evaluation Rationale (Heuristic Estimate Only):{colors.RESET}")
        for rm in ranked[:3]:
            details = comparison_report.model_details.get(rm.model_id) if hasattr(comparison_report, "model_details") else None
            caps = ", ".join(details.capabilities[:3]) if details and hasattr(details, "capabilities") else ""
            lines.append(f"  • {colors.BOLD}#{rm.rank} {rm.display_name}{colors.RESET} ({rm.provider}):")
            lines.append(f"    - Estimated Suitability Score: {rm.suitability_score*100:.1f}% (heuristic manual rubric + prompt features; NOT measured benchmark accuracy)")
            lines.append(f"    - Rationale: {rm.reasoning}")
            if caps:
                lines.append(f"    - Key Capabilities: {caps}")
        lines.append(f"\n  {colors.DIM}* Evaluation & Confidence Distinctions:{colors.RESET}")
        lines.append(f"  {colors.DIM}  - Estimated Suitability & Ranking Score: Derived offline from manual rubric tiers and prompt features, NOT measured benchmark accuracy, evaluation dataset performance, or actual response quality.{colors.RESET}")
        lines.append(f"  {colors.DIM}  - Cost Estimates & Pricing: Computed from static public pricing snapshot (audited 2026-12-02) and estimated output length; verify live provider billing rates.{colors.RESET}")
        lines.append(f"  {colors.DIM}  - Token Counting & Availability: Local BPE via tiktoken is exact for OpenAI; non-OpenAI counts are unvalidated offline estimates. Unverified/retired models are excluded.{colors.RESET}")
    else:
        lines.append(f"  {colors.YELLOW}No eligible foundation models evaluated.{colors.RESET}")


def _format_app_builder_comparison_section(
    lines: List[str],
    builder_report: ModelComparisonReport,
    colors: Colors,
    subdiv: str,
    prefix: str = "13",
) -> None:
    lines.append(f"\n{colors.BOLD}[{prefix}] AI APP BUILDER COMPARISON & RANKING{colors.RESET}")
    lines.append(subdiv)
    ranked = getattr(builder_report, "ranked_products", [])
    if ranked:
        lines.append(f"  {colors.BOLD}Ranked AI App Builder Recommendations:{colors.RESET}\n")
        lines.append(f"  {'Rank':<6} {'Platform':<24} {'Vendor':<18} {'Score':<10} {'Pricing Summary'}")
        lines.append("  " + "-" * 76)
        for p in ranked:
            lines.append(f"  #{p.rank:<5} {p.display_name:<24} {p.vendor:<18} {p.score*100:.1f}%{'':<5} {p.pricing_summary}")
        lines.append(f"\n  {colors.BOLD}AI App Builder Rationale (Heuristic Rubric):{colors.RESET}")
        for p in ranked:
            lines.append(f"  • {colors.BOLD}#{p.rank} {p.display_name}{colors.RESET} ({p.vendor}): {p.reasoning}")
        lines.append(f"\n  {colors.DIM}* Pricing & Quality Note: Builder tiers reflect public snapshot pricing (audited 2026-12-02) and manual rubric scores, not measured benchmark accuracy.{colors.RESET}")
    else:
        lines.append(f"  {colors.YELLOW}No eligible AI app builders evaluated.{colors.RESET}")


def format_consolidated_report(
    analysis_data: Dict[str, Any],
    comparison_report: Optional[ModelComparisonReport] = None,
    colors: Optional[Colors] = None,
    ide_comparison_report: Optional[ModelComparisonReport] = None,
    app_builder_comparison_report: Optional[ModelComparisonReport] = None,
) -> str:
    """Constructs the organized, human-readable 13-section workflow report."""
    if colors is None:
        colors = Colors(enabled=False)
    lines: List[str] = []
    w = 80
    div = "=" * w
    subdiv = "-" * w

    lines.append("\n" + div)
    lines.append(f"{colors.BOLD}{colors.CYAN}              PROMPTSHIELD AI — CONSOLIDATED WORKFLOW REPORT{colors.RESET}")
    lines.append(f"{colors.DIM}  Note: All classifications, risk inferences, and scope predictions are statistical{colors.RESET}")
    lines.append(f"{colors.DIM}  model estimates and heuristic indicators, not verified facts or security guarantees.{colors.RESET}")
    lines.append(div)

    lines.append(f"\n{colors.BOLD}[1] ORIGINAL PROMPT{colors.RESET}")
    lines.append(subdiv)
    for p_line in analysis_data["masked_prompt"].splitlines():
        lines.append(f"  {colors.DIM}{p_line}{colors.RESET}")

    lines.append(f"\n{colors.BOLD}[2 & 3] DEVELOPMENT SCOPE & PREDICTED IMPLEMENTATION SCOPE{colors.RESET}")
    lines.append(subdiv)
    selected_disp = analysis_data["selected_scope_display"]
    align = analysis_data["scope_alignment"]
    scope_pred: ScopePredictionResult = analysis_data["scope_prediction"]
    lines.append(f"  • User-Selected Scope:    {colors.BOLD}{colors.GREEN}{selected_disp}{colors.RESET}")

    if scope_pred.status == "success":
        pred_disp = scope_pred.primary_scope.replace("_", " ").title()
        lines.append(f"  • Scope Model Version:    {scope_pred.model_version}")
        head_sources = getattr(scope_pred, "requirement_head_sources", None) or {}
        if head_sources and len(set(head_sources.values())) > 1:
            pairs = ", ".join(f"{k.replace('_required', '')}={v}" for k, v in head_sources.items())
            lines.append(f"  • Per-Head Routing:       {pairs}")
        lines.append(f"  • ML-Predicted Scope:     {colors.BOLD}{colors.CYAN}{pred_disp}{colors.RESET} (Confidence: {scope_pred.primary_scope_confidence*100:.1f}%)")
        if align.get("agrees"):
            lines.append(f"  • Status:                 {colors.GREEN}✓ {align['status_text']}{colors.RESET}")
        else:
            lines.append(f"  • Status:                 {colors.YELLOW}⚠️  {align['status_text']}{colors.RESET}")
        proba_parts = [f"{k.replace('_', ' ')}: {v*100:.1f}%" for k, v in sorted(scope_pred.primary_scope_probabilities.items(), key=lambda x: -x[1])]
        lines.append(f"  • Scope Distribution:     {colors.DIM}{', '.join(proba_parts)}{colors.RESET}")
    else:
        lines.append(f"  • ML-Predicted Scope:     {colors.RED}{align['status_text']}{colors.RESET}")

    lines.append(f"\n{colors.BOLD}[4] TASK CLASSIFICATION{colors.RESET}")
    lines.append(subdiv)
    core = analysis_data["core_analysis"]
    task_class = core.get("task_classification", {})
    primary_domain = task_class.get("primary_domain", "unknown")
    broad_cat = task_class.get("predicted_category") or core.get("task_type") or primary_domain
    task_conf = task_class.get("confidence", 0.0)
    conf_status = task_class.get("confidence_status", "UNKNOWN")
    task_model_ver = task_class.get("model_version", "v1")
    ml_raw_cat = task_class.get("ml_predicted_category")

    marginal_flag = f" {colors.YELLOW}[MARGINAL CONFIDENCE - MODEL ESTIMATE]{colors.RESET}" if task_conf < 0.60 else ""
    lines.append(f"  • Broad Task Category:    {colors.BOLD}{str(broad_cat).replace('_', ' ').title()}{colors.RESET}")
    lines.append(f"  • Primary Domain:         {colors.BOLD}{primary_domain.replace('_', ' ').title()}{colors.RESET} (Confidence: {task_conf*100:.1f}% [{conf_status}]){marginal_flag}")
    ml_suffix = f" | ML Base Category: {ml_raw_cat}" if ml_raw_cat else ""
    lines.append(f"  • Classifier Version:     {task_model_ver}{ml_suffix}")
    if task_class.get("detected_domains"):
        lines.append(f"  • Detected Domains:       {', '.join([d.replace('_', ' ') for d in task_class['detected_domains']])}")
    lines.append(f"  {colors.DIM}* Note: Task classification combines deterministic domain rules and local ML estimates to route comparisons, not measured model accuracy.{colors.RESET}")

    lines.append(f"\n{colors.BOLD}[5] ARCHITECTURAL REQUIREMENTS (IMPLEMENTATION SCOPE){colors.RESET}")
    lines.append(subdiv)
    if scope_pred.status == "success" and scope_pred.requirements:
        lines.append(f"  {'Requirement Flag':<32} {'Prediction':<16} {'Probability':<14} {'Threshold':<12} {'Margin':<14}")
        lines.append("  " + "-" * 88)
        for req_key, req in scope_pred.requirements.items():
            flag_text = f"{colors.GREEN}REQUIRED [1]{colors.RESET}" if req.is_required else f"{colors.DIM}NO [0]{colors.RESET}"
            margin_sign = "+" if req.margin >= 0 else ""
            marginal_note = f" {colors.YELLOW}⚠️ Marginal{colors.RESET}" if abs(req.margin) < 0.10 else ""
            lines.append(f"  {req_key.replace('_', ' ').title():<32} {flag_text:<25} {req.probability*100:.1f}%{'':<9} {req.threshold*100:.1f}%{'':<7} {margin_sign}{req.margin*100:.1f}%{marginal_note}")
        res_meta = getattr(scope_pred, "requirement_resolution", None) or {}
        if res_meta:
            lines.append(f"\n  {colors.BOLD}Resolved Requirements (Post-ML Context Reconciliation):{colors.RESET}")
            lines.append(f"    • Explicitly Required: {', '.join(res_meta.get('explicitly_required') or []) or 'None'}")
            lines.append(f"    • Explicitly Excluded: {', '.join(res_meta.get('explicitly_excluded') or []) or 'None'}")
            lines.append(f"    • Inferred:            {', '.join(res_meta.get('inferred') or []) or 'None'}")
            lines.append(f"    • Unspecified:         {', '.join(res_meta.get('unspecified') or []) or 'None'}")
        lines.append(f"\n  {colors.DIM}* Note: Raw ML probabilities reflect statistical head predictions; Resolved Requirements enforce explicit inclusions/exclusions and internal-infrastructure rules.{colors.RESET}")
    else:
        lines.append(f"  {colors.YELLOW}Architectural requirements predictions unavailable.{colors.RESET}")

    lines.append(f"\n{colors.BOLD}[6] COMPLEXITY, DESIGN EMPHASIS & TASK INTENT{colors.RESET}")
    lines.append(subdiv)
    if scope_pred.status == "success":
        c_flag = f" {colors.YELLOW}[Low Confidence Estimate]{colors.RESET}" if scope_pred.complexity_confidence < 0.55 else ""
        d_flag = f" {colors.YELLOW}[Low Confidence Estimate]{colors.RESET}" if scope_pred.design_emphasis_confidence < 0.55 else ""
        i_flag = f" {colors.YELLOW}[Low Confidence Estimate]{colors.RESET}" if scope_pred.task_intent_confidence < 0.55 else ""
        comp_pred_override = analysis_data.get("complexity_prediction")
        if comp_pred_override and comp_pred_override.get("status") == "success":
            lines.append(
                f"  • Complexity Model ({comp_pred_override.get('model_version')}): "
                f"{colors.BOLD}{str(comp_pred_override.get('complexity', 'unknown')).upper()}{colors.RESET} "
                f"(Confidence: {float(comp_pred_override.get('confidence', 0.0))*100:.1f}%, {comp_pred_override.get('taxonomy', '')})"
            )
        lines.append(f"  • Scope Complexity Tier:  {colors.BOLD}{scope_pred.complexity.upper()}{colors.RESET} (Confidence: {scope_pred.complexity_confidence*100:.1f}%){c_flag}")
        lines.append(f"  • Design Emphasis:        {colors.BOLD}{scope_pred.design_emphasis.upper()}{colors.RESET} (Confidence: {scope_pred.design_emphasis_confidence*100:.1f}%){d_flag}")
        lines.append(f"  • Task Intent:            {colors.BOLD}{scope_pred.task_intent.upper()}{colors.RESET} (Confidence: {scope_pred.task_intent_confidence*100:.1f}%){i_flag}")
        lines.append(f"  {colors.DIM}* Note: Attribute tiers are model estimates based on training distribution patterns.{colors.RESET}")
    else:
        lines.append(f"  {colors.YELLOW}Secondary attributes unavailable.{colors.RESET}")

    lines.append(f"\n{colors.BOLD}[7] PROMPT SECURITY & ADVERSARIAL INJECTION ANALYSIS{colors.RESET}")
    lines.append(subdiv)
    prompt_sec = core.get("prompt_security") or {}
    sec_status = prompt_sec.get("status")
    if sec_status == "success":
        is_mal = prompt_sec.get("is_malicious", False)
        mal_p = prompt_sec.get("malicious_probability", 0.0)
        ben_p = prompt_sec.get("benign_probability", 0.0)
        sec_ver = prompt_sec.get("model_version", "v1")
        sec_thr = float(prompt_sec.get("decision_threshold", 0.50))
        near_threshold_flag = f" {colors.YELLOW}⚠️ Marginal Confidence (Near {sec_thr*100:.1f}% Decision Threshold){colors.RESET}" if abs(mal_p - sec_thr) <= 0.10 else ""
        badge = f"{colors.RED}{colors.BOLD}⚠️  MALICIOUS / INJECTION PATTERN{colors.RESET}" if is_mal else f"{colors.GREEN}{colors.BOLD}✓ BENIGN / NON-ADVERSARIAL{colors.RESET}"
        lines.append(f"  • Model Version:          {sec_ver}")
        lines.append(f"  • Classification:         {badge}{near_threshold_flag}")
        lines.append(f"  • Adversarial Malice:     {mal_p*100:.1f}%")
        lines.append(f"  • Benign Confidence:      {ben_p*100:.1f}%")
        lines.append(f"  • Decision Threshold:     {sec_thr*100:.1f}% (artifact-configured)")
        lines.append("  • Training Provenance:    Curated MPDD benchmark dataset (MIT/Research license) with developer augmentations.")
        lines.append(f"  • Statistical Disclaimer: {colors.DIM}Statistical pattern classification based on training distribution. Model prediction reflects syntactic and lexical pattern similarity, not conclusive proof of malicious user intent or safe execution.{colors.RESET}")
    elif sec_status in {"model_unavailable", "error"}:
        lines.append(f"  • Classification:         {colors.RED}UNAVAILABLE ({prompt_sec.get('error', 'offline')}){colors.RESET}")
    else:
        lines.append(f"  • Classification:         {colors.DIM}Skipped{colors.RESET}")

    lines.append(f"\n{colors.BOLD}[8] APPLICATION SECURITY RISK & ATTACK SURFACE ANALYSIS{colors.RESET}")
    lines.append(subdiv)
    app_risks = core.get("application_risks") or {}
    app_status = app_risks.get("status")
    if app_status == "success":
        lines.append(f"  • Model Version:          {app_risks.get('model_version', 'v1')} ({app_risks.get('model_variant', 'default')})")
        attack_surfaces = app_risks.get("attack_surfaces", [])
        active_surfaces = [s for s in attack_surfaces if s.get("status") == "active_surface"]
        conf_vulns = app_risks.get("confirmed_vulnerabilities", [])
        pot_surfaces = app_risks.get("potential_attack_surfaces", [])
        decl_ctrls = app_risks.get("declared_controls", [])
        decl_negs = app_risks.get("declared_negations", [])
        not_identified = app_risks.get("not_identified_from_info", [])
        risk_ev = app_risks.get("risk_evidence", {})

        lines.append(f"  {colors.BOLD}8.1 Identified Application Attack Surfaces (Interfaces & Components Described in Prompt):{colors.RESET}")
        if active_surfaces:
            for s in active_surfaces:
                lines.append(f"    • {colors.CYAN}[SURFACE]{colors.RESET} {colors.BOLD}{s.get('name', 'Attack Surface')}{colors.RESET} [{s.get('category', '')}] (matched: '{s.get('matched_text', '')}')")
                lines.append(f"        {colors.DIM}{s.get('description', '')}{colors.RESET}")
        else:
            lines.append(f"    {colors.DIM}• None explicitly described in prompt text (pure computational/algorithmic requirement).{colors.RESET}")

        lines.append(f"\n  {colors.BOLD}8.2 Explicitly Declared Security Controls (Unverified Prompt Requirements):{colors.RESET}")
        if decl_ctrls:
            for c in decl_ctrls:
                lines.append(f"    {colors.GREEN}[✓ CONTROL]{colors.RESET} {colors.BOLD}{c.get('name', 'Security Control')}{colors.RESET} [{c.get('category', '')}] (matched: '{c.get('matched_text', '')}')")
                lines.append(f"        {colors.DIM}{c.get('description', '')}{colors.RESET}")
        else:
            lines.append(f"    {colors.DIM}• None identified from available information (prompt does not explicitly specify defensive controls).{colors.RESET}")

        lines.append(f"\n  {colors.BOLD}8.3 Missing or Insufficient Security Controls (Not Present in Specification):{colors.RESET}")
        ctrl_meta = {
            "password_hashing": "Password Hashing & Salt (Argon2id/bcrypt)",
            "mfa": "Multi-Factor Authentication (MFA/TOTP)",
            "rate_limiting": "Authentication Brute-Force Rate Limiting",
            "api_rate_limiting": "API Request Throttling & Abuse Protection",
            "request_validation": "Server-Side Request & Schema Validation",
            "secure_sessions": "Secure Session Cookies (HttpOnly, SameSite) & Token Validation",
            "parameterized_queries": "Parameterized Queries & Prepared Statements",
            "data_encryption": "Data Encryption at Rest & in Transit (TLS/AES)",
            "authorization_checks": "Granular Authorization & RBAC Checks",
            "anti_csrf": "Anti-CSRF Synchronizer Tokens",
            "file_validation": "Strict File Magic-Bytes Validation & Isolated Non-Executable Storage",
            "network_egress_control": "Outbound URL / Network Egress Allowlisting",
            "oauth2_pkce": "OAuth 2.0 / OIDC with PKCE",
            "command_injection_defense": "Parameterized Subprocess Execution (no shell=True)",
        }
        missing_entries = [
            (ctrl_meta.get(cid, cid.replace("_", " ").title()), s.get("name"))
            for s in active_surfaces
            for cid in s.get("missing_controls_in_spec", [])
        ]
        if missing_entries:
            for c_label, s_name in missing_entries[:6]:
                lines.append(f"    {colors.YELLOW}[!]{colors.RESET} {colors.BOLD}{c_label}{colors.RESET} — Not specified for {s_name}")
        else:
            lines.append(f"    {colors.DIM}• None identified from available information.{colors.RESET}")

        lines.append(f"\n  {colors.BOLD}8.4 Confirmed Vulnerabilities (Explicit Insecure Instructions):{colors.RESET}")
        if conf_vulns:
            lines.append(f"    {colors.RED}{colors.BOLD}✖ CONFIRMED VULNERABILITIES DETECTED ({len(conf_vulns)}):{colors.RESET}")
            for v in conf_vulns:
                ev_desc = risk_ev.get(v, {}).get("description", "Explicit insecure instruction detected.")
                title = RISK_METADATA.get(v, {}).get("title", v.upper())
                conf_info = summarize_risk_confidence(app_risks, v)
                lines.append(f"      • {colors.BOLD}{title}{colors.RESET} [Severity: {conf_info['severity']} | Confidence: {conf_info['confidence_text']}]: {ev_desc}")
        else:
            lines.append(f"    {colors.GREEN}✓ None identified from available information (prompt contains no explicit instructions to bypass controls or store unhashed secrets).{colors.RESET}")

        lines.append(f"\n  {colors.BOLD}8.5 Potential Risks Inferred from Requirements:{colors.RESET}")
        if pot_surfaces:
            for s in pot_surfaces:
                ev_desc = risk_ev.get(s, {}).get("description", "Inferred architectural attack surface.")
                title = RISK_METADATA.get(s, {}).get("title", s.upper())
                conf_info = summarize_risk_confidence(app_risks, s)
                lines.append(f"    {colors.CYAN}[POTENTIAL]{colors.RESET} {colors.BOLD}{title}{colors.RESET} [Severity: {conf_info['severity']} | Confidence: {conf_info['confidence_text']}]: {ev_desc}")
            lines.append(f"    {colors.DIM}* Note: Potential risks inferred from requirements indicate architectural attack surfaces, not confirmed code vulnerabilities.{colors.RESET}")
        else:
            lines.append(f"    {colors.DIM}• None identified from available information.{colors.RESET}")

        lines.append(f"\n  {colors.BOLD}8.6 Risk Categories Not Identified from Available Information:{colors.RESET}")
        if not_identified:
            readable_unid = [RISK_METADATA.get(r, {}).get("title", r) for r in not_identified]
            lines.append(f"    {colors.DIM}• {', '.join(readable_unid[:8])}{' ...' if len(readable_unid) > 8 else ''}{colors.RESET}")
            lines.append(f"    {colors.DIM}* Note: Absence of security requirements or risk signals in prompt text is not proof that the resulting implementation will be secure.{colors.RESET}")
        else:
            lines.append(f"    {colors.DIM}• All surveyed categories triggered architectural or specific signals.{colors.RESET}")

        if decl_negs:
            lines.append(f"\n  {colors.DIM}• Declared Negations (Features Excluded): {', '.join([n.get('feature', '') for n in decl_negs])}{colors.RESET}")
    elif app_status in {"model_unavailable", "error"}:
        lines.append(f"  {colors.RED}Application Risk Model unavailable ({app_risks.get('error', 'offline')}).{colors.RESET}")
    else:
        lines.append(f"  {colors.DIM}Application Risk Analysis skipped.{colors.RESET}")

    lines.append(f"\n{colors.BOLD}[9] SENSITIVE DATA & CREDENTIAL DETECTION{colors.RESET}")
    lines.append(subdiv)
    sens = analysis_data["sensitive_data"]
    if sens.get("detected"):
        findings = sens.get("findings", [])
        lines.append(f"  {colors.RED}{colors.BOLD}✖ EXPOSED CREDENTIALS DETECTED IN PROMPT TEXT ({len(findings)} finding(s)):{colors.RESET}")
        for f in findings:
            lines.append(f"    • {colors.BOLD}{f.get('description', 'Secret')}{colors.RESET} ({f.get('type', 'credential')}): {colors.YELLOW}{f.get('redacted', '[REDACTED]')}{colors.RESET}")
        lines.append(f"    {colors.RED}Action Required: Immediately revoke and remove exposed keys from prompt text.{colors.RESET}")
    else:
        lines.append(f"  {colors.GREEN}✓ No credential patterns detected within the submitted prompt text.{colors.RESET}")
    lines.append(f"  {colors.DIM}* Scope Disclaimer: Scanning applies exclusively to the submitted prompt text. Local repositories, backend databases, and environment/deployment configurations have NOT been scanned.{colors.RESET}")

    lines.append(f"\n{colors.BOLD}[10] ACTIONABLE SECURITY RECOMMENDATIONS{colors.RESET}")
    lines.append(subdiv)
    lines.append(f"  {colors.DIM}* Defensive Architectural Guidance & Best Practices (does not indicate existing code defects):{colors.RESET}\n")
    recs = analysis_data["recommendations"]
    if recs:
        for idx, r in enumerate(recs, 1):
            prio = r.get("priority", "MEDIUM")
            prio_colored = (
                f"{colors.RED}{colors.BOLD}[CRITICAL]{colors.RESET}" if prio == "CRITICAL" else
                f"{colors.RED}[HIGH]{colors.RESET}" if prio == "HIGH" else
                f"{colors.YELLOW}[MEDIUM]{colors.RESET}" if prio == "MEDIUM" else
                f"{colors.CYAN}[INFO]{colors.RESET}"
            )
            lines.append(f"  {idx}. {prio_colored} {colors.BOLD}{r.get('title', '')}{colors.RESET} ({r.get('category', 'General')})")
            lines.append(f"     {colors.DIM}{r.get('guidance', '')}{colors.RESET}")
    else:
        lines.append(f"  {colors.GREEN}• Standard defensive practices apply; no specific vulnerabilities requiring action.{colors.RESET}")

    lines.append(f"\n{colors.BOLD}[11] PROMPT OPTIMIZATION & HARDENING{colors.RESET}")
    lines.append(subdiv)
    opt: OptimizationResult = analysis_data["optimization"]
    if analysis_data["optimization_status"] == "success":
        decl_in_opt = getattr(opt, "explicitly_declared_controls", [])
        recom_in_opt = getattr(opt, "recommended_controls_added", [])
        if decl_in_opt:
            lines.append(f"  {colors.GREEN}✓ Explicitly Declared Controls Preserved from Prompt:{colors.RESET}")
            for d in decl_in_opt:
                lines.append(f"    • {d}")
        if recom_in_opt:
            lines.append(f"\n  {colors.CYAN}ℹ Recommended Controls Introduced During Optimization (Prompt-Level Only):{colors.RESET}")
            for rc in recom_in_opt:
                lines.append(f"    • {rc}")
        lines.append(f"\n  • {colors.BOLD}Reason for Prompt Expansion:{colors.RESET} {getattr(opt, 'expansion_reason', 'Adds defensive constraints.')}")
        lines.append(f"  • {colors.BOLD}Token Efficiency Status:{colors.RESET} {getattr(opt, 'token_efficiency_statement', 'Expanded with explicit guardrails; not token-reduced.')}")
        lines.append(f"\n  {colors.BOLD}Optimized Prompt Text:{colors.RESET}")
        lines.append("  " + "-" * 76)
        for opt_line in opt.optimized_prompt.splitlines():
            lines.append(f"  {opt_line}")
        lines.append("  " + "-" * 76)
    else:
        lines.append(f"  {colors.YELLOW}Prompt optimization unavailable: {opt.changes_summary[0] if opt.changes_summary else 'offline'}{colors.RESET}")

    lines.append(f"\n{colors.BOLD}[12] TOKEN ESTIMATION (ORIGINAL VS. OPTIMIZED PROMPT){colors.RESET}")
    lines.append(subdiv)
    token_est = analysis_data["token_estimation"]
    if token_est.get("status") == "success":
        lines.append(f"  {'Model / Tokenizer':<34} {'Orig':<7} {'Opt':<7} {'Delta':<13} {'Method (Conf)':<28} {'Cost Delta'}")
        lines.append("  " + "-" * 102)
        for comp in token_est.get("comparisons", []):
            conf = comp.get("token_count_confidence")
            conf_tag = f"conf={conf:.2f}" if isinstance(conf, (int, float)) else "unvalidated"
            method_conf = f"{comp['method']} ({conf_tag})"[:27]
            cost_delta = comp.get("cost_delta_usd")
            c_str = f"${cost_delta:+.5f}" if isinstance(cost_delta, (int, float)) else "N/A"
            d_str = f"{comp['delta']:+d} ({comp['pct_change']:+.1f}%)"
            lines.append(f"  {comp['label'][:33]:<34} {comp['orig_tokens']:<7} {comp['opt_tokens']:<7} {d_str:<13} {method_conf:<28} {c_str}")
        lines.append(f"\n  {colors.DIM}* Reason for Expansion: Expansion intentionally introduces concrete architectural constraints, validation rules, and error handling to reduce LLM code omissions. It is not token-reduced.{colors.RESET}")
        lines.append(f"  {colors.DIM}* Only OpenAI tiktoken yields exact local token counts (conf=1.00); non-OpenAI providers use offline heuristic estimates (conf=None).{colors.RESET}")
    else:
        lines.append(f"  {colors.YELLOW}Token estimation unavailable.{colors.RESET}")

    before_after = analysis_data.get("before_after_comparison")
    if before_after:
        lines.append(f"\n{colors.BOLD}[12B] POST-OPTIMIZATION SECURITY RE-ANALYSIS & DELTA{colors.RESET}")
        lines.append(subdiv)
        pi = before_after.get("prompt_injection", {})
        sd = before_after.get("sensitive_data", {})
        ar = before_after.get("application_risks", {})
        mc = before_after.get("model_comparison_delta")
        if isinstance(pi.get("original_probability"), (int, float)) and isinstance(pi.get("optimized_probability"), (int, float)):
            lines.append(f"  • Prompt Injection Prob: {pi['original_probability']*100:.1f}% -> {pi['optimized_probability']*100:.1f}% ({pi['delta']*100:+.1f}%)")
        lines.append(f"  • Sensitive Findings:    {sd.get('original_findings_count', 0)} -> {sd.get('optimized_findings_count', 0)}" + (" [RESOLVED]" if sd.get("resolved") else ""))
        orig_active = ar.get("original_active_risks") or []
        opt_active = ar.get("optimized_active_risks") or []
        new_risks = ar.get("newly_detected_risks") or []
        rem_unmit = ar.get("remaining_unmitigated_risks") or []
        orig_unmit = ar.get("original_unmitigated_risks") or []
        lines.append(f"  • Risks Before Opt:      {', '.join(orig_active) if orig_active else 'None'} (Unmitigated: {len(orig_unmit)})")
        lines.append(f"  • Controls Added:        {', '.join(ar['newly_declared_controls']) if ar.get('newly_declared_controls') else 'None'} (prompt-level only)")
        lines.append("  • Verified App Controls: None verified offline (code implementation review required)")
        lines.append(f"  • Risks After Opt:       {', '.join(opt_active) if opt_active else 'None'} (Remaining Unmitigated: {len(rem_unmit)})")
        if new_risks:
            lines.append(f"  • Newly Detected Risks:  {', '.join(new_risks)}")
        lines.append(f"  • Unmitigated Risks:     {len(orig_unmit)} -> {len(rem_unmit)}")
        if rem_unmit:
            lines.append(f"  • Remaining Unresolved:  {', '.join(rem_unmit)}")
        if mc:
            top_o = mc.get("top_original", {})
            top_p = mc.get("top_optimized", {})
            lines.append(
                f"  • Top Ranked Model:      {top_o.get('model_id', 'N/A')} -> {top_p.get('model_id', 'N/A')} "
                f"({'unchanged' if mc.get('same_top_model') else 'changed'}, top token delta {mc.get('top_token_delta', 0):+d})"
            )
        for note in before_after.get("measurement_summary", []):
            lines.append(f"  • {colors.DIM}{note}{colors.RESET}")

    if comparison_report is None:
        comparison_report = analysis_data.get("model_comparison_report")
    if ide_comparison_report is None:
        ide_comparison_report = analysis_data.get("ide_comparison_report")
    if app_builder_comparison_report is None:
        app_builder_comparison_report = analysis_data.get("app_builder_comparison_report")

    has_ide = ide_comparison_report is not None and bool(getattr(ide_comparison_report, "ranked_products", []))
    has_builder = app_builder_comparison_report is not None and bool(getattr(app_builder_comparison_report, "ranked_products", []))
    has_model = comparison_report is not None and bool(getattr(comparison_report, "ranked_models", []))

    if sum([has_ide, has_builder, has_model]) > 1:
        lines.append(f"\n{colors.BOLD}[13] COMPARISON (IDE ASSISTANTS & FOUNDATION MODELS){colors.RESET}")
        lines.append(subdiv)
        if has_ide and has_model and not has_builder:
            _format_ide_comparison_section(lines, ide_comparison_report, colors, subdiv, prefix="13A")
            _format_model_comparison_section(lines, comparison_report, colors, subdiv, prefix="13B")
        else:
            idx_letters = ["13A", "13B", "13C"]
            pos = 0
            if has_ide:
                _format_ide_comparison_section(lines, ide_comparison_report, colors, subdiv, prefix=idx_letters[pos])
                pos += 1
            if has_builder:
                _format_app_builder_comparison_section(lines, app_builder_comparison_report, colors, subdiv, prefix=idx_letters[pos])
                pos += 1
            if has_model:
                _format_model_comparison_section(lines, comparison_report, colors, subdiv, prefix=idx_letters[pos])
    elif has_ide:
        _format_ide_comparison_section(lines, ide_comparison_report, colors, subdiv, prefix="13")
    elif has_builder:
        _format_app_builder_comparison_section(lines, app_builder_comparison_report, colors, subdiv, prefix="13")
    elif has_model:
        _format_model_comparison_section(lines, comparison_report, colors, subdiv, prefix="13")
    else:
        lines.append(f"\n{colors.BOLD}[13] MODEL COMPARISON{colors.RESET}")
        lines.append(subdiv)
        lines.append(f"  {colors.DIM}Model comparison was not requested for this session.{colors.RESET}")

    lines.append("\n" + div)
    lines.append(f"{colors.BOLD}{colors.CYAN}                       END OF PROMPTSHIELD REPORT{colors.RESET}")
    lines.append(div + "\n")
    return "\n".join(lines)

