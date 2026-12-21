"""Custom rules: checks applied to the finished pipeline result, before it is stored and returned.

Rules are shared by every programme (scope "all") or belong to one programme. See config.py (what can
be configured), engine.py (how a result is checked) and docs/CUSTOM_RULES.md.
"""
from .config import CustomRule, CustomRulesConfig, ProgrammeSettings, RequestParameter, RESERVED_PARAMS
from .engine import apply_custom_rules, read_expected

__all__ = ["CustomRule", "CustomRulesConfig", "ProgrammeSettings", "RequestParameter", "RESERVED_PARAMS",
           "apply_custom_rules", "read_expected"]
