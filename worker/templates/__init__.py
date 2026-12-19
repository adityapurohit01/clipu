"""Curated 10-template motion-typography registry."""

from worker.templates.registry import (
    DEFAULT_TEMPLATE_ID,
    TEMPLATE_IDS,
    TEMPLATE_ORDER,
    CaptionTemplateSpec,
    TemplateModeLiteral,
    get_allowed_template_pool,
    get_template,
    hex_to_ass_abgr,
    list_templates,
    normalize_template_selection,
    resolve_template_for_clip,
)

__all__ = [
    "DEFAULT_TEMPLATE_ID",
    "TEMPLATE_IDS",
    "TEMPLATE_ORDER",
    "CaptionTemplateSpec",
    "TemplateModeLiteral",
    "get_allowed_template_pool",
    "get_template",
    "hex_to_ass_abgr",
    "list_templates",
    "normalize_template_selection",
    "resolve_template_for_clip",
]
