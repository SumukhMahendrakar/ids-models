"""Label-column detection. Original labels are NEVER rewritten here: this module only *finds* them.

Standardised attack-category mappings (CIC-IDS2017 <-> UNSW-NB15) are deliberately deferred to Phase 2,
where they must be explicit, documented and reviewable (spec section 3: no silent merging of categories).
"""
from __future__ import annotations

# Priority order: a multiclass/category column beats a plain binary one.
CATEGORY_CANDIDATES = ("attack_cat", "attack_category", "attack_type", "label", "class", "attack", "target")
BINARY_CANDIDATES = ("label", "is_attack", "binary_label")


def detect_label_columns(columns: list[str]) -> dict[str, str | None]:
    lower = {c.strip().lower(): c for c in columns}
    category = next((lower[c] for c in CATEGORY_CANDIDATES if c in lower), None)
    binary = next((lower[c] for c in BINARY_CANDIDATES if c in lower and lower[c] != category), None)
    return {"label_column": category, "binary_column": binary}
