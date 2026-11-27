"""
Data-quality rule registry for the Fraud & Risk Platform.

Every rule carries a stable rule_id, one action (ALLOW / WARN / QUARANTINE /
REJECT), a rationale, and a severity per §7.2. Draft rules are marked DRAFT
pending Phase 1B observation.
"""

__all__ = ["rule_registry"]
