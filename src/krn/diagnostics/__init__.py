"""Typed diagnostics and rule records for compile-time performance feedback. `catalog.RULES` holds the seven rules,
each judged from facts the caller measured, and a rule whose fact is missing is unknown. No compile path measures
these facts yet, so no rule runs on a kernel."""
