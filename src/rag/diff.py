"""Version diff: given two policy versions, surface *what changed* per section.

The useful signal for a managed-care team isn't 'a policy changed' but which
clauses changed — added, removed, or reworded.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Dict, List

from .ingest import PolicyDoc


@dataclass
class SectionChange:
    section: str
    status: str            # "added" | "removed" | "changed" | "unchanged"
    added_sentences: List[str]
    removed_sentences: List[str]

    def summary(self) -> str:
        if self.status == "unchanged":
            return f"{self.section}: no change"
        bits = []
        if self.removed_sentences:
            bits.append(f"removed: {' '.join(self.removed_sentences)}")
        if self.added_sentences:
            bits.append(f"now: {' '.join(self.added_sentences)}")
        return f"{self.section} [{self.status}] — " + " | ".join(bits)


def _sentences(text: str) -> List[str]:
    parts = re.split(r"(?<=[.!?])\s+", text.strip())
    return [p.strip() for p in parts if p.strip()]


def _section_map(doc: PolicyDoc) -> Dict[str, str]:
    return {s.heading: s.text for s in doc.sections}


def diff_policies(prior: PolicyDoc, current: PolicyDoc) -> List[SectionChange]:
    old, new = _section_map(prior), _section_map(current)
    changes: List[SectionChange] = []

    for heading in sorted(set(old) | set(new)):
        if heading in old and heading not in new:
            changes.append(SectionChange(heading, "removed", [], _sentences(old[heading])))
        elif heading in new and heading not in old:
            changes.append(SectionChange(heading, "added", _sentences(new[heading]), []))
        else:
            old_s, new_s = _sentences(old[heading]), _sentences(new[heading])
            o, n = set(old_s), set(new_s)
            added = [s for s in new_s if s not in o]      # keep document order
            removed = [s for s in old_s if s not in n]
            status = "changed" if (added or removed) else "unchanged"
            changes.append(SectionChange(heading, status, added, removed))
    return changes


def material_changes(changes: List[SectionChange]) -> List[SectionChange]:
    return [c for c in changes if c.status != "unchanged"]
