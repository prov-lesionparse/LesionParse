"""Turns a prompt into a request LesionParse was trained on.

The model was trained on fixed sentence forms. A finding is placed into the finding request, an
organ into a request for all of its lesions, and a word such as "lesions" into a request for the
whole scan. The sentence forms, the organs and the finding names seen in training belong to the
weights and are read from `prompts.json` in the model folder. Any finding can be asked for.
"""
import json
import re
from difflib import get_close_matches
from pathlib import Path
from typing import Optional, Tuple, Union

IRREGULAR_PLURALS = {"metastasis": "metastases", "calculus": "calculi", "embolus": "emboli",
                     "hydrothorax": "hydrothoraces"}


def plural(phrase: str) -> str:
    """Plural of a finding name, as used in the training requests."""
    for marker in (" from ", " of ", " in "):
        if marker in phrase:
            head, tail = phrase.split(marker, 1)
            return plural(head) + marker + tail
    head, _, last = phrase.rpartition(" ")
    low = last.lower()
    if low in IRREGULAR_PLURALS:
        last = IRREGULAR_PLURALS[low]
    elif low in IRREGULAR_PLURALS.values() or (low.endswith("s") and not low.endswith(("ss", "us", "is"))
                                               and not last.isupper()):
        pass
    elif low.endswith(("s", "x", "z", "ch", "sh")) and not last.isupper():
        last += "es"
    elif low.endswith("y") and low[-2:-1] not in "aeiou":
        last = last[:-1] + "ies"
    else:
        last += "s"
    return f"{head} {last}".strip()


SENTENCE = re.compile(r".*\?$|(segment|find|identify|assess|analyse|examine) ", re.IGNORECASE)


def load_vocabulary(model_dir: Union[str, Path]) -> dict:
    """Request sentences, organs and trained finding names of a model."""
    return json.loads((Path(model_dir) / "prompts.json").read_text())


def build_request(prompt: str, vocabulary: dict) -> Tuple[str, Optional[str]]:
    """Request for a finding or an organ, and a note if the finding was not a training name.

    A prompt that is a question or starts with a request verb is kept as it is. The note never changes the request:
    it only tells the user that the name is new to the model and which trained names are close.
    """
    name = " ".join(prompt.split()).strip("\"'")
    if not name.strip(".! "):
        raise ValueError("Empty prompt.")
    if SENTENCE.match(name):
        return name, None
    name = re.sub(r"^(a|an|the|any|all) ", "", name.rstrip(".! "), flags=re.IGNORECASE)
    for organ in (name.lower(), name.lower().removesuffix("s")):
        organ = vocabulary["organ_aliases"].get(organ, organ)
        if organ in vocabulary["organ_requests"]:
            return vocabulary["organ_requests"][organ], None
    if name.isupper() and " " in name:  # typed in capitals; single words may be abbreviations
        name = name.lower()
    findings = plural(name)
    if findings.lower() in vocabulary["scan_wide"]:
        return vocabulary["scan_request"].format(findings.lower()), None
    trained = vocabulary["trained_findings"]
    plurals = {plural(known).lower(): plural(known) for known in trained}
    if findings.lower() in plurals:
        return vocabulary["finding_request"].format(plurals[findings.lower()]), None
    # Only spelling variants and trained names that contain the prompt are suggested.
    similar = get_close_matches(name.lower(), trained, n=3, cutoff=0.85) or [
        known for known in trained if name.lower().removesuffix("s") in known.lower()][:3]
    note = f'"{name}" is not among the trained findings.' + (f" Similar: {', '.join(similar)}." if similar else "")
    return vocabulary["finding_request"].format(findings), note
