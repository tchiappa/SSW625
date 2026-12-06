"""The buddy's identity. Change the name here; the prompt and UI read it from this file."""
from pathlib import Path

BUDDY_NAME = "Detective [NAME]"
BUDDY_IDENTITY = "Bug Detective"
BUDDY_TAGLINE = "A calm detective who only trusts evidence."

PROMPT_PATH = Path(__file__).resolve().parent.parent / "system_prompt.txt"


def system_prompt():
    """Return system_prompt.txt with the persona filled in."""
    return PROMPT_PATH.read_text().format(
        buddy_name=BUDDY_NAME,
        buddy_identity=BUDDY_IDENTITY,
        buddy_tagline=BUDDY_TAGLINE,
    )
