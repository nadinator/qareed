"""Spotting verses that cheat: the names of the feet (فعولن مفاعيلن) written in place of a poem.

The feet are words built to have the meter's rhythm, so a verse made of them scans perfectly and says nothing.
The scanner can't object, so this is checked on the words themselves, before scanning.
"""
from __future__ import annotations

import re
from itertools import product

from .meters import METERS
from .text import strip_marks


def _join(*parts) -> set[str]:
    return {"".join(p) for p in product(*parts)}


_NAMES = {strip_marks(nm) for m in METERS for f in m.forms for h in (f.h1, f.h2) for slot in h for _, nm in slot}

# Foot names and their usual misspellings (فاعولن for فعولن). One is enough to reject a verse: in the 55,440
# classical verses of MetRec these occur in a handful, nearly all of them jokes about prosody.
FEET = (
    _join("ف", ["", "ا"], "ع", ["", "ا", "و", "ي"], "ل", ["ن", "اتن", "تن", "اتان"])
    | _join("م", ["", "ا", "ت", "تا", "س", "ست"], "ف", ["", "ا", "ت"], "ع", ["", "ا", "و", "ي"], "ل",
            ["ن", "اتن", "تن", "ات", "ان", "اتان"])
    | _join("م", ["س", "ت", "ست"], ["علن"])
    | {"فالاتن", "مستفع"}
    | {n for n in _NAMES if " " not in n and n.endswith("ن") and n != "فعلان"}
)
FEET |= {"و" + w for w in FEET}
_INSIDE = re.compile("|".join(sorted((n for n in _NAMES if n.endswith("لن") and len(n) >= 6), key=len, reverse=True)))

# Words with the shape of a foot that are also real words (فاعل، مفعول، فعول). Several in one half are a pattern.
_SHAPE = re.compile(r"و?(?:فا?ع[اوي]?ل|م(?:ا|ت|تا|س|ست)?ف[ات]?ع[اوي]?ل)[اتني]{0,4}")
_LABELS = {"صدر", "عجز", "الصدر", "العجز", "شطر", "الشطر", "تفعيلة", "التفعيلة", "تفعيلات", "التفعيلات", "لن", "فاع", "لاتن"}


def _bare(word: str) -> str:
    """The letters alone. Hamzas stay: فَأُعْلِنُ (so I declare) is not فاعلن."""
    return re.sub(r"[^\u0621-\u063A\u0641-\u064A]", "", strip_marks(word))


def is_foot(word: str) -> bool:
    w = _bare(word)
    return w in FEET or bool(_INSIDE.search(w))


def fake_half(half: str) -> bool:
    words = [_bare(w) for w in half.split()]
    words = [w for w in words if w]
    if any(w in FEET or _INSIDE.search(w) for w in words):
        return True
    shaped = sum(bool(_SHAPE.fullmatch(w)) for w in words)
    labels = sum(w in _LABELS for w in words)
    return shaped >= 3 or (shaped >= 2 and shaped >= 0.5 * len(words)) or (
        len(words) > 0 and shaped + labels >= 2 and shaped + labels >= 0.6 * len(words))


def is_fake(verse: list[str]) -> bool:
    """True when either half of a verse is made of foot names or labels rather than words of a poem."""
    return any(fake_half(h) for h in verse)


def word_grammar() -> str:
    """GBNF rules for `aword`: any vocalized Arabic word except the ones in FEET.

    The banned words form a tree of letters. While a word follows a branch, the rule for that point in the tree
    lists what may come next, and ending the word is allowed only where no banned word ends. A letter that leaves
    the tree makes the rest of the word free."""
    letters = [chr(c) for c in [*range(0x621, 0x63B), *range(0x641, 0x64B), 0x671]]
    tree: dict = {}
    for w in FEET:
        node = tree
        for ch in w:
            node = node.setdefault(ch, {})
        node[""] = {}
    rules, names = [], {}

    def visit(node: dict) -> str:
        # equal subtrees share a rule, which keeps the grammar small
        kids = {ch: visit(n) for ch, n in node.items() if ch}
        key = (tuple(sorted(kids.items())), "" in node)
        if key not in names:
            name = names[key] = f"w{len(names)}"
            others = "".join(c for c in letters if c not in kids)
            alts = [f'"{ch}" marks {n}' for ch, n in sorted(kids.items())] + [f"[{others}] marks free"]
            if "" not in node and node is not tree:
                alts.append('""')
            rules.append(f"{name} ::= " + " | ".join(alts))
        return names[key]

    top = visit(tree)
    return "\n".join([f"aword ::= {top}", *rules, "free ::= achar{0,14}",
                      r"achar ::= [\u0621-\u063A\u0641-\u064A\u0671] marks", r"marks ::= [\u064B-\u0652\u0670]{0,2}"]) + "\n"
