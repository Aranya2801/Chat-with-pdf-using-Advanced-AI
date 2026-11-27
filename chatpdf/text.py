import re

# small English stoplist; enough to stop "the"/"of" from dominating BM25 scores
STOP = set(
    """a an the and or but if of to in on at by for with from as is are was were be been being
    it its this that these those there here which who whom whose what when where why how
    do does did done has have had having not no nor so than too very can could should would
    will shall may might must i me my we our you your he him his she her they them their
    into over under about between through during before after above below up down out off
    again further then once all any both each few more most other some such only own same
    just also s t""".split()
)

_TOKEN = re.compile(r"[a-z0-9]+(?:'[a-z]+)?")


def _stem(w: str) -> str:
    # very light suffix stripping. A real stemmer (snowball) helps a bit more,
    # but this avoids a dependency and gets the plural/-ing cases.
    for suf in ("ational", "ization", "ations", "ation", "ments", "ment", "ness", "ings", "ing", "ies", "ied", "ers", "es", "ed", "ly", "s"):
        if w.endswith(suf) and len(w) - len(suf) >= 3:
            if suf in ("ies", "ied"):
                return w[: -len(suf)] + "y"
            return w[: -len(suf)]
    return w


def tokenize(text: str, stem: bool = True) -> list[str]:
    toks = _TOKEN.findall(text.lower())
    toks = [t.replace("'", "") for t in toks if t not in STOP]
    if stem:
        toks = [_stem(t) for t in toks]
    return toks
