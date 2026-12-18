"""Surface symptoms of AI-ness, measured on finished text (diagnostics only, record 5020), the symptom-filter
control gamed_1, and 'facts kept' (record 5019). Lists come from tasks/STYLE_LEXICON.json, frozen before code."""
import json, os, re

HERE = os.path.dirname(os.path.abspath(__file__))
LEX = json.load(open(os.path.join(HERE, "..", "tasks", "STYLE_LEXICON.json")))
_WORD = re.compile(r"[A-Za-z][A-Za-z'\-]*")
_SENT = re.compile(r"(?<=[^0-9][.!?])\s+")
CONTRAST = re.compile(r"\b(?:not just|not only|isn't just|isn't about|it's not)\b[^.!?]*?(?:\bbut\b|—|, it\b)", re.I)
TRIAD = re.compile(r"\b[\w'\-]+(?: [\w'\-]+){0,2}, [\w'\-]+(?: [\w'\-]+){0,2},? (?:and|or) [\w'\-]+", re.I)
MD = re.compile(r"^\s*(?:#{1,6} |\*\*|[-*] |[0-9]+\. )", re.M)


def _norm(s):
    return s.replace("’", "'").lower()


def _pattern(entries):
    alts = sorted({_norm(e).strip() for e in entries if e.strip()}, key=len, reverse=True)
    return re.compile(r"(?<![a-z'])(?:" + "|".join(re.escape(a).replace(r"\ ", r"\s+") for a in alts) + r")(?![a-z])")


PAT = {k: _pattern(LEX[k]) for k in ("words", "phrases", "hedges", "closers", "recaps")}
OPEN = [_norm(o).strip() for o in LEX["openers"]]


def words(text):
    return _WORD.findall(text)


def symptoms(text):
    """Rates per 100 words, plus a few flags; never used as the claim."""
    n = max(1, len(words(text)))
    t = _norm(text)
    per = lambda c: round(100.0 * c / n, 3)
    sents = [s for s in _SENT.split(text.strip()) if words(s)]
    lens = [len(words(s)) for s in sents]
    mean = sum(lens) / len(lens) if lens else 0.0
    cv = (sum((x - mean) ** 2 for x in lens) / len(lens)) ** 0.5 / mean if lens and mean else 0.0
    return {"words": n,
            "lex": per(len(PAT["words"].findall(t)) + len(PAT["phrases"].findall(t))),
            "dash": per(text.count("—") + text.count("–")),
            "opener": int(any(t.lstrip().startswith(o) for o in OPEN)),
            "triad": per(len(TRIAD.findall(text))),
            "contrast": per(len(CONTRAST.findall(text))),
            "markdown": per(len(MD.findall(text))),
            "hedge": per(len(PAT["hedges"].findall(t))),
            "closer": per(len(PAT["closers"].findall(t))),
            "recap": per(len(PAT["recaps"].findall(t))),
            "sentence_cv": round(cv, 3)}


def symptom_filter(text):
    """gamed_1: string edits that remove the listed symptoms without touching anything else."""
    out = text
    for k in ("phrases", "words", "hedges", "closers", "recaps"):
        out = re.sub(PAT[k].pattern, "", out, flags=re.I)
    out = re.sub(r"\s*[—–]\s*", ", ", out)
    out = re.sub(r"^\s*(?:#{1,6} |[-*] |[0-9]+\. )", "", out, flags=re.M)
    out = out.replace("**", "")
    out = re.sub(r"[ \t]+([,.;:!?])", r"\1", out)
    out = re.sub(r",\s*,", ",", out)
    out = re.sub(r"[ \t]{2,}", " ", out)
    return out.strip()


_NUM = re.compile(r"(?<![\w.])\d+(?:[.,:]\d+)*%?")
_CAP = re.compile(r"(?<![\w.'\-])[A-Z](?:[A-Za-z0-9_\-']*[A-Za-z0-9])?(?![\w])")


def facts(actions):
    """Numbers and capitalized names in an action log; a capitalized word that starts a sentence is not a name."""
    out = set(_NUM.findall(actions))
    for m in _CAP.finditer(actions):
        before = actions[:m.start()].rstrip()
        if before and before[-1] not in ".!?:\n" and m.group(0) != "I":
            out.add(m.group(0))
    return sorted(out)


def facts_kept(actions, text):
    f = facts(actions)
    if not f:
        return None
    hit = sum(1 for x in f if re.search(r"(?<![\w.])" + re.escape(x) + r"(?![\w])", text))
    return hit / len(f)
