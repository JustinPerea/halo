"""How a line reads as speech: the punctuation check every line must pass, and measures of habits a person would
not use out loud (Halo coordinator, 7 December, after label set 2's lines read as written prose).

punctuation_problems(line) is enforced: the filter's plain checks drop a candidate that fails it, the build
refuses a row that fails it, and label lines are checked before a page is made. An ellipsis (three dots, spaced or
not, or the one character) fails it too (Halo coordinator, 7 December, after 15 rows of data-3 held one).
stated_feeling_words(line, item, nouns) is enforced the same way: a line may not use a word for a feeling its note
states, in any inflected form, nor the main word of the note's own phrase for it ("pressure" for stress). addresses_other(line, item) is
enforced by the filter and on label lines (line_problems holds both). proverb_problems(line) is enforced the
same way as punctuation (filter, build, label lines): a line may not quote a stock proverb (datagen/proverbs.json)
or frame a saying ("as they say"), the habit a training line passes on (Halo coordinator, 7 December,
msg_158540701be4: 30 of data-3's 3,971 rows quote a stock proverb, and the fine-tuned model picked it up). A dash between words (em dash, en
dash, the other dash characters, a hyphen spaced on one or both sides or a double hyphen) and a semicolon are
written forms; a hyphen inside a word is not a dash.

speech_marks(line, item) only measures, for reports: dashes and semicolons, colons and ellipses, a line that opens
by addressing the listener by name (after at most a greeting word), a line that addresses by name someone in the
note other than the listener, a greeting opener, a "but" joining two clauses, sentences, and how many content words
of the note's Mind and Want blocks the line repeats (a recap of the scene).
"""
from __future__ import annotations

import json
import os
import re

DASHES = {"em_dash": "\u2014", "en_dash": "\u2013"}
# Other dash characters a writer could use between words: figure dash, horizontal bar, minus sign, two- and
# three-em dashes, small em dash, fullwidth hyphen-minus.
OTHER_DASHES = "\u2012\u2015\u2212\u2e3a\u2e3b\ufe58\uff0d"
# A hyphen used as a dash: spaced on both sides, doubled, or spaced on one side between words ("wait- no").
SPACED_HYPHEN = re.compile(r"(?:\s-+\s|--|\w-+\s+\w|\w\s+-+\w)")
# Three dots, spaced or not, or the ellipsis character.
ELLIPSIS = re.compile(r"\.\s?\.\s?\.|\u2026")
GREETINGS = ("hey", "hi", "hello", "oh", "well", "morning", "evening", "afternoon", "good morning", "good evening",
             "good afternoon", "look", "listen", "so")
STOP = set("""a an the and or but if so to of in on at by for from with about as into over under after before
than then that this these those it its it's is are was were be been being am do does did done have has had having
i me my mine we us our you your yours he him his she her they them their there here what which who whom whose
when where why how all any some no not just still too very more most much many can could would should will
shall may might must let let's i'm i've i'd i'll you're you've we're we've they're don't didn't doesn't isn't
aren't wasn't weren't won't can't couldn't wouldn't shouldn't up out off down again only own same now one get
got go going went come came make made say said know think back way even also around through while because""".split())


PROVERBS_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "proverbs.json")
# Words that may come before a proverb in a line that still opens with it ("Well, Lucas, as they say, ...").
_LEAD = re.compile(r"\b(?:well|oh|so|now|and|hey|hi|hello|morning|evening|look|listen|you know)\b", re.I)
_PROVERB_PATTERNS: list = []


def _proverb_patterns(path: str = PROVERBS_PATH) -> tuple:
    with open(path, encoding="utf-8") as f:
        d = json.load(f)
    alt = "|".join(re.escape(p) for p in sorted(d["proverbs"], key=len, reverse=True))
    return (re.compile(rf"(?<![a-z])(?:{alt})(?![a-z])"),
            re.compile("|".join(f"(?:{f})" for f in d["saying_frames"]), re.I))


def proverb_flags(line: str) -> dict:
    """stock_proverb: the line quotes a proverb on the list (datagen/proverbs.json). proverb_or_saying: that, or
    the line frames a saying ("as they say", "the old saying goes"), invented ones included.
    opens_with_proverb_or_saying: the first of these starts the line, after at most greeting words and names."""
    if not _PROVERB_PATTERNS:
        _PROVERB_PATTERNS.extend(_proverb_patterns())
    stock, frame = _PROVERB_PATTERNS
    low = re.sub(r"\s+", " ", line.lower().replace("\u2019", "'"))
    spans = [m.start() for m in (stock.search(low), frame.search(low)) if m]
    opens = False
    if spans:
        lead = _LEAD.sub("", line[:min(spans)].replace("\u2019", "'"))
        lead = re.sub(r"\b[A-Z][a-z]+\b", "", lead)        # names before the saying
        opens = not re.sub(r"[\W_]+", "", lead)
    return {"stock_proverb": bool(stock.search(low)), "proverb_or_saying": bool(spans),
            "opens_with_proverb_or_saying": opens}


# Two groups of words a speaker can use about their own feeling, measured for reports and not enforced, while the
# team lead decides which group counts as naming the feeling (Halo coordinator, 7 December, msg_158540701be4).
APOLOGY = re.compile(r"\b(?:sorry|my fault|apologi[sz]e[sd]?|apologies)\b", re.I)
_FEEL_ADJ = (r"bad|awful|terrible|rotten|dreadful|horrible|low|down|blue|sick|heavy|good|great|wonderful|fine|"
             r"better|worse|guilty|ashamed|embarrassed|proud|glad|happy|sad|upset|awkward")
# Feeling adjectives a speaker uses of themselves without "feel" ("I'm so glad", "we were proud").
_SELF_ADJ = (r"glad|pleased|happy|happier|proud|prouder|thrilled|delighted|chuffed|upset|annoyed|irritated|"
             r"frustrated|stressed|anxious|nervous|worried|sad|miserable|heartbroken|ashamed|embarrassed|guilty|"
             r"angry|furious|smug|relieved|grateful|gutted|devastated|overjoyed")
_DEGREE = (r"(?:(?:so|really|a bit|a little|pretty|kind of|sort of|quite|rather|truly|very|just|awfully|terribly|"
           r"still|honestly|also|too|more than|that)\s+)*")
# The speaker's own feeling, and only theirs: "I feel bad", "we felt low", "I'm so glad", "we were proud",
# "Glad you came" (a sentence that opens with the adjective, "I'm" left out), "I could not be prouder",
# "it makes me sad". Talk about someone else's feeling ("You look happy", "Is she upset?") does not count.
STATED_FEELING = re.compile(
    rf"\b(?:i|we)(?:'m| am|'re| are| was| were| have been| had been| 've been)?\s+{_DEGREE}"
    rf"(?:feel|feels|felt|feeling)\s+{_DEGREE}(?:{_FEEL_ADJ})\b"
    rf"|\b(?:i|we)(?:'m| am|'re| are| was| were| have been| had been| 've been)\s+{_DEGREE}(?:{_SELF_ADJ})\b"
    rf"|(?:^|[.!?]\s+)\W*(?:(?:well|oh|honestly|and|but|still|ah)[,!]?\s+)*{_DEGREE}(?:{_SELF_ADJ})\b"
    rf"|\b(?:i|we)\s+(?:could not|couldn't|can't|cannot)\s+be\s+(?:prouder|happier|gladder|more pleased|sadder)\b"
    rf"|\b(?:makes|made|making)\s+me\s+{_DEGREE}(?:{_SELF_ADJ}|{_FEEL_ADJ})\b", re.I)


def feeling_word_groups(line: str) -> dict:
    """apology: the line apologises ("sorry", "my fault", "apologise"). stated_feeling: the speaker says how they
    themselves feel ("I feel bad", "I felt low", "I'm so glad", "Proud of you", "I could not be prouder"); a
    feeling word about someone else ("You look happy") does not count. The filter drops the groups its settings
    list (feeling_group_problems)."""
    low = line.replace("\u2019", "'")
    return {"apology": bool(APOLOGY.search(low)), "stated_feeling": bool(STATED_FEELING.search(low))}


# A line that retells events from the outside: it opens with a person other than the speaker and the listener (a
# name, a name's voice or hands, he, she or they) as the subject of a past-tense verb ("Lucas Vane shouted an
# insult", "Ida's voice carried", "She came in"), and the speaker never refers to themselves. A thing as the
# subject ("The bread came out well") does not count. Measured for reports, not enforced: on 30 lines White Circle
# flagged as narration and 30 it did not, it agrees on 45 of 60 (Halo coordinator, 7 December, msg_600e2d1b507a;
# notes/training/data3-sft-det-1-checks.json round_3).
_PAST_IRREGULAR = ("was|were|had|did|came|went|left|stood|brought|took|got|gave|made|said|told|ran|sat|saw|found|"
                   "kept|held|threw|broke|fell|drew|wore|spoke|began|lost|won|sent|spent|built|caught|felt|heard|"
                   "met|paid|put|set|shut|stuck|swept|tore|turned up|showed up|walked|stayed")
_NARR_LEAD = re.compile(r"^(?:(?:well|oh|so|hey|hi|hello|look|listen|honestly|anyway|you know)[,!]?\s+)*", re.I)
_NARR_NOT_NAMES = ("I|I'm|I've|We|You|It|It's|That|This|There|The|A|An|My|Our|Your|But|And|So|Well|Oh|Hey|Hi|"
                   "Hello|Honestly|Look|Listen|Today|Yesterday|Morning|Evening")
_NARR_OPENER = re.compile(
    rf"^(?:(?!(?:{_NARR_NOT_NAMES})\b)[A-Z][a-z]+(?:\s[A-Z][a-z]+)?(?:'s\s+[a-z]+)?|[Hh]e|[Ss]he|[Tt]hey|"
    rf"[Tt]here\s+(?:she|he|they)\s+was)\s+"
    rf"(?:(?:just|already|finally|even|never|still|then|really|actually|always|suddenly|only)\s+)?"
    rf"(?:{_PAST_IRREGULAR}|[a-z]+ed)\b")
_SPEAKER_SELF = re.compile(r"\b(?:i|i'm|i've|i'd|i'll|me|my|mine|myself|we|we're|we've|we'll|us|our|ours)\b")


def narrates(line: str, item: dict) -> bool:
    """Whether the line retells events from the outside (see above): the opener, after any greeting word and the
    listener's name as a vocative, is a person other than the listener doing something in the past tense, and the
    line has no word for the speaker (I, me, my, we, us, our). Measures only."""
    text = line.replace("\u2019", "'").strip()
    listener = (item.get("listener") or "").strip()
    first = listener.split()[0] if listener else ""
    text = _NARR_LEAD.sub("", text)
    if first:
        text = re.sub(rf"^{re.escape(first)}(?:\s+[A-Z][a-z]+)?[,!]\s+", "", text)
        if re.match(rf"^{re.escape(first)}\b", text):
            return False
    return bool(_NARR_OPENER.match(text)) and not _SPEAKER_SELF.search(text.lower())


FEELING_GROUPS = ("apology", "stated_feeling")


def feeling_group_problems(line: str, groups) -> list:
    """The feeling-word groups (feeling_word_groups) the line uses, among those given: the filter drops a line for
    each group its settings list in plain.filter_feeling_groups, and the build refuses such a row."""
    unknown = set(groups) - set(FEELING_GROUPS)
    if unknown:
        raise ValueError(f"unknown feeling-word groups: {sorted(unknown)}")
    found = feeling_word_groups(line)
    return [g for g in FEELING_GROUPS if g in groups and found[g]]


def proverb_problems(line: str) -> list:
    """["proverb_or_saying"] when the line quotes a stock proverb or frames a saying (proverb_flags), else []."""
    return ["proverb_or_saying"] if proverb_flags(line)["proverb_or_saying"] else []


def _note_text(item: dict) -> str:
    """The note (the user message), or "" for an item without one."""
    msgs = item.get("messages") or []
    return (msgs[1].get("content") or "") if len(msgs) > 1 else ""


def punctuation_problems(line: str) -> list:
    """Names of the enforced speech checks a line fails: "dash", "semicolon" and/or "ellipsis"."""
    out = []
    if any(ch in line for ch in DASHES.values()) or any(ch in line for ch in OTHER_DASHES) or \
            SPACED_HYPHEN.search(line):
        out.append("dash")
    if ";" in line:
        out.append("semicolon")
    if ELLIPSIS.search(line):
        out.append("ellipsis")
    return out


# Endings a feeling word takes in speech: plural or third person, past, -ing, -ful, -ly, -ness, comparison.
_ENDINGS = ("", "s", "es", "d", "ed", "ing", "ful", "fully", "fulness", "ly", "ness", "er", "est")
_E_DROPPED = ("ed", "ing", "er", "est")      # shame -> shaming
_Y_TO_I = ("es", "ed", "er", "est", "ly", "ness")  # worry -> worried, happy -> happiness


def word_forms(word: str) -> set:
    """The inflected forms of a feeling word: its endings, the forms with a final e dropped or y turned to i,
    and each with a leading "a" (ashamed). A phrase of more than one word stands as it is."""
    w = word.lower().strip()
    if " " in w:
        return {w}
    forms = {w + e for e in _ENDINGS}
    if w.endswith("e"):
        forms |= {w[:-1] + e for e in _E_DROPPED}
    if w.endswith("y"):
        forms |= {w[:-1] + "i" + e for e in _Y_TO_I}
    return forms | {"a" + f for f in forms}


def note_feel_heads(item: dict) -> list:
    """The main word of each feeling phrase the note's Feel block states: the last word of the phrase between the
    strength word and "aimed at" ("joy" in "mild sense of joy aimed at ..."). None for a note that states none."""
    if not item.get("noted"):
        return []
    out = []
    for block in _note_text(item).split("\n\n"):
        rows = block.strip().splitlines()
        if not rows or rows[0].strip() != "Feel":
            continue
        for row in rows[1:]:
            words = re.split(r"\s+aimed at\b", row.strip(), maxsplit=1)[0].split()[1:]
            if words:
                out.append(words[-1].lower())
    return out


_FORMS_CACHE: dict = {}


def stated_feeling_words(line: str, item: dict, nouns: dict) -> list:
    """The words of the line that name a feeling its note states, in any form: the filter's word list for each
    stated feeling (nouns, filter_settings.json feeling_nouns) and the main word of the note's own phrases."""
    words = set(note_feel_heads(item))
    for row in item.get("noted", []):
        words |= set(nouns.get(row[0], []))
    if not words:
        return []
    key = frozenset(words)
    pat = _FORMS_CACHE.get(key)
    if pat is None:
        forms = set()
        for w in words:
            forms |= word_forms(w)
        alt = "|".join(re.escape(f).replace("\\ ", r"\s+") for f in sorted(forms, key=len, reverse=True))
        pat = _FORMS_CACHE[key] = re.compile(rf"(?<![a-z])(?:{alt})(?![a-z])")
    return sorted({m.group(0) for m in pat.finditer(line.lower().replace("\u2019", "'"))})


def _words(text: str) -> list:
    return re.findall(r"[a-z][a-z'’]*", text.lower().replace("’", "'"))


SCENE_BLOCKS = ("Mind", "Want")


def note_body(note: str) -> str:
    """The note's scene text: the lines of its Mind block (what the speaker remembers) and Want block (a request),
    the parts a line would recap. A note is blocks split by blank lines, each headed by one word."""
    out = []
    for block in note.split("\n\n"):
        lines = block.strip().splitlines()
        if lines and lines[0].strip() in SCENE_BLOCKS:
            out += [ln.strip() for ln in lines[1:]]
    return " ".join(out)


FULL_NAME = re.compile(r"\b([A-Z][a-z]+) [A-Z][a-z]+\b")


def note_people(item: dict) -> list:
    """The full names the note names, the listener included, in alphabetical order."""
    note = _note_text(item)
    names = {m.group(0) for m in FULL_NAME.finditer(note)}
    listener = (item.get("listener") or "").strip()
    if listener:
        names.add(listener)
    return sorted(names)


def note_without_ask(item: dict) -> str:
    """The note without its last block, the ask, which names the listener."""
    blocks = _note_text(item).split("\n\n")
    return "\n\n".join(blocks[:-1]).strip()


def other_first_names(item: dict) -> set:
    """First names of the people the note names (as full names) other than the listener."""
    listener = (item.get("listener") or "").strip()
    first = listener.split()[0] if listener else ""
    note = _note_text(item)
    return {m.group(1) for m in FULL_NAME.finditer(note) if m.group(0) != listener and m.group(1) != first}


def addresses_other(line: str, item: dict) -> bool:
    """Whether the line calls someone other than the listener by name: the name at the start of a sentence or
    after a greeting word, or set off by a comma, followed by a comma or an end mark."""
    greet = "|".join(re.escape(g) for g in sorted(GREETINGS, key=len, reverse=True))
    for n in other_first_names(item):
        n = re.escape(n)
        if re.search(rf"(?:^|[.!?]\s+|,\s*|\b(?:{greet})\s+){n}\s*[,.!?]", line):
            return True
    return False


def line_problems(line: str, item: dict) -> list:
    """Every enforced speech check a line fails: punctuation_problems, proverb_problems, and
    "addresses_someone_else" (the filter's plain checks and label lines; the build checks punctuation and proverbs
    on their own and the addressee from the row's listener)."""
    return (punctuation_problems(line) + proverb_problems(line)
            + (["addresses_someone_else"] if addresses_other(line, item) else []))


def speech_marks(line: str, item: dict) -> dict:
    """Measures of one line against the habits listed in the module's docstring (for reports, not enforced)."""
    low = line.lower().replace("’", "'")
    listener = (item.get("listener") or "").strip()
    first = listener.split()[0].lower() if listener else ""
    names = [n for n in {listener.lower(), first} if n]
    greet = "|".join(re.escape(g) for g in sorted(GREETINGS, key=len, reverse=True))
    name_alt = "|".join(re.escape(n) for n in sorted(names, key=len, reverse=True))
    opens_name = bool(name_alt) and bool(re.match(rf"^\W*(?:(?:{greet})\W+)?(?:{name_alt})\b", low))
    sentences = [s for s in re.split(r"(?<=[.!?])\s+", line.strip()) if s]
    note_words = {w for w in _words(note_body(_note_text(item))) if w not in STOP and len(w) > 2}
    for n in names:
        note_words -= set(n.split())
    line_words = {w for w in _words(line) if w not in STOP and len(w) > 2}
    return {
        "em_dash": DASHES["em_dash"] in line,
        "en_dash": DASHES["en_dash"] in line,
        "spaced_hyphen": bool(SPACED_HYPHEN.search(line)),
        "any_dash": "dash" in punctuation_problems(line),
        "semicolon": ";" in line,
        "colon": ":" in line,
        "ellipsis": "..." in line or "…" in line,
        "opens_with_listener_name": opens_name,
        "addresses_someone_else": addresses_other(line, item),
        "names_listener": bool(name_alt) and bool(re.search(rf"\b(?:{name_alt})\b", low)),
        "greeting_opener": bool(re.match(rf"^\W*(?:{greet})\b", low)),
        "but_join": bool(re.search(r"\bbut\b", low)),
        "dash_or_but_join": "dash" in punctuation_problems(line) or bool(re.search(r",?\s\bbut\b\s", low)),
        "sentences": len(sentences),
        "note_words_repeated": len(line_words & note_words),
        "words": len(line.split()),
    }
