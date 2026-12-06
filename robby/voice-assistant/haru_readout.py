"""Check actual Haru PCM against the approved words, independent of duplex captions."""

import re
import unicodedata

NUMBERS = "null eins zwei drei vier fünf sechs sieben acht neun zehn elf zwölf".split()


def lexical(text):
    text = unicodedata.normalize("NFKC", text).casefold().replace("’", "'")
    text = re.sub(r"(?<!\w)[−-](?=\d)", "minus ", text)
    text = re.sub(r"\bgeht'?s\b", "geht es", text)
    return [
        NUMBERS[int(t)]
        if t.isascii()
        and t.isdigit()
        and len(t) <= 2
        and str(int(t)) == t
        and int(t) < len(NUMBERS)
        else t
        for t in re.findall(r"[^\W_]+", text)
    ]


def matches(script, transcript):
    expected = lexical(script)
    heard = lexical(transcript)
    # ASR may spell these acoustically identical German names either way.
    spellings = {"thorsten": "torsten"}
    return bool(expected) and [spellings.get(w, w) for w in expected] == [
        spellings.get(w, w) for w in heard
    ]


def utterances(script):
    # Limit the latency and memory of one local synthesis call, even for an
    # unpunctuated passage. Never split inside a word or change the wording.
    for sentence in re.split(r"(?<=[.!?…])\s+|\n+", script.strip()):
        parts = sentence.split()
        for start in range(0, len(parts), 35):
            yield " ".join(parts[start : start + 35])


def playback_language(text, question):
    # The language tag changes pronunciation guidance for the same Mira reference.
    tokens = set(lexical(text))
    english = len(
        tokens
        & set(
            "the is are have you your and with how that this a i my it in me thank thanks four one".split()
        )
    )
    german = len(
        tokens
        & set(
            "der die das ich du und ist auf zu in dir mir mit für dem der wie vier eins".split()
        )
    )
    return (
        "en"
        if english > german
        or (english == german and re.search(r"auf englisch|in english", question, re.I))
        else "de"
    )


def voice_explanation(question, last_engine):
    """Answer simple playback diagnostics from the session's actual audio path."""
    query = " ".join(lexical(question))
    if len(query.split()) > 22 or " und " in query or " and " in query:
        return None
    german = re.fullmatch(
        r"(?:(?:aber|robby|robbie|hey|sag mal) )*(?:(?:warum|wieso|weshalb) "
        r"(?:redest|sprichst|klingst|benutzt|verwendest|nimmst) du .*"
        r"(?:lokal\w* stimme|andere\w* stimme|thorsten|torsten|piper|anders)(?: jetzt)?"
        r"|(?:welche stimme (?:benutzt|verwendest|hast) du|mit welcher stimme (?:sprichst|redest) du)(?: gerade| jetzt)?)",
        query,
    )
    english = re.fullmatch(
        r"(?:but )?(?:why (?:are you (?:using|speaking with)|do you (?:use|sound like)) .*"
        r"(?:local voice|different voice|thorsten|piper)|(?:which|what) voice are you using(?: now)?)",
        query,
    )
    if not (german or english):
        return None
    if german:
        result = "Meine Stimme entsteht hier auf dem Rechner mit Miras Stimmvorlage."
        if last_engine == "Humaneness Small 1.1":
            result += " Den letzten Satz hat mein Vorlesemodell vorgelesen."
        elif last_engine == "Haru":
            result += " Den letzten Satz habe ich direkt gesprochen."
        if re.search(
            r"thorsten|torsten|piper|andere|anders|warum|wieso|weshalb", query
        ):
            result += " Früher ist manchmal Thorsten eingesprungen."
    else:
        result = "My voice is generated locally using Mira’s voice sample."
        if last_engine == "Humaneness Small 1.1":
            result += " My speech synthesizer read the last reply."
        elif last_engine == "Haru":
            result += " I spoke the last reply directly."
        if re.search(r"thorsten|piper|different|why", query):
            result += " An earlier version sometimes switched to Thorsten."
    return result
