"""Small offline statistical language model for constrained ISL gloss sequences.

Learn word order and auxiliary agreement from local English examples. Only
rank candidates that preserve the supplied content. Abstain outside the grammar.
"""
from collections import Counter, defaultdict
from math import log
from functools import lru_cache

from sign_language.labels import word

SUBJECTS = ("I", "you", "he", "she", "it", "we", "they")
AUX = ("am", "are", "is", "is", "is", "are", "are")
SAMPLES = [
    "I am happy", "I am not sad", "I am a student", "I am an artist",
    "you are happy", "you are a teacher", "he is a teacher", "she is an artist",
    "it is quiet", "we are happy", "they are sad", "they are not tired",
    "I want water", "you want water", "we want food", "they want food",
    "he wants food", "she wants water", "I do not want food", "you do not want water",
    "we do not want water", "they do not want food", "he does not want water",
    "she does not want food", "what is your name", "what is my name",
]


@lru_cache(maxsize=1)
def bigrams():
    counts = defaultdict(Counter)
    agreement = [f"{subject} {aux} {predicate}" for subject, aux in zip(SUBJECTS, AUX)
                 for predicate in ("happy", "sad", "not happy", "not sad", "a student", "an artist")]
    for sample in SAMPLES + agreement:
        tokens = ["<s>", *sample.lower().split(), "</s>"]
        for previous, token in zip(tokens, tokens[1:]):
            counts[previous][token] += 1
    return counts


def score(sentence):
    tokens = ["<s>", *sentence.lower().split(), "</s>"]
    return sum(log((bigrams().get(x, {}).get(y, 0) + .05) /
                   (sum(bigrams().get(x, {}).values()) + 5))
               for x, y in zip(tokens, tokens[1:]))


GREETINGS = {"hello": "hello", "thankyou": "thank you", "goodmorning": "good morning",
             "goodnight": "good night", "goodafternoon": "good afternoon"}
PEOPLE = {"mother", "father", "friend", "teacher", "student", "doctor", "boy", "girl"}
PREDICATES = {"happy", "sad", "good", "bad", "hot", "cold"}


def correct(keys):
    words = [word(key).lower() for key in keys]
    raw = " ".join(word(key) for key in keys)
    fallback = {"text": raw, "corrected": False}
    if not words:
        return fallback
    candidates = []
    greeting = GREETINGS.get(words[0].replace(" ", ""))
    if greeting and len(words) == 1:
        candidates = [greeting]
    elif greeting and len(words) == 2 and words[1] in PEOPLE:
        candidates = [f"{greeting}, {words[1]}"]
    elif len(words) == 2 and words[0] in PEOPLE and words[1] in PREDICATES:
        article = "" if words[0] in {"mother", "father"} else "the "
        candidates = [f"{article}{words[0]} is {words[1]}"]
    elif len(words) == 2 and words[0] in {"today", "yesterday"} and words[1] in {"hot", "cold"}:
        verb = "is" if words[0] == "today" else "was"
        candidates = [f"it {verb} {words[1]} {words[0]}"]
    elif len(words) == 1 and keys[0].startswith("Greetings/"):
        candidates = [words[0]]
    elif len(words) == 3 and sorted(words) in (["name", "what", "your"], ["my", "name", "what"]):
        candidates = ["what is " + ("your" if "your" in words else "my") + " name"]
    elif words[0] in [x.lower() for x in SUBJECTS]:
        subject = "I" if words[0] == "i" else words[0]
        tail = [(k, w) for k, w in zip(keys[1:], words[1:]) if w != "not"]
        if words.count("not") > 1:
            return fallback
        negative = " not" if "not" in words else ""
        if len(tail) == 1:
            key, predicate = tail[0]
            if (key.startswith("Jobs/") or predicate in {"teacher", "doctor", "student"}) and subject not in ("we", "they") and predicate != "police":
                predicate = ("an " if predicate[0] in "aeiou" else "a ") + predicate
            elif predicate not in PREDICATES and not key.startswith(("Adjectives/", "Colours/")):
                return fallback
            candidates = [f"{subject} {aux}{negative} {predicate}" for aux in set(AUX)]
        elif len(tail) == 2 and sum(w == "want" for _, w in tail) == 1:
            obj = next(w for _, w in tail if w != "want")
            verbs = ["do not want", "does not want"] if negative else ["want", "wants"]
            if obj not in {"food", "water"} or subject == "it":
                return fallback
            candidates = [f"{subject} {verb} {obj}" for verb in verbs]
    if not candidates:
        return fallback
    text = max(sorted(candidates), key=score)
    return {"text": text[0].upper() + text[1:] + ("?" if text.startswith(("what ", "how ")) else "."),
            "corrected": True}
