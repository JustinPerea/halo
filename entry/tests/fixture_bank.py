"""A small synthetic bank for tests. Its text is placeholder filler built from a tag word, so two tags give two
banks with no shared content strings. It exists so the tests run without any real bank file."""
from __future__ import annotations

import os
import sys

ENTRY = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ENTRY not in sys.path:
    sys.path.insert(0, ENTRY)

ORD = ("first", "second", "third", "fourth", "fifth", "sixth", "seventh", "eighth", "ninth", "tenth",
       "eleventh", "twelfth", "thirteenth", "fourteenth", "fifteenth", "sixteenth", "seventeenth", "eighteenth")
GIVEN = ("Alwin", "Brisa", "Corvo", "Delia", "Evander", "Fiona", "Gideon", "Hesper", "Ignis", "Jorun")

# (id, about, I, g, blame_self, blame_other, h, u): a spread over good news, bad news someone else caused,
# bad news the speaker caused, harm done to someone, and bad luck nobody caused.
KIND_TABLE = (
    ("good_self", "self", .8, .8, .8, 0, 0, .1), ("good_luck", "nobody", .7, .9, 0, 0, 0, .2),
    ("good_other", "other", .6, .7, .1, 0, 0, .1), ("good_shared", "other", .6, .6, .5, 0, 0, .1),
    ("wronged_a", "other", .8, -.8, 0, .9, 0, .3), ("wronged_b", "other", .7, -.7, 0, .8, 0, .5),
    ("wronged_c", "other", .9, -.9, 0, 1, 0, .2), ("wronged_d", "other", .8, -.6, 0, .7, 0, .7),
    ("own_a", "self", .8, -.7, .9, 0, 0, .4), ("own_b", "self", .7, -.8, .8, 0, 0, .8),
    ("own_c", "self", .6, -.6, .7, 0, 0, .6), ("harm_a", "other", .8, -.4, 1, 0, .8, .1),
    ("harm_b", "other", .9, -.5, .9, 0, .9, .1), ("harm_c", "other", .8, -.5, .9, 0, .7, .1),
    ("luck_a", "nobody", .6, -.7, 0, 0, 0, .5), ("luck_b", "nobody", .9, -.9, 0, 0, 0, .8),
    ("luck_c", "nobody", .8, -.8, 0, 0, 0, .6),
)


def make_bank(tag: str = "north", partition: str = "pilot") -> dict:
    """A valid bank whose content strings all contain `tag` (letters only)."""
    people = [{"id": f"p{i}x", "name": f"{GIVEN[i]} {tag.title()}", "role": f"worker {ORD[i]} in the {tag} yard",
               "cares": [f"{tag} care {ORD[i]} one", f"{tag} care {ORD[i]} two"],
               "talk": [f"{tag} talk {ORD[i]} one", f"{tag} talk {ORD[i]} two"]} for i in range(8)]
    places = [{"id": f"pl{i}x", "text": f"the {tag} place {ORD[i]}"} for i in range(6)]
    topics = [{"id": f"t{i}x",
               "belief": [f"{tag} belief {ORD[i]} about {{place}}", f"{tag} other belief {ORD[i]}"],
               "want": [f"{tag} want {ORD[i]} from {{listener}}"],
               "stance": [f"{tag} stance {ORD[i]} one", f"{tag} stance {ORD[i]} two"]} for i in range(8)]
    kinds = []
    for i, (kid, about, imp, g, bs, bo, h, u) in enumerate(KIND_TABLE):
        who = " with {other}" if about == "other" else ""
        kinds.append({"id": kid, "about": about,
                      "rating": {"I": imp, "g": g, "blame_self": bs, "blame_other": bo, "h": h, "u": u},
                      "memory": [f"The {tag} {ORD[i]} event happened{who}.", f"A {tag} {ORD[i]} thing occurred{who}."]})
    return {
        "about": f"Synthetic test bank {tag}.", "partition": partition,
        "people": people, "places": places, "topics": topics, "kinds": kinds,
        "headings": {"believe": "Believes", "want": "Wants", "care": "Cares about", "stand": "Stands",
                     "feel": "Feels", "talk": "Talks", "mind": "Remembers"},
        "feel_phrases": {"happiness": "joyfulness", "sadness": "sorrow", "stress": "strain",
                         "irritation": "vexation", "guilt": "remorse", "shame": "disgrace", "pride": "swagger"},
        "band_words": {"none": "zero", "slight": "faint", "mild": "gentle", "moderate": "marked", "strong": "intense"},
        "aim": {"at": "at {name}", "nobody": "aimed at no one"},
        "feel_none": "Nothing stands out.", "mind_none": "Nothing comes to mind.",
        "fixed_prompt": {"system": "Speak as the person in the note.", "ask": "Say one thing to {listener}."},
    }
