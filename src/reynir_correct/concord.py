"""

    Greynir: Natural language processing for Icelandic

    Concord of determiners and nouns

    Copyright © 2026 Miðeind ehf.

    This software is licensed under the MIT License:

        Permission is hereby granted, free of charge, to any person
        obtaining a copy of this software and associated documentation
        files (the "Software"), to deal in the Software without restriction,
        including without limitation the rights to use, copy, modify, merge,
        publish, distribute, sublicense, and/or sell copies of the Software,
        and to permit persons to whom the Software is furnished to do so,
        subject to the following conditions:

        The above copyright notice and this permission notice shall be
        included in all copies or substantial portions of the Software.

        THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND,
        EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF
        MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.
        IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY
        CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT,
        TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE
        SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.


    A determiner that stands in front of a noun is in its gender, number
    and case: 'þessir menn', not 'þessu menn'. The grammar of the parser has
    no noun phrase where the two differ, so that a sentence with such a pair
    is often left without a parse. This module finds the pairs in a sentence
    and the forms of the determiner that go with the noun; the checker then
    parses the sentence with each of them, and a form that gives a parse
    is offered as a correction.

    Only a few determiners are looked at. Adjectives, numerals and the
    other pronouns stand on their own too often ('hann gaf mörgum bækur',
    'þetta eru mistök', 'flestir leikaranna'), and with them it is as often
    the noun that is wrong ('sólríkur pall').

"""

from typing import Any, Iterator, List, Sequence, Set, Tuple

import re

from reynir import TOK
from tokenizer import Tok

from .pattern import BIN

# The determiners that are checked against their noun
DETERMINERS = frozenset(("báðir", "enginn", "hinn", "nokkur", "þessi"))

# Words between a determiner and its noun: adjectives and other determiners
_MODIFIERS = frozenset(("lo", "fn", "gr"))
_GENDERS = {"kk": "KK", "kvk": "KVK", "hk": "HK"}
# The word classes of a word that may be something else than a noun
_NOT_NOUNS = frozenset(("so", "fs", "st", "ao", "pfn", "fn", "nhm", "uh", "to", "rt", "abfn"))
_CASE_NUMBER = re.compile(r"(NF|ÞF|ÞGF|EF)(ET|FT)")
# The most forms of a determiner that are tried for one noun
MAX_FORMS = 4

# (gender, case, number), as in the marks of BÍN
Reading = Tuple[str, str, str]


def _modifier_readings(entries: Sequence[Any]) -> Set[Reading]:
    """The genders, cases and numbers of the forms of adjectives and pronouns"""
    result: Set[Reading] = set()
    for e in entries:
        if e.ofl in _MODIFIERS or e.ofl in {"to", "rt"}:
            m = _CASE_NUMBER.search(e.mark)
            gender = next((p for p in e.mark.split("-") if p in {"KK", "KVK", "HK"}), "")
            if m and gender:
                result.add((gender, m.group(1), m.group(2)))
    return result


def _noun_readings(entries: Sequence[Any]) -> Set[Reading]:
    """The genders, cases and numbers of the forms of nouns"""
    result: Set[Reading] = set()
    for e in entries:
        if e.ofl in _GENDERS:
            m = _CASE_NUMBER.search(e.mark)
            if m:
                result.add((_GENDERS[e.ofl], m.group(1), m.group(2)))
    return result


def _is_word(token: Tok) -> bool:
    """A word as it was written: one that has been corrected may be a
    foreign word that was made into an Icelandic one ('hinner' > 'hinnar')"""
    if getattr(token, "error_code", ""):
        return False
    return token.kind == TOK.WORD and bool(token.txt) and token.txt.isalpha()


def determiner_forms(tokens: Sequence[Tok]) -> Iterator[Tuple[int, int, List[str]]]:
    """Yield (index of determiner, index of noun, forms) for each determiner
    that has no gender, number and case in common with the noun that follows
    it. The forms are those of the determiner that go with the noun, the
    ones nearest to the form in the text first."""
    for i, token in enumerate(tokens[:-1]):
        if not _is_word(token):
            continue
        first = i == 0 or all(t.kind == TOK.PUNCTUATION for t in tokens[:i])
        if token.txt[:1].isupper() and not first:
            continue
        word = token.txt.lower()
        _, entries = BIN.lookup(word)
        if not entries or any(e.ord not in DETERMINERS or e.ofl not in {"fn", "gr"} for e in entries):
            continue
        if any(e.mark in {"HK-NFET", "HK-ÞFET"} for e in entries):
            # 'þetta', 'ekkert', 'nokkuð', 'hitt': they stand on their own
            # more often than not ('þetta eru mistök')
            continue
        determiner = _modifier_readings(entries)
        # The noun, which may have adjectives in front of it
        j = i + 1
        between: List[Set[Reading]] = []
        noun: Set[Reading] = set()
        while j < len(tokens) and j - i <= 3 and _is_word(tokens[j]):
            if tokens[j].txt[:1].isupper():
                break
            _, entries_j = BIN.lookup(tokens[j].txt)
            if determiner & _modifier_readings(entries_j):
                # An adjective, an ordinal or another pronoun in the form
                # of the determiner: 'hinn áttunda', 'þessu tvennu'
                break
            if entries_j and not any(e.ofl in _NOT_NOUNS for e in entries_j):
                noun = _noun_readings(entries_j)
                if noun:
                    break
            if not entries_j or any(e.ofl not in _MODIFIERS for e in entries_j):
                break
            between.append(_modifier_readings(entries_j))
            j += 1
        if not noun or determiner & noun:
            continue
        if any(not (noun & b) for b in between):
            # An adjective between them does not go with the noun either
            continue
        if all(case == "EF" for _, case, _ in noun) and not any(case == "EF" for _, case, _ in determiner):
            # A noun in the genitive belongs to what follows it: 'þessar fræðimanna stöður'
            continue
        forms: List[Tuple[int, str]] = []
        for e in entries:
            m = _CASE_NUMBER.search(e.mark)
            gender = next((p for p in e.mark.split("-") if p in {"KK", "KVK", "HK"}), "")
            if not m or not gender:
                continue
            for n_gender, n_case, n_number in noun:
                mark = "-".join((n_gender, n_case + n_number))
                for v in BIN.lookup_variants(word, e.ofl, (n_gender, n_case + n_number), lemma=e.ord):
                    if v.mark == mark and v.ord == e.ord and v.bmynd != word:
                        nearness = 2 * (n_case == m.group(1)) + (n_number == m.group(2)) + (n_gender == gender)
                        forms.append((-nearness, v.bmynd))
        seen: List[str] = []
        for _, form in sorted(forms):
            if form not in seen:
                seen.append(form)
        if seen:
            yield i, j, seen[:MAX_FORMS]
