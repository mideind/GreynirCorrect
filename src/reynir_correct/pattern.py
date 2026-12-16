"""

    Greynir: Natural language processing for Icelandic

    Sentence tree pattern matching module

    Copyright © 2025 Miðeind ehf.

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


    This module contains the PatternMatcher class, which implements
    functionality to look for questionable grammatical patterns in parse
    trees. These are typically not grammatical errors per se, but rather
    incorrect usage, e.g., attaching a wrong/uncommon preposition
    to a verb. The canonical example is "Ég leitaði af kettinum"
    ("I searched off the cat") which should very likely have been
    "Ég leitaði að kettinum" ("I searched for the cat"). The first form
    is grammatically correct but the meaning is borderline nonsensical.

"""

from typing import (
    Any, Callable, Dict, FrozenSet, Iterable, List, Mapping, NamedTuple, Optional, Sequence, Set, Tuple, Union, cast
)  # fmt: skip

import json
import os
from functools import partial

from islenska import Bin
from reynir import NounPhrase, Sentence, correct_spaces
from reynir.bintokenizer import ALL_CASES
from reynir.matcher import ContextDict
from reynir.simpletree import SimpleTree
from reynir.verbframe import VerbErrors, VerbFrame
from tokenizer import Tok

from reynir_correct.errtokenizer import emulate_case

from .annotation import Annotation

# The types involved in pattern processing
AnnotationFunction = Callable[[SimpleTree], None]
PatternTuple = Tuple[Union[str, Set[str], FrozenSet[str]], str, AnnotationFunction, Optional[ContextDict]]

BIN = Bin()


class MissingWord(NamedTuple):
    """A phrase that is usually written with a word which the writer may
    have left out. The phrase is matched in the parse tree and gets a
    warning (P_MISSING_WORD/w) that suggests the phrase with the word added,
    unless the word is already there, at the place where it goes"""

    # A lemma that is in the sentence wherever the phrase is; the pattern is
    # tried in those sentences only
    trigger: str
    # The pattern of the phrase, without the word
    pattern: str
    # The word that may be missing
    word: str
    # The explanation that goes in the detail field of the annotation
    detail: str
    # A pattern for the part of the phrase that the word goes in front of
    # ("'eigin'" for 'á [sínum] eigin ...'). The word goes in front of the
    # phrase if this is left out
    before: str = ""


# To have the checker suggest a missing word in one more phrase, add it here
MISSING_WORDS: List[MissingWord] = [
    MissingWord(
        trigger="spýta",
        pattern="PP > { P > { \"á\" } NP > { 'eigin' \"spýtur\" } }",
        word="upp",
        detail="Orðasambandið er að jafnaði haft með atviksorðinu: 'upp á eigin spýtur'.",
    ),
]

# Variants not needed for lookup
SKIPVARS = frozenset(("op", "subj", "0", "1", "2"))

# The genders, which are the word categories of nouns in BÍN
GENDERS = frozenset(("kk", "kvk", "hk"))

# The genders and numbers as they are in the marks of BÍN
BIN_GENDERS = {"kk": "KK", "kvk": "KVK", "hk": "HK"}
BIN_NUMBERS = {"et": "ET", "ft": "FT"}

# The cases as they are in the marks of BÍN
BIN_CASE_MARKS = {"nf": "NF", "þf": "ÞF", "þgf": "ÞGF", "ef": "EF"}

# The verbs whose complement agrees with the subject
COPULAS = frozenset(("vera", "verða"))

# Nouns of the feminine gender that are used of men as well as women; an
# adjective may be in the gender of the person ('hetjan var borinn af velli')
FEMININE_NOUNS_OF_PERSONS = frozenset(
    ("fyrirmynd", "hetja", "kempa", "lögga", "manneskja", "persóna", "stjarna", "vera")
)

# Nouns of quantity: what is said of them is often in the number and gender
# of the noun that they measure ('fjöldi kvenna var neyddur/voru neyddar')
QUANTITY_NOUNS = frozenset(
    (
        "fjórðungur", "fjöldi", "hluti", "helmingur", "hópur", "hundrað", "meirihluti", "milljón",
        "minnihluti", "par", "prósent", "röð", "tugur", "þorri", "þriðjungur", "þúsund",
    )
)  # fmt: skip

# Adjectives that stand for a noun phrase more often than they describe one
# ('margir voru á vellinum')
QUANTIFYING_ADJECTIVES = frozenset(
    ("allur", "annar", "báðir", "einn", "fár", "hálfur", "margur", "nokkur", "samur", "sjálfur", "slíkur", "sumur", "ýmis")
)

# Prepositions and the infinitive marker after a participle in the neuter
# singular: the passive has no subject there ('er ráðgert að gefa út',
# 'varað er við úrkomu', 'unnið hefur verið að því')
AFTER_IMPERSONAL_PASSIVE = frozenset(("að", "eftir", "frá", "fyrir", "til", "um", "við"))

# Forms of the demonstrative pronoun 'sá' that are personal pronouns as well
PERSONAL_PRONOUN_FORMS = frozenset(("það", "því", "þess", "þau", "þeir", "þær", "þá", "þeim", "þeirra"))

# Terminal categories of words that stand between a pronoun and its noun
ADJECTIVE_LIKE = frozenset(("lo", "raðnr", "töl", "to", "tala"))

# Nouns of time, which are commonly definite after a demonstrative pronoun
# ('í þetta skiptið', 'þessa dagana', 'þann daginn', 'þetta árið')
TIME_NOUNS = frozenset(
    (
        "augnablik",
        "ár",
        "áratugur",
        "dagur",
        "dægur",
        "haust",
        "helgi",
        "kvöld",
        "leiktíð",
        "misseri",
        "morgunn",
        "mánuður",
        "mínúta",
        "nótt",
        "sinn",
        "skipti",
        "stund",
        "sumar",
        "tímabil",
        "vertíð",
        "vetur",
        "vika",
        "vor",
        "öld",
        "önn",
    )
)

# Nouns that 'um' is an adverb with, in the sense of 'approximately', besides
# the nouns of quantity and time: 'Þetta er um metri á breidd', 'Um hálftími
# var eftir', 'Þetta var um klukkan sjö'. A compound counts as its last part.
APPROXIMATED_NOUNS = (
    QUANTITY_NOUNS
    | TIME_NOUNS
    | frozenset(
        (
            "áttungur", "bolli", "desilítri", "faðmur", "fermetri", "fimmtungur", "hálftími", "hektari",
            "helft", "kílómetri", "klukka", "klukkustund", "klukkutími", "króna", "lítri", "metri",
            "milljarður", "millimetri", "míla", "poki", "sekúnda", "sentimetri", "sjöttungur",
            "skammtur", "sólarhringur", "stundarfjórðungur", "tylft", "þumlungur",
        )
    )
)  # fmt: skip

# Pronouns that begin an indirect question: 'Deilt er um hver réttur þeirra er'
INTERROGATIVE_PRONOUNS = frozenset(("hver", "hvor", "hvaða", "hvílíkur"))

# The explanation of an error where 'að' is missing after 'um'
MISSING_AÐ_AFTER_UM = "Á eftir forsetningunni 'um' þarf 'að' á undan sögn í nafnhætti eða aukasetningu."

# Verbs and other words that introduce reported speech. Within reported
# speech, the subjunctive is used in subclauses of every kind ('Hann segir að
# þeir sem komi fái kaffi', 'Hún telur að ef veðrið verði gott mæti margir')
REPORTING_WORDS = frozenset(
    (
        "álíta",
        "árétta",
        "benda",
        "efa",
        "efast",
        "fullyrða",
        "greina",
        "gruna",
        "halda",
        "herma",
        "hyggja",
        "gagnrýna",
        "ítreka",
        "kalla",
        "kvarta",
        "kveða",
        "lýsa",
        "meina",
        "nefna",
        "neita",
        "óttast",
        "saka",
        "samkvæmt",
        "segja",
        "skrifa",
        "spyrja",
        "staðhæfa",
        "svara",
        "sögn",
        "telja",
        "tilkynna",
        "tjá",
        "trúa",
        "útskýra",
        "viðurkenna",
        "vísa",
        "vilja",
        "vona",
        "þykja",
        "ætla",
    )
)

# Words after which a relative clause may have the subjunctive: a negated or
# indefinite antecedent ('Ég þekki engan sem geti þetta', 'Er einhver hér
# sem kunni frönsku?')
NEGATIVE_OR_INDEFINITE = frozenset(
    ("aldrei", "einhver", "eitthvað", "ekkert", "ekki", "enginn", "fár", "hver", "neinn", "nokkur", "varla")
)

# Verbs that take 'eftir að' and a clause in the subjunctive ('Hann beið
# eftir að hún hefði lokið verkinu'), which is not a temporal clause
VERBS_WITH_EFTIR = frozenset(("bíða", "falast", "ganga", "kalla", "leita", "óska", "sækja", "vonast"))

# Verbs so common that a form of theirs is seldom anything else, although
# it may be a form of a noun or another word as well ('hafi', 'verði', 'taki')
VERBS_BEFORE_OTHER_WORDS = frozenset(
    (
        "bera",
        "eiga",
        "fara",
        "fá",
        "ganga",
        "gera",
        "geta",
        "hafa",
        "halda",
        "koma",
        "láta",
        "mega",
        "ná",
        "standa",
        "taka",
        "vera",
        "verða",
        "vilja",
        "vita",
        "þurfa",
    )
)

# Nouns that are definite after the pronoun 'sá' in set phrases ('taka þann
# kostinn að...', 'hafa þann háttinn á', 'taka þann pólinn í hæðina')
DEFINITE_AFTER_SÁ = frozenset(("háttur", "kostur", "leið", "póll", "siður", "vegur"))


def is_stranded_um(tokens: Sequence[Tok], ix: int) -> bool:
    """Return True if 'um', the token with index ix, may belong to a word in
    front of it, so that what comes next is not governed by it: 'Maðurinn sem
    um ræðir', 'Líkt og Vísir hefur fjallað um hafa átökin...', 'Þar um má
    kenna ýmsu', 'Hann lét sér fátt um finnast'"""
    before = [t.txt.lower() for t in tokens[:ix]]
    if before and before[-1] in ("þar", "hér", "fátt", "lítið", "mikið"):
        return True
    return not {"sem", "líkt", "eins", "hvað", "hverju", "hvern", "hverja"}.isdisjoint(before)


class IcelandicPlaces:

    """Wraps a dictionary of Icelandic place names with their
    associated prepositions"""

    # This is not strictly accurate as the correct prepositions
    # are based on convention, not rational rules. :/
    _SUFFIX2PREP: Mapping[str, str] = {
        "vík": "í",
        # "fjörður": "á",  # Skip this since 'í *firði' is also common
        "eyri": "á",
        "vogur": "í",
        "brekka": "í",
        "staðir": "á",
        # "höfn": "á",  # Skip this since 'í *höfn' is also common
        "eyjar": "í",
        "ey": "í",
        "nes": "á",
        "borg": "í",
    }
    _SUFFIXES = tuple(_SUFFIX2PREP.keys())

    ICELOC_PREP: Optional[Dict[str, str]] = None
    ICELOC_PREP_JSONPATH = os.path.join(os.path.dirname(__file__), "resources", "iceloc_prep.json")

    @classmethod
    def _load_json(cls) -> None:
        """Load the place name dictionary from a JSON file into memory"""
        with open(cls.ICELOC_PREP_JSONPATH, encoding="utf-8") as f:
            cls.ICELOC_PREP = json.load(f)

    @classmethod
    def lookup_preposition(cls, place: str) -> Optional[str]:
        """Look up the correct preposition to use with a placename,
        or None if the placename is not known"""
        if cls.ICELOC_PREP is None:
            cls._load_json()
        assert cls.ICELOC_PREP is not None
        prep = cls.ICELOC_PREP.get(place)
        if prep is None and place.endswith(cls._SUFFIXES):
            # Not explicitly known: try to associate a preposition by suffix
            for suffix, prep in cls._SUFFIX2PREP.items():
                if place.endswith(suffix):
                    break
            else:
                # Should not get here
                assert False
                prep = None
        return prep

    @classmethod
    def includes(cls, place: str) -> bool:
        """Return True if the given place is found in the dictionary"""
        if cls.ICELOC_PREP is None:
            cls._load_json()
        assert cls.ICELOC_PREP is not None
        return place in cls.ICELOC_PREP


class PatternMatcher:

    """Class to match parse trees with patterns to find probable usage errors"""

    # The patterns to be matched are created when the
    # first class instance is initialized.

    # Each entry in the patterns list is a tuple of four values:

    # * Trigger lemma, which must be present in the sentence for the pattern
    #   to be applied. This is an optimization only, to save unnecessary matching.
    #   If the trigger is falsy (None, ""), it is not applied and the sentence will be
    #   checked regardless of its content.
    # * Match pattern expression, to be passed to match_pattern()
    # * Annotation function, called for each match
    # * Context dictionary to be passed to match_pattern()
    def __init__(self, ann: List[Annotation], sent: Sentence) -> None:
        # Annotation list
        self._ann = ann
        # The original sentence object
        self._sent = sent
        # Token list
        self._tokens = sent.tokens
        # Terminal node list
        self._terminal_nodes = sent.terminal_nodes

        self.PATTERNS: List[PatternTuple] = []

        self.ctx_af: ContextDict = cast(ContextDict, None)
        self.ctx_að: ContextDict = cast(ContextDict, None)
        self.ctx_noun_af: ContextDict = cast(ContextDict, None)
        self.ctx_noun_af_obj: ContextDict = cast(ContextDict, None)
        self.ctx_verb_01: ContextDict = cast(ContextDict, None)
        self.ctx_verb_02: ContextDict = cast(ContextDict, None)
        self.ctx_noun_að: ContextDict = cast(ContextDict, None)
        self.ctx_subjsing: ContextDict = cast(ContextDict, None)
        self.ctx_place_names: ContextDict = cast(ContextDict, None)
        self.ctx_uncertain_verbs: ContextDict = cast(ContextDict, None)
        self.ctx_confident_verbs: ContextDict = cast(ContextDict, None)
        self.ctx_dir_loc: ContextDict = cast(ContextDict, None)

        # First instance: create the class-wide pattern list
        self.create_patterns()

    def span_text(self, start: int, end: int, replace: Optional[Tuple[int, int, str]] = None) -> str:
        """Return the text of the tokens from start to end, optionally with
        the tokens from replace[0] to replace[1] replaced by replace[2].
        The suggestion of an annotation replaces all the tokens of its span,
        so a handler that corrects one word within a wider span uses this to
        keep the words around it."""
        words: List[str] = []
        for ix in range(start, end + 1):
            if replace is not None and replace[0] <= ix <= replace[1]:
                if ix == replace[0] and replace[2]:
                    words.append(replace[2])
                continue
            txt = self._tokens[ix].txt
            if txt:
                words.append(txt)
        return correct_spaces(" ".join(words))

    @staticmethod
    def pronoun_objects_after(clause: SimpleTree, verb: SimpleTree) -> List[SimpleTree]:
        """Return the pronouns that are objects of the verb, within the
        clause, and stand directly after it, in order. These are the objects
        that go in front of the negation and other adverbs of the clause
        when the verb is finite ('Ég skil þetta ekki', 'Ég gef honum það
        ekki', 'Þið standið ykkur ekki vel'), while a noun phrase stays
        behind them ('Ég skil ekki þetta mál'), as do indefinite pronouns
        ('Ég skil ekki neitt') and a pronoun with a relative clause ('Ég
        skil ekki þá sem tala svona')."""
        for vp in clause.all_matches("VP"):
            children = list(vp.children)
            # Find the verb phrase whose first child is the verb alone
            if not children or children[0].is_terminal or children[0].span != verb.span:
                continue
            result: List[SimpleTree] = []
            next_token = verb.span[1] + 1
            for obj in children[1:]:
                if obj.is_terminal or not obj.match_tag("NP") or obj.span[0] != next_token:
                    break
                words = list(obj.children)
                word = words[0]
                # Personal and reflexive pronouns, and the demonstratives
                # 'þessi' and 'sá' ('þetta', 'það', 'því')
                if not word.is_terminal or not (
                    word.tcat in ("pfn", "abfn") or (word.tcat == "fn" and word.lemma in ("þessi", "sá", "það"))
                ):
                    break
                # The pronoun is the whole object, or it stands for a clause
                # that follows, possibly after a particle of the verb ('Ég
                # held því ekki fram að hann komi')
                rest = words[1:]
                if any(w.is_terminal or not (w.match_tag("ADVP") or w.match_tag("CP-THT")) for w in rest):
                    break
                result.append(word)
                if rest:
                    break
                next_token += 1
            return result
        return []

    @staticmethod
    def get_wordform(word: str, lemma: str, cat: str, variants: Iterable[str]) -> str:
        """Get correct wordform from BinPackage,
        given a set of variants"""
        requested: Set[str] = set(variants)
        realvars: Set[str] = set(requested)
        if cat == "so":
            # Get rid of irrelevant variants for verbs
            realvars -= SKIPVARS
            if "lhþt" not in realvars:
                # No need for cases if this is not LHÞT
                realvars -= ALL_CASES
        wordforms = BIN.lookup_variants(word, cat, tuple(realvars), lemma=lemma)
        if cat == "so" and "op" not in requested:
            # The forms of impersonal use, which do not change by person and
            # number ('þeim fór fram'), are not what is asked for
            wordforms = [w for w in wordforms if not w.mark.startswith("OP-")] or wordforms
        if not wordforms:
            return ""
        # Can be many possible word forms; we want the first one in most cases
        return wordforms[0].bmynd

    def wrong_preposition_af(self, match: SimpleTree) -> None:
        """Handle a match of a suspect preposition pattern"""
        # Find the offending verb phrase
        vp = match.first_match("VP > { %verb }", self.ctx_af)
        if vp is None:
            vp = match.first_match("VP >> { %verb }", self.ctx_af)
        # Find the attached prepositional phrase
        pp = match.first_match('P > { "af" }')
        if vp is None or pp is None:
            return
        pp_af = pp.first_match('"af"')
        if pp_af is None:
            return
        # Calculate the start and end token indices, spanning both phrases
        start, end = pp_af.span
        text = "'{0} af' á sennilega að vera '{0} að'".format(vp.tidy_text)
        detail = "Sögnin '{0}' tekur yfirleitt með sér " "forsetninguna 'að', ekki 'af'.".format(vp.tidy_text)
        suggest = pp_af.substituted_text(pp_af, "að")
        if suggest == pp_af.tidy_text:
            # No need to annotate, no changes were made
            return
        self._ann.append(
            Annotation(
                start=start,
                end=end,
                code="P_WRONG_PREP_AF",
                text=text,
                detail=detail,
                original=pp_af.tidy_text,
                suggest=suggest,
            )
        )

    def wrong_preposition_að(self, match: SimpleTree) -> None:
        """Handle a match of a suspect preposition pattern"""
        # Find the offending verb phrase
        vp = match.first_match("VP > { %verb }", self.ctx_að)
        if vp is None:
            vp = match.first_match("VP >> { %verb }", self.ctx_að)
        # Find the attached prepositional phrase
        pp = match.first_match('P > { "að" }')
        # Calculate the start and end token indices, spanning both phrases
        if vp is None or pp is None:
            return
        pp_að = pp.first_match('"að"')
        if pp_að is None:
            return
        start, end = pp_að.span
        text = "'{0} að' á sennilega að vera '{0} af'".format(vp.tidy_text)
        detail = "Sögnin '{0}' tekur yfirleitt með sér " "forsetninguna 'af', ekki 'að'.".format(vp.tidy_text)
        suggest = pp_að.substituted_text(pp_að, "af")
        if suggest == pp_að.tidy_text:
            # No need to annotate, no changes were made
            return
        self._ann.append(
            Annotation(
                start=start,
                end=end,
                code="P_WRONG_PREP_AÐ",
                text=text,
                detail=detail,
                original=pp_að.tidy_text,
                suggest=suggest,
            )
        )

    def wrong_preposition_spyrja_af(self, match: SimpleTree) -> None:
        """Handle a match of a suspect preposition pattern"""
        # Find the offending verbal phrase
        vp = match.first_match("VP > { 'spyrja' }")
        if vp is None:
            return
        # Find the attached prepositional/adverbial phrase
        pp = match.first_match('P > { "af" }')
        if pp is None:
            pp = match.first_match('ADVP > { "af" }')
        if pp is None:
            return
        pp_af = pp.first_match('"af"')
        if pp_af is None:
            return
        # Calculate the start and end token indices, spanning both phrases
        start, end = pp_af.span
        text = "Í '{0}' á 'af' sennilega að vera 'að'".format(vp.tidy_text)
        detail = "Í samhenginu 'að spyrja að e-u' er notuð " "forsetningin 'að', ekki 'af'."
        suggest = pp_af.substituted_text(pp, "að")
        if suggest == pp_af.tidy_text or not suggest:
            # No need to annotate, no changes were made
            return
        self._ann.append(
            Annotation(
                start=start,
                end=end,
                code="P_WRONG_PREP_AF",
                text=text,
                detail=detail,
                original=pp_af.tidy_text,
                suggest=suggest,
            )
        )

    def wrong_preposition_vitni_af(self, match: SimpleTree) -> None:
        """Handle a match of a suspect preposition pattern"""
        # Find the offending nominal phrase
        np = match.first_match(". >> { 'vitni' }")
        # Find the attached prepositional phrase
        pp = match.first_match('P > { "af" }')
        if pp is None:
            pp = match.first_match('ADVP > { "af" }')
        if np is None or pp is None:
            return
        pp_af = pp.first_match('"að"')
        if pp_af is None:
            return
        # Calculate the start and end token indices, spanning both phrases
        start, end = pp_af.span
        text = "'verða vitni af' á sennilega að vera 'verða vitni að'"
        detail = "Í samhenginu 'verða vitni að e-u' er notuð " "forsetningin 'að', ekki 'af'."
        suggest = pp_af.substituted_text(pp_af, "að")
        if suggest == pp_af.tidy_text or not suggest:
            # No need to annotate, no changes were made
            return
        self._ann.append(
            Annotation(
                start=start,
                end=end,
                code="P_WRONG_PREP_AF",
                text=text,
                detail=detail,
                original=pp_af.tidy_text,
                suggest=suggest,
            )
        )

    def wrong_preposition_grin_af(self, match: SimpleTree) -> None:
        """Handle a match of a suspect preposition pattern"""
        # Find the offending verbal and nominal phrases
        vp = match.first_match("VP > { 'gera' }")
        np = match.first_match("NP >> { 'grín' }")
        # Find the attached prepositional phrase
        pp = match.first_match('P > { "af" }')
        if pp is None:
            pp = match.first_match('ADVP > { "af" }')
        if vp is None or np is None or pp is None:
            return
        pp_af = pp.first_match('"af"')
        if pp_af is None:
            return
        # Calculate the start and end token indices, spanning both phrases
        start, end = pp_af.span
        text = "'gera grín af' á sennilega að vera 'gera grín að'"
        detail = "Í samhenginu 'gera grín að e-u' er notuð " "forsetningin 'að', ekki 'af'."
        suggest = pp_af.substituted_text(pp_af, "að")
        if suggest == pp_af.tidy_text or not suggest:
            # No need to annotate, no changes were made
            return
        self._ann.append(
            Annotation(
                start=start,
                end=end,
                code="P_WRONG_PREP_AF",
                text=text,
                detail=detail,
                original=pp_af.tidy_text,
                suggest=suggest,
            )
        )

    def wrong_preposition_leida_af(self, match: SimpleTree) -> None:
        """Handle a match of a suspect preposition pattern"""
        # Find the offending verbal and nominal phrases
        vp = match.first_match("VP > { 'leiða' }")
        np = match.first_match("NP >> { ( 'líkur'|'rök'|'rak' ) }")
        # Find the attached prepositional phrase
        pp = match.first_match('P > { "af" }')
        if pp is None:
            pp = match.first_match('ADVP > { "af" }')
        if vp is None or np is None or pp is None:
            return
        pp_af = pp.first_match('"af"')
        if pp_af is None:
            return
        # Calculate the start and end token indices, spanning both phrases
        start, end = pp_af.span
        text = "'leiða {0} af' á sennilega að vera 'leiða {0} að'".format(np.tidy_text)
        detail = "Í samhenginu 'leiða {0} af e-u' er notuð " "forsetningin 'að', ekki 'af'.".format(np.tidy_text)
        suggest = pp_af.substituted_text(pp_af, "að")
        if suggest == pp_af.tidy_text or not suggest:
            # No need to annotate, no changes were made
            return
        self._ann.append(
            Annotation(
                start=start,
                end=end,
                code="P_WRONG_PREP_AF",
                text=text,
                detail=detail,
                original=pp_af.tidy_text,
                suggest=suggest,
            )
        )

    def wrong_preposition_marka_af(self, match: SimpleTree) -> None:
        """Handle a match of a suspect preposition pattern"""
        # Find the offending verbal and nominal phrases
        vp = match.first_match("VP > { 'marka' }")
        if vp is None:
            vp = match.first_match("NP > { 'markaður' }")
        np = match.first_match("NP >> { ( 'upphaf'|'upphafinn' ) }")
        if np is None:
            np = match.first_match("VP > { 'upphefja' }")
        # Find the attached prepositional phrase
        pp = match.first_match('P > { "af" }')
        if pp is None:
            pp = match.first_match('ADVP > { "af" }')
        if vp is None or np is None or pp is None:
            return
        pp_af = pp.first_match('"af"')
        if pp_af is None:
            return
        # Calculate the start and end token indices, spanning both phrases
        start, end = pp_af.span
        text = "'marka upphaf af' á sennilega að vera 'marka upphaf að'"
        detail = "Í samhenginu 'marka upphaf að e-u' er notuð " "forsetningin 'að', ekki 'af'."
        suggest = pp_af.substituted_text(pp_af, "að")
        if suggest == pp_af.tidy_text or not suggest:
            # No need to annotate, no changes were made
            return
        self._ann.append(
            Annotation(
                start=start,
                end=end,
                code="P_WRONG_PREP_AF",
                text=text,
                detail=detail,
                original=pp_af.tidy_text,
                suggest=suggest,
            )
        )

    def wrong_preposition_leggja_af(self, match: SimpleTree) -> None:
        """Handle a match of a suspect preposition pattern"""
        # Find the offending verbal phrase
        vp = match.first_match("VP > { 'leggja' }")
        if vp is None:
            vp = match.first_match("VP >> { 'leggja' }")
        # Find the attached prepositional phrase
        pp = match.first_match('P > { "af" }')
        if pp is None:
            pp = match.first_match('ADVP > { "af" }')
        # Find the offending nominal phrase
        np = match.first_match('NP >> { "velli" }')
        if vp is None or pp is None or np is None:
            return
        pp_af = pp.first_match('"af"')
        if pp_af is None:
            return
        # Calculate the start and end token indices, spanning both phrases
        start, end = pp_af.span
        text = "'leggja af velli' á sennilega að vera 'leggja að velli'"
        detail = "Í samhenginu 'leggja einhvern að velli' er notuð " "forsetningin 'að', ekki 'af'."
        suggest = pp_af.substituted_text(pp_af, "að")
        if suggest == pp_af.tidy_text or not suggest:
            # No need to annotate, no changes were made
            return
        self._ann.append(
            Annotation(
                start=start,
                end=end,
                code="P_WRONG_PREP_AF",
                text=text,
                detail=detail,
                original=pp_af.tidy_text,
                suggest=suggest,
            )
        )

    def wrong_preposition_utan_af(self, match: SimpleTree) -> None:
        """Handle a match of a suspect preposition pattern"""
        # Find the offending adverbial phrase
        advp = match.first_match("ADVP > { 'utan' }")
        if advp is None:
            advp = match.first_match("ADVP >> { 'utan' }")
        # Find the attached prepositional phrase
        pp = match.first_match('ADVP > { "af" }')
        if advp is None or pp is None:
            return
        pp_af = pp.first_match('"af"')
        if pp_af is None:
            return
        # Calculate the start and end token indices, spanning both phrases
        start, end = pp_af.span
        text = "'utan af' á sennilega að vera 'utan að'"
        detail = "Í samhenginu 'kunna eitthvað utan að' er notuð " "forsetningin 'að', ekki 'af'."
        suggest = pp_af.substituted_text(pp_af, "að")
        if suggest == pp_af.tidy_text or not suggest:
            # No need to annotate, no changes were made
            return
        self._ann.append(
            Annotation(
                start=start,
                end=end,
                code="P_WRONG_PREP_AF",
                text=text,
                detail=detail,
                original=pp_af.tidy_text,
                suggest=suggest,
            )
        )

    def wrong_preposition_uppvis_af(self, match: SimpleTree) -> None:
        """Handle a match of a suspect preposition pattern"""
        # Find the offending verbal phrase
        vp = match.first_match("VP >> { 'verða' }")
        # Find the attached nominal phrase
        np = match.first_match("NP >> { 'uppvís' }")
        # Find the attached prepositional phrase
        pp = match.first_match('PP > { "af" }')
        if pp is None:
            pp = match.first_match("ADVP > { 'af' }")
        if vp is None or np is None or pp is None:
            return
        pp_af = pp.first_match('"af"')
        if pp_af is None:
            return
        # Calculate the start and end token indices, spanning both phrases
        start, end = pp_af.span
        text = "'uppvís af' á sennilega að vera 'uppvís að'"
        detail = "Í samhenginu 'verða uppvís að einhverju' er notuð " "forsetningin 'að', ekki 'af'."
        suggest = pp_af.substituted_text(pp_af, "að")
        if suggest == pp_af.tidy_text or not suggest:
            # No need to annotate, no changes were made
            return
        self._ann.append(
            Annotation(
                start=start,
                end=end,
                code="P_WRONG_PREP_AF",
                text=text,
                detail=detail,
                original=pp_af.tidy_text,
                suggest=suggest,
            )
        )

    def wrong_preposition_verða_af(self, match: SimpleTree) -> None:
        """Handle a match of a suspect preposition pattern"""
        # Find the offending verbal phrase
        vp = match.first_match("VP > { 'verða' }")
        if vp is None:
            vp = match.first_match("VP >> { 'verða' }")
        # Find the attached prepositional phrase
        pp = match.first_match("P > 'af' ")
        if pp is None:
            pp = match.first_match("ADVP > 'af' ")
        # Find the attached nominal phrase
        np = match.first_match("NP > 'ósk' ")
        if np is None:
            np = match.first_match("NP >> 'ósk' ")
        if vp is None or pp is None or np is None:
            return
        pp_af = pp.first_match('"af"')
        if pp_af is None:
            return
        # Calculate the start and end token indices, spanning both phrases
        start, end = pp_af.span
        text = "'af ósk' á sennilega að vera 'að ósk'"
        detail = "Í samhenginu 'að verða að ósk' er notuð " "forsetningin 'að', ekki 'af'."
        suggest = pp_af.substituted_text(pp_af, "að")
        if suggest == pp_af.tidy_text or not suggest:
            # No need to annotate, no changes were made
            return
        self._ann.append(
            Annotation(
                start=start,
                end=end,
                code="P_WRONG_PREP_AF",
                text=text,
                detail=detail,
                original=pp_af.tidy_text,
                suggest=suggest,
            )
        )

    def suggestion_complex(self, match: SimpleTree, lemma: str, prep: str) -> str:
        """Find the preposition to correct for the suggestion"""
        p_ter = match.first_match(f"'{lemma}'")
        if p_ter is None:
            return ""
        # The instance of the preposition which comes right after the phrase terminal is substituted
        all_m = match.all_matches(f"@'{prep}'")
        subtree = None
        for m in all_m:
            if m.span[0] > p_ter.span[-1]:
                subtree = m
                break
        if subtree is None:
            return ""
        suggest = ""
        if prep == "að":
            suggest = match.substituted_text(subtree, "af")
        elif prep == "af":
            suggest = match.substituted_text(subtree, "að")
        assert suggest != ""  # All cases should be handled above
        return suggest

    def wrong_preposition_ahyggja_að(self, match: SimpleTree) -> None:
        """Handle a match of a suspect preposition pattern"""
        # Calculate the start and end token indices, spanning both phrases
        np = match.first_match("NP > { 'áhyggja' }")
        pp = match.first_match('PP > { "að" }')
        if np is None or pp is None:
            return
        pp_að = pp.first_match('"að"')
        if pp_að is None:
            return
        start, end = pp_að.span
        text = "'{0} að' á sennilega að vera '{0} af'".format(np.tidy_text)
        detail = "Í samhenginu 'hafa áhyggjur af e-u' er notuð " "forsetningin 'af', ekki 'að'."
        suggest = pp_að.substituted_text(pp_að, "af")
        if suggest == pp_að.tidy_text or not suggest:
            # No need to annotate, no changes were made
            return
        self._ann.append(
            Annotation(
                start=start,
                end=end,
                code="P_WRONG_PREP_AÐ",
                text=text,
                detail=detail,
                original=pp_að.tidy_text,
                suggest=suggest,
            )
        )

    def wrong_preposition_hluti_að(self, match: SimpleTree) -> None:
        """Handle a match of a suspect preposition pattern"""
        # Calculate the start and end token indices, spanning both phrases
        np = match.first_match("NP > { 'hluti' }")
        pp = match.first_match("PP > { 'að' }")
        if np is None or pp is None:
            return
        pp_að = pp.first_match('"að"')
        if pp_að is None:
            return
        start, end = pp_að.span
        text = "'hluti að' á sennilega að vera 'hluti af'"
        detail = "Í samhenginu 'hluti af e-u' er notuð forsetningin 'af', ekki 'að'."
        suggest = pp_að.substituted_text(pp_að, "af")
        if suggest == pp_að.tidy_text or not suggest:
            # No need to annotate, no changes were made
            return
        self._ann.append(
            Annotation(
                start=start,
                end=end,
                code="P_WRONG_PREP_AÐ",
                text=text,
                detail=detail,
                original=pp_að.tidy_text,
                suggest=suggest,
            )
        )

    def wrong_preposition_að_mörkum(self, match: SimpleTree) -> None:
        """Handle a match of a suspect preposition pattern"""
        # Find the offending prepositional phrase
        pp = match.first_match('PP > { "að" "mörkum" }')
        if pp is None:
            return
        pp_að = pp.first_match('"að"')
        if pp_að is None:
            return
        # Calculate the start and end token indices, spanning both phrases
        start, end = pp_að.span
        suggest = self.suggestion_complex(match, "leggja", "að")
        text = f"'{pp_að.tidy_text}' á sennilega að vera '{suggest}'"
        detail = "Í samhenginu 'leggja e-ð af mörkum' er notuð " "forsetningin 'af', ekki 'að'."
        if suggest == pp_að.tidy_text or not suggest:
            # No need to annotate, no changes were made
            return
        self._ann.append(
            Annotation(
                start=start,
                end=end,
                code="P_WRONG_PREP_AÐ",
                text=text,
                detail=detail,
                original=pp_að.tidy_text,
                suggest=suggest,
            )
        )

    def wrong_preposition_að_leiða(self, match: SimpleTree) -> None:
        """Handle a match of a suspect preposition pattern"""
        # Calculate the start and end token indices, spanning both phrases
        pp = match.first_match("P > { 'að' }")
        if pp is None:
            return
        pp_að = pp.first_match('"að"')
        if pp_að is None:
            return
        start, end = pp_að.span
        suggest = pp_að.substituted_text(pp_að, "af")
        whole = self.suggestion_complex(match, "láta", "að")
        text = f"'{match.tidy_text}' á sennilega að vera '{whole}'"
        detail = "Í samhenginu 'láta gott af sér leiða' er notuð " "forsetningin 'af', ekki 'að'."
        if suggest == pp_að.tidy_text or not suggest:
            # No need to annotate, no changes were made
            return
        self._ann.append(
            Annotation(
                start=start,
                end=end,
                code="P_WRONG_PREP_AÐ",
                text=text,
                detail=detail,
                original=pp_að.tidy_text,
                suggest=suggest,
            )
        )

    def wrong_preposition_heiður_að(self, match: SimpleTree) -> None:
        """Handle a match of a suspect preposition pattern"""
        # Find the offending nominal phrase
        np = match.first_match("NP > { 'heiður' }")
        # Find the attached prepositional phrase
        pp = match.first_match("P > { 'að' }")
        if np is None or pp is None:
            return
        pp_að = pp.first_match('"að"')
        if pp_að is None:
            return
        # Calculate the start and end token indices, spanning both phrases
        start, end = pp_að.span
        whole = self.suggestion_complex(match, "heiður", "að")
        suggest = pp_að.substituted_text(pp_að, "af")
        text = f"'{match.tidy_text}' á sennilega að vera '{whole}'"
        detail = "Í samhenginu 'fá/hljóta heiðurinn af' er notuð " "forsetningin 'af', ekki 'að'."
        if suggest == pp_að.tidy_text or not suggest:
            # No need to annotate, no changes were made
            return
        self._ann.append(
            Annotation(
                start=start,
                end=end,
                code="P_WRONG_PREP_AÐ",
                text=text,
                detail=detail,
                original=pp_að.tidy_text,
                suggest=suggest,
            )
        )

    def wrong_preposition_eiga_að(self, match: SimpleTree) -> None:
        """Handle a match of a suspect preposition pattern"""
        # Find the offending verb phrase
        vp = match.first_match("VP > { 'eiga' }")
        if vp is None:
            vp = match.first_match("VP >> { 'eiga' }")
        # Find the nominal object
        np = match.first_match("( NP|ADVP )")
        if np is None:
            return
        legal_lemmas = frozenset(("aðild", "frumkvæði", "hlut", "upptak"))
        if any(lemma in legal_lemmas for lemma in np.lemmas):
            # 'Eiga aðild/frumkvæði/hlut/upptök að e-u' is legal; do not complain
            return
        # Find the attached prepositional phrase
        pp = match.first_match('P > { "að" }')
        if pp is None:
            pp = match.first_match('PP > { "að" }')
        if vp is None or pp is None:
            return
        pp_að = pp.first_match('"að"')
        if pp_að is None:
            return
        # Calculate the start and end token indices, spanning both phrases
        start, end = pp_að.span
        suggest = pp_að.substituted_text(pp_að, "af")
        whole = self.suggestion_complex(match, "eiga", "að")
        text = f"'{match.tidy_text}' á sennilega að vera '{whole}'"
        detail = f"Orðasambandið '{match.tidy_text}' tekur yfirleitt með sér " f"forsetninguna 'af', ekki 'að'."
        if suggest == pp_að.tidy_text or not suggest:
            # No need to annotate, no changes were made
            return
        self._ann.append(
            Annotation(
                start=start,
                end=end,
                code="P_WRONG_PREP_AÐ",
                text=text,
                detail=detail,
                original=pp_að.tidy_text,
                suggest=suggest,
            )
        )

    def wrong_preposition_vera_til_að(self, match: SimpleTree) -> None:
        """Handle a match of a suspect preposition pattern"""
        pp = match.first_match('P > { "að" }')
        if pp is None:
            pp = match.first_match('PP > { "að" }')
        if pp is None:
            return
        pp_að = pp.first_match('"að"')
        if pp_að is None:
            return
        start, end = pp_að.span
        text = "'til að' á sennilega að vera 'til af'"
        detail = "Orðasambandið 'vera mikið/lítið til af e-u' innifelur " "yfirleitt forsetninguna 'af', ekki 'að'."
        suggest = pp_að.substituted_text(pp_að, "af")
        if suggest == pp_að.tidy_text or not suggest:
            # No need to annotate, no changes were made
            return
        self._ann.append(
            Annotation(
                start=start,
                end=end,
                code="P_WRONG_PREP_AÐ",
                text=text,
                detail=detail,
                original=pp_að.tidy_text,
                suggest=suggest,
            )
        )

    def wrong_preposition_gagn_að(self, match: SimpleTree) -> None:
        """Handle a match of a suspect preposition pattern"""
        pp = match.first_match('P > { "að" }')
        if pp is None:
            pp = match.first_match('PP > { "að" }')
        if pp is None:
            return
        pp_að = pp.first_match('"að"')
        if pp_að is None:
            return
        start, end = pp_að.span
        text = "'gagn að' á sennilega að vera 'gagn af'"
        detail = "Orðasambandið 'að hafa gagn af e-u' tekur yfirleitt með sér " "forsetninguna 'af', ekki 'að'."
        suggest = pp_að.substituted_text(pp_að, "af")
        if suggest == pp_að.tidy_text or not suggest:
            # No need to annotate, no changes were made
            return
        self._ann.append(
            Annotation(
                start=start,
                end=end,
                code="P_WRONG_PREP_AÐ",
                text=text,
                detail=detail,
                original=pp_að.tidy_text,
                suggest=suggest,
            )
        )

    def wrong_preposition_frettir_að(self, match: SimpleTree) -> None:
        """Handle a match of a suspect preposition pattern"""
        # Find the offending preposition
        pp = match.first_match('P > { "að" }')
        if pp is None:
            pp = match.first_match('PP > { "að" }')
        if pp is None:
            return
        pp_að = pp.first_match('"að"')
        if pp_að is None:
            return
        start, end = pp_að.span
        # Calculate the start and end token indices, spanning both phrases
        text = "'að' á sennilega að vera 'af'"
        detail = "Orðasambandið 'fréttir berast af e-u' tekur yfirleitt með sér " "forsetninguna 'af', ekki 'að'."
        suggest = pp_að.substituted_text(pp_að, "af")
        if suggest == pp_að.tidy_text or not suggest:
            # No need to annotate, no changes were made
            return
        self._ann.append(
            Annotation(
                start=start,
                end=end,
                code="P_WRONG_PREP_AÐ",
                text=text,
                detail=detail,
                original=pp_að.tidy_text,
                suggest=suggest,
            )
        )

    def wrong_preposition_stafa_að(self, match: SimpleTree) -> None:
        """Handle a match of a suspect preposition pattern"""
        # Find the offending verbal phrase
        vp = match.first_match("VP > { 'stafa' }")
        if vp is None:
            return
        pp = vp.first_match('P > { "að" }')
        if pp is None:
            pp = vp.first_match('PP > { "að" }')
        if pp is None:
            return
        pp_að = pp.first_match('"að"')
        if pp_að is None:
            return
        start, end = pp_að.span
        suggest = pp_að.substituted_text(pp_að, "af")
        whole = self.suggestion_complex(match, "stafa", "að")
        if " að " in vp.tidy_text:
            text = "'{0}' á sennilega að vera '{1}'".format(match.tidy_text, whole)
        else:
            text = "'{0} að' á sennilega að vera '{0} af'".format(vp.tidy_text)
        detail = "Orðasambandið 'að stafa af e-u' tekur yfirleitt með sér " "forsetninguna 'af', ekki 'að'."
        if suggest == pp_að.tidy_text:
            # No need to annotate, no changes were made
            return
        self._ann.append(
            Annotation(
                start=start,
                end=end,
                code="P_WRONG_PREP_AÐ",
                text=text,
                detail=detail,
                original=pp_að.tidy_text,
                suggest=suggest,
            )
        )

    def wrong_preposition_ólétt_af(self, match: SimpleTree) -> None:
        """Handle a match of a suspect preposition pattern"""
        # Find the offending nominal phrase
        np = match.first_match("NP > { 'óléttur' }")
        # Find the attached prepositional phrase
        pp = match.first_match("P > { 'af' }")
        if np is None or pp is None:
            return
        pp_af = pp.first_match('"af"')
        if pp_af is None:
            return
        # Calculate the start and end token indices, spanning both phrases
        start, end = pp_af.span
        text = "'{0} af' á sennilega að vera '{0} að'".format(np.tidy_text)
        detail = "Orðasambandið 'að vera ólétt/ur að e-u' tekur yfirleitt með sér " "forsetninguna 'að', ekki 'af'."
        suggest = pp_af.substituted_text(pp_af, "að")
        if suggest == pp_af.tidy_text or not suggest:
            # No need to annotate, no changes were made
            return
        self._ann.append(
            Annotation(
                start=start,
                end=end,
                code="P_WRONG_PREP_AF",
                text=text,
                detail=detail,
                original=pp_af.tidy_text,
                suggest=suggest,
            )
        )

    def wrong_preposition_heyra_að(self, match: SimpleTree) -> None:
        """Handle a match of a suspect preposition pattern"""
        # Find the offending verbal phrase
        vp = match.first_match("VP > { 'heyra' }")
        # Find the attached prepositional phrase
        pp = match.first_match("P > { 'að' }")
        if vp is None or pp is None:
            return
        pp_að = pp.first_match('"að"')
        if pp_að is None:
            return
        # Calculate the start and end token indices, spanning both phrases
        start, end = pp_að.span
        suggest = pp_að.substituted_text(pp_að, "af")
        whole = self.suggestion_complex(match, "heyra", "að")
        text = "'{0}' á sennilega að vera '{1}'".format(match.tidy_text, whole)
        detail = "Orðasambandið 'að heyra af e-u' tekur yfirleitt með sér " "forsetninguna 'af', ekki 'að'."
        if suggest == pp_að.tidy_text or not suggest:
            # No need to annotate, no changes were made
            return
        self._ann.append(
            Annotation(
                start=start,
                end=end,
                code="P_WRONG_PREP_AÐ",
                text=text,
                detail=detail,
                original=pp_að.tidy_text,
                suggest=suggest,
            )
        )

    def wrong_preposition_hafa_gaman_að(self, match: SimpleTree) -> None:
        """Handle a match of a suspect preposition pattern"""
        # Find the offending nominal phrase
        np = match.first_match("NP > { 'gaman' }")
        # Find the attached prepositional phrase
        pp = match.first_match("P > { 'að' }")
        if np is None or pp is None:
            return
        pp_að = pp.first_match('"að"')
        if pp_að is None:
            return
        # Calculate the start and end token indices, spanning both phrases
        start, end = pp_að.span
        text = "'gaman að' á sennilega að vera 'gaman af'"
        detail = "Orðasambandið 'að hafa gaman af e-u' tekur yfirleitt með sér " "forsetninguna 'af', ekki 'að'."
        suggest = pp_að.substituted_text(pp_að, "af")
        if suggest == pp_að.tidy_text or not suggest:
            # No need to annotate, no changes were made
            return
        self._ann.append(
            Annotation(
                start=start,
                end=end,
                code="P_WRONG_PREP_AÐ",
                text=text,
                detail=detail,
                original=pp_að.tidy_text,
                suggest=suggest,
            )
        )

    def wrong_preposition_heillaður_að(self, match: SimpleTree) -> None:
        """Handle a match of a suspect preposition pattern"""
        # Calculate the start and end token indices, spanning both phrases
        pp = match.first_match("P > { 'að' }")
        if pp is None:
            return
        pp_að = pp.first_match('"að"')
        if pp_að is None:
            return
        start, end = pp_að.span
        text = "'heillaður að' á sennilega að vera 'heillaður af'"
        detail = "Í samhenginu 'heillaður af e-u' er notuð " "forsetningin 'af', ekki 'að'."
        suggest = pp_að.substituted_text(pp_að, "af")
        if suggest == pp_að.tidy_text or not suggest:
            # No need to annotate, no changes were made
            return
        self._ann.append(
            Annotation(
                start=start,
                end=end,
                code="P_WRONG_PREP_AÐ",
                text=text,
                detail=detail,
                original=pp_að.tidy_text,
                suggest=suggest,
            )
        )

    def wrong_preposition_valinn_að(self, match: SimpleTree) -> None:
        """Handle a match of a suspect preposition pattern"""
        # Find the offending nominal phrase
        vp = match.first_match("VP > { 'velja' }")
        if vp is None:
            vp = match.first_match("NP > { 'valinn' }")
        pp = match.first_match('P > { "að" }')
        if vp is None or pp is None:
            return
        pp_að = pp.first_match('"að"')
        if pp_að is None:
            return
        start, end = pp_að.span
        if " að " in vp.tidy_text:
            text = "'{0}' á sennilega að vera '{1}'".format(vp.tidy_text, vp.tidy_text.replace(" að ", " af "))
        else:
            text = "'{0} að' á sennilega að vera '{0} af'".format(vp.tidy_text)
        detail = "Orðasambandið 'að vera valin/n af e-m' tekur yfirleitt með sér " "forsetninguna 'af', ekki 'að'."
        suggest = pp_að.substituted_text(pp_að, "af")
        if suggest == pp_að.tidy_text or not suggest:
            # No need to annotate, no changes were made
            return
        self._ann.append(
            Annotation(
                start=start,
                end=end,
                code="P_WRONG_PREP_AÐ",
                text=text,
                detail=detail,
                original=pp_að.tidy_text,
                suggest=suggest,
            )
        )

    def wrong_að_use(self, match: SimpleTree, context: ContextDict) -> None:
        """Handle a match of a suspect preposition pattern"""
        # Find the offending noun
        np = match.first_match(" %noun ", context)
        # Find the attached prepositional phrase
        pp = match.first_match("P > { 'að' }")
        if np is None or pp is None:
            return
        pp_að = pp.first_match('"að"')
        if pp_að is None:
            return
        # Calculate the start and end token indices, spanning both phrases
        start, end = pp_að.span
        suggest = match.substituted_text(pp_að, "af")
        text = "Hér á líklega að vera forsetningin 'af' í stað 'að'."
        detail = f"Í samhenginu '{match.tidy_text}' er rétt að nota " f"forsetninguna 'af' í stað 'að'."
        if suggest == match.tidy_text:
            # No need to annotate, no changes were made
            return
        self._ann.append(
            Annotation(
                start=start,
                end=end,
                code="P_WRONG_PREP_AÐ",
                text=text,
                detail=detail,
                original=pp_að.tidy_text,
                suggest=suggest,
            )
        )

    def check_pp_with_place(self, match: SimpleTree) -> None:
        """Check whether the correct preposition is being used with a place name"""
        place = match.NP.lemma
        if not IcelandicPlaces.includes(place):
            # Not a known place name as a whole ('Vík í Mýrdal' is one):
            # go by what the preposition governs, that is the words of the
            # noun phrase itself from its first name on ('gömlu Akureyri'),
            # without the phrases that hang on it. Otherwise 'á lista
            # Viðreisnar í Reykjavík' and 'á vegum Reykjavíkurborgar' are
            # taken for the places at their end.
            words: List[str] = []
            for child in match.NP.children:
                if not child.is_terminal:
                    if words:
                        # What follows the name hangs on it
                        break
                    # A phrase before any name: the name that the pattern
                    # saw is inside it ('lista Viðreisnar'), or is a part
                    # of a longer name ('Center Hotel Skjaldbreið')
                    return
                if words or child.lemma[:1].isupper():
                    words.append(child.lemma)
            if not words:
                # The head of the noun phrase is not a name
                return
            place = " ".join(words)
        correct_preposition = IcelandicPlaces.lookup_preposition(place)
        if correct_preposition is None:
            # This is not a known or likely place name
            return
        preposition = match.P.lemma
        if correct_preposition == preposition:
            # Correct: return
            return
        start, end = match.span
        suggest = match.substituted_text(match.P, correct_preposition)
        text = "Rétt er að rita '{0}'".format(suggest)
        detail = (
            "Ýmist eru notaðar forsetningarnar 'í' eða 'á' með nöfnum "
            "staða, bæja og borga. Í tilviki {0:ef} er notuð forsetningin '{1}'.".format(
                NounPhrase(place), correct_preposition
            )
        )
        if suggest == match.tidy_text:
            # No need to annotate, no changes were made
            return
        self._ann.append(
            Annotation(
                start=start,
                end=end,
                code="P_WRONG_PLACE_PP",
                text=text,
                detail=detail,
                original=match.tidy_text,
                suggest=suggest,
            )
        )

    def wrong_noun_with_verb(self, match: SimpleTree) -> None:
        """Wrong noun used with a verb, for instance
        'bjóða e-m birginn' instead of 'byrginn'"""
        # TODO: This code is provisional, intended as a placeholder for similar cases
        start, end = match.span
        text = "Mælt er með að rita 'bjóða e-m byrginn' í stað 'birginn'."
        detail = text
        tidy_text = match.tidy_text
        suggest = tidy_text.replace("birginn", "byrginn", 1)
        if suggest == match.tidy_text:
            # No need to annotate, no changes were made
            return
        self._ann.append(
            Annotation(
                start=start,
                end=end,
                code="P_WRONG_NOUN_WITH_VERB",
                text=text,
                detail=detail,
                original="birginn",
                suggest=suggest,
            )
        )

    def wrong_verb_use(
        self,
        match: SimpleTree,
        correct_verb: str,
        context: ContextDict,
    ) -> None:
        """Annotate wrong verbs being used with nouns,
        for instance 'byði hnekki' where the verb should
        be 'bíða' -> 'biði hnekki' instead of 'bjóða'"""
        vp = match.first_match("VP > { %verb }", context)
        if vp is None:
            return
        verb = next(ch for ch in vp.children if ch.tcat == "so").own_lemma_mm
        np = match.first_match("NP >> { %noun }", context)
        if np is None:
            return
        start, end = min(vp.span[0], np.span[0]), max(vp.span[1], np.span[1])
        # noun = next(ch for ch in np.leaves if ch.tcat == "no").own_lemma
        text = "Hér á líklega að vera sögnin '{0}' í stað '{1}'.".format(correct_verb, verb)
        detail = "Í samhenginu '{0}' er rétt að nota sögnina '{1}' í stað '{2}'.".format(
            match.tidy_text, correct_verb, verb
        )
        suggest = ""
        # TODO get better suggest value
        self._ann.append(
            Annotation(
                start=start,
                end=end,
                code="P_WRONG_VERB_USE",
                text=text,
                detail=detail,
                original=verb,
                suggest=suggest,
            )
        )

    def wrong_af_use(self, match: SimpleTree, context: ContextDict) -> None:
        """Handle a match of a suspect preposition pattern"""
        # Find the offending nominal phrase
        np = match.first_match(" %noun ", context)
        # Find the attached prepositional phrase
        pp = match.first_match("P > { 'af' }")
        if np is None or pp is None:
            return
        pp_af = pp.first_match('"af"')
        if pp_af is None:
            return
        # Calculate the start and end token indices, spanning both phrases
        start, end = pp_af.span
        text = "Hér á líklega að vera forsetningin 'að' í stað 'af'."
        detail = "Í samhenginu '{0}' er rétt að nota forsetninguna 'að' í stað 'af'.".format(match.tidy_text)
        suggest = pp_af.substituted_text(pp_af, "að")
        if suggest == pp_af.tidy_text:
            # No need to annotate, no changes were made
            return
        self._ann.append(
            Annotation(
                start=start,
                end=end,
                code="P_WRONG_PREP_AF",
                text=text,
                detail=detail,
                original=pp_af.tidy_text,
                suggest=suggest,
            )
        )

    # Verbs of state, perception and feeling. They do not describe something
    # that is going on, so that 'vera að' does not go well with them: 'Ég
    # skil þetta ekki' is preferred to 'Ég er ekki að skilja þetta'.
    VERBS_WITHOUT_VERA_AÐ = frozenset(
        (
            "búast",
            "dýrka",
            "eiga",
            "elska",
            "fíla",
            "hata",
            "heyra",
            "kunna",
            "langa",
            "meina",
            "muna",
            "nenna",
            "óttast",
            "sakna",
            "sjá",
            "skilja",
            "skulda",
            "skynja",
            "treysta",
            "trúa",
            "upplifa",
            "virða",
            "vita",
            "vilja",
            "vona",
            "þekkja",
            "þola",
            "þurfa",
            "þykja",
        )
    )
    # 'Liðið er að spila vel', 'Hann er að standa sig illa'
    ADVERBS_OF_SUCCESS = frozenset(("vel", "illa", "betur", "verr", "best", "verst", "ágætlega", "frábærlega"))
    REFLEXIVE_PRONOUNS = frozenset(("sig", "mig", "þig", "okkur", "ykkur"))

    def vera_að(self, match: SimpleTree) -> None:
        """'vera að' in front of a verb of state ('Ég er ekki að skilja þetta'),
        or of a verb with an adverb of manner that tells how well things
        go ('Liðið er að spila vel'), where the simple verb is preferred.
        'Vera að' with a verb of activity is what the language has for
        something that is going on ('Við erum að opna gámana') and is left alone."""
        vp = match.first_match("VP > [VP > { @'vera' } (ADVP|NP-SUBJ)? IP-INF > {TO > nhm}]")
        if vp is None:
            return
        ipinf = next((child for child in vp.children if child.tag == "IP-INF"), None)
        if ipinf is None:
            return
        inf_start, _ = ipinf.span
        # The form of 'vera' that the infinitive goes with: the last one in front of it
        so: Optional[SimpleTree] = None
        for node in vp.descendants:
            if node.is_terminal and node.tcat == "so" and node.lemma == "vera":
                if node.index is not None and node.index < inf_start:
                    so = node
        if so is None or {"fh", "vh"}.isdisjoint(so.all_variants):
            return
        subj = match.first_match("NP-SUBJ")
        if subj is None:
            return
        works = False
        # Only if the subject is a 1st or 2nd person pronoun or a person name
        allowed: FrozenSet[str] = frozenset(["PERSON"])
        for x in subj.children:
            if x.is_terminal and x.kind != "PUNCTUATION":
                if x.kind in allowed:
                    works = True
                if x.cat and x.cat == "pfn":
                    # In the nominative: not 'okkar' in 'Okkar hlutverk er að skilja þarfirnar'
                    if {"p1", "p2"} & frozenset(x.all_variants) and "nf" in x.all_variants:
                        works = True
        if not works:
            return
        start, _ = so.span
        realso = ipinf.first_match("so_nh")
        if realso is None:
            return
        _, end = realso.span
        if end <= start:
            return
        if "þt" in so.all_variants:
            # The past tense behaves differently, much less likely to be an error
            return
        if realso.lemma not in self.VERBS_WITHOUT_VERA_AÐ and not ("mm" in realso.all_variants and realso.lemma == "finna"):
            # A verb of activity: only with an adverb that tells how well it goes
            following = [t.txt.lower() for t in self._tokens[end + 1 : end + 3]]
            if following[:1] and following[0] in self.REFLEXIVE_PRONOUNS:
                following = following[1:]
            if not following or following[0] not in self.ADVERBS_OF_SUCCESS:
                return
        suggest = PatternMatcher.get_wordform(realso.text.lower(), realso.lemma, realso.cat, so.all_variants)
        if not suggest:
            return
        text = (
            f"Mælt er með að sleppa '{so.tidy_text} að' og beygja frekar sögnina "
            f"'{realso.lemma}' svo hún verði '{suggest}'."
        )
        detail = (
            "Skýrara er að nota beina ræðu ('Ég skil þetta ekki') fremur en "
            "svokallað dvalarhorf ('Ég er ekki að skilja þetta')."
        )
        if suggest == "vera að":
            # No need to annotate, no changes were made
            return
        # The suggestion replaces the whole span, so it has all the words of
        # the span other than 'vera' and the infinitive marker, in the order
        # that they have with a finite verb:
        # 1) The verb, in the form that 'vera' had
        # 2) The subject, if it stands after 'vera' ('Er ég að skilja' -> 'Skil ég')
        # 3) Pronoun objects that directly follow the verb. They go in front
        #    of an adverb ('er ekki að skilja þetta' -> 'skil þetta ekki',
        #    not 'skil ekki þetta'), and the span is extended to take them in.
        # 4) What else stood between 'vera' and the verb: the negation and
        #    other adverbs ('er alls ekki að skilja' -> 'skil alls ekki')
        subj_start, subj_end = subj.span
        subject: List[str] = []
        adverbs: List[str] = []
        for ix in range(start + 1, end):
            txt = self._tokens[ix].txt
            if not txt or txt.lower() == "að":
                continue
            if subj_start <= ix <= subj_end:
                subject.append(txt)
            else:
                adverbs.append(txt)
        pronouns: List[str] = []
        if adverbs:
            for obj in self.pronoun_objects_after(ipinf, realso):
                pronouns.append(obj.tidy_text)
                end = obj.span[1]
        if so.tidy_text[:1].isupper():
            suggest = suggest.capitalize()
        suggest = correct_spaces(" ".join([suggest] + subject + pronouns + adverbs))
        self._ann.append(
            Annotation(
                start=start,
                end=end,
                code="P_VeraAð",
                text=text,
                detail=detail,
                original=self.span_text(start, end),
                suggest=suggest,
            )
        )

    # Verbs that take 'út', 'inn', 'upp' or 'niður' as their own directional
    # adverb or particle: verbs of motion ('fara út', 'koma inn'), of caused
    # motion ('senda út', 'bera inn') and particle verbs ('gefa út', 'segja
    # upp', 'leggja niður'). With these the short form of the adverb is right,
    # and a dative phrase after it is not where the adverb points but when,
    # how or where the event takes place ('fóru út í frímínútum', 'braust út
    # í borginni', 'var gefin út á Norður-Írlandi', 'fór niður í teignum').
    # The rule is for verbs of state and activity, where the place takes the
    # long form ('voru úti í frímínútum', 'léku sér úti á túni').
    _MOTION_VERBS = frozenset(
        (
            "aka", "bera", "beina", "detta", "draga", "dæla", "falla", "fara",
            "ferðast", "fleygja", "fljúga", "flykkjast", "flytja", "flýja",
            "fylgja", "færa", "ganga", "hella", "henda", "hjóla", "hlaupa",
            "hleypa", "hníga", "hoppa", "hrapa", "hrinda", "hrynja", "hörfa",
            "kasta", "keyra", "kíkja", "klifra", "koma", "labba", "lauma",
            "leiða", "líta", "reka", "renna", "ríða", "rjúka", "róa", "rúlla",
            "rölta", "senda", "sigla", "skjóta", "skreppa", "skríða", "skunda",
            "sleppa", "smeygja", "smygla", "sparka", "stíga", "streyma",
            "strunsa", "stökkva", "sturta", "synda", "troða", "velta", "víkja",
            "vísa", "ýta", "þjóta", "æða",
        )
    )
    DIR_VERBS: Mapping[str, FrozenSet[str]] = {
        "út": _MOTION_VERBS
        | frozenset(
            (
                "bjóða", "blæða", "breiða", "brjóta", "deyja", "dreifa", "gefa",
                "kalla", "leigja", "lofta", "slá", "snúa",
            )
        ),
        "inn": _MOTION_VERBS | frozenset(("bjóða", "brjóta", "gefa", "hringja", "skrá", "slá", "stíla")),
        "upp": _MOTION_VERBS
        | frozenset(
            (
                "ala", "bjóða", "byggja", "dúkka", "gefa", "kveða", "rifja", "segja",
                "setja", "slá", "spretta", "taka",
            )
        ),
        "niður": _MOTION_VERBS
        | frozenset(
            (
                "brjóta", "brotna", "bæla", "fella", "grafa", "hlaða", "höggva",
                "kveða", "leggja", "lækka", "raða", "setja", "sjóða", "skera",
                "skipta", "taka", "þagga",
            )
        ),
    }

    @staticmethod
    def _participle_lemmas(leaf: SimpleTree) -> Set[str]:
        """Return the lemmas of the verbs that the terminal is a past
        participle of, also where the parser has taken it for an adjective
        ('Þyrlan var kölluð út', 'Bækurnar voru dreifðar'); an empty set
        if it is not a past participle"""
        if leaf.tcat == "so":
            return {leaf.lemma} if "lhþt" in leaf.all_variants else set()
        if leaf.tcat != "lo":
            return set()
        _, meanings = BIN.lookup(leaf.text.lower())
        lemmas = {m.ord for m in meanings if m.ofl == "so" and m.mark.startswith("LHÞT")}
        if leaf.lemma.endswith("aður"):
            # BÍN lists some participles of weak verbs only as
            # adjectives ('lækkaður' but not 'lækka' LHÞT)
            lemmas.add(leaf.lemma[:-4] + "a")
        return lemmas

    def adverb_of_verb(self, adv: SimpleTree) -> bool:
        """Return True if the adverb 'út', 'inn', 'upp' or 'niður' is the
        directional adverb or particle of a verb in DIR_VERBS. That is the
        verb before it in the same phrase, with nothing but objects,
        predicates and other adverbs in between: 'Hún fór síðan út',
        'Hann gaf bókina út', 'Þyrlan var kölluð út'. A prepositional
        phrase in between means that the adverb is not the verb's own:
        'Hann hafi komist í snertingu við efni inn á heimilinu'."""
        verbs = self.DIR_VERBS.get(adv.tidy_text.lower())
        if verbs is None:
            return False
        advp = adv.parent if adv.is_terminal else adv
        parent = advp.parent if advp is not None else None
        if advp is None or parent is None:
            return False
        if (parent.tag or "").startswith("PP") and parent.span[0] == advp.span[0]:
            # The adverb heads a prepositional phrase ('komin niður í bæ'):
            # look for the verb before the phrase
            advp, parent = parent, parent.parent
            if parent is None:
                return False
        before: List[SimpleTree] = []
        for child in parent.children:
            if child.span == advp.span:
                break
            before.append(child)
        for child in reversed(before):
            tag = child.tag or ""
            if tag.startswith("PP"):
                return False
            if tag == "VP":
                so = list(child.all_matches("so"))
                return bool(so) and so[-1].lemma in verbs
            if tag.startswith("NP"):
                # A past participle at the end of a noun phrase, which the
                # parser can take for an adjective ('Þyrlan var kölluð út',
                # 'Tollurinn var lækkaður niður í tíu prósent') or attach to
                # the phrase ('er fylgið komið niður í 4,5%')
                if self._participle_lemmas(list(child.leaves)[-1]) & verbs:
                    return True
        return False

    def everywhere(self, um: SimpleTree) -> bool:
        """Return True if the preposition 'um' after 'út' starts one of the
        phrases for 'everywhere': 'út um allt', 'út um allan bæ', 'út um allar
        trissur', 'út um víðan völl'. These are checked by dir_loc_everywhere()
        and not by the other handlers, since they are right with any verb
        that is not a verb of state."""
        ix = um.span[1] + 1
        after = [t for t in self._terminal_nodes if t.span[0] >= ix][:2]
        lemmas = [t.lemma for t in after]
        if lemmas == ["víður", "völlur"]:
            return True
        # 'allt' on its own can be parsed as an adverb
        return bool(after) and (lemmas[0] == "allur" or after[0].text.lower() == "allt")

    # Verbs of state, which say where something is and not where it goes.
    # The list is short on purpose: 'liggja', 'standa' and 'hanga' are left
    # out, as they also take 'út' for a direction ('Vegir liggja út um allt',
    # 'Hárið stóð út um allt').
    STATE_VERBS = frozenset(("vera", "búa", "dvelja", "sitja", "starfa", "eiga"))
    # Nouns that make a verb of state say that something moves:
    # 'Hann var á ferðinni út um allt land'
    _MOTION_NOUNS = frozenset(
        ("ferð", "ferðalag", "flakk", "flótti", "flug", "hlaup", "leið", "reik", "rölt", "sveim", "þeytingur")
    )

    @classmethod
    def _is_participle(cls, leaf: SimpleTree) -> bool:
        """Return True if the terminal is a past participle, also where the
        parser has taken it for an adjective ('Bækurnar voru dreifðar')"""
        return bool(cls._participle_lemmas(leaf))

    def _verb_lemma(self, node: SimpleTree) -> Optional[str]:
        """Return the lemma of the verb that the node holds, if it is a verb
        or a verb phrase; an empty string if it ends in a past participle
        that the parser has read as an adjective; and None if there is no
        verb in it to go by."""
        tag = node.tag or ""
        if node.is_terminal:
            if node.tcat == "so":
                return node.lemma
            return "" if self._is_participle(node) else None
        if tag.startswith(("VP", "IP-INF")):
            so = list(node.all_matches("so"))
            return so[-1].lemma if so else None
        if tag.startswith("NP"):
            leaves = list(node.leaves)
            if leaves and self._is_participle(leaves[-1]):
                return leaves[-1].lemma if leaves[-1].tcat == "so" else ""
            return None
        if tag.startswith(("CP", "S", "IP")):
            # A clause in between: do not guess
            return ""
        if tag.startswith("PP"):
            leaves = list(node.leaves)
            if any(leaf.lemma in self._MOTION_NOUNS for leaf in leaves):
                return ""
            if len(leaves) > 1 and leaves[0].text.lower() == "að":
                # 'eru að slátra út um allt', where the parser has taken the
                # infinitive for a noun after the preposition 'að'
                _, meanings = BIN.lookup(leaves[1].text.lower())
                if any(m.ofl == "so" and m.mark.endswith("NH") for m in meanings):
                    return ""
        # Adverbs and other prepositional phrases
        return None

    def state_verb(self, adv: SimpleTree) -> bool:
        """Return True if the adverb goes with a verb of state, so that it
        says where something is: 'Bækurnar voru út um allt', 'Í íbúðinni var
        drasl út um allt', 'Út um allt var drasl'. The verb is the one
        closest in front of the adverb within its clause, or the verb of the
        clause if the adverb is in front of it. A past participle on the way
        ('voru komnar út um allt', 'var dreift út um allt') is that verb, and
        with it the adverb says where something went."""
        node = adv
        in_noun_phrase = False
        while True:
            parent = node.parent
            if parent is None:
                return False
            before: List[SimpleTree] = []
            after: List[SimpleTree] = []
            for child in parent.children:
                if child.span[1] < node.span[0]:
                    before.append(child)
                elif child.span[0] > node.span[1]:
                    after.append(child)
            for child in reversed(before):
                lemma = self._verb_lemma(child)
                if lemma is not None:
                    return lemma in self.STATE_VERBS
            tag = parent.tag or ""
            if tag.startswith("IP"):
                if before or in_noun_phrase:
                    return False
                # The adverb is in front of the verb: 'Út um allt var drasl'
                vp = next((child for child in after if (child.tag or "").startswith("VP")), None)
                if vp is None:
                    return False
                verbs = [self._verb_lemma(child) for child in vp.children if (child.tag or "").startswith("VP")]
                return bool(verbs) and verbs[-1] in self.STATE_VERBS
            if tag.startswith(("CP", "S")):
                return False
            if tag.startswith("NP"):
                in_noun_phrase = True
            node = parent

    def dir_loc_everywhere(self, match: SimpleTree) -> None:
        """'út um allt' and the like ('út um allan bæ', 'út um allt land')
        say where something goes; where something is, the phrase is 'úti um
        allt'. 'Innihaldið fór út um allt' is right and so is 'Í íbúðinni
        var drasl úti um allt', but 'Í íbúðinni var drasl út um allt' is
        annotated. Only a verb of state gets the annotation; with any other
        verb the phrase is left alone."""
        if not match.is_terminal or match.text.lower() != "út":
            return
        after = [t for t in self._terminal_nodes if t.span[0] > match.span[1]][:4]
        if len(after) < 2 or after[0].text.lower() != "um" or not self.everywhere(after[0]):
            return
        if after[1].lemma == "víður" or (len(after) > 2 and after[2].lemma in ("trissa", "trissur", "tranti")):
            # The idioms 'út um víðan völl' and 'út um allar trissur' keep
            # 'út' in both senses; 'úti um allar trissur' is probably
            # hypercorrection (Jón G. Friðjónsson, Málfarsbankinn, 58. pistill)
            return
        before = [t for t in self._terminal_nodes if t.span[1] < match.span[0]]
        if before and (before[-1].tcat == "st" or before[-1].text.lower() in ("og", "eða", "en", "heldur")):
            # One of two or more phrases: 'skilar sér á vinnustaði og út um allt'
            return
        if not self.state_verb(match):
            return
        # The phrase ends at 'allt', at the noun that stands with it
        # ('allan bæ') or at 'völl'
        last = after[1]
        if len(after) > 2 and after[2].tcat == "no" and "þf" in after[2].all_variants:
            last = after[2]
        start, end = match.span[0], last.span[1]
        correction = match.text + "i"
        original = self.span_text(start, end)
        suggest = self.span_text(start, end, (match.span[0], match.span[1], correction))
        self._ann.append(
            Annotation(
                start=start,
                end=end,
                code="P_DIR_LOC",
                text=f"Hér á líklega að vera '{correction}' í stað '{match.text}'",
                detail=(
                    "Í samhenginu '{0}' er rétt að nota atviksorðið '{1}' í stað '{2}', "
                    "því að hér er átt við dvöl en ekki hreyfingu "
                    "('draslið var úti um allt' en 'draslið fór út um allt').".format(original, correction, match.text)
                ),
                original=original,
                suggest=suggest,
            )
        )

    def dir_loc(self, match: SimpleTree) -> None:
        adv = match.first_match("( 'inn'|'út'|'upp' )")
        if adv is None:
            return
        if self.adverb_of_verb(adv):
            return
        after = [t for t in self._terminal_nodes if t.span[0] > adv.span[1]][:1]
        if after and after[0].text.lower() == "um" and self.everywhere(after[0]):
            # 'að leka út um allt í kæli': see dir_loc_everywhere()
            return
        pps = list(match.all_matches("PP > { P > { ( 'í'|'á'|'um' ) } NP > { ( no_þgf|no_þf|pfn_þgf|pfn_þf ) } }"))
        if not pps:
            return
        # Prefer the phrase that starts with the adverb or right after it to
        # one earlier in the clause ('komist í snertingu við efni inn á heimilinu')
        pp = next((p for p in pps if p.span[0] in (adv.span[0], adv.span[1] + 1)), pps[0])
        start, end = min(adv.span[0], pp.span[0]), max(adv.span[1], pp.span[1])
        if adv.span < pp.span:
            if pp.tidy_text.startswith(adv.tidy_text):
                narrow_match = pp.tidy_text
            else:
                narrow_match = adv.tidy_text + " " + pp.tidy_text
        elif pp.span < adv.span:
            narrow_match = pp.tidy_text + " " + adv.tidy_text
        else:
            # Should not happen
            narrow_match = ""
            assert False
        correction = adv.tidy_text + "i"
        text = f"Hér á líklega að vera '{correction}' í stað '{adv.tidy_text}'"
        detail = "Í samhenginu '{0}' er rétt að nota atviksorðið '{1}' í stað '{2}'.".format(
            narrow_match, correction, adv.tidy_text
        )
        if correction == adv.tidy_text:
            # No need to annotate, no changes were made
            return
        # The suggestion replaces the whole span: keep the prepositional phrase
        self._ann.append(
            Annotation(
                start=start,
                end=end,
                code="P_DIR_LOC",
                text=text,
                detail=detail,
                original=self.span_text(start, end),
                suggest=self.span_text(start, end, (adv.span[0], adv.span[1], correction)),
            )
        )

    def dir_loc_comp(self, match: SimpleTree) -> None:
        p = match.first_match("P > ( 'inná'|'inní'|'útá'|'útí'|'uppá'|'uppí' ) ")
        if p is None:
            return
        start, end = match.span
        correction = p.tidy_text[:-1] + "i" + " " + p.tidy_text[-1]
        text = f"Hér á líklega að vera '{correction}' í stað '{p.tidy_text}'"
        detail = "Í samhenginu '{0}' er rétt að nota '{1}' í stað '{2}'.".format(
            match.tidy_text, correction, p.tidy_text
        )
        suggest = match.tidy_text.replace(p.tidy_text, correction)
        if suggest == match.tidy_text:
            # No need to annotate, no changes were made
            return
        self._ann.append(
            Annotation(
                start=start,
                end=end,
                code="P_DIR_LOC",
                text=text,
                detail=detail,
                original=match.tidy_text,
                suggest=suggest,
            )
        )

    def dir_loc_ut_um(self, match: SimpleTree) -> None:
        advp = match.first_match("ADVP > { ( 'út'|'útum' ) }")
        if advp is None:
            advp = match.first_match("( 'út'|'útum' )")
        pp = match.first_match("PP > { 'um' }")
        if pp is None:
            pp = match.first_match("NP > { 'um' }")
        if advp is None:
            return
        if pp is None:
            return
        um = pp.first_match("'um'")
        if um is not None and self.everywhere(um):
            return
        if self.adverb_of_verb(advp):
            # 'Þyrlan var kölluð út um leið'
            return
        start, end = min(advp.span[0], pp.span[0]), max(advp.span[1], pp.span[1])
        if advp.tidy_text == "útum":
            correction = "úti um"
        else:
            correction = advp.tidy_text + "i"
        if pp.tidy_text.startswith(advp.tidy_text):
            context = pp.tidy_text
        else:
            if pp.span < advp.span:
                context = pp.tidy_text + " " + advp.tidy_text
            else:
                context = advp.tidy_text + " " + pp.tidy_text
        text = f"Hér á líklega að vera '{correction}' í stað '{advp.tidy_text}'"
        detail = "Í samhenginu '{0}' er rétt að nota atviksorðið '{1}' í stað '{2}'.".format(
            context, correction, advp.tidy_text
        )
        if correction == advp.tidy_text:
            # No need to annotate, no changes were made
            return
        # The suggestion replaces the whole span: keep the words around the adverb
        self._ann.append(
            Annotation(
                start=start,
                end=end,
                code="P_DIR_LOC",
                text=text,
                detail=detail,
                original=self.span_text(start, end),
                suggest=self.span_text(start, end, (advp.span[0], advp.span[1], correction)),
            )
        )

    def dir_loc_simple(self, match: SimpleTree) -> None:
        advp = match.first_match("ADVP > { ('inn'|'út'|'niður'|'upp') }")
        if advp is None:
            return
        if self.adverb_of_verb(advp):
            return
        um = match.first_match("'um'")
        if um is not None and um.span[0] == advp.span[1] + 1 and self.everywhere(um):
            return
        start, end = match.span
        if "niður" in match.tidy_text.lower():
            correction = "Niðri" if advp.tidy_text[:1].isupper() else "niðri"
        else:
            correction = advp.tidy_text + "i"
        text = f"Hér á líklega að vera '{correction}' í stað '{advp.tidy_text}'"
        detail = "Í samhenginu '{0}' er rétt að nota atviksorðið '{1}' í stað '{2}'.".format(
            match.tidy_text, correction, advp.tidy_text
        )
        if correction == advp.tidy_text:
            # No need to annotate, no changes were made
            return
        # The suggestion replaces the whole span: keep the words around the adverb
        self._ann.append(
            Annotation(
                start=start,
                end=end,
                code="P_DIR_LOC",
                text=text,
                detail=detail,
                original=self.span_text(start, end),
                suggest=self.span_text(start, end, (advp.span[0], advp.span[1], correction)),
            )
        )

    def vegna_case(self, match: SimpleTree) -> None:
        """'vegna' with a noun phrase that is not in the genitive, where the
        parser has found a way around the error. The grammar rule for a
        preposition with a wrong case is a last resort and loses to any
        reading without an error, so that these went unnoticed. There are
        two such readings. In the first, 'vegna' is a form of the adjective
        'veginn', which agrees with many nouns in other cases ('Ég kom of
        seint vegna umferðina' as 'the weighed traffic', object of the
        verb). As an adjective, 'vegna' is next to unknown outside weighted
        averages ('miðað við vegna meðalvexti'). The second is described
        below."""
        if not match.is_terminal or match.text.lower() != "vegna":
            return
        parent = match.parent
        if parent is None:
            return
        before = [t for t in self._terminal_nodes if t.span[1] < match.span[0]]
        # The last token that the noun phrase after 'vegna' can reach
        limit = self._terminal_nodes[-1].span[1]
        if match.tcat == "lo":
            if before and "ef" in before[-1].all_variants:
                # 'vegna' may stand after its phrase: 'hvers vegna', 'þess vegna'
                return
            limit = parent.span[1]
        elif match.tcat == "fs":
            # The other way around the error: 'vegna' after its phrase
            # ('sýningarinnar vegna'), where the phrase is a word in front
            # that does not show its case, and the noun after 'vegna' is an
            # argument of the verb. 'Hún var heima vegna veikindum' is read
            # as 'heima vegna' (of the noun 'heima', as in 'eiga heima') +
            # a dative with 'vera' (the frame of 'Hann var öllum til ama');
            # 'Hann var fjarverandi vegna veikindum' in the same way.
            pp = parent.parent
            if pp is None or not (pp.tag or "").startswith("PP"):
                return
            phrase = [leaf for leaf in pp.leaves if leaf.span[1] < match.span[0]]
            if len(phrase) != 1 or pp.span[1] != match.span[1]:
                return
            word = phrase[0]
            if word.tcat not in ("no", "lo") or (word.nominative or "").lower() != word.text.lower():
                # A word that shows the genitive: 'barnanna vegna', 'þess vegna'
                return
        else:
            return
        # The words that stand with 'vegna', up to and including the noun
        words: List[SimpleTree] = []
        last = match.span[1]
        for t in self._terminal_nodes:
            if t.span[0] <= match.span[1]:
                continue
            if t.span[0] != last + 1 or t.span[1] > limit:
                # Not the next token: punctuation in between ('vegna „uppreist æru“-málsins')
                return
            if t.tcat not in ("lo", "fn", "to", "töl", "eo", "no"):
                return
            words.append(t)
            last = t.span[1]
            if t.tcat == "no":
                break
        if not words or words[-1].tcat != "no":
            return
        noun = words[-1]
        if "ef" in noun.all_variants or noun.lemma.replace("-", "").startswith("meðal"):
            return
        if " " in noun.text or noun.text.startswith("-") or noun.text.endswith("-"):
            # 'vegna rifbeins- og upphandleggsbrots'
            return
        _, meanings = BIN.lookup(noun.text.lower())
        if any("EF" in m.mark or m.ofl in ("ao", "fs") for m in meanings):
            # The word can be a genitive, of another noun than the parser
            # chose ('vegna ótta'), or an adverb ('vegna sunnan hvassviðris')
            return
        start, end = words[0].span[0], noun.span[1]
        original = self.span_text(start, end)
        # An adjective is weak with a definite noun or after a demonstrative pronoun
        weak = "gr" in noun.all_variants or any(t.tcat == "fn" and t.lemma in ("sá", "þessi", "hinn") for t in words)
        agreement = tuple(v for v in noun.all_variants if v in ("et", "ft", "kk", "kvk", "hk"))
        forms: List[str] = []
        for t in words:
            form = ""
            if t.tcat == "eo":
                form = t.text
            elif t.tcat == "lo" and not {"mst", "est", "esb", "evb"} & set(t.all_variants):
                form = self.get_wordform(t.text.lower(), t.lemma, "lo", ("ef", "fvb" if weak else "fsb") + agreement)
            forms.append(form or t.genitive or t.text)
        suggest = correct_spaces(" ".join(forms))
        if suggest == original:
            return
        self._ann.append(
            Annotation(
                start=start,
                end=end,
                # The same code as for the grammar rule VillaFsMeðFallstjórn,
                # which annotates this error where the parser has no way around it
                code="P_NT_FsMeðFallstjórn",
                text=f"Á sennilega að vera '{suggest}'",
                detail="Forsetningin 'vegna' stýrir eignarfalli.",
                original=original,
                suggest=suggest,
            )
        )

    def um_case(self, match: SimpleTree) -> None:
        """'um' with a noun phrase in the nominative, where the parser has read
        'um' as an adverb and the noun phrase as a complement or a subject:
        'Bókin er um hestur', like 'Þetta er um helmingur'. As with 'vegna',
        above, that reading wins over the grammar rule for a preposition with
        a wrong case. The adverb means 'approximately', and is an error with
        anything but a quantity."""
        if not match.is_terminal or match.text.lower() != "um" or match.tcat not in ("eo", "ao", "fs"):
            return
        if any(a.code == "P_NT_UmÁnAð" and a.start == match.span[0] for a in self._ann):
            # The noun is the subject of a clause: 'Ákvörðun um leikarnir verði ekki haldnir'
            return
        phrase = match.parent
        if phrase is not None and match.tcat == "fs":
            # The grammar rule did find the error, but VillaFsMeðFallstjórn()
            # gives it for a simple noun phrase only, and not for
            # 'Ég veit um maður sem getur þetta'
            phrase = phrase.parent
        if phrase is None:
            return
        limit = phrase.span[1]
        # The words of the noun phrase, up to and including the noun, and
        # those of a second one that is joined to it: 'um hestur og hundur'
        words: List[SimpleTree] = []
        pending: List[SimpleTree] = []
        last = match.span[1]
        for t in self._terminal_nodes:
            if t.span[0] <= match.span[1]:
                continue
            if t.span[0] != last + 1 or t.span[1] > limit:
                break
            last = t.span[1]
            pending.append(t)
            if t.tcat in ("no", "person"):
                if not self._is_nominative_after_um(t):
                    break
                words.extend(pending)
                pending = []
            elif t.tcat in ("lo", "fn"):
                if "nf" not in t.all_variants or t.lemma in INTERROGATIVE_PRONOUNS:
                    break
                if t.lemma == "hálfur" or t.lemma.endswith("faldur"):
                    # A quantity: 'um hálfur milljarður', 'um tvöföld landsframleiðsla'
                    break
            elif not (words and len(pending) == 1 and t.text.lower() in ("og", "eða")):
                break
        if not words or words[0].text.lower() == "leið":
            # 'um leið' is an adverb: 'og um leið skemmtileg áminning'
            return
        start, end = words[0].span[0], words[-1].span[1]
        before = next((t for t in reversed(self._terminal_nodes) if t.span[1] < match.span[0]), None)
        after = next((t for t in self._terminal_nodes if t.span[0] > end), None)
        if after is not None and after.span[0] == end + 1:
            if after.text.lower() == "af":
                # A measure: 'um bolli af hveiti'
                return
            mood = self._finite_mood(after)
            if mood and (
                before is None
                or before.tcat != "no"
                or (mood == "vh" and all(t.text.lower() != "að" for t in self._terminal_nodes[: before.index]))
            ):
                # The subject of the verb, in a clause where 'að' is missing:
                # 'Reglurnar kveða á um munurinn megi ekki vera meiri'. After
                # a noun, the phrase goes with that if the verb is in the
                # indicative: 'Tillagan um aðildarumsóknin var felld'
                self._annotate_missing_að(match)
                return
            if (
                start == end
                and after.tcat in ("no", "lo", "fn", "pfn", "person", "so")
                and "ef" not in after.all_variants
                and any(m.ofl == "so" and "NH" in m.mark for m in BIN.lookup(words[0].text.lower())[1])
            ):
                # An infinitive with its object, not a noun: 'Nefndin sem tók
                # ákvörðun um veita leyfi'; see missing_að_after_um()
                return
        if any(a.start <= end and start <= a.end for a in self._ann):
            # The grammar rule has found the error
            return
        original = self.span_text(start, end)
        # An adjective is weak with a definite noun or after a demonstrative pronoun
        weak = any("gr" in t.all_variants for t in words if t.tcat == "no") or any(
            t.tcat == "fn" and t.lemma in ("sá", "þessi", "hinn") for t in words
        )
        forms: List[str] = []
        for t in words:
            form = ""
            if t.tcat == "lo":
                agreement = tuple(v for v in t.all_variants if v in ("et", "ft", "kk", "kvk", "hk"))
                if not {"mst", "est", "esb", "evb"} & set(t.all_variants):
                    form = self.get_wordform(
                        t.text.lower(), t.lemma, "lo", ("þf", "fvb" if weak else "fsb") + agreement
                    )
            forms.append(form or t.accusative or t.text)
        suggest = correct_spaces(" ".join(forms))
        if suggest == original:
            return
        self._ann.append(
            Annotation(
                start=start,
                end=end,
                # The same code as for the grammar rule VillaFsMeðFallstjórn
                code="P_NT_FsMeðFallstjórn",
                text=f"Á sennilega að vera '{suggest}'",
                detail="Forsetningin 'um' stýrir þolfalli.",
                original=original,
                suggest=suggest,
            )
        )

    @staticmethod
    def _finite_mood(node: SimpleTree) -> str:
        """Return 'fh' or 'vh' if a word is a finite verb, or else an empty
        string. The parser may have taken a form of a common verb
        for a noun: 'um strákurinn væri veikur'"""
        if node.tcat == "so":
            return next((v for v in node.all_variants if v in ("fh", "vh")), "")
        marks = [m.mark for m in BIN.lookup(node.text)[1] if m.ofl == "so" and m.ord in VERBS_BEFORE_OTHER_WORDS]
        if any("FH" in m for m in marks):
            return "fh"
        return "vh" if any("VH" in m for m in marks) else ""

    def _annotate_missing_að(self, um: SimpleTree) -> None:
        """Annotate 'um' where 'að' is missing after it"""
        ix = um.span[0]
        if is_stranded_um(self._tokens, ix):
            return
        if any(a.code == "P_NT_UmÁnAð" and a.start == ix for a in self._ann):
            return
        # The clause after 'um' has been parsed as something else: the verb
        # does not have the subject that it was thought to have
        self._ann[:] = [a for a in self._ann if a.code != "P_PRED_AGREEMENT" or a.start < ix]
        self._ann.append(
            Annotation(
                start=ix,
                end=ix,
                # The same code as for the grammar rule VillaUmÁnAð
                code="P_NT_UmÁnAð",
                text=f"Á sennilega að vera '{um.text} að'",
                detail=MISSING_AÐ_AFTER_UM,
                original=um.text,
                suggest=um.text + " að",
            )
        )

    @staticmethod
    def can_govern_um(node: SimpleTree) -> bool:
        """Return True if 'um' and an infinitive can go with the word in front
        of it: a noun, a pronoun or an adjective ('ákvörðun um', 'sakar Rússa
        um', 'sekur um'). After a verb, 'um' may be the last word of a clause."""
        return node.tcat in ("no", "person", "pfn", "lo") or (node.tcat == "so" and "lhþt" in node.all_variants)

    def missing_að_after_um(self, match: SimpleTree) -> None:
        """'um' and an infinitive without 'að', where the parser has found a
        way around the error: the infinitive is also a finite form ('Ákvörðun
        um veita leyfi', as in 'þeir veita leyfi') and often a noun in the
        genitive as well ('Hann er sakaður um hafa stolið bílnum', of 'haf')."""
        if not match.is_terminal or match.text.lower() != "um":
            return
        ix = match.span[0]
        if ix == 0 or ix + 2 >= len(self._tokens):
            return
        before = next((t for t in self._terminal_nodes if t.span[1] == ix - 1), None)
        if before is None or not self.can_govern_um(before):
            return
        after = [t for t in self._terminal_nodes if t.span[0] > ix][:2]
        if len(after) == 2 and after[0].tcat == "person" and match.tcat in ("eo", "ao"):
            # 'um' is never an adverb with the name of a person. The name is
            # the subject of the verb after it: 'Við erum sannfærð um Guðrún
            # vinni kosningarnar'. (After a noun, 'um' may govern the name:
            # 'Umræðan um Guðrúnu kom á óvart'; see um_case())
            if before.tcat == "lo" and self._finite_mood(after[1]):
                self._annotate_missing_að(match)
            return
        word, following = self._tokens[ix + 1].txt, self._tokens[ix + 2].txt
        if not word.isalpha() or not word.islower() or not following.islower():
            # (A token can be more than one word: 'klukkan átta', '57 milljónir dala')
            return
        _, meanings = BIN.lookup(word)
        if not any(m.ofl == "so" and "NH" in m.mark and "-" not in m.ord for m in meanings):
            return
        if any("ÞF" in m.mark or m.ofl in ("ao", "fs", "to", "töl") for m in meanings if m.ofl != "so"):
            # 'um nýja leið', 'um átta hús'
            return
        if any("NF" in m.mark for m in meanings if m.ofl != "so"):
            # Also a noun in the nominative ('um saga landsins', for
            # 'sögu'): an infinitive only if an object comes next
            _, objects = BIN.lookup(following)
            if any("EF" in m.mark for m in objects) or not any(
                m.ofl in GENDERS and ("ÞF" in m.mark or "ÞGF" in m.mark) for m in objects
            ):
                return
        self._annotate_missing_að(match)

    @staticmethod
    def _is_nominative_after_um(noun: SimpleTree) -> bool:
        """Return True if a noun after 'um' can only be in the nominative,
        and is not one that 'um' is used with in the sense of 'approximately'"""
        if "nf" not in noun.all_variants:
            return False
        if noun.lemma.split("-")[-1] in APPROXIMATED_NOUNS:
            return False
        for part in noun.text.split():
            _, meanings = BIN.lookup(part)
            if any("-" in m.ord for m in meanings):
                # A compound that is not in BÍN, and may have been divided in
                # the wrong place ('titilhug-arfar'): go by the longest
                # last part that is in BÍN ('hugarfar')
                for i in range(1, len(part) - 2):
                    _, known = BIN.lookup(part[i:])
                    if known and not any("-" in m.ord for m in known):
                        meanings = known
                        break
            if not meanings or any("ÞF" in m.mark or m.ofl in ("ao", "fs", "to", "töl") for m in meanings):
                # Not a known word, or it can be something else than a nominative
                return False
        return True

    @staticmethod
    def conjunction_words(clause: SimpleTree) -> List[str]:
        """The words of the conjunction that a subclause begins with, in lower case"""
        for child in clause.children:
            if child.tag == "C":
                return [word for node in child.descendants if node.is_terminal for word in node.text.lower().split()]
        return []

    @staticmethod
    def finite_verbs(clause: SimpleTree) -> List[SimpleTree]:
        """The finite verbs of a clause itself, leaving out those of
        the clauses and phrases within it"""
        result: List[SimpleTree] = []

        def scan(node: SimpleTree) -> None:
            for child in node.children:
                if child.is_terminal:
                    if child.tcat == "so" and not {"fh", "vh"}.isdisjoint(child.all_variants):
                        result.append(child)
                elif child.tag == "IP" or (child.tag or "").startswith("VP"):
                    scan(child)

        scan(clause)
        return result

    @staticmethod
    def is_sure_mood(so: SimpleTree, mood: str) -> bool:
        """Return True if the verb can not well be anything else than a form
        in the given mood: 'fh' for the indicative, or 'vh' for the present
        subjunctive. The parser may have chosen a verb where the writer had
        a noun ('sem dæmi um þetta', 'á láni') or another form of a verb
        ('ef svo færi', 'ef ráðist er á hann') in mind."""
        _, entries = BIN.lookup(so.text.lower())
        person = next((v[1] + "P" for v in so.all_variants if v in {"p1", "p2", "p3"}), "")
        for entry in entries:
            mark = entry.mark
            if entry.ofl != "so":
                if so.lemma not in VERBS_BEFORE_OTHER_WORDS:
                    return False
            elif mood == "fh":
                if "VH" in mark:
                    # 'kunni' is both the past indicative and the present subjunctive
                    return False
            elif "VH-NT" not in mark and ("FH-NT" not in mark or not person or person in mark):
                # Another form than the present subjunctive, unless it is
                # an indicative form in another person ('sé' of 'sjá')
                return False
        return True

    def in_reported_speech(self, clause: SimpleTree) -> bool:
        """Return True if the sentence that the clause is in has signs of
        being reported speech: a verb in the subjunctive, or a word that
        introduces reported speech, outside the clause"""
        first, last = clause.span
        for node in self._terminal_nodes:
            index = node.index
            if index is None:
                continue
            if node.lemma in REPORTING_WORDS:
                # Also within the clause: 'ef það er rétt sem þú segir, að þeim hafi fundist það'
                return True
            if node.tcat == "so" and "vh" in node.all_variants and not first <= index <= last:
                return True
        return False

    def lemma_before(self, clause: SimpleTree, lemmas: FrozenSet[str]) -> bool:
        """Return True if a word with one of the given lemmas
        precedes the clause in its sentence"""
        first, _ = clause.span
        return any(
            node.index is not None and node.index < first and node.lemma in lemmas for node in self._terminal_nodes
        )

    def mood_sub(self, kind: str, match: SimpleTree) -> None:
        """Subjunctive mood, present tense, is used instead of indicative
        in conditional ("COND"), relative ("REL") or temporal ("TEMP/w")
        subclauses"""
        conjunction = self.conjunction_words(match)
        if not conjunction:
            return
        if kind == "COND":
            # 'nema' takes the subjunctive: 'Ég fer ekki nema hann komi'
            if conjunction[0] != "ef":
                return
        elif kind == "REL":
            if conjunction[0] != "sem":
                return
            if self.lemma_before(match, NEGATIVE_OR_INDEFINITE) or self._tokens[-1].txt == "?":
                return
        elif kind == "TEMP/w":
            # 'áður en' and 'þangað til' take either mood
            if conjunction[0] not in {"þegar", "eftir"}:
                return
        else:
            return
        if self.in_reported_speech(match):
            return
        for so in self.finite_verbs(match):
            variants = set(so.all_variants)
            if "vh" not in variants or "þt" in variants:
                continue
            if kind == "TEMP/w" and conjunction[0] == "eftir":
                # 'eftir að hann hafi komið' is the common mistake; the
                # clause of 'bíða eftir að hann komi' is not a temporal clause
                if so.lemma != "hafa" or self.lemma_before(match, VERBS_WITH_EFTIR):
                    continue
            if not self.is_sure_mood(so, "vh"):
                continue
            start, end = so.span
            variants.discard("vh")
            variants.add("fh")
            so_text = so.text.lower()
            suggest = PatternMatcher.get_wordform(so_text, so.lemma, so.cat, variants)
            if not suggest or suggest == so_text:
                continue
            text = f"Hér á líklega að nota framsöguhátt sagnarinnar '{so_text}', " f"þ.e. '{suggest}'."
            if kind == "COND":
                sent_kind = "skilyrðissetningum á borð við 'Z' í 'X gerir Y ef Z'"
            elif kind == "TEMP/w":
                sent_kind = "tíðarsetningum á borð við 'Z' í 'X gerði Y þegar Z'"
            else:
                sent_kind = "tilvísunarsetningum á borð við 'Z' í 'X sem Z'"
            detail = f"Í {sent_kind} er yfirleitt notaður framsöguháttur sagna, nema í óbeinni ræðu."
            self._ann.append(
                Annotation(
                    start=start,
                    end=end,
                    code="P_MOOD_" + kind,
                    text=text,
                    detail=detail,
                    original=so.text,
                    suggest=emulate_case(suggest, template=so.text),
                )
            )

    def mood_ind(self, kind: str, match: SimpleTree) -> None:
        """Indicative mood is used instead of subjunctive
        in concessive or purpose subclauses"""
        conjunction = self.conjunction_words(match)
        if not conjunction:
            return
        if kind == "ACK":
            if "þótt" in conjunction or conjunction[0] == "þrátt":
                pass
            elif conjunction[0] in {"þó", "jafnvel"} and conjunction[-1] == "að":
                # 'þó að' is a conjunction at the start of a clause, but an
                # adverb and the conjunction of another clause in 'Ljóst er
                # þó að þetta verður erfitt' and 'Hann segir þó að hún kemur'
                first, _ = match.span
                if first > 0 and self._tokens[first - 1].txt.lower() not in {",", "en", "og", "eða", "enda"}:
                    return
            else:
                # 'enda' takes the indicative: '..., enda hefur hann gaman af því'
                return
            detail = (
                "Í viðurkenningarsetningum á borð við 'Z' í dæminu "
                "'X gerði Y þrátt fyrir að Z' á sögnin að vera í "
                "viðtengingarhætti fremur en framsöguhætti."
            )
        elif kind == "PURP":
            # 'svo' and 'svo að' begin clauses of result as well, and
            # they have the indicative: 'Hann var veikur svo að hann kom ekki'
            if conjunction[0] != "til":
                return
            detail = (
                "Í tilgangssetningum á borð við 'Z' í dæminu "
                "'X gerði Y til þess að Z' á sögnin að vera í "
                "viðtengingarhætti fremur en framsöguhætti."
            )
        else:
            return
        for so in self.finite_verbs(match):
            variants = set(so.all_variants)
            if "fh" not in variants or not self.is_sure_mood(so, "fh"):
                continue
            start, end = so.span
            variants.discard("fh")
            variants.add("vh")
            so_text = so.text.lower()
            lemma = so.lemma
            if lemma == "hefja" and so_text in {"hef", "hefur"}:
                # The auxiliary verb, far more often than not
                lemma = "hafa"
            suggest = PatternMatcher.get_wordform(so_text, lemma, so.cat, variants)
            if not suggest or suggest == so_text:
                continue
            text = f"Hér er réttara að nota viðtengingarhátt " f"sagnarinnar '{lemma}', þ.e. '{suggest}'."
            self._ann.append(
                Annotation(
                    start=start,
                    end=end,
                    code="P_MOOD_" + kind,
                    text=text,
                    detail=detail,
                    original=so.text,
                    suggest=emulate_case(suggest, template=so.text),
                )
            )

    # Verbs of belief, hope, wish and doubt whose 'að' clause object takes
    # the subjunctive: 'Ég held að hann sé heima', not 'er'. Verbs of
    # knowledge and perception (vita, sjá, heyra, muna) take the indicative,
    # and verbs of saying (segja) and of fear or suspicion (óttast, gruna)
    # take either, so they are not listed.
    MOOD_THT_VERBS = frozenset(("halda", "vona", "telja", "álíta", "vilja"))
    # Middle voice verbs whose 'að' clause is the object of a preposition:
    # 'vonast til að', 'efast um að', 'búast við að'
    MOOD_THT_MM_VERBS = {"vona": "til", "efa": "um", "búa": "við"}

    def mood_tht(self, match: SimpleTree) -> None:
        """Indicative mood is used instead of subjunctive in an 'að' clause
        that is the complement of a verb such as 'halda' or 'vona'"""

        def finite_verb(vp: SimpleTree) -> Optional[SimpleTree]:
            """Return the first verb of a verb phrase, looking into
            auxiliary and nested verb phrases but not into clauses"""
            for c in vp.children:
                if c.is_terminal:
                    if c.tcat == "so":
                        return c
                elif c.tag in ("VP", "VP-AUX"):
                    v = finite_verb(c)
                    if v is not None:
                        return v
            return None

        def subj_words(node: SimpleTree) -> Iterable[SimpleTree]:
            """Yield the words of a phrase, except those in nested clauses"""
            for c in node.children:
                if c.is_terminal:
                    yield c
                elif not (c.tag or "").startswith(("CP", "IP")):
                    yield from subj_words(c)

        children = list(match.children)
        for i, node in enumerate(children):
            # Find the 'að' clause and the verb that governs it
            cp: Optional[SimpleTree] = None
            if node.tag == "CP-THT-OBJ":
                # 'Ég held að ...'
                cp = node
                prep = ""
            elif node.tag == "PP":
                # 'Ég vonast til að ...'
                pc = list(node.children)
                if len(pc) != 2 or pc[0].tag != "P" or pc[1].tag != "CP-THT":
                    continue
                cp = pc[1]
                prep = pc[0].text.lower()
            else:
                continue
            # The governing verb is in the nearest verb phrase before the clause;
            # only adverbs, a subject ('Heldur þú að ...') and, for the
            # prepositional form, an auxiliary ('Búist er við að ...') may intervene
            matrix: Optional[SimpleTree] = None
            has_subject = False
            for prev in reversed(children[:i]):
                if prev.tag == "VP":
                    matrix = finite_verb(prev)
                    break
                if prev.tag == "NP-SUBJ":
                    has_subject = True
                if prev.tag in ("ADVP", "NP-SUBJ") or (prep and prev.tag == "VP-AUX"):
                    continue
                break
            if matrix is None:
                continue
            if prep:
                if "mm" not in matrix.all_variants or self.MOOD_THT_MM_VERBS.get(matrix.lemma) != prep:
                    continue
            elif "mm" in matrix.all_variants or matrix.lemma not in self.MOOD_THT_VERBS:
                continue
            # The governing verb must have a subject, before it or after it
            # ('Heldur þú að ...'), or be a passive ('Búist er við að ...').
            # This excludes misparses such as the conjunction 'heldur' as a
            # verb in 'Það þýðir ekki X, heldur að við erum virkari'.
            if not has_subject and "sagnb" not in matrix.all_variants:
                prev_node: Optional[SimpleTree] = None
                if match.parent is not None:
                    for c in match.parent.children:
                        if c.span == match.span:
                            break
                        if c.tag != "ADVP":
                            prev_node = c
                if prev_node is None or prev_node.tag != "NP-SUBJ":
                    continue
            if prep == "um" and any(
                t.txt.lower() in ("ekki", "ekkert", "aldrei", "enginn", "engin", "engan", "engum", "engir")
                for t in self._tokens[: cp.span[0]]
            ):
                # 'Ég efast ekki um að hann kemur' states a certainty
                continue
            # The clause must be 'að' followed by a full clause; adverbs before
            # 'að' belong to the governing verb ('Ég held ekki að ...')
            cpc = list(cp.children)
            ix = next((j for j, c in enumerate(cpc) if c.tag == "C"), -1)
            if ix < 0 or cpc[ix].text.lower() != "að" or ix + 1 >= len(cpc) or cpc[ix + 1].tag != "IP":
                continue
            if any(c.tag != "ADVP" or "víst" in c.text.lower().split() for c in cpc[:ix]):
                # 'Ég tel víst að ...' states a certainty rather than a belief
                continue
            # The clause must begin with its subject and then its verb phrase
            # ('að hann er heima'). Only the finite verb of the clause itself is
            # checked: not one in a clause nested within it ('Ég held að maðurinn
            # sem kom sé veikur'), and only the first of coordinated verbs.
            ipc = [c for c in cpc[ix + 1].children if c.tag != "ADVP"]
            if len(ipc) < 2 or ipc[0].tag != "NP-SUBJ" or ipc[1].tag != "VP":
                continue
            # A subject that contains a subjunctive verb, or a word outside a
            # clause nested in it that can be a subjunctive verb in the third
            # person, is usually a misparse that has swallowed the verb of the
            # clause ('að það væri lágmarkskrafa að ...' with 'væri' as a noun,
            # 'að það sé ljóst ... að fólki getur orðið á' with 'það sé ljóst'
            # as a conditional clause). Second person plural forms are common
            # nouns ('veðrið').
            if any(t.is_terminal and t.tcat == "so" and "vh" in t.all_variants for t in ipc[0].descendants):
                continue
            if any(
                m.ofl == "so" and {"VH", "3P"} <= set(m.mark.split("-"))
                for t in subj_words(ipc[0])
                for m in BIN.lookup(t.text.lower())[1]
            ):
                continue
            so = finite_verb(ipc[1])
            if so is None or "fh" not in so.all_variants:
                continue
            so_text = so.text.lower()
            # The parser picks one terminal for a word form that is both
            # indicative and subjunctive ('við komum', 'hann talaði'):
            # such forms are correct and must not be flagged
            meanings = [m for m in BIN.lookup(so_text)[1] if m.ofl == "so"]
            if not meanings or any("VH" in m.mark.split("-") for m in meanings):
                continue
            # An indicative form of more than one verb ('hefur': 'hafa' or
            # 'hefja') is still wrong, but the parser's choice of verb may be,
            # so it gets no suggestion
            one_verb = len({m.ord for m in meanings if "FH" in m.mark.split("-")}) == 1
            # Sequence of tenses: after a governing verb in the past tense,
            # the past subjunctive ('Ég hélt að hann væri heima')
            fin: Optional[SimpleTree] = matrix
            if not ({"fh", "vh"} & set(matrix.all_variants)):
                # Non-finite governing verb: the tense is that of the auxiliary
                # ('Ég hafði haldið að ...')
                fin = None
                for prev in children[:i]:
                    if prev.tag == "VP-AUX":
                        fin = finite_verb(prev)
            matrix_past = fin is not None and {"fh", "þt"} <= set(fin.all_variants)
            variants = set(so.all_variants) - {"fh"}
            variants.add("vh")
            suggest: Optional[str] = None
            if matrix_past:
                variants -= {"nt"}
                variants.add("þt")
            text = f"Hér er réttara að nota viðtengingarhátt í stað '{so.text}'."
            if one_verb and "þt" in variants and not matrix_past:
                # 'Ég held að hann var heima' -> 'hafi verið': two words, and the
                # verb's own adverbs may have to move, so give no suggestion
                hafa = PatternMatcher.get_wordform("hafa", "hafa", "so", (variants - {"þt", "mm"}) | {"nt", "gm"})
                voice = "mm" if "mm" in variants else "gm"
                supine = PatternMatcher.get_wordform(so_text, so.lemma, "so", {"sagnb", voice})
                if hafa and supine:
                    text = f"Hér er réttara að nota viðtengingarhátt, t.d. '{hafa} {supine}' í stað '{so.text}'."
            elif one_verb:
                suggest = PatternMatcher.get_wordform(so_text, so.lemma, so.cat, variants)
                if not suggest or suggest == so_text:
                    continue
                text = f"Hér er réttara að nota viðtengingarhátt sagnarinnar '{so.lemma}', þ.e. '{suggest}'."
            detail = (
                "Í skýringarsetningum á borð við 'Z' í dæminu 'X heldur að Z', "
                "með sögnum sem tákna skoðun, von, ósk eða efa, á sögnin að vera "
                "í viðtengingarhætti fremur en framsöguhætti."
            )
            start, end = so.span
            self._ann.append(
                Annotation(
                    start=start,
                    end=end,
                    code="P_MOOD_THT",
                    text=text,
                    detail=detail,
                    original=so.text,
                    suggest=emulate_case(suggest, template=so.text) if suggest else None,
                )
            )

    def nominal_readings(self, head: SimpleTree) -> Set[Tuple[str, str]]:
        """The genders and numbers that the head of a noun phrase may have,
        as (gender, number) in the notation of BÍN. An empty gender stands
        for any gender (the pronouns of the first and the second person).
        An empty set if they are not known: a name has the gender of what
        it is the name of ('Williams, sem er þrítug', 'Kólumbía voru frábærir')."""
        variants = set(head.all_variants)
        gender = next((BIN_GENDERS[g] for g in GENDERS if g in variants or head.cat == g), "")
        number = next((BIN_NUMBERS[n] for n in ("et", "ft") if n in variants), "")
        if not number:
            return set()
        result = {(gender, number)}
        if head.tcat == "pfn":
            return result
        if head.tcat != "no" or not gender:
            return set()
        word = head.text
        if word[:1].isupper():
            if head.index != 0:
                return set()
            word = word.lower()
        case = next((c for c in ("nf", "þf", "þgf", "ef") if c in variants), "nf").upper()
        _, entries = BIN.lookup(word)
        readings = {
            (BIN_GENDERS[e.ofl], "FT" if "FT" in e.mark else "ET")
            for e in entries
            if e.ofl in GENDERS and e.mark.startswith(case)
        }
        if not readings:
            return set()
        return result | readings

    @staticmethod
    def adjective_readings(word: str) -> Optional[List[Any]]:
        """The BÍN entries of a word as an adjective or a past participle in
        the nominative. None if the word may be something else that does not
        change by gender and number, or is not in BÍN as such a word."""
        _, entries = BIN.lookup(word)
        result = []
        for e in entries:
            if e.ofl in {"fs", "ao", "st"}:
                # 'frá', 'frekar'
                return None
            if e.ofl == "lo" or (e.ofl == "so" and "LHÞT" in e.mark):
                if "OBEYGJANLEGT" in e.mark:
                    return None
                if "NF" in e.mark:
                    result.append(e)
            elif e.ofl == "so" and e.mark == "LH-NT":
                return None
        return result or None

    @staticmethod
    def agreeing_form(entries: List[Any], gender: str, number: str) -> str:
        """The form of an adjective, given as its BÍN entries, in a
        gender and number"""
        for e in entries:
            parts = e.mark.split("-")
            if parts[-1][:2] != "NF" or parts[-2] not in BIN_GENDERS.values():
                continue
            target = "-".join(parts[:-2] + [gender, "NF" + number])
            for v in BIN.lookup_variants(e.bmynd, e.ofl, tuple(target.split("-")), lemma=e.ord):
                if v.mark == target:
                    return v.bmynd.replace("-", "")
        return ""

    def agrees_with_outer_noun(self, np: SimpleTree, forms: Set[Tuple[str, str]]) -> bool:
        """Return True if a noun phrase that the given one is a part of, or
        one that stands in front of a phrase that it is a part of, has a
        head noun in one of the given genders and numbers"""

        def agrees(phrase: SimpleTree) -> bool:
            for ch in phrase.children:
                if ch.is_terminal and ch.tcat == "no":
                    variants = set(ch.all_variants)
                    gender = next((BIN_GENDERS[g] for g in GENDERS if g in variants or ch.cat == g), "")
                    number = next((BIN_NUMBERS[n] for n in ("et", "ft") if n in variants), "")
                    if (gender, number) in forms:
                        return True
            return False

        node = np
        parent = np.parent
        while parent is not None:
            if parent.match_tag("NP") and agrees(parent):
                return True
            for sibling in parent.children:
                if sibling.span[0] >= node.span[0]:
                    break
                if sibling.match_tag("NP") and not sibling.is_terminal and agrees(sibling):
                    # 'Elsti beitukóngurinn hér við land sem aldursgreindur hefur verið'
                    return True
            node = parent
            parent = parent.parent
        return False

    @staticmethod
    def is_participle_of_accusative_verb(entries: List[Any]) -> bool:
        """Return True if the BÍN entries are those of the past participle
        of a verb that takes an object in the accusative and not one in the
        dative or the genitive. The passive of such a verb has a subject
        that the participle agrees with ('myndin var sýnd'); that of other
        verbs has none ('ísbúðinni var lokað', 'vitnað var í hann')."""
        lemmas = {e.ord for e in entries if e.ofl == "so"}
        frames = VerbFrame.CASE_FRAMES
        return any(
            frames.get(lemma + "_þf") and not frames.get(lemma + "_þgf") and not frames.get(lemma + "_ef")
            for lemma in lemmas
        )

    def predicate_agreement(self, subj: SimpleTree, vp: SimpleTree, relative: bool = False) -> None:
        """An adjective or a participle that is the complement of 'vera' or
        'verða' is to be in the gender and number of the subject:
        'Stelpurnar voru þreyttur', 'Konan er góður'. The subject is the
        NP-SUBJ of the clause, or the noun phrase that a relative clause
        is about."""
        prd = next((ch for ch in vp.children if ch.match_tag("NP-PRD")), None)
        if prd is None:
            return
        # The verb in front of the complement
        prd_start = prd.span[0]
        if subj.match_tag("NP-SUBJ") and subj.span[0] > prd_start:
            # 'Urðu strax mikilvægt lýðheilsumál': one noun phrase, read as two
            return
        verbs = [
            leaf
            for ch in vp.children
            if ch.match_tag("VP") and not ch.is_terminal
            for leaf in ch.descendants
            if leaf.is_terminal and leaf.tcat == "so" and leaf.index is not None and leaf.index < prd_start
        ]
        if not verbs:
            # The complement is in front of the verbs: 'göngin sem grafin hafa verið'
            verbs = [
                leaf
                for ch in vp.children
                if ch.match_tag("VP") and not ch.is_terminal
                for leaf in ch.descendants
                if leaf.is_terminal and leaf.tcat == "so" and leaf.index is not None
            ]
        if not verbs or max(verbs, key=lambda v: v.index or 0).lemma not in COPULAS:
            return
        # The complement: adjectives, with adverbs of degree in front of
        # them and nothing that they could belong to
        words = [ch for ch in prd.children if ch.is_terminal]
        adjectives = [w for w in words if w.tcat == "lo"]
        if not adjectives or any(w.tcat not in {"lo", "eo", "ao", "st"} for w in words):
            return
        if any(w.text[:1].isupper() and w.index != 0 for w in words):
            # A title: 'Annað lagið er Svo ung og blíð'
            return
        if not any(w.tcat == "st" for w in words):
            # Without a conjunction, the last adjective is the one; those
            # in front of it are adverbs ('var ítrekað kærður')
            adjectives = adjectives[-1:]
        if any(ch.match_tag("NP") for ch in prd.children if not ch.is_terminal):
            return
        # The subject: one noun, pronoun or name, in the nominative if it
        # is the subject of this clause
        heads = [ch for ch in subj.children if ch.is_terminal and ch.tcat in {"no", "pfn", "person"}]
        if len(heads) != 1:
            # A pronoun such as 'allir', or more than one noun or name
            return
        if any(
            ch.tag == "C" or (ch.match_tag("NP") and not ch.match_tag("NP-POSS"))
            for ch in subj.children
            if not ch.is_terminal
        ):
            # Words joined by 'og', or a phrase in apposition
            return
        for poss in subj.children:
            if poss.is_terminal or not poss.match_tag("NP-POSS"):
                continue
            if any(not ch.is_terminal for ch in poss.children):
                # A clause within the subject: the parse is not to be relied on
                return
            if any(ch.text[:1].isupper() and not BIN.lookup(ch.text)[1] for ch in poss.children):
                # A name that BÍN does not have, taken for a noun and a
                # phrase in the genitive: 'Mark Webber verður fremstur'
                return
        head = heads[0]
        if any(ch.is_terminal and ch.tcat in {"töl", "to", "tala"} for ch in subj.children):
            # 'Þrjú prósent eru óákveðin'
            return
        if " " in head.text or any(c.isdigit() or c == "%" for c in head.text):
            # An amount or a percentage: '88% stofnsins', 'átján milljónir króna'
            return
        if subj.match_tag("NP-SUBJ") and "nf" not in head.all_variants:
            return
        if head.tcat == "pfn" and "hk" in head.all_variants and "et" in head.all_variants:
            # 'það' stands for many things
            return
        readings = self.nominal_readings(head)
        if not readings:
            return
        # The finite verb is in the number of the subject; if it is not,
        # the fault is not that of the complement alone. That is also so
        # where a noun of quantity has a verb in the number of what it
        # counts ('mestur hluti innréttinganna eru nútímalegar'); with a
        # verb in its own number, the complement is to follow it ('fjöldi
        # kvenna var neyddar' > 'neyddur')
        finite = min(verbs, key=lambda v: v.index or 0)
        finite_number = next((BIN_NUMBERS[n] for n in ("et", "ft") if n in finite.all_variants), "")
        if finite_number and all(number != finite_number for _, number in readings):
            return
        for lo in adjectives:
            if "nf" not in lo.all_variants or lo.index is None or lo.lemma in QUANTIFYING_ADJECTIVES:
                continue
            if getattr(self._tokens[lo.index], "error_code", ""):
                # The word has been corrected, perhaps wrongly
                continue
            if lo.index + 1 < len(self._tokens) and self._tokens[lo.index + 1].txt.lower() in {"og", "eða", "né", "en"}:
                # The adjective may be the first of two that stand with a
                # noun: 'sem er rokgjarn og eldfimur vökvi'
                continue
            entries = self.adjective_readings(lo.text)
            if entries is None:
                continue
            forms = {(e.mark.split("-")[-2], e.mark.split("-")[-1][2:]) for e in entries}
            if any((gender or g, number) in forms for gender, number in readings for g, _ in forms):
                # The form may be in the gender and number of the subject
                continue
            if relative and self.agrees_with_outer_noun(subj, forms):
                # The clause may be about a noun further to the left:
                # 'afgreiðslusalur félagsins á 2. hæð, sem prýddur er útskurði'
                continue
            if len(readings) != 1:
                continue
            gender, number = next(iter(readings))
            if number == "FT" and gender == "KK" and ("HK", "FT") in forms:
                # Men and women together: 'Foreldrar hans voru trúuð'
                continue
            if ("HK", "ET") in forms and lo.index + 1 < len(self._tokens):
                if self._tokens[lo.index + 1].txt.lower() in AFTER_IMPERSONAL_PASSIVE:
                    continue
            if ("HK", "ET") in forms and not self.is_participle_of_accusative_verb(entries):
                # The neuter singular is the form of an adjective that is
                # used as an adverb ('Ökumenn eru ekki mikið að virða það')
                # or stands with a clause, and of a participle that has no
                # subject to agree with ('Ísbúðinni hefur verið lokað',
                # where the form of the noun is that of the nominative)
                continue
            same_number = any(n == number for _, n in forms)
            if same_number and head.tcat == "no" and number == "ET":
                if gender == "KK" and any(g == "KVK" for g, _ in forms):
                    # A woman who has a title in the masculine gender:
                    # 'Ráðherra var viðstödd athöfnina'
                    continue
                if gender == "KVK" and head.lemma.split("-")[-1] in FEMININE_NOUNS_OF_PERSONS:
                    continue
            suggest = self.agreeing_form(entries, gender, number) if gender else ""
            if suggest == lo.text.lower():
                continue
            subject_text = head.tidy_text
            if suggest:
                text = "'{0}' á sennilega að vera '{1}', eins og '{2}'".format(lo.tidy_text, suggest, subject_text)
            else:
                text = "'{0}' á sennilega að vera í {1} eins og '{2}'".format(
                    lo.tidy_text, "fleirtölu" if number == "FT" else "eintölu", subject_text
                )
            self._ann.append(
                Annotation(
                    start=lo.index,
                    end=lo.index,
                    code="P_PRED_AGREEMENT",
                    text=text,
                    detail=(
                        "Lýsingarorð og lýsingarháttur sem standa með sögnunum 'vera' og 'verða' "
                        "eru í sama kyni og sömu tölu og frumlagið."
                    ),
                    original=lo.text,
                    suggest=emulate_case(suggest, template=lo.text) if suggest else None,
                )
            )

    @staticmethod
    def plural_of_verb(word: str, lemma: str, person: str) -> str:
        """The plural, in the given person ('1P', '2P', '3P'), of a verb form
        that is a finite one in the singular and nothing else. An empty
        string if the form is not such a form of the verb."""
        _, entries = BIN.lookup(word)
        # (The forms of impersonal use are the same in both numbers)
        finite = [
            e.mark.split("-")
            for e in entries
            if e.ofl == "so" and e.ord == lemma and not e.mark.startswith("OP-") and ("-FH-" in e.mark or "-VH-" in e.mark)
        ]
        if not finite or any(parts[-1] != "ET" for parts in finite):
            return ""
        for parts in finite:
            target = "-".join(parts[:-2] + [person, "FT"])
            for w in BIN.lookup_variants(word, "so", tuple(target.split("-")), lemma=lemma):
                if w.mark == target:
                    return w.bmynd
        return ""

    @staticmethod
    def number_of_verb(word: str, lemma: str, number: str) -> str:
        """The form of a finite verb in the third person in the other
        number ('ET' or 'FT') than the one it is in. An empty string if
        the form is not a finite one of that verb in one number only."""
        _, entries = BIN.lookup(word)
        finite = [
            e.mark.split("-")
            for e in entries
            if e.ofl == "so" and e.ord == lemma and not e.mark.startswith("OP-") and ("-FH-" in e.mark or "-VH-" in e.mark)
        ]
        if not finite or any(parts[-1] == number for parts in finite):
            return ""
        for parts in finite:
            if parts[-2] != "3P":
                continue
            target = "-".join(parts[:-1] + [number])
            for w in BIN.lookup_variants(word, "so", tuple(target.split("-")), lemma=lemma):
                if w.mark == target:
                    return w.bmynd
        return ""

    def number_with_fronted_subject(self, match: SimpleTree) -> None:
        """'Hækkun skatta hafa mikil áhrif': the verb is in the number of
        the noun phrase after it, so that the parser takes that one for the
        subject and the first one for an object in front. If the first one
        may be in the nominative, and the latter one is an indefinite noun
        that may be in the case of the object, the verb is in the wrong number."""
        if match.tag != "IP":
            # Not an infinitive clause: 'hann segir fólk hafa áhyggjur'
            return
        vp = next((ch for ch in match.children if ch.match_tag("VP") and not ch.is_terminal), None)
        if vp is None:
            return
        kids = [ch for ch in vp.children]
        if len(kids) < 2 or not kids[0].match_tag("NP-OBJ") or not kids[1].match_tag("VP") or kids[1].is_terminal:
            return
        obj = kids[0]
        verbs = [leaf for leaf in kids[1].descendants if leaf.is_terminal]
        if len(verbs) != 1 or verbs[0].tcat != "so":
            return
        so = verbs[0]
        subj = next((ch for ch in list(match.children) + kids[2:] if ch.match_tag("NP-SUBJ")), None)
        if subj is None or so.index is None:
            return
        if obj.span[0] != 0 or so.index != obj.span[1] + 1 or subj.span[0] != so.index + 1:
            # Only at the start of the sentence: further in, the parse is
            # less to be relied on ('til að mynda fólk hafa meiri áhyggjur')
            return
        v = set(so.all_variants)
        if "nh" in v or not ({"fh", "vh"} & v):
            return
        case = next((c for c in ("þf", "þgf") if c in v), None)
        if case is None:
            return
        # The first noun phrase: one noun with its modifiers and a phrase
        # in the genitive, all of which may be in the nominative
        words = [ch for ch in obj.children if ch.is_terminal]
        heads = [w for w in words if w.tcat == "no"]
        if len(heads) != 1 or any(w.tcat not in {"no", "lo", "fn", "gr"} for w in words):
            return
        if any(not ch.is_terminal and not ch.match_tag("NP-POSS") for ch in obj.children):
            return
        numbers: Set[str] = set()
        for w in words:
            _, entries = BIN.lookup(w.text)
            nominative = {("FT" if "FT" in e.mark else "ET") for e in entries if "NF" in e.mark}
            if not nominative:
                return
            if w is heads[0]:
                numbers = nominative
        if len(numbers) != 1:
            return
        number = next(iter(numbers))
        # The latter noun phrase: an indefinite noun that may be in the case of the object
        subj_words = [ch for ch in subj.children if ch.is_terminal]
        subj_heads = [w for w in subj_words if w.tcat == "no"]
        if len(subj_heads) != 1 or any(w.tcat not in {"no", "lo"} for w in subj_words):
            return
        head = subj_heads[0]
        if "gr" in head.all_variants or head.text[:1].isupper():
            return
        if any(not ch.is_terminal and ch.match_tag(tag) for ch in subj.children for tag in ("NP", "CP")):
            # A noun with a phrase in the genitive or a clause is a definite
            # one, and may well be the subject: 'Athygli vöktu ummæli ráðherrans'
            return
        mark = BIN_CASE_MARKS[case]
        for w in subj_words:
            _, entries = BIN.lookup(w.text)
            if not any(mark in e.mark for e in entries):
                return
        # 'hefur' is a form of 'hefja' as well, but hardly ever in a text
        suggest = self.number_of_verb(so.text.lower(), "hafa", number) or self.number_of_verb(
            so.text.lower(), so.lemma, number
        )
        if not suggest or suggest == so.text.lower():
            return
        self._ann.append(
            Annotation(
                start=so.index,
                end=so.index,
                code="P_NT_ÍTölu",
                text="Sögnin á sennilega að vera í {1}, þ.e. '{0}'".format(
                    suggest, "eintölu" if number == "ET" else "fleirtölu"
                ),
                detail="Frumlagið '{0}' er í {1} og með því á að vera sögn í {1}.".format(
                    obj.tidy_text, "eintölu" if number == "ET" else "fleirtölu"
                ),
                original=so.text,
                suggest=emulate_case(suggest, template=so.text),
            )
        )

    def number_with_persons(self, match: SimpleTree) -> None:
        """Two persons joined by 'og' are the subject of a verb in the
        plural: 'Jón og Gunna fór heim'. (Things and notions that are spoken
        of as one may have a verb in the singular, and the grammar allows
        that: 'mikil ró og friður ríkti'.)"""
        vp = next((ch for ch in match.children if ch.match_tag("VP") and not ch.is_terminal), None)
        if vp is None:
            return
        subj = next((ch for ch in match.children if ch.match_tag("NP-SUBJ")), None)
        fronted = subj is None or subj.span[0] > vp.span[0]
        if fronted:
            # The parser may take the two for an object in front of the
            # verb, and what follows the verb for its subject: 'Jón og
            # Gunna skoraði mark'
            subj = next(iter(vp.children), None)
            if subj is None or not subj.match_tag("NP-OBJ") or subj.span[0] != match.span[0]:
                return
        assert subj is not None
        persons = []
        for ch in subj.children:
            if ch.is_terminal and ch.tcat in {"person", "pfn"} and (fronted or "nf" in ch.all_variants):
                persons.append(ch)
            elif ch.tag == "C" and ch.text.lower() == "og":
                continue
            else:
                return
        if len(persons) != 2:
            return
        if fronted:
            # Both are forms of the nominative, and one of them of no other case
            only_nominative = 0
            for p in persons:
                _, entries = BIN.lookup(p.text)
                cases = {c for e in entries for c in BIN_CASE_MARKS.values() if c in e.mark}
                if "NF" not in cases:
                    return
                if cases == {"NF"}:
                    only_nominative += 1
            if not only_nominative:
                return
        if any(p.tcat == "pfn" and "hk" in p.all_variants for p in persons):
            # 'það' is not a person
            return
        # The finite verb, which is the first one of the verb phrase
        so = next(
            (
                leaf
                for ch in vp.children
                if ch.match_tag("VP") and not ch.is_terminal
                for leaf in ch.descendants
                if leaf.is_terminal and leaf.tcat == "so"
            ),
            None,
        )
        if so is None or so.index is None or so.index != subj.span[1] + 1:
            return
        # The person of the verb: the first before the second before the third
        texts = {p.text.lower() for p in persons if p.tcat == "pfn"}
        person = "1P" if "ég" in texts else "2P" if "þú" in texts else "3P"
        suggest = self.plural_of_verb(so.text.lower(), so.lemma, person)
        if not suggest or suggest == so.text.lower():
            return
        self._ann.append(
            Annotation(
                start=so.index,
                end=so.index,
                code="P_NT_ÍTölu",
                text="Sögnin á sennilega að vera í fleirtölu, þ.e. '{0}'".format(suggest),
                detail="Frumlagið '{0}' er tveir einstaklingar og með því á að vera sögn í fleirtölu.".format(
                    subj.tidy_text
                ),
                original=so.text,
                suggest=emulate_case(suggest, template=so.text),
            )
        )

    def number_with_nouns(self, match: SimpleTree) -> None:
        """Two nouns in the singular joined by 'og' are the subject of a
        verb in the singular: 'Mikil ró og friður ríkti í salnum'. This is
        common where the two are thought of as one, but the plural is the
        rule ('ríktu'), so a warning is given with the plural as a
        suggestion. Not given where the two may well be one and the same
        ('stofnandi og forstjóri félagsins er...', 'söngkonan og
        Íslandsvinurinn Bonnie Tyler er...'): for nouns of the same gender,
        with a name in the subject or with a complement that follows the verb."""
        subj = next((ch for ch in match.children if ch.match_tag("NP-SUBJ")), None)
        vp = next((ch for ch in match.children if ch.match_tag("VP") and not ch.is_terminal), None)
        if subj is None or vp is None or subj.span[0] > vp.span[0]:
            return
        nouns: List[SimpleTree] = []
        conjunctions = 0
        for ch in subj.children:
            if ch.is_terminal:
                variants = set(ch.all_variants)
                if ch.tcat == "no" and {"nf", "et"} <= variants:
                    if len(nouns) != conjunctions:
                        return
                    nouns.append(ch)
                elif ch.tcat not in {"lo", "fn", "gr", "eo"} or "ft" in variants:
                    return
            elif ch.tag == "C" and ch.text.lower() == "og":
                conjunctions += 1
            elif not ch.match_tag("NP-POSS") or any(not c.is_terminal or c.tcat != "no" for c in ch.children):
                return
        if len(nouns) != 2 or conjunctions != 1:
            return
        if any(n.text[:1].isupper() and n.index != 0 for n in nouns):
            return
        genders = [next((g for g in GENDERS if g in n.all_variants or n.cat == g), "") for n in nouns]
        if not all(genders) or genders[0] == genders[1]:
            return
        if any(ch.match_tag("NP-PRD") for ch in vp.children):
            return
        so = next(
            (
                leaf
                for ch in vp.children
                if ch.match_tag("VP") and not ch.is_terminal
                for leaf in ch.descendants
                if leaf.is_terminal and leaf.tcat == "so"
            ),
            None,
        )
        if so is None or so.index is None or so.index != subj.span[1] + 1:
            return
        # 'hefur' is a form of 'hefja' as well, but hardly ever in a text
        word = so.text.lower()
        suggest = self.plural_of_verb(word, "hafa", "3P") or self.plural_of_verb(word, so.lemma, "3P")
        if not suggest or suggest == word:
            return
        self._ann.append(
            Annotation(
                start=so.index,
                end=so.index,
                code="P_NT_ÍTölu",
                text="Sögnin ætti fremur að vera í fleirtölu, þ.e. '{0}'".format(suggest),
                detail=(
                    "Frumlagið '{0}' er tvö nafnorð tengd með 'og', og með því er sögn að jafnaði "
                    "í fleirtölu, þótt eintala sé algeng þegar orðin eru hugsuð sem ein heild.".format(subj.tidy_text)
                ),
                original=so.text,
                suggest=emulate_case(suggest, template=so.text),
                is_warning=True,
            )
        )

    def predicate_agreement_in_clause(self, match: SimpleTree) -> None:
        """Check the complement of the clause against its subject"""
        subj = next((ch for ch in match.children if ch.match_tag("NP-SUBJ")), None)
        for vp in match.children:
            if not vp.match_tag("VP") or vp.is_terminal:
                continue
            clause_subj = subj or next((ch for ch in vp.children if ch.match_tag("NP-SUBJ")), None)
            if clause_subj is not None:
                self.predicate_agreement(clause_subj, vp)

    def predicate_agreement_in_relative_clause(self, match: SimpleTree) -> None:
        """Check the complement of a relative clause against the noun
        phrase that the clause is about: 'bókin sem var skrifaður'"""
        for cp in match.children:
            if not cp.match_tag("CP-REL"):
                continue
            if not any(ch.tag == "C" and ch.text.lower() == "sem" for ch in cp.children):
                # 'þar sem svartir voru ekki í minnihluta'
                continue
            for ip in cp.children:
                if not ip.match_tag("IP"):
                    continue
                if any(ch.match_tag("NP-SUBJ") for ch in ip.descendants if not ch.is_terminal):
                    # The clause has a subject of its own
                    continue
                for vp in ip.children:
                    if vp.match_tag("VP") and not vp.is_terminal:
                        self.predicate_agreement(match, vp, relative=True)

    def doubledefinite(self, match: SimpleTree) -> None:
        """A definite noun appears with a definite pronoun,
        e.g. 'þessi maðurinn'"""
        no = match.first_match("no_gr")
        if no is None:
            return
        fn = match.first_match("fn")
        if fn is None:
            return
        fn_lemma = fn.lemma
        if fn_lemma not in {"sá", "þessi"}:
            return
        if fn.text.lower() in PERSONAL_PRONOUN_FORMS:
            # 'þau hjónin', 'þeir bræðurnir' are a personal pronoun and a noun
            # in apposition, and with 'það' the next word is more often
            # something else than a noun ('það orðið of seint', 'það metið')
            return
        first, last = fn.index, no.index
        if first is None or last is None or first >= last:
            return
        # The words from the pronoun to the noun: nothing but adjectives
        # and numbers may stand between them ('þessi stóri maðurinn')
        leaves = [
            node for node in match.descendants if node.is_terminal and node.index is not None and first <= node.index <= last
        ]
        if len(leaves) != last - first + 1 or any(node.tcat not in ADJECTIVE_LIKE for node in leaves[1:-1]):
            return
        # They are to agree in case and number
        if not (set(fn.all_variants) & set(no.all_variants) & ALL_CASES) or not (
            set(fn.all_variants) & set(no.all_variants) & {"et", "ft"}
        ):
            return
        no_lemma = no.lemma
        if no_lemma in TIME_NOUNS or (fn_lemma == "sá" and no_lemma in DEFINITE_AFTER_SÁ):
            # 'í þetta skiptið', 'þessa dagana', 'það árið' and 'taka þann
            # kostinn að...' are established usage
            return
        _, entries = BIN.lookup(no.text)
        if not entries or any(e.ofl not in GENDERS or not e.mark.endswith("gr") for e in entries):
            # The word is not a definite noun and nothing else ('þessum keppnum'
            # is a form of 'keppni', 'sú minnsta síðan' is not about a page)
            return
        variants = set(no.all_variants)
        variants.discard("gr")
        variants.discard(no.cat)  # all_variants for no_ terminals includes the gender
        variants.add("nogr")
        v = BIN.lookup_variants(no_lemma, no.cat, tuple(variants))
        if not v:
            return
        suggest_noun = v[0].bmynd.replace("-", "")
        original = " ".join(node.text for node in leaves)
        suggest = " ".join([node.text for node in leaves[:-1]] + [suggest_noun])
        if suggest == original:
            # No need to annotate, no changes were made
            return
        text = f"Hér ætti annaðhvort að sleppa '{fn.tidy_text}' eða " f"breyta '{no.tidy_text}' í '{suggest_noun}'."
        detail = (
            "Hér er notuð tvöföld ákveðni, þ.e. ábendingarfornafn á undan "
            "nafnorði með greini. Það er ekki í samræmi við viðtekinn málstaðal."
        )
        self._ann.append(
            Annotation(
                start=first,
                end=last,
                code="P_DOUBLE_DEFINITE",
                text=text,
                detail=detail,
                original=original,
                suggest=suggest,
            )
        )

    def plursub(self, kind: str, match: SimpleTree) -> None:
        """Subject is singular in meaning grammatically, e.g. '40.000 manns', 'meirihluti'"""
        # Check if verb is singular
        ip = match.enclosing_tag("IP")
        if ip is None:
            return
        vp = ip.first_match("VP > so_et")
        if vp is None:
            return
        so = vp.first_match("so")
        if so is None:
            return
        no = match.first_match("no_ft")
        if no is None:
            return
        start, end = so.span
        variants = set(so.all_variants) - {"et"}
        variants.add("ft")
        so_text = so.text.lower()
        suggest = PatternMatcher.get_wordform(so_text, so.lemma, so.cat, variants)
        if not suggest or suggest == so_text:
            return
        text = f"Hér er réttara að nota fleirtölu " f"sagnarinnar '{so.lemma}', þ.e. '{suggest}'."
        if kind == "GEN":
            nogen = match.first_match("NP-POSS > { no_ft_ef }")
            if nogen is None:
                return
            detail = f"Þrátt fyrir að eignarfallsliðurinn '{nogen.lemma}' sé eintölumerkingar er aðalnafnliðurinn '{no.lemma}' frumlagið og stjórnar tölu sagnarinnar '{so.lemma}'."
        elif kind == "QUANT":
            detail = f"Fleirtölunafnorðið '{no.lemma}' hefur eintölumerkingu en er málfræðilega fleirtala og sögnin '{so.lemma}' á því að standa í fleirtölu."
        else:
            return

        generic = frozenset(("P_NT_ÍTölu", "P_NT_FjöldiHluti"))  # TODO update list
        # This is more precise, we want to delete the more generic one
        for ann in self._ann:
            if ann.code in generic and ann.start == start and ann.end == end:
                self._ann.remove(ann)
        suggest = emulate_case(suggest, template=so.text)
        if suggest == so.tidy_text:
            # No need to annotate, no changes were made
            return
        self._ann.append(
            Annotation(
                start=start,
                end=end,
                code="P_PLURSUB_" + kind,
                text=text,
                detail=detail,
                original=so.tidy_text,
                suggest=suggest,
            )
        )

    def singsub(self, kind: str, match: SimpleTree) -> None:
        """Subject is plural in meaning but singular grammatically, e.g. 'Hluti ferðamanna', 'tvíeykið X og Y"""
        # Check if verb is plural
        ip = match.enclosing_tag("IP")
        if ip is None:
            return
        vp = ip.first_match("VP > so_ft")
        if vp is None:
            return
        so = vp.first_match("so")
        if so is None:
            return
        no = match.first_match("no_et")
        if no is None:
            return
        start, end = so.span
        variants = set(so.all_variants) - {"ft"}
        variants.add("et")
        so_text = so.text.lower()
        suggest = PatternMatcher.get_wordform(so_text, so.lemma, so.cat, variants)
        if not suggest or suggest == so_text:
            return
        text = f"Hér er réttara að nota eintölu " f"sagnarinnar '{so.lemma}', þ.e. '{suggest}'."
        if kind == "GEN":
            nogen = match.first_match("NP-POSS > { no_ft_ef }")
            if nogen is None:
                return
            detail = f"Þrátt fyrir að eignarfallsliðurinn '{nogen.lemma}' sé fleirtölumerkingar er aðalnafnliðurinn '{no.lemma}' frumlagið og stjórnar tölu sagnarinnar '{so.lemma}'."
        elif kind == "QUANT":
            detail = f"Eintölunafnorðið '{no.lemma}' hefur fleirtölumerkingu en er málfræðilega eintala og sögnin '{so.lemma}' á því að standa í eintölu."
        elif kind == "AF":
            noaf = match.first_match("PP >> { no_ft_þgf }")
            if noaf is None:
                return
            detail = (
                f"Tala sagnarinnar '{so.lemma}' stjórnast af tölu '{no.lemma}', ekki '{noaf.lemma}' í forsetningarlið."
            )
        else:
            return

        generic = frozenset(("P_NT_ÍTölu", "P_NT_FjöldiHluti"))
        # This is more precise, we want to delete the more generic one
        for ann in self._ann:
            if ann.code in generic and ann.start == start and ann.end == end:
                self._ann.remove(ann)
        if suggest == so.tidy_text:
            # No need to annotate, no changes were made
            return
        self._ann.append(
            Annotation(
                start=start,
                end=end,
                code="P_SINGSUB_" + kind,
                text=text,
                detail=detail,
                original=so.text,
                suggest=emulate_case(suggest, template=so.text),
            )
        )

    def né(self, match: SimpleTree) -> None:
        c = match.first_match("'né'")
        if c is None:
            return
        start, end = c.span[0], c.span[1]
        if match.root.first_match("'hvorki'") is not None or "eitt né neitt" in match.root.text:
            # Check to see if VillaNé (P_NT_Né) has been activated
            # and should be deleted
            for ann in self._ann:
                if ann.code == "P_NT_Né" and ann.start == start and ann.end == end:
                    self._ann.remove(ann)
            return

        for ann in self._ann:
            if ann.code == "P_NT_Né" and ann.start == start and ann.end == end:
                # We have already annotated the error, no need to do it twice
                return
        correction = "eða"
        text = "'né' gæti átt að vera 'eða'"
        detail = (
            "'né' er hluti af margorða samtengingunni 'hvorki né' en getur ekki staðið eitt og sér sem aukatenging."
        )
        self._ann.append(
            Annotation(
                start=start,
                end=end,
                code="P_Né",
                text=text,
                detail=detail,
                original="né",
                suggest=correction,
            )
        )

    def missing_word(self, entry: MissingWord, match: SimpleTree) -> None:
        """Suggest the word that is missing from a phrase in MISSING_WORDS"""
        start, end = match.span
        before = match.first_match(entry.before) if entry.before else match
        if before is None:
            return
        # The index of the token that the word goes in front of
        ix = before.span[0]
        if any(self._tokens[i].txt.lower() == entry.word for i in (ix - 1, ix) if i >= 0):
            # The word is there, in front of the phrase ('upp' as an adverb
            # of the clause) or as the first word of it
            return
        word = entry.word
        rest = self.span_text(ix, end)
        if ix == start and rest[:1].isupper() and next(before.leaves).lemma[:1].islower():
            # The phrase starts a sentence, and now the word does
            word, rest = word.capitalize(), rest[0].lower() + rest[1:]
        suggest = correct_spaces(" ".join(filter(None, (self.span_text(start, ix - 1), word, rest))))
        self._ann.append(
            Annotation(
                start=start,
                end=end,
                code="P_MISSING_WORD",
                text=f"Hér gæti vantað orðið '{entry.word}': '{suggest}'",
                detail=entry.detail,
                original=self.span_text(start, end),
                suggest=suggest,
                is_warning=True,
            )
        )

    def add_pattern(self, p: PatternTuple) -> None:
        """Validates and adds a pattern to the class global pattern list"""
        _, pattern, _, ctx = p
        if "%" in pattern:
            assert ctx is not None, "Missing context for pattern with %macro"
        else:
            assert ctx is None, "Unnecessary context given for pattern with no %macro"
        self.PATTERNS.append(p)

    def create_patterns(self) -> None:
        """Initialize the list of patterns and handling functions"""

        # Access the dictionary of verb+preposition attachment errors
        # from the settings (actually from the reynir settings),
        # read from config/Verbs.conf
        prep_errors = VerbErrors.PREPOSITIONS_ERRORS

        # Build a set of verbs with common af/að errors
        verbs_af: Set[str] = set()
        verbs_að: Set[str] = set()

        for verb, d in prep_errors.items():
            if "_" in verb:
                # At this point, we're not interested in composites ('birgja_sig' etc.)
                continue

            spec = d.get("af")
            if spec is not None:
                # Decipher the error specification from config/Verbs.conf
                a = spec.split(", ")
                if len(a) >= 2 and a[0] == "PP":
                    a = a[1].split()
                    if len(a) == 2 and a[0] == "/að" and a[1] == "þgf":
                        # Found a verb that has a correction from 'af' to 'að'
                        verbs_af.add(verb)
                continue

            spec = d.get("að")
            if spec is not None:
                # Decipher the error specification from config/Verbs.conf
                a = spec.split(", ")
                if len(a) >= 2 and a[0] == "PP":
                    a = a[1].split()
                    if len(a) == 2 and a[0] == "/af" and a[1] == "þgf":
                        # Found a verb that has a correction from 'að' to 'af'
                        verbs_að.add(verb)
                continue

        if verbs_af:
            # Create matching patterns with a context that catches the af/að verbs.

            # The following context dictionary defines a resolver function for the
            # '%verb' macro. This function returns True if the potentially matching
            # tree node refers to a lemma that is one of the að/af verbs, and that verb
            # does not have arguments (i.e. it doesn't have 1 or 2 arguments; it may
            # have none or 0). An example is a 'so_0_gm_fh_nt' terminal matching the
            # verb 'leita'.

            # Note that we use the own_lemma_mm property instead of own_lemma. This
            # means that the lambda condition matches middle voice stem forms,
            # such as 'dást' instead of 'dá'.
            self.ctx_af = {
                "verb": lambda tree: (tree.own_lemma_mm in verbs_af and not (set(tree.variants) & {"1", "2"}))
            }
            # Catch sentences such as 'Jón leitaði af kettinum'
            self.add_pattern(
                (
                    verbs_af,  # Trigger lemma for this pattern
                    'VP > { VP >> { %verb } PP >> { P > { "af" } } }',
                    self.wrong_preposition_af,
                    self.ctx_af,
                )
            )
            # Catch sentences such as 'Vissulega er hægt að brosa af þessu',
            # 'Friðgeir var leitandi af kettinum í allan dag'
            self.add_pattern(
                (
                    verbs_af,  # Trigger lemma for this pattern
                    '. > { (NP-PRD | IP-INF) > { VP > { %verb } } PP >> { P > { "af" } } }',
                    self.wrong_preposition_af,
                    self.ctx_af,
                )
            )
            # Catch "Það sem Jón spurði ekki af...", "Jón spyr (ekki) af því."
            #    self.add_pattern(
            #        (
            #            "spyrja",  # Trigger lemma for this pattern
            #            "IP > { VP >> { 'spyrja' } ADVP > { 'af' } }",
            #            self.wrong_preposition_af,
            #            self.ctx_af,
            #        )
            #    )
            self.add_pattern(
                (
                    "spyrja",  # Trigger lemma for this pattern
                    "VP > { VP > { 'spyrja' } ADVP > { \"af\" } }",
                    self.wrong_preposition_spyrja_af,
                    None,
                )
            )
            # Catch "Jón spyr af því."
            #    self.add_pattern(
            #        (
            #            "spyrja",  # Trigger lemma for this pattern
            #            "IP > { VP >> { 'spyrja' } PP > { 'af' } }",
            #            self.wrong_preposition_af,
            #            None,
            #        )
            #    )
            # Catch "...vegna þess að dýr leita af öðrum smærri dýrum."
            self.add_pattern(
                (
                    "leita",  # Trigger lemma for this pattern
                    "VP > { PP >> { 'leita' } PP > 'af' }",
                    self.wrong_preposition_af,
                    None,
                )
            )

            # Catch "Þetta er mesta vitleysa sem ég hef orðið vitni af", "Hún varð vitni af því þegar kúturinn sprakk"
            self.add_pattern(
                (
                    "vitni",  # Trigger lemma for this pattern
                    "VP > { VP > { ('verða'|'vera') } NP > { \"vitni\" } ADVP > \"af\" }",
                    self.wrong_preposition_vitni_af,
                    None,
                )
            )
            # Catch "Hún gerði grín af því.", "Þetta er mesta vitleysa sem ég hef gert grín af.", "...og gerir grín af sjálfum sér."
            self.add_pattern(
                (
                    "grín",  # Trigger lemma for this pattern
                    # "IP",
                    "VP > { NP > { 'grín' } ( PP|ADVP ) > { \"af\" } }",
                    self.wrong_preposition_grin_af,
                    None,
                )
            )
            # Catch "Hann leiðir (ekki) líkur af því.", "Hann hefur aldrei leitt líkur af því."
            self.add_pattern(
                (
                    "leiða",  # Trigger lemma for this pattern
                    "VP > { VP > { 'leiða' } NP > { ('líkur' | 'rök' | 'rak') } PP > { \"af\" } }",
                    self.wrong_preposition_leida_af,
                    None,
                )
            )
            # Catch "Tíminn markar upphaf af því."
            self.add_pattern(
                (
                    "upphaf",  # Trigger lemma for this pattern
                    "VP > { VP > { 'marka' } NP-OBJ > { 'upphaf' PP > { 'af' } } }",
                    self.wrong_preposition_marka_af,
                    None,
                )
            )
            # Catch "Það markar ekki upphaf af því."
            self.add_pattern(
                (
                    frozenset(("upphafinn", "upphaf")),  # Trigger lemma for this pattern
                    "VP > { VP > { 'marka' } NP > { ('upphafinn'|'upphaf') } PP > { 'af' } }",
                    self.wrong_preposition_marka_af,
                    None,
                )
            )
            # Catch "Það markar upphaf af því."
            self.add_pattern(
                (
                    "upphaf",  # Trigger lemma for this pattern
                    "VP > { VP > { VP > { 'marka' } NP-SUBJ > { 'upphaf' } } PP > { 'af' } }",
                    self.wrong_preposition_marka_af,
                    None,
                )
            )
            #    self.add_pattern(
            #        (
            #            "upphefja",  # Trigger lemma for this pattern
            #            "IP",
            #            self.wrong_preposition_marka_af,
            #            None,
            #        )
            #    )
            # Catch "Það hefur ekki markað upphafið af því."
            self.add_pattern(
                (
                    "upphefja",  # Trigger lemma for this pattern
                    "VP > { NP > { 'markaður' } VP > { 'upphefja' } PP > { 'af' } }",
                    self.wrong_preposition_marka_af,
                    None,
                )
            )
            # Catch "Jón leggur hann (ekki) af velli.", "Jón hefur (ekki) lagt hann af velli."
            self.add_pattern(
                (
                    frozenset(("völlur", "vell", "velli")),  # Trigger lemmas for this pattern
                    'VP > { VP > { \'leggja\' } PP > { P > { "af" } NP > { "velli" } } }',
                    self.wrong_preposition_leggja_af,
                    None,
                )
            )
            # Catch "Jón kann það (ekki) utan af."
            self.add_pattern(
                (
                    "kunna",  # Trigger lemma for this pattern
                    "VP > { VP > { 'kunna' } ADVP > { 'utan' } ADVP > { 'af' } }",
                    self.wrong_preposition_utan_af,
                    None,
                )
            )
            # Catch "Honum varð af ósk sinni."
            self.add_pattern(
                (
                    "ósk",  # Trigger lemma for this pattern
                    "(S-MAIN | IP) > { VP > { 'verða' } PP > { 'af' NP > { 'ósk' } } }",
                    self.wrong_preposition_verða_af,
                    None,
                )
            )
            # Catch "...en varð ekki af ósk sinni."
            self.add_pattern(
                (
                    "ósk",  # Trigger lemma for this pattern
                    "IP > { VP > { VP > { 'verða' } PP > { P > { 'af' } NP > { 'ósk' } } } }",
                    self.wrong_preposition_verða_af,
                    None,
                )
            )
            # Catch "Ég varð (ekki) uppvís af athæfinu.", "Hann hafði (ekki) orðið uppvís af því."
            self.add_pattern(
                (
                    "uppvís",  # Trigger lemma for this pattern
                    "VP > { VP > { 'verða' } NP > { 'uppvís' } PP > { 'af' } }",
                    self.wrong_preposition_uppvis_af,
                    None,
                )
            )

        if verbs_að:
            # Create matching patterns with a context that catches the að/af verbs.
            self.ctx_að = {
                "verb": lambda tree: (tree.own_lemma_mm in verbs_að and not (set(tree.variants) & {"1", "2"}))
            }
            # Catch sentences such as 'Jón heillaðist að kettinum'
            self.add_pattern(
                (
                    verbs_að,  # Trigger lemmas for this pattern
                    'VP > { VP >> { %verb } PP >> { P > { "að" } } }',
                    self.wrong_preposition_að,
                    self.ctx_að,
                )
            )
            # Catch sentences such as 'Vissulega er hægt að heillast að þessu'
            self.add_pattern(
                (
                    verbs_að,  # Trigger lemma for this pattern
                    '(NP-PRD | IP-INF) > { VP > { %verb } } PP >> { P > { "að" } }',
                    self.wrong_preposition_að,
                    self.ctx_að,
                )
            )
            # Catch "Þetta er fallegasta kona sem ég hef orðið heillaður að"
            self.add_pattern(
                (
                    "heilla",  # Trigger lemma for this pattern
                    "VP > { VP > [ .* ('verða' | 'vera') ] NP-PRD > [ .* 'heilla' .* ADVP > { \"að\" } ] }",
                    self.wrong_preposition_heillaður_að,
                    None,
                )
            )
            # Catch "Ég hef lengi verið heillaður að henni."
            self.add_pattern(
                (
                    "heilla",  # Trigger lemma for this pattern
                    "NP > { NP >> { 'heilla' } PP > { 'að' } }",
                    self.wrong_preposition_heillaður_að,
                    None,
                )
            )
            # Catch "Ég er (ekki) hluti að heildinni.", "Við höfum öll verið hluti að heildinni."
            self.add_pattern(
                (
                    "hluti",  # Trigger lemma for this pattern
                    "VP > { NP > { 'hluti' } PP > { \"að\" } }",
                    # "VP > { VP > { 'vera' NP-PRD > { 'hluti' } } PP > { 'að' } }",
                    self.wrong_preposition_hluti_að,
                    None,
                )
            )
            # Catch "Þeir sögðu að ég hefði verið hluti að heildinni."
            self.add_pattern(
                (
                    "hluti",  # Trigger lemma for this pattern
                    "NP > { 'hluti' PP > { \"að\" } }",
                    self.wrong_preposition_hluti_að,
                    None,
                )
            )
            # Catch "Þeir sögðu að ég hefði verið hluti að heildinni."  # Two patterns to catch the same sentence due to variable parsing
            self.add_pattern(
                (
                    "hluti",  # Trigger lemma for this pattern
                    "VP > { CP >> { 'hluti' } PP > { \"að\" } }",
                    self.wrong_preposition_hluti_að,
                    None,
                )
            )
            # Catch "Ég hef (ekki) áhyggjur að honum.", "Ég hef áhyggjur að því að honum líði illa."
            self.add_pattern(
                (
                    "áhyggja",  # Trigger lemma for this pattern
                    "VP > { NP > { 'áhyggja' } PP > { \"að\" } }",
                    # "VP > { VP >> { 'áhyggja' } PP > { 'að' } }",
                    self.wrong_preposition_ahyggja_að,
                    None,
                )
            )
            # Catch "Ég hafði ekki lagt mikið að mörkum."
            self.add_pattern(
                (
                    frozenset(("mörk", "mark")),  # Trigger lemmas for this pattern
                    'VP > { VP >> { \'leggja\' } PP > { "að" "mörkum" } }',
                    self.wrong_preposition_að_mörkum,
                    None,
                )
            )
            # Catch "Jón hefur látið gott að sér leiða."
            # self.add_pattern(
            #    (
            #        "leiða",  # Trigger lemma for this pattern
            #        "VP > { VP > { 'láta' } PP > { P > \"að\" } VP > { 'leiða' } }",
            #        self.wrong_preposition_að_leiða,
            #        None,
            #    )
            # )
            # Catch "Ég lét gott að mér leiða."
            self.add_pattern(
                (
                    "leiða",  # Trigger lemma for this pattern
                    'VP > [ .* VP > { \'láta\' } NP ("að mér"|"að þér"|"að sér") \'leiða\']',
                    self.wrong_preposition_að_leiða,
                    None,
                )
            )
            # Catch "Ég lét (ekki) gott að mér leiða." (In case of different parse)
            self.add_pattern(
                (
                    "leiður",  # Trigger lemma for this pattern
                    'VP > [ VP > [ .* \'láta\' .* ] NP > [ .* "gott" .* ] PP > [ "að" NP > [ ("mér"|"þér"|"sér"|"okkur") ] "leiða" ] ]',
                    self.wrong_preposition_að_leiða,
                    None,
                )
            )
            # Catch "Hann lét (ekki) gott að sér leiða"
            self.add_pattern(
                (
                    "leiða",  # Trigger lemma for this pattern
                    'VP > [ VP > [ .* \'láta\' .* ] .* NP > [ .* "gott" .* ] PP > [ "að" NP > [ ("mér"|"þér"|"sér"|"okkur") ] ] VP > { \'leiða\' } ]',
                    self.wrong_preposition_að_leiða,
                    None,
                )
            )
            # Catch "...lét ég (ekki) gott að mér leiða"
            self.add_pattern(
                (
                    "leiða",  # Trigger lemma for this pattern
                    'VP > [ VP > [ .* \'láta\' .* ] .* IP > [ NP > [ .* "gott" PP > [ "að" NP > [ ("mér"|"þér"|"sér"|"okkur") ] ] ] VP > { \'leiða\' } ] ]',
                    self.wrong_preposition_að_leiða,
                    None,
                )
            )
            self.add_pattern(
                (
                    frozenset(("leiða", "leiður")),  # Trigger lemma for this pattern (probably a wrong parse)
                    'VP > [ .* \'láta\' .* NP-OBJ > [ .* "gott" .* ("að mér leiða" | "að sér leiða" | "að þér leiða") ] ]',
                    self.wrong_preposition_að_leiða,
                    None,
                )
            )
            self.add_pattern(
                (
                    frozenset(("leiða", "leiður")),  # Trigger lemma for this pattern (probably a wrong parse)
                    'VP > { IP-INF > { "að" "láta" } NP-PRD > { "gott" } PP > [ "að" ( "mér" | "þér" | "sér" ) "leiða" ] }',
                    self.wrong_preposition_að_leiða,
                    None,
                )
            )
            # Catch "Hún á/fær/hlýtur (ekki) heiðurinn að þessu.", "Hún hafði (ekki) fengið/hlotið heiðurinn að þessu." ÞA: Including 'eiga' here causes double annotation
            self.add_pattern(
                (
                    "heiður",  # Trigger lemma for this pattern
                    (
                        "( "
                        "VP > [ VP-AUX? .* VP > { ( 'fá'|'hljóta' ) } .* NP-OBJ > { 'heiður' PP > { P > { 'að' } NP } } ] "
                        "| "
                        "VP > [ VP-AUX? .* VP > { ( 'fá'|'hljóta' ) } .* NP-OBJ > { 'heiður' } PP > { P > { 'að' } NP } ] "
                        ") "
                    ),
                    self.wrong_preposition_heiður_að,
                    None,
                )
            )
            # Catch "Hún á (ekki) mikið/fullt/helling/gommu... að börnum."
            self.add_pattern(
                (
                    "eiga",  # Trigger lemma for this pattern
                    (
                        "( "
                        "VP > [ VP-AUX? .* VP > { 'eiga' } .* NP-OBJ PP > { P > { 'að' } NP } ] "
                        "| "
                        "VP > [ VP-AUX? .* VP > { 'eiga' } .* NP-OBJ > { PP > { P > { 'að' } NP } } ] "
                        ") "
                    ),
                    self.wrong_preposition_eiga_að,
                    None,
                )
            )
            # Catch "Hún á (ekki) lítið að börnum."
            self.add_pattern(
                (
                    "eiga",  # Trigger lemma for this pattern
                    "VP > { VP > { 'eiga' } ADVP > { 'lítið' } PP > { P > { 'að' } NP } }",
                    self.wrong_preposition_eiga_að,
                    None,
                )
            )
            # Catch "Það er (ekki) til mikið að þessu."
            self.add_pattern(
                (
                    "vera",  # Trigger lemma for this pattern
                    "VP > { VP > { 'vera' } NP > { NP >> { 'til' } PP > { 'að' } } }",
                    self.wrong_preposition_vera_til_að,
                    None,
                )
            )
            # Catch "Mikið er til að þessu."
            self.add_pattern(
                (
                    "vera",  # Trigger lemma for this pattern
                    "( S|VP ) > { NP VP > { 'vera' } ADVP > { 'til' } PP > { 'að' } }",
                    self.wrong_preposition_vera_til_að,
                    None,
                )
            )
            # Catch "Ekki er mikið til að þessu."
            self.add_pattern(
                (
                    "vera",  # Trigger lemma for this pattern
                    "VP > { VP > { 'vera' } ADVP > { 'til' } PP > { 'að' } }",
                    self.wrong_preposition_vera_til_að,
                    None,
                )
            )
            # Catch "Hún hefur (ekki) gagn að þessu.", "Hún hefur (ekki) haft gagn að þessu."
            self.add_pattern(
                (
                    "gagn",  # Trigger lemma for this pattern
                    "VP > { NP > { 'gagn' } PP > { \"að\" } }",
                    self.wrong_preposition_gagn_að,
                    None,
                )
            )
            # Catch "Hvaða gagn hef ég að þessu?"
            self.add_pattern(
                (
                    "gagn",  # Trigger lemma for this pattern
                    "S > { NP > { 'gagn' } IP > { VP > { VP > { 'hafa' } PP > { 'að' } } } }",
                    self.wrong_preposition_gagn_að,
                    None,
                )
            )
            # Catch "Fréttir bárust (ekki) að slysinu."
            self.add_pattern(
                (
                    "frétt",  # Trigger lemma for this pattern
                    "( IP|VP ) > { NP > { 'frétt' } VP > { PP > { P > { 'að' } } } }",
                    self.wrong_preposition_frettir_að,
                    None,
                )
            )
            # Catch "Það bárust (ekki) fréttir að slysinu."
            self.add_pattern(
                (
                    "frétt",  # Trigger lemma for this pattern
                    "NP > { 'frétt' PP > { P > { 'að' } } }",
                    self.wrong_preposition_frettir_að,
                    None,
                )
            )
            # Catch "Hætta stafar (ekki) að þessu.", "Hætta hefur (ekki) stafað að þessu."
            self.add_pattern(
                (
                    "stafa",  # Trigger lemma for this pattern
                    "VP > { VP >> { 'stafa' } ( PP|ADVP ) > { 'að' } }",
                    self.wrong_preposition_stafa_að,
                    None,
                )
            )
            # Catch "Hún er (ekki) ólétt af sínu þriðja barni.", "Hún hefur (ekki) verið ólétt af sínu þriðja barni."
            self.add_pattern(
                (
                    "óléttur",  # Trigger lemma for this pattern
                    "VP > { NP > { 'óléttur' } PP > { 'af' } }",
                    self.wrong_preposition_ólétt_af,
                    None,
                )
            )
            # Catch "Hún heyrði að lausa starfinu.", "Hún hefur (ekki) heyrt að lausa starfinu."
            self.add_pattern(
                (
                    "heyra",  # Trigger lemma for this pattern
                    "( "
                    "VP > { VP >> { 'heyra' } PP > { 'að' } }"
                    "| "
                    "VP > [ VP > { 'heyra' } .* NP > { PP > { 'að' } } .* ]"
                    ") ",
                    self.wrong_preposition_heyra_að,
                    None,
                )
            )
            # Catch "Ég hef (ekki) gaman að henni.", "Ég hef aldrei haft gaman að henni."
            self.add_pattern(
                (
                    "gaman",  # Trigger lemma for this pattern
                    "( "
                    "VP > { VP > { 'hafa' } NP > { 'gaman' } PP > { 'að' } }"
                    "| "
                    "VP > [ .* VP > { 'hafa' } .* NP > { 'gaman' PP > { 'að' } } .* ]"
                    ")",
                    self.wrong_preposition_hafa_gaman_að,
                    None,
                )
            )
            # Catch "Ég var valinn að henni.", "Ég hafði (ekki) verið valinn að henni."
            self.add_pattern(
                (
                    "velja",  # Trigger lemma for this pattern
                    "VP > { VP > { 'velja' } PP > { 'að' } }",
                    # "NP-PRD > { NP-PRD > { 'velja' } PP > { 'að' } }",
                    self.wrong_preposition_valinn_að,
                    None,
                )
            )
            # Catch "Ég var ekki valinn að henni.", "Þau voru sérstaklega valin að stjórninni."
            self.add_pattern(
                (
                    "valinn",  # Trigger lemma for this pattern
                    "VP > { NP > { 'valinn' } PP > { 'að' } }",
                    self.wrong_preposition_valinn_að,
                    None,
                )
            )

        # Verbs used wrongly with particular nouns
        def wrong_noun(nouns: FrozenSet[str], tree: SimpleTree) -> bool:
            """Context matching function for the %noun macro in combinations
            of verbs and their noun objects"""
            lemma = tree.own_lemma
            if not lemma:
                # The passed-in tree node is probably not a terminal
                return False
            try:
                case = (set(tree.variants) & ALL_CASES).pop()
            except KeyError:
                return False
            return (lemma + "_" + case) in nouns

        NOUNS_01: FrozenSet[str] = frozenset(
            [
                "ósigur_þf",
                "hnekkir_þf",
                "álitshnekkir_þf",
                "afhroð_þf",
                "bani_þf",
                "færi_ef",
                "boð_ef",
                "átekt_ef",
            ]
        )
        # The macro %verb expands to "@'bjóða'" which matches terminals
        # whose corresponding token has a meaning with the 'bjóða' lemma.
        # The macro %noun is resolved by calling the function wrong_noun()
        # with the potentially matching tree node as an argument.
        self.ctx_verb_01 = {"verb": "@'bjóða'", "noun": partial(wrong_noun, NOUNS_01)}
        self.add_pattern(
            (
                "bjóða",  # Trigger lemma for this pattern
                "VP > { VP > { %verb } NP-OBJ >> { %noun } }",
                lambda match: self.wrong_verb_use(
                    match,
                    "bíða",
                    self.ctx_verb_01,
                ),
                self.ctx_verb_01,
            )
        )

        NOUNS_02: FrozenSet[str] = frozenset(["haus_þgf", "þvottur_þgf"])
        self.ctx_verb_02 = {"verb": "@'hegna'", "noun": partial(wrong_noun, NOUNS_02)}
        self.add_pattern(
            (
                "hegna",  # Trigger lemma for this pattern
                "VP > { VP > { %verb } NP-OBJ >> { %noun } }",
                lambda match: self.wrong_verb_use(
                    match,
                    "hengja",
                    self.ctx_verb_02,
                ),
                self.ctx_verb_02,
            )
        )

        # 'af' incorrectly used with particular nouns
        def wrong_noun_af(nouns: FrozenSet[str], tree: SimpleTree) -> bool:
            """Context matching function for the %noun macro in combination
            with 'af'"""
            lemma = tree.own_lemma
            if not lemma:
                # The passed-in tree node is probably not a terminal
                return False
            try:
                case = (set(tree.variants) & {"nf", "þf", "þgf", "ef"}).pop()
            except KeyError:
                return False
            return (lemma + "_" + case) in nouns

        NOUNS_AF: FrozenSet[str] = frozenset(("beiðni_þgf", "siður_þgf", "tilefni_þgf", "fyrirmynd_þgf"))
        # The macro %noun is resolved by calling the function wrong_noun_af()
        # with the potentially matching tree node as an argument.
        self.ctx_noun_af = {"noun": partial(wrong_noun_af, NOUNS_AF)}
        af_lemmas = set(n.split("_")[0] for n in NOUNS_AF)
        self.add_pattern(
            (
                af_lemmas,  # Trigger lemmas for this pattern
                "PP > { P > { 'af' } NP > { %noun } }",
                lambda match: self.wrong_af_use(match, self.ctx_noun_af),
                self.ctx_noun_af,
            )
        )

        NOUNS_AF_OBJ: FrozenSet[str] = frozenset(
            [
                "aðgangur_þf",
                "aðgangur_nf",
                "drag_nf",
                "drag_þf",
                "grunnur_nf",
                "grunnur_þf",
                "hugmynd_nf",
                "hugmynd_þf",
                "leit_nf",
                "leit_þf",
                "dauðaleit_nf",
                "dauðaleit_þf",
                "lykill_nf",
                "lykill_þf",
                "uppskrift_nf",
                "uppskrift_þf",
                # "grín_þf"
            ]
        )
        # The macro %noun is resolved by calling the function wrong_noun_af()
        # with the potentially matching tree node as an argument.
        self.ctx_noun_af_obj = {"noun": partial(wrong_noun_af, NOUNS_AF_OBJ)}
        af_lemmas = set(n.split("_")[0] for n in NOUNS_AF_OBJ)
        self.add_pattern(
            (
                af_lemmas,  # Trigger lemmas for this pattern
                "NP > { %noun PP > { P > { 'af' } } }",
                lambda match: self.wrong_af_use(match, self.ctx_noun_af_obj),
                self.ctx_noun_af_obj,
            )
        )
        self.add_pattern(
            (
                af_lemmas,  # Trigger lemmas for this pattern
                "VP > { VP >> { %noun } PP > { P > { 'af' } } }",
                lambda match: self.wrong_af_use(match, self.ctx_noun_af_obj),
                self.ctx_noun_af_obj,
            )
        )
        self.add_pattern(
            (
                af_lemmas,  # Trigger lemmas for this pattern
                "VP > { PP > { NP > %noun } PP > { 'af' } }",
                lambda match: self.wrong_af_use(match, self.ctx_noun_af_obj),
                self.ctx_noun_af_obj,
            )
        )

        def wrong_noun_að(nouns: Set[str], tree: SimpleTree) -> bool:
            """Context matching function for the %noun macro in combination
            with 'að'"""
            lemma = tree.own_lemma
            if not lemma:
                # The passed-in tree node is probably not a terminal
                return False
            try:
                case = (set(tree.variants) & {"nf", "þf", "þgf", "ef"}).pop()
            except KeyError:
                return False
            return (lemma + "_" + case) in nouns

        NOUNS_AÐ: Set[str] = {
            "tag_þgf",
            "togi_þgf",
            "kraftur_þgf",
            "hálfa_þgf",
            "hálfur_þgf",
        }
        # The macro %noun is resolved by calling the function wrong_noun_að()
        # with the potentially matching tree node as an argument.
        self.ctx_noun_að = {"noun": partial(wrong_noun_að, NOUNS_AÐ)}
        að_lemmas = set(n.split("_")[0] for n in NOUNS_AÐ)
        self.add_pattern(
            (
                að_lemmas,  # Trigger lemma for this pattern
                "PP > { P > { 'að' } NP > { %noun } }",
                lambda match: self.wrong_að_use(match, self.ctx_noun_að),
                self.ctx_noun_að,
            )
        )

        def maybe_place(tree: SimpleTree) -> bool:
            """Context matching function for the %maybe_place macro.
            Returns True if the associated lemma is an uppercase
            word that might be a place name."""
            lemma = tree.lemma
            return lemma[0].isupper() if lemma else False

        # Check prepositions used with place names
        self.ctx_place_names = {"maybe_place": maybe_place}
        self.add_pattern(
            (
                frozenset(("á", "í")),  # Trigger lemmas for this pattern
                "PP > { P > ('á' | 'í') NP > %maybe_place }",
                lambda match: self.check_pp_with_place(match),
                self.ctx_place_names,
            )
        )
        # Check use of 'bjóða e-m birginn' instead of 'bjóða e-m byrginn'
        # !!! TODO: This is a provisional placeholder for similar cases
        self.add_pattern(
            (
                "birgir",  # Trigger lemma for this pattern
                "VP > [ VP > { 'bjóða' } .* NP-IOBJ .* NP-OBJ > { \"birginn\" } ]",
                self.wrong_noun_with_verb,
                None,
            )
        )
        # Check use of "vera að" instead of a simple verb
        self.add_pattern(
            (
                "vera",  # Trigger lemma for this pattern
                "IP > {VP > [VP > { @'vera' } (ADVP|NP-SUBJ)? IP-INF > {TO > nhm}]}",
                lambda match: self.vera_að(match),
                None,
            )
        )

        # Check mood in subclauses

        # Concessive clause - viðurkenningarsetning
        self.add_pattern(
            (
                frozenset(("þrátt fyrir", "þrátt", "þó", "þótt")),  # Trigger lemmas for this pattern
                "CP-ADV-ACK > { IP >> {VP > so_fh} }",
                lambda match: self.mood_ind("ACK", match),
                None,
            )
        )
        # Relative clause - tilvísunarsetning
        self.add_pattern(
            (
                frozenset(("sem", "er")),  # Trigger lemmas for this pattern
                "CP-REL > { IP >> {VP > so_vh} }",
                lambda match: self.mood_sub("REL", match),
                None,
            )
        )
        # Temporal clause - tíðarsetning
        self.add_pattern(
            (
                frozenset(("áður", "eftir", "þangað", "þegar")),  # Trigger lemmas for this pattern
                "CP-ADV-TEMP > { IP >> {VP > so_vh} }",
                lambda match: self.mood_sub("TEMP/w", match),
                None,
            )
        )
        # Conditional clause - skilyrðissetning
        self.add_pattern(
            (
                frozenset(("ef", "svo")),  # Trigger lemmas for this pattern
                "CP-ADV-COND > { IP >> {VP > so_vh} }",
                lambda match: self.mood_sub("COND", match),
                None,
            )
        )
        # Purpose clause - tilgangssetning
        self.add_pattern(
            (
                frozenset(("til", "svo")),  # Trigger lemmas for this pattern
                "CP-ADV-PURP > { IP >> {VP > so_fh} }",
                lambda match: self.mood_ind("PURP", match),
                None,
            )
        )
        # 'Að' clause as the object of a verb of belief, hope or wish -
        # skýringarsetning: 'Ég held að hann sé heima'
        self.add_pattern(
            (
                self.MOOD_THT_VERBS,  # Trigger lemmas for this pattern
                "VP > { VP CP-THT-OBJ }",
                self.mood_tht,
                None,
            )
        )
        # ...and as the object of a preposition after a middle voice verb:
        # 'Ég vonast til að hann komi', 'Búist er við að hann komi'
        self.add_pattern(
            (
                frozenset(("vonast", "efast", "búast")),  # Trigger lemmas for this pattern
                "(VP | IP) > { PP > { P CP-THT } }",
                self.mood_tht,
                None,
            )
        )
        # A subject that the parser takes for an object in front of the
        # verb, since the verb is in the number of the noun after it:
        # 'Hækkun skatta hafa mikil áhrif' > 'hefur',
        # 'Nýjar reglur tekur gildi í dag' > 'taka'
        self.add_pattern(
            (
                "",  # No trigger lemma: applies to all sentences
                "IP > { VP > { NP-OBJ VP } }",
                lambda match: self.number_with_fronted_subject(match),
                None,
            )
        )
        # Two persons joined by 'og' with a verb in the singular:
        # 'Jón og Gunna fór heim' > 'fóru', 'Ég og þú fór heim' > 'fórum'
        self.add_pattern(
            (
                "og",  # Trigger lemma for this pattern
                "IP > { NP-SUBJ > { C } VP }",
                lambda match: self.number_with_persons(match),
                None,
            )
        )
        # ...where the parser takes the two for an object in front of the
        # verb, and what follows the verb for its subject:
        # 'Sigurður og Anna keypti hús' > 'keyptu'
        self.add_pattern(
            (
                "og",  # Trigger lemma for this pattern
                "IP > { VP > { NP-OBJ > { C } VP } }",
                lambda match: self.number_with_persons(match),
                None,
            )
        )
        # Two nouns in the singular joined by 'og' with a verb in the
        # singular (a warning): 'Mikil ró og friður ríkti í salnum' > 'ríktu'
        self.add_pattern(
            (
                "og",  # Trigger lemma for this pattern
                "IP > { NP-SUBJ > { C } VP }",
                lambda match: self.number_with_nouns(match),
                None,
            )
        )
        # An adjective or a participle with 'vera' or 'verða' that is not
        # in the gender and number of the subject of the clause:
        # 'Stefnan var tekinn á háskólann' > 'tekin',
        # 'Kosningar voru haldnir í maí' > 'haldnar',
        # 'Fjöldi kvenna var neyddar í þrælkun' > 'neyddur'
        self.add_pattern(
            (
                COPULAS,  # Trigger lemmas for this pattern
                "IP > { VP > { NP-PRD } }",
                lambda match: self.predicate_agreement_in_clause(match),
                None,
            )
        )
        # ...or of the noun that a relative clause is about:
        # 'í fjárhagsupplýsingum flokksins sem birt eru á vefnum' > 'birtar',
        # 'göngin sem grafinn hafa verið' > 'grafin'
        self.add_pattern(
            (
                COPULAS,  # Trigger lemmas for this pattern
                "NP > { CP-REL > { IP > { VP > { NP-PRD } } } }",
                lambda match: self.predicate_agreement_in_relative_clause(match),
                None,
            )
        )
        # Article errors; demonstrative pronouns and nouns with an article
        self.add_pattern(
            (
                frozenset(("sá", "þessi")),  # Trigger lemmas for this pattern
                "NP > [.* fn .* no_gr]",
                lambda match: self.doubledefinite(match),
                None,
            )
        )

        # Check errors in dir4loc
        def dir4loc(verbs: FrozenSet[str], tree: SimpleTree) -> bool:
            """Context matching function for the %noun macro in combination
            with 'að'"""
            lemma = tree.own_lemma
            if not lemma:
                # The passed-in tree node is probably not a terminal
                return False
            return lemma in verbs

        VERBS = frozenset(("safna", "kaupa", "læsa", "geyma"))
        # The macro %verb is resolved by calling the function dir4loc()
        # with the potentially matching tree node as an argument.
        self.ctx_dir_loc = {"verb": partial(dir4loc, VERBS)}
        self.add_pattern(
            (
                "út",  # Trigger lemma for this pattern
                "VP > { VP > { %verb } NP > { PP > { ADVP > { 'út' } P > { 'í' } NP > { 'búð' } } } }",
                lambda match: self.dir_loc(match),
                self.ctx_dir_loc,
            )
        )
        # The same, with the prepositional phrase in the verb phrase and not
        # inside the object, which is where GreynirEngine 4.2 attaches it
        # after a pronoun ('Ég keypti þetta út í búð')
        self.add_pattern(
            (
                "út",  # Trigger lemma for this pattern
                "VP > { VP > { %verb } NP PP > { ADVP > { 'út' } P > { 'í' } NP > { 'búð' } } }",
                lambda match: self.dir_loc(match),
                self.ctx_dir_loc,
            )
        )
        self.add_pattern(
            (
                "inn",  # Trigger lemma for this pattern
                "VP > { VP > { %verb } ADVP > { 'saman' } PP > { ADVP > { 'inn' } P > { 'í' } NP } }",
                lambda match: self.dir_loc(match),
                self.ctx_dir_loc,
            )
        )
        self.add_pattern(
            (
                "inn",  # Trigger lemma for this pattern
                "VP > { VP > { %verb } NP > { PP > { ADVP > { 'inn' } } } }",
                lambda match: self.dir_loc(match),
                self.ctx_dir_loc,
            )
        )
        # The same, with the prepositional phrase in the verb phrase
        # ('Hann geymdi þetta inn í skáp')
        self.add_pattern(
            (
                "inn",  # Trigger lemma for this pattern
                "VP > { VP > { %verb } NP PP > { ADVP > { 'inn' } } }",
                lambda match: self.dir_loc(match),
                self.ctx_dir_loc,
            )
        )
        self.add_pattern(
            (
                "inn",  # Trigger lemma for this pattern
                "VP > { VP > { %verb } ADVP > { 'inn' } }",
                lambda match: self.dir_loc(match),
                self.ctx_dir_loc,
            )
        )

        self.add_pattern(
            (
                "út",  # Trigger lemma for this pattern
                "( PP|VP|IP ) > [ .* ADVP > { 'út' } PP > [ P > { ( 'í'|'á'|'um' ) } NP > ( no_þgf|pfn_þgf ) ] ]",
                lambda match: self.dir_loc(match),
                None,
            )
        )
        self.add_pattern(
            (
                "út",  # Trigger lemma for this pattern
                "( PP|VP|IP ) > [ .* VP > { 'hafa' } .* ADVP > { 'út' } PP > [ P > { ( 'í'|'á'|'um' ) } NP > ( no_þgf|pfn_þgf ) ] ]",
                lambda match: self.dir_loc(match),
                None,
            )
        )
        self.add_pattern(
            (
                "út",  # Trigger lemma for this pattern
                "NP > [ ( no_nf|pfn_nf ) PP > [ ADVP > { 'út' } PP > [ P > { ( 'í'|'á'|'um' ) } NP > ( no_þgf|pfn_þgf ) ] ] ]",
                lambda match: self.dir_loc(match),
                None,
            )
        )
        self.add_pattern(
            (
                "út",  # Trigger lemma for this pattern
                "( IP|NP|VP ) > { IP >> [ .* ADVP > { 'út' } ] PP > [ P > { ( 'í'|'á'|'um' ) } NP > ( no_þgf|pfn_þgf ) ] }",
                lambda match: self.dir_loc(match),
                None,
            )
        )
        self.add_pattern(
            (
                "út",  # Trigger lemma for this pattern
                "VP > [ .* VP > { VP > [ 'vera' ] IP >> { ADVP > [ 'út' ] } } .* PP > [ P > [ 'á' ] NP > { ( no_þgf|pfn_þgf ) } ] .* ]",
                lambda match: self.dir_loc(match),
                None,
            )
        )
        self.add_pattern(
            (
                "út",  # Trigger lemma for this pattern
                "VP > [ VP > [ 'gera' ] NP > [ .* PP > { ADVP > { 'út' } P > [ 'í' ] NP } ] ]",
                lambda match: self.dir_loc(match),
                None,
            )
        )
        self.add_pattern(
            (
                "útá",  # Trigger lemma for this pattern
                "PP > { P > { 'útá' } NP > { ( no_þgf|pfn_þgf ) } }",
                lambda match: self.dir_loc_comp(match),
                None,
            )
        )
        self.add_pattern(
            (
                "útí",  # Trigger lemma for this pattern
                "PP > { P > { 'útí' } NP > { ( no_þgf|pfn_þgf ) } }",
                lambda match: self.dir_loc_comp(match),
                None,
            )
        )
        self.add_pattern(
            (
                "inn",  # Trigger lemma for this pattern
                "( PP|VP|IP ) > [ .* ADVP > { 'inn' } PP > { P > { ( 'í'|'á' ) } NP > { ( no_þgf|pfn_þgf ) } } .* ]",
                #    "( PP|VP|IP ) > [ .* ADVP > { 'inn' } .* PP > { P > { ( 'í'|'á' ) } NP > { ( no_þgf|pfn_þgf ) } } .* ]",
                lambda match: self.dir_loc(match),
                None,
            )
        )
        self.add_pattern(
            (
                "inn",  # Trigger lemma for this pattern
                "( IP|NP|VP ) > { IP >> [ .* ADVP > { 'inn' } ] PP > [ P > { ( 'í'|'á' ) } NP > ( no_þgf|pfn_þgf ) ] }",
                lambda match: self.dir_loc(match),
                None,
            )
        )
        self.add_pattern(
            (
                "inn",  # Trigger lemma for this pattern
                "NP > { IP >> { VP > { 'vera' } ADVP > { 'inn' } } PP > [ P > { ( 'í'|'á' ) } NP > ( no_þgf|pfn_þgf ) ] }",
                lambda match: self.dir_loc(match),
                None,
            )
        )
        self.add_pattern(
            (
                "inn",  # Trigger lemma for this pattern
                "VP > { VP > { 'verða' } ADVP > { 'inn' } PP > [ P > { ( 'í'|'á' ) } NP > ( no_þgf|pfn_þgf ) ] }",
                lambda match: self.dir_loc(match),
                None,
            )
        )
        self.add_pattern(
            (
                "geyma",  # Trigger lemma for this pattern
                "VP > { VP > { 'geyma' } ADVP > { 'inn' } PP }",
                lambda match: self.dir_loc(match),
                None,
            )
        )
        self.add_pattern(
            (
                "inná",  # Trigger lemma for this pattern
                "PP > { P > { 'inná' } NP > { ( no_þgf|pfn_þgf ) } }",
                lambda match: self.dir_loc_comp(match),
                None,
            )
        )
        self.add_pattern(
            (
                "inní",  # Trigger lemma for this pattern
                "VP > { VP > [ .* ] NP > { PP > { P > { 'inní' } NP > { ( no_þgf|pfn_þgf ) } } } }",
                # "PP > { P > { 'inní' } NP > { ( no_þgf|pfn_þgf ) } }",
                lambda match: self.dir_loc_comp(match),
                None,
            )
        )
        self.add_pattern(
            (
                "inn",  # Trigger lemma for this pattern
                "VP > [ VP > { ( 'verða'|'vera' ) } .* ADVP > { 'inn' } PP > { P > { 'á' } } ]",
                lambda match: self.dir_loc(match),
                None,
            )
        )
        self.add_pattern(
            (
                "inn",  # Trigger lemma for this pattern
                "VP > [ VP > { 'vera' } .* ADVP > { 'inn' } PP > { P > { 'í' } } ]",
                lambda match: self.dir_loc(match),
                None,
            )
        )
        # Catches "Ég hef upp á honum."
        self.add_pattern(
            (
                "upp",  # Trigger lemma for this pattern
                "( PP|VP|IP ) > [ VP > { ('standa'|'hafa') } .* ADVP > { 'upp' } PP > { P > { ( 'í'|'á' ) } NP > { ( no_þgf|pfn_þgf ) } } ]",
                lambda match: self.dir_loc(match),
                None,
            )
        )
        # Catches "Það liggur í augum upp."
        self.add_pattern(
            (
                "auga",  # Trigger lemma for this pattern
                "VP > [ VP > [ 'liggja' ] PP > [ P > { ( 'í'|'á' ) } NP > { 'auga' } ] ADVP > [ 'upp' ] ]",
                lambda match: self.dir_loc(match),
                None,
            )
        )
        self.add_pattern(
            (
                "teningur",  # Trigger lemma for this pattern
                "PP > [ .* ADVP > { 'upp' } PP > { P > { ( 'í'|'á' ) } NP > { 'teningur' } } ]",
                lambda match: self.dir_loc(match),
                None,
            )
        )
        self.add_pattern(
            (
                "upp",  # Trigger lemma for this pattern
                "( IP|NP|VP ) > [ IP >> { ADVP > { 'upp' } } PP > [ P > { ( 'í'|'á' ) } NP > ( no_þgf|pfn_þgf ) ] ]",
                lambda match: self.dir_loc(match),
                None,
            )
        )

        self.add_pattern(
            (
                "upp",  # Trigger lemma for this pattern
                "VP > [ VP >> { VP > { VP > { 'hafa' } ADVP > { 'upp' } } } PP > [ P > { ( 'í'|'á' ) } NP > ( no_þgf|pfn_þgf ) ] .* ]",
                lambda match: self.dir_loc(match),
                None,
            )
        )
        self.add_pattern(
            (
                "uppá",  # Trigger lemma for this pattern
                "VP > { VP > { 'taka' } NP > { PP > { P > { 'uppá' } NP > { ( no_þgf|pfn_þgf|no_þf|pfn_þf ) } } } }",
                lambda match: self.dir_loc_comp(match),
                None,
            )
        )
        self.add_pattern(
            (
                "uppí",  # Trigger lemma for this pattern
                "PP > { P > { 'uppí' } NP > { ( no_þgf|pfn_þgf ) } }",
                lambda match: self.dir_loc_comp(match),
                None,
            )
        )
        self.add_pattern(
            (
                "uppí",  # Trigger lemma for this pattern
                "VP > { VP > { 'vera' } PP > { P > { 'uppí' } NP > { ( no_þf|pfn_þf ) } } }",
                lambda match: self.dir_loc_comp(match),
                None,
            )
        )
        self.add_pattern(
            (
                "niður",  # Trigger lemma for this pattern
                "( PP|VP|IP ) > [ .* ADVP > { 'niður' } PP > { P > { ( 'í'|'á' ) } NP > ( no_þgf|pfn_þgf ) } ]",
                lambda match: self.dir_loc_simple(match),
                None,
            )
        )
        self.add_pattern(
            (
                "niður",  # Trigger lemma for this pattern
                "VP > [ VP > { 'vera' } .* PP > { ADVP > { 'niður' } P > { 'í' } NP } ]",
                lambda match: self.dir_loc_simple(match),
                None,
            )
        )
        # 'vegna' + a wrong case, read as the adjective 'veginn'
        self.add_pattern(
            (
                "veginn",  # Trigger lemma for this pattern
                "'veginn'",
                lambda match: self.vegna_case(match),
                None,
            )
        )
        # ...or as a preposition that stands after its phrase
        self.add_pattern(
            (
                "vegna",  # Trigger lemma for this pattern
                "'vegna'",
                lambda match: self.vegna_case(match),
                None,
            )
        )
        # 'um' + an infinitive without 'að': 'Ákvörðun um veita leyfi'
        self.add_pattern(
            (
                "um",  # Trigger lemma for this pattern
                "'um'",
                lambda match: self.missing_að_after_um(match),
                None,
            )
        )
        # 'um' + the nominative, read as an adverb: 'Bókin er um hestur'
        self.add_pattern(
            (
                "um",  # Trigger lemma for this pattern
                "'um'",
                lambda match: self.um_case(match),
                None,
            )
        )
        # 'út um allt' with a verb of state: 'Bækurnar voru út um allt'.
        # The handler looks at each 'út' in the sentence, however the phrase
        # after it has been parsed
        self.add_pattern(
            (
                "út",  # Trigger lemma for this pattern
                "'út'",
                lambda match: self.dir_loc_everywhere(match),
                None,
            )
        )
        self.add_pattern(
            (
                "verða",  # Trigger lemma for this pattern
                "VP > { VP > { 'verða' } NP > { ( pfn_þgf|abfn_þgf ) } NP > { 'út' 'um' } }",
                lambda match: self.dir_loc_ut_um(match),
                None,
            )
        )
        self.add_pattern(
            (
                "standa",  # Trigger lemma for this pattern
                "IP > { ADVP > { 'upp' } VP > { VP > { 'vera' } NP > { 'standa' } } }",
                lambda match: self.dir_loc_simple(match),
                None,
            )
        )
        self.add_pattern(
            (
                "út",  # Trigger lemma for this pattern
                "VP > { VP > [ 'vera' ] NP > { PP > { ADVP > { 'út' } PP > { P > { 'um' } NP } } } }",
                lambda match: self.dir_loc_simple(match),
                None,
            )
        )
        self.add_pattern(
            (
                "út",  # Trigger lemma for this pattern
                "VP > { VP > [ 'vera' ] NP > [ .* PP > { ADVP > { 'út' } PP > { P > { 'um' } NP } } ] }",
                lambda match: self.dir_loc_ut_um(match),
                None,
            )
        )
        self.add_pattern(
            (
                "út",  # Trigger lemma for this pattern
                "VP > { VP PP >> { NP > { PP > { ADVP > { 'út' } PP > { P > { 'um' } NP } } } } }",
                lambda match: self.dir_loc_ut_um(match),
                None,
            )
        )
        self.add_pattern(
            (
                "út",  # Trigger lemma for this pattern
                "VP > { VP > [ 'vera' ] ADVP > [ 'út' ] PP > { P > [ 'um' ] } }",
                lambda match: self.dir_loc_ut_um(match),
                None,
            )
        )
        self.add_pattern(
            (
                "út",  # Trigger lemma for this pattern
                "VP > { VP > [ 'vera' .* ] NP > { 'út' 'um' } }",
                lambda match: self.dir_loc_ut_um(match),
                None,
            )
        )
        self.add_pattern(
            (
                "útum",  # Trigger lemma for this pattern
                "VP > { VP > { 'vera' } NP > { 'útum' } }",
                lambda match: self.dir_loc_ut_um(match),
                None,
            )
        )
        self.add_pattern(
            (
                "útum",  # Trigger lemma for this pattern
                "VP > { VP > { 'sækja' } PP > { 'um' } NP > { 'útum' } }",
                lambda match: self.dir_loc_ut_um(match),
                None,
            )
        )
        self.add_pattern(
            (
                "út",  # Trigger lemma for this pattern
                "VP > { VP > [ 'vera' .* ] ADVP > { 'út' } PP > { P > { 'um' } NP } }",
                lambda match: self.dir_loc_ut_um(match),
                None,
            )
        )
        self.add_pattern(
            (
                "út",  # Trigger lemma for this pattern
                "VP > { VP > { 'gera' } NP > [ .* PP > { ADVP > { 'út' } P > { 'í' } } ] }",
                lambda match: self.dir_loc(match),
                None,
            )
        )
        self.add_pattern(
            (
                "inn",  # Trigger lemma for this pattern
                "VP > { VP >> { ADVP > { 'hér' } } PP > { ADVP > { 'inn' } } }",
                lambda match: self.dir_loc(match),
                None,
            )
        )
        self.add_pattern(
            (
                "Skagi",  # Trigger lemma for this pattern
                "VP > { VP > { 'vera' } PP >> { PP > { ADVP > { 'upp' } P > { 'á' } NP > { 'Skagi' } } } }",
                lambda match: self.dir_loc(match),
                None,
            )
        )

        self.add_pattern(
            (
                "né",  # Trigger lemma for this pattern
                " IP >> { 'né' } ",
                lambda match: self.né(match),
                None,
            )
        )

        def subjsing(nouns: FrozenSet[str], tree: SimpleTree) -> bool:
            """Context matching function for the %noun macro"""
            if not tree.is_terminal:
                return False
            if "et" not in tree.all_variants:
                return False
            lemma = tree.own_lemma
            if not lemma:
                # The passed-in tree node is probably not a terminal
                return False
            return lemma in nouns

        NOUNS_NUM = frozenset(("þríeyki", "tvíeyki", "hluti", "hópur"))
        # The macro %noun is resolved by calling the function subjnum()
        # with the potentially matching tree node as an argument.
        self.ctx_subjsing = {"noun": partial(subjsing, NOUNS_NUM)}

        self.add_pattern(
            (
                NOUNS_NUM,  # Trigger lemmas for this pattern
                "NP-SUBJ >> [ %noun .* 'og' ]",
                lambda match: self.singsub("QUANT", match),
                self.ctx_subjsing,
            )
        )
        self.add_pattern(
            (
                NOUNS_NUM,  # Trigger lemmas for this pattern
                "NP-SUBJ >> [ %noun .* NP-POSS >> { no_ft_ef } ]",
                lambda match: self.singsub("GEN", match),
                self.ctx_subjsing,
            )
        )
        self.add_pattern(
            (
                NOUNS_NUM,
                "NP-SUBJ >> [ %noun .* PP >> [ no_ft_ef  ]]",
                lambda match: self.singsub("AF", match),
                self.ctx_subjsing,
            )
        )

        # Phrases where a word may be missing
        for entry in MISSING_WORDS:
            self.add_pattern((entry.trigger, entry.pattern, partial(self.missing_word, entry), None))

    def run(self) -> None:
        """Apply the patterns to the sentence"""
        tree = self._sent.tree
        if tree is None:
            # No tree: nothing to do
            return
        # Make a set of the lemmas in the sentence.
        # Note that we collect the middle voice lemmas, such as 'dást' for the
        # verb 'dá'. This means that trigger lemmas should also be middle voice lemmas.
        lemmas_mm = self._sent.lemmas_mm
        if not lemmas_mm:
            return
        lemmas = set(lemma.replace("-", "") for lemma in lemmas_mm)

        def lemma_match(trigger: Union[str, FrozenSet[str], Set[str]]) -> bool:
            """Returns True if any of the given trigger lemmas
            occur in the sentence"""
            if not trigger:
                return True
            if isinstance(trigger, str):
                return trigger in lemmas
            return bool(lemmas & trigger)

        for trigger, pattern, func, context in self.PATTERNS:
            # We only do the expensive pattern matching if the trigger lemma
            # for a pattern rule (if given) is actually found in the sentence
            if lemma_match(trigger):
                for match in tree.all_matches(pattern, context):
                    # Call the annotation function for this match
                    func(match)
