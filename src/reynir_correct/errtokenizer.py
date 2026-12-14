"""

    Greynir: Natural language processing for Icelandic

    Error-correcting tokenization layer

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


    This module adds layers to the bintokenizer.py module in GreynirPackage.
    These layers add token-level error corrections and recommendation flags
    to the token stream.

"""

from __future__ import annotations

from typing import (
    Any,
    Dict,
    FrozenSet,
    Iterable,
    Iterator,
    List,
    Mapping,
    Optional,
    Sequence,
    Set,
    Tuple,
    Type,
    TypeVar,
    TypedDict,
    Union,
    cast,
)

import copy
import re
import threading
from abc import ABC, abstractmethod

from islenska.basics import Ksnid
from reynir import TOK, Tok
from reynir.bindb import GreynirBin
from reynir.binparser import BIN_Token, VariantHandler
from reynir.bintokenizer import (
    Bin_TOK,
    DefaultPipeline,
    MatchingStream,
    StringIterable,
    TokenConstructor,
    TokenIterator,
    load_token,
)
from tokenizer.abbrev import Abbreviations
from tokenizer.definitions import (
    UNICODE_REGEX,
    UNICODE_REPLACEMENTS,
    BIN_Tuple,
    BIN_TupleList,
    NumberTuple,
    PersonNameList,
    ValType,
)

from .settings import Settings
from .spelling import Corrector

# Token constructor classes
TokenCtor = Type["Correct_TOK"]

class TemplateDict(TypedDict):
    """TypedDict representing the structure returned by create_template_dict()"""
    explanation: str
    explanation_w_sugg: str
    error_warning: Type[ToneOfVoiceWarning] | Type[TabooWarning]
    words: Dict[str, Tuple[str, str]]

# Words that contain any letter from the following set are assumed
# to be foreign and their spelling is not corrected, but suggestions are made
NON_ICELANDIC_LETTERS_SET = frozenset("cwqøâãäçĉčêëîïñôõûüÿßĳ")

# Month names, incorrectly capitalized
MONTH_NAMES_CAPITALIZED = (
    "Janúar",
    "Febrúar",
    # "Mars", # Can also be planet
    "Apríl",
    "Maí",
    "Júní",
    "Júlí",
    # "Ágúst",    # Also a name
    "September",
    "Október",
    "Nóvember",
    "Desember",
)

# Acronyms that should be all-uppercase
WRONG_ACRONYMS = frozenset(
    (
        # HÍ og HA ganga kannski ekki hér
        "Dv",
        "Rúv",
        "Byko",
        "Íbv",
        "Pga",
        "Em",
        "Ví",
        "Mr",
        "Mh",
        "Ms",
        "Hr",
        "Ísí",
        "Ksí",
        "Así",
        "Kr",
        "Fh",
        "Ía",
        "Ka",
        "Hk",
    )
)

# Word categories and their names
POS: Mapping[str, str] = {
    "lo": "lýsingarorð",
    "ao": "atviksorð",
    "kk": "nafnorð",
    "hk": "nafnorð",
    "kvk": "nafnorð",
    "so": "sagnorð",
}

# Dict of { (at sentence start, single letter token) : allowed correction }
SINGLE_LETTER_CORRECTIONS: Mapping[Tuple[bool, str], str] = {
    (False, "a"): "á",
    (False, "i"): "í",
    (True, "A"): "Á",
    (True, "I"): "Í",
}

# Correction of abbreviations that are not present in Abbreviations.WRONGDOTS
# !!! TODO: Move this to a config file
WRONG_ABBREVS: Mapping[str, str] = {
    "Amk.": "A.m.k.",
    "A.m.k": "A.m.k.",
    "Etv.": "E.t.v.",
    "Mtt.": "M.t.t.",
    "n.k.": "nk.",
    "T.d": "T.d.",
    "Uþb.": "U.þ.b.",
    "þ.á.m.": "þ. á m.",
    "Þ.á.m.": "Þ. á m.",
    "þeas.": "þ.e.a.s.",
    "Þeas.": "Þ.e.a.s.",
    "Þmt.": "Þ.m.t.",
    "ca": "ca.",
    "Ca": "Ca.",
    "kr": "kr.",
}


# Style mark from BÍN:
# NID = Niðrandi / disparaging
# OVID = Óviðeigandi / inappropriate
# URE = Úrelt / obsolete
# SJALD = Sjaldgæft / rare
# VILLA = Villa / error
# GAM = Gamalt / old
STYLE_WARNINGS: Mapping[str, str] = {
    "NID": "niðrandi",
    "OVID": "óviðeigandi",
    "URE": "úrelt",
    "SJALD": "sjaldgæft",
    "VILLA": "villa",
    "GAM": "gamalt",
}

NEUTRAL_RITMYNDIR_CODES = frozenset(
    (
        "R001",  # Not an error
        "SO-ÞGF4ÞF",  # Impersonal verbs that can have a wrong subject case, not implicitly an error
        "SN-TALA-GR",  # Unusual word forms, such as plural names with an article ('Jónarnir'), not an error
    )
)

STOP_WORDS = frozenset(("in", "the", "for", "at"))

# The mark in BÍN of an imperative with the pronoun attached ('bittu', 'komdu')
CLITIC_IMPERATIVE = "BH-ET"

# Accented letters and the letters that are typed for them without the accent
WITHOUT_ACCENTS = str.maketrans("áéíóúý", "aeiouy")

# Letters that the first part of a compound word may end in, as a linking
# letter or a genitive ending ('land-s-lið', 'pílagrím-a-för', 'lista-r-maður')
LINKING_LETTERS = frozenset("aiusr")

# Icelandic letters and what is written for them in names from other languages
# ('Jon' for 'Jón', 'Vidar' for 'Viðar', 'Paris' for 'París')
FOREIGN_SPELLING = str.maketrans(
    {"á": "a", "é": "e", "í": "i", "ó": "o", "ú": "u", "ý": "y", "ö": "o", "ð": "d", "þ": "th", "æ": "ae"}
)

# A capitalised word that is not in BÍN is more often a name than a misspelling
# ('Keir', 'Morgan', 'Sarr'). It is corrected if the correction is this many
# times as frequent in the language model as the word itself, written as it is:
# the model has the common misspellings too, but far more rarely than the
# words they stand for ('Jónson' once for every 3,500 of 'Jónsson', while
# 'Keir' occurs once for every 50 of 'Geir')
NAME_CORRECTION_MIN_RATIO = 1000
# ...or if the word is this long: a name of that length is seldom one letter
# away from another word by chance ('Banndaríkjanna', 'Seltjarnaness'), unless
# it is the same name without the Icelandic letters ('Magnusson')
NAME_CORRECTION_SURE_LENGTH = 9
# A word in lower case, which is a compound of known words and also the name
# of a company or the like, is taken for the name if the name is this many
# times as frequent in the language model ('sjálfstæðisflokksins')
NAME_CAPITALIZATION_MIN_RATIO = 10
# A word that the model has never seen and that lacks nothing but an accent
# ('Inuítar') is corrected if it is this long; shorter ones are found in
# other languages ('Urda')
NAME_ACCENT_MIN_LENGTH = 6

# A word form in Ritmyndir that is also a correct form of another word is
# taken to be a misspelling, where the parse does not decide, if the
# correction is this many times more frequent in the language model
RITMYNDIR_MISSPELLING_RATIO = 20

RITREGLUR_URL = "https://ritreglur.arnastofnun.is/#"

# Single word forms: 'nýbúinn' should be excluded, but other word forms of 'nýbúi' should not
NOT_TABOO = frozenset(("nýbúinn",))

# A dictionary of token error classes, used in serialization
ErrorType = Type["Error"]
ERROR_CLASS_REGISTRY: Dict[str, ErrorType] = dict()

_ErrorClass = TypeVar("_ErrorClass", bound=ErrorType)

# Cached settings for simple (legacy) API
_cached_settings: Optional[Settings] = None
_cached_settings_lock = threading.Lock()


def load_config(tov_config_path: Optional[str] = None) -> Settings:
    """Load the default configuration file and return a Settings object. Optionally load
    an additional config if given."""
    settings = Settings()
    # The forward slash below is intentional and correct, also under Windows
    settings.read("config/GreynirCorrect.conf")
    if tov_config_path:
        settings.read(tov_config_path, external=True)
    return settings


def register_error_class(cls: _ErrorClass) -> _ErrorClass:
    """A decorator that populates the registry of all error classes,
    to aid in serialization"""
    global ERROR_CLASS_REGISTRY
    ERROR_CLASS_REGISTRY[cast(Any, cls).__name__] = cast(ErrorType, cls)
    return cls


def emulate_case(s: str, *, template: str) -> str:
    """Return the string s but emulating the case of the template
    (lower/upper/capitalized), also for multi-word templates ('Hesturinn Skjóni')"""
    s_list = s.split()
    if len(s_list) > 1:
        template_list = template.split()
        if len(s_list) == len(template_list):
            # Multi-word case emulation
            return " ".join(
                emulate_case(word, template=template_word) for word, template_word in zip(s_list, template_list)
            )
    if template.isupper():
        return s.upper()
    if template and template[0].isupper():
        # The first letter of the template word is uppercase
        return s.capitalize()
    return s


def has_inner_capital(word: str) -> bool:
    """Return True if a capital letter follows a letter in lower case, an
    apostrophe or a hyphen within the word ('McSweeney', 'easyJet', 'd’Or'),
    which is how names and codes are written. (Not so in 'HAnn', where the
    shift key was held down for too long.)"""
    return any(b.isupper() and (a.islower() or a in "'’-") for a, b in zip(word, word[1:]))


def split_at_capital(word: str) -> Optional[Tuple[str, str]]:
    """If the word is made of letters only and has one capital letter,
    with letters in lower case before it and after it, return its
    two parts ('segirGunnar' -> 'segir', 'Gunnar'). The parts are at least two
    and three letters long, which leaves out 'iPod' and 'mmHg'."""
    if not word.isalpha():
        return None
    capitals = [i for i, ch in enumerate(word) if i > 0 and ch.isupper()]
    if len(capitals) != 1:
        return None
    i = capitals[0]
    prefix, suffix = word[:i], word[i:]
    if len(prefix) < 2 or len(suffix) < 3 or not prefix.islower() or not suffix[1:].islower():
        # (A capital at the start as well is the mark of a name: 'SmartLess')
        return None
    return prefix, suffix


# Quotation marks that may open direct speech
OPENING_QUOTES = frozenset(("„", "“", '"', "«", "»", "‚", "'"))


def is_cap(word: str) -> bool:
    """Return True if the word is capitalized, i.e. starts with an
    uppercase character and is otherwise lowercase"""
    return word[0].isupper() and (len(word) == 1 or word[1:].islower())


def style_warning(k: Ksnid) -> str:
    """Return a style warning for the given Ksnid tuple, if any"""
    if k.malsnid in STYLE_WARNINGS:
        return k.malsnid
    if k.bmalsnid in STYLE_WARNINGS:
        return k.bmalsnid
    return ""


class CorrectToken(Tok):

    """Instances of this class, which is derived from tokenizer.Tok,
    replace tokenizer.Tok instances in the tokenization pipeline.
    When applying a CorrectionPipeline (instead of a DefaultPipeline,
    as defined in binparser.py in GreynirPackage), tokens get translated to
    instances of this class in the correct() phase. It adds an _err attribute
    to hold information about spelling and grammar errors, and some
    higher level functions to aid in error reporting and correction."""

    def __init__(
        self,
        kind: int,
        txt: str,
        val: ValType,
        original: Optional[str] = None,
        origin_spans: Optional[List[int]] = None,
    ) -> None:
        super().__init__(kind, txt, val, original, origin_spans)
        # The following seems to be required for mypy
        self.val: ValType
        self.kind: int
        # Error annotation
        self._err: Union[None, Error, bool] = None
        # Capitalization state: indicates where this token appears in a sentence.
        # None or one of ("sentence_start", "after_ordinal", "in_sentence")
        self._cap: Optional[str] = None

    def __eq__(self, o: Any) -> bool:
        """Comparison between two CorrectToken instances"""
        if not isinstance(o, CorrectToken):
            return False
        return self.kind == o.kind and self.txt == o.txt and self.val == o.val and self._err == o._err

    def __ne__(self, o: Any) -> bool:
        """Comparison between two CorrectToken instances"""
        return not self.__eq__(o)

    @staticmethod
    def dump(tok: Tok) -> Tuple[Any, ...]:
        """Returns a JSON-dumpable object corresponding to a CorrectToken"""
        if not hasattr(tok, "_err"):
            # We assume this is a "plain" token, i.e. (kind, txt, val)
            assert isinstance(tok, Tok)
            return tok.as_tuple
        # This looks like a CorrectToken
        assert isinstance(tok, CorrectToken)
        t: Tuple[Any, ...] = (tok.kind, tok.txt, tok.val)
        err = tok._err
        if err is None or isinstance(err, bool):
            # Simple err field: return a 4-tuple
            return t + (err,)
        # This token has an associated error object:
        # return a 5-tuple with the error class name and instance dict
        # (which must be JSON serializable!)
        return t + (err.__class__.__name__, err.__dict__)

    @staticmethod
    def load(*args: Any) -> "CorrectToken":
        """Loads a CorrectToken instance from a JSON dump"""
        largs = len(args)
        assert largs > 3
        ct = CorrectToken(*load_token(*args))
        if largs == 4:
            # Simple err field: add it
            ct.set_error(args[3])
            return ct
        # 5-tuple: We have a proper error object
        error_class_name: str = args[3]
        error_dict = args[4]
        error_cls = ERROR_CLASS_REGISTRY[error_class_name]
        # Python hack to create a fresh, empty instance of the
        # error class, then update its dict directly from the JSON data.
        # Note that directly assigning __dict__ = error_dict causes
        # a segfault on PyPy, hence the .update() call - which anyway
        # feels cleaner.
        instance = error_cls.__new__(error_cls)
        instance.__dict__.update(error_dict)
        ct.set_error(instance)
        return ct

    @classmethod
    def from_token(cls, t: Tok) -> "CorrectToken":
        """Wrap a raw token in a CorrectToken"""
        return cls(t.kind, t.txt, t.val, t.original, t.origin_spans)

    @classmethod
    def word(
        cls,
        txt: str,
        val: Optional[BIN_TupleList] = None,
        original: Optional[str] = None,
    ) -> "CorrectToken":
        """Create a wrapped word token"""
        return cls(TOK.WORD, txt, val, original)

    def __repr__(self) -> str:
        return "<CorrectToken(kind: {0}, txt: '{1}', val: {2}, original: '{3}')>".format(
            TOK.descr[self.kind], self.txt, self.val, self.original # type: ignore
        )

    __str__ = __repr__

    def concatenate(self, other: Tok, *, separator: str = "", metadata_from_other: bool = False) -> "CorrectToken":
        new_kind = other.kind if metadata_from_other else self.kind
        new_val = other.val if metadata_from_other else self.val
        self_txt = self.txt or ""
        other_txt = other.txt or ""
        new_txt = self_txt + separator + other_txt
        self_original = self.original or "" # type: ignore
        other_original = other.original or ""
        new_original = self_original + other_original

        new_ent = CorrectToken(new_kind, new_txt, new_val, new_original)
        new_ent.set_error(self._err)
        return new_ent

    def set_capitalization(self, cap: str) -> None:
        """Set the capitalization state for this token"""
        self._cap = cap

    def copy_capitalization(self, other: Union[Tok, Sequence[Tok]]) -> None:
        """Copy the capitalization state from another CorrectToken instance"""
        if isinstance(other, CorrectToken):
            self._cap = other._cap
        elif isinstance(other, Tok):
            pass
        elif other:
            # other is a sequence: copy from its first item
            self.copy_capitalization(other[0])

    @property
    def cap_sentence_start(self) -> bool:
        """True if this token appears at sentence start"""
        return self._cap == "sentence_start"

    @property
    def cap_after_ordinal(self) -> bool:
        """True if this token appears after an ordinal at sentence start"""
        return self._cap == "after_ordinal"

    @property
    def cap_in_sentence(self) -> bool:
        """True if this token appears within a sentence"""
        return self._cap == "in_sentence"

    def set_error(self, err: Union[None, "Error", bool]) -> None:
        """Associate an Error class instance with this token"""
        self._err = err

    def remove_error(self, txt: str) -> None:
        self._err = None
        self.txt = txt

    def copy(self, other: Union[Tok, Sequence[Tok]], coalesce: bool = False) -> bool:
        """Copy the error field and origin information
        from another CorrectToken instance"""
        if isinstance(other, CorrectToken):
            self._err = other._err
            self.original = other.original # type: ignore
            if coalesce and other.error_span > 1:
                # The original token had an associated error
                # spanning more than one token; now we're creating
                # a single token out of the span
                # ('fimm hundruð' -> number token), so we reset
                # the span to one token
                assert isinstance(self._err, Error)
                self._err.set_span(1)
        elif isinstance(other, Tok):
            self.original = other.original
        else:
            # We have a list of tokens to copy from:
            # find the first error in the list, if any, and copy it
            assert isinstance(other, list) or isinstance(other, tuple)
            other = cast(Sequence[Tok], other)
            for t in other:
                if self.copy(t, coalesce=True):
                    break
            self.original = "".join(t.original or "" for t in other)
        return self._err is not None

    @property
    def error(self) -> Union[None, "Error", bool]:
        """Return the error object associated with this token, if any"""
        # Note that self._err may be a bool
        return self._err

    @property
    def has_error(self) -> bool:
        """Return True if this token has an associated error"""
        return self._err is not None

    @property
    def error_description(self) -> str:
        """Return the description of an error associated with this token, if any"""
        return getattr(self._err, "description", "")

    @property
    def error_code(self) -> str:
        """Return the code of an error associated with this token, if any"""
        return getattr(self._err, "code", "")

    @property
    def error_original(self) -> str:
        """Return the original text of the token"""
        return getattr(self._err, "original", "")

    @property
    def error_suggest(self) -> str:
        """Return the text of a suggested replacement of this token, if any"""
        return getattr(self._err, "suggest", "")

    @property
    def error_span(self) -> int:
        """Return the number of tokens affected by this error"""
        return getattr(self._err, "span", 1)

    @property
    def error_detail(self) -> Optional[str]:
        """Return the detailed description of this error, if any"""
        return getattr(self._err, "detail", None)

    @property
    def error_references(self) -> List[str]:
        """Return references to Icelandic Standards, if any"""
        return getattr(self._err, "references", [])

    def add_corrected_meanings(self, m: Sequence[BIN_Tuple]) -> None:
        """Add alternative BÍN meanings for this token, based on a
        suggested spelling correction"""
        assert self.kind == TOK.WORD
        # We assume that the token has already been marked
        # with a SpellingError or SpellingSuggestion error
        assert isinstance(self._err, (SpellingSuggestion, SpellingError, RitmyndirError))
        if self.val is None:
            self.val = list(m)
        else:
            assert isinstance(self.val, list)
            cast(List[BIN_Tuple], self.val).extend(m)

    def keep_without_parse(self) -> bool:
        """Return False if this token's error depends on context and
        should not be reported when the sentence is not parsed"""
        return getattr(self._err, "keep_if_undecided", None) is not False

    def is_imperative_with_suggestion(self) -> bool:
        """Return True if this token is an imperative with the pronoun
        attached ('þagnaðu') that has a spelling suggestion"""
        if not isinstance(self._err, SpellingSuggestion):
            return False
        txt = self.txt.lower()
        return any(CLITIC_IMPERATIVE in m.beyging and m.ordmynd.lower() == txt for m in self.meanings)

    def suggestion_does_not_match(self, terminal: VariantHandler, token: BIN_Token) -> bool:
        """Return True if this token has an associated spelling
        suggestion and that suggestion doesn't work grammatically
        within the sentence, as parsed"""
        if not hasattr(self._err, "does_not_match"):
            return False
        return cast(Any, self._err).does_not_match(terminal, token)


class Error(ABC):

    """Base class for spelling and grammar errors, warnings and recommendations.
    An Error has a code and can provide a description of itself.
    Note that Error instances (including subclass instances) are
    serialized to JSON and must therefore only contain serializable
    attributes, in a plain __dict__."""

    def __init__(
        self,
        code: str,
        *,
        original: Optional[str] = None,
        suggest: Optional[str] = None,
        is_warning: bool = False,
        span: int = 1,
    ) -> None:
        # Note that if is_warning is True, "/w" is appended to
        # the error code. This causes the Greynir UI to display
        # a warning annotation instead of an error annotation.
        self._code = code + ("/w" if is_warning else "")
        self._span = span
        self._original = original
        self._suggest = suggest

    def __eq__(self, o: Any) -> bool:
        return isinstance(o, Error) and self._code == o._code and self._span == o._span

    def __ne__(self, o: Any) -> bool:
        return not self.__eq__(o)

    @property
    def code(self) -> str:
        return self._code

    @property
    @abstractmethod
    def description(self) -> str:
        """Should be overridden"""
        ...

    def set_span(self, span: int) -> None:
        """Set the number of tokens spanned by this error"""
        self._span = span

    @property
    def span(self) -> int:
        """Return the number of tokens spanned by this error"""
        return self._span

    @property
    def original(self) -> Optional[str]:
        """Return the original text to which the error applies"""
        return self._original

    @property
    def suggest(self) -> Optional[str]:
        """Return a suggestion for correction, if available"""
        return self._suggest

    def __str__(self) -> str:
        return "{0}: {1} | {2}->{3}".format(self.code, self.description, self._original, self._suggest)

    def __repr__(self) -> str:
        return "<{3} {0}: {1} (span {2}) | '{4}'->'{5}'>".format(
            self.code,
            self.description,
            self.span,
            self.__class__.__name__,
            self.original or "",
            self.suggest or "",
        )

    def to_dict(self) -> Dict[str, Any]:
        return {"code": self.code, "descr": self.description}


@register_error_class
class PunctuationError(Error):

    """A PunctuationError is an error where punctuation is wrong"""

    # N001: Wrong quotation marks.
    # N002/w: Three periods should be an ellipsis.
    # N003/w: Informal combination of punctuation marks (??!!).

    def __init__(self, code: str, txt: str, original: str, suggest: str, span: int = 1) -> None:
        # Punctuation error codes start with "N"
        super().__init__("N" + code, span=span, original=original, suggest=suggest)
        self._txt = txt

    @property
    def description(self) -> str:
        return self._txt


@register_error_class
class CompoundError(Error):

    """A CompoundError is an error where words are duplicated, split or not
    split correctly."""

    # C001: Duplicated word removed. Should be corrected.
    # C002: Wrongly compounded words split up. Should be corrected.
    # C003: Wrongly split compounds united. Should be corrected.
    # C004: Duplicated word marked as a possible error.
    #       Should be pointed out but not deleted.
    # C005/w: Possible split compound, depends on meaning/PoS chosen by parser.
    # C006: A part of a compound word is wrong.
    # C007: A multiword compound such as "skóla-og frístundasvið" with merged first parts split up.

    def __init__(self, code: str, txt: str, *, original: str, suggest: str, span: int = 1) -> None:
        # Compound error codes start with "C"
        # We consider C004 to be a warning, not an error
        is_warning = code == "004"
        super().__init__(
            "C" + code,
            is_warning=is_warning,
            span=span,
            original=original,
            suggest=suggest,
        )
        self._txt = txt

    @property
    def description(self) -> str:
        return self._txt


@register_error_class
class UnknownWordError(Error):

    """An UnknownWordError is an error where the given word form does not
    exist in BÍN or additional vocabularies, and cannot be explained as
    a compound word."""

    # U001: Unknown word. Nothing more is known. Cannot be corrected, only pointed out.

    def __init__(
        self,
        code: str,
        txt: str,
        original: str,
        suggest: Optional[str],
        is_warning: bool = False,
    ) -> None:
        # Unknown word error codes start with "U"
        super().__init__("U" + code, is_warning=is_warning, original=original, suggest=suggest)
        self._txt = txt

    @property
    def description(self) -> str:
        return self._txt


@register_error_class
class CapitalizationError(Error):

    """A CapitalizationError is an error where a word is capitalized
    incorrectly, i.e. should be lower case but occurs in upper case
    except at the beginning of a sentence, or should be upper case
    but occurs in lower case."""

    # Z001: Word should begin with a lowercase letter.
    # Z002: Word should begin with an uppercase letter.
    # Z003: Month name should begin with a lowercase letter.
    # Z004: Numbers should be written in lowercase ('24 milljónir').
    # Z005: Amounts should be written in lowercase ('24 milljónir króna') (is_warning).
    # Z006: Acronyms should be written in uppercase ('RÚV').

    def __init__(self, code: str, txt: str, original: str, suggest: str, is_warning: bool = False) -> None:
        # Capitalization error codes start with "Z"
        super().__init__("Z" + code, original=original, suggest=suggest, is_warning=is_warning)
        self._txt = txt

    @property
    def description(self) -> str:
        return self._txt


@register_error_class
class AbbreviationError(Error):

    """An AbbreviationError is an error where an abbreviation
    is not spelled out, punctuated or spaced correctly."""

    # A001: Abbreviation corrected.
    # A002: Token found in Abbreviations.WRONGDOTS and no
    #       other meaning available; corrected as an acronym.

    def __init__(self, code: str, txt: str, original: str, suggest: str) -> None:
        # Abbreviation error codes start with "A"
        super().__init__("A" + code, original=original, suggest=suggest)
        self._txt = txt

    @property
    def description(self) -> str:
        return self._txt


@register_error_class
class TabooWarning(Error):

    """A TabooWarning marks a word that is vulgar or not appropriate
    in formal text."""

    # T001: Taboo word usage warning, with suggested replacement.

    def __init__(
        self,
        code: str,
        txt: str,
        detail: Optional[str],
        original: str,
        suggest: Optional[str],
        suggestlist: Optional[List[str]] = None,
    ) -> None:
        # Taboo word warnings start with "T"
        super().__init__("T" + code, is_warning=True, original=original, suggest=suggest)
        self._txt = txt
        self._detail = detail
        self._suggestlist = suggestlist

    @property
    def description(self) -> str:
        return self._txt

    @property
    def detail(self) -> Optional[str]:
        return self._detail

    def to_dict(self) -> Dict[str, Any]:
        d = super().to_dict()
        d["detail"] = self.detail
        d["suggest"] = self.suggest
        d["suggestlist"] = self._suggestlist
        return d


@register_error_class
class ToneOfVoiceWarning(Error):

    """A ToneOfVoiceWarning marks a word that is not conforming to a particular tone of voice."""

    # 001: Tone of voice word usage warning, with suggested replacement.

    def __init__(
        self,
        code: str,
        txt: str,
        detail: Optional[str],
        original: str,
        suggest: Optional[str],
        suggestlist: Optional[List[str]] = None,
    ) -> None:
        # Tone of voice word warnings start with "V"
        super().__init__("V" + code, is_warning=True, original=original, suggest=suggest)
        self._txt = txt
        self._detail = detail
        self._suggestlist = suggestlist

    @property
    def description(self) -> str:
        return self._txt

    @property
    def detail(self) -> Optional[str]:
        return self._detail

    def to_dict(self) -> Dict[str, Any]:
        d = super().to_dict()
        d["detail"] = self.detail
        d["suggest"] = self.suggest
        d["suggestlist"] = self._suggestlist
        return d


@register_error_class
class StyleWarning(Error):

    """A StyleWarning marks a word that is annotated with a
    style comment in BÍN (malsnid/bmalsnid properties in Ksnid)."""

    # Y001/w: Style warning for word.

    def __init__(
        self,
        code: str,
        txt: str,
        detail: Optional[str],
        original: str,
        suggest: Optional[str],
    ) -> None:
        # Style warnings start with "Y"
        super().__init__("Y" + code, is_warning=True, original=original, suggest=suggest)
        self._txt = txt
        self._detail = detail

    @property
    def description(self) -> str:
        return self._txt

    @property
    def detail(self) -> Optional[str]:
        return self._detail

    def to_dict(self) -> Dict[str, Any]:
        d = super().to_dict()
        d["detail"] = self.detail
        return d


@register_error_class
class SpellingError(Error):

    """A SpellingError is an erroneous word that was replaced
    by a much more likely word that exists in the dictionary."""

    # S001: Common errors that cannot be interpreted as other words, picked up by unique_errors. Should be corrected.
    # S002: Less common errors that cannot be interpreted as other words, handled by spelling.py.
    #       Corrections should possibly only be suggested.
    # S003: Erroneously formed words picked up by ErrorForms.
    #       Should be corrected.
    # S004: Rare word, a more common one has been substituted.
    # S005: Error has been corrected but annotation was lost in merging,
    #       a more generic message is given.

    def __init__(self, code: str, txt: str, original: str, suggest: str) -> None:
        # Spelling error codes start with "S"
        super().__init__("S" + code, original=original, suggest=suggest)
        self._txt = txt

    @property
    def description(self) -> str:
        return self._txt


def parse_matches(
    terminal: VariantHandler, token: BIN_Token, suggest: str, suggestlist: Optional[List[str]]
) -> Tuple[bool, bool]:
    """Return whether the terminal that the parser chose for the token
    matches the original word form, and whether it matches the
    suggested correction(s)"""
    matches_original = False
    matches_suggestion = False
    # Go through the meaning list, which includes BIN_Tuple tuples
    # corresponding to both the original and the suggested word forms
    token_ref = token.lower
    has_hyphen = "-" in token_ref
    suggestion_ref = suggest.lower()
    for m in cast(Iterable[BIN_Tuple], token.t2):
        if terminal.matches_token(token, m):
            # This meaning matches the terminal
            meaning_ref = m.ordmynd.lower()
            if "-" in m.stofn and not has_hyphen:
                # Understood as a compound word
                meaning_ref = meaning_ref.replace("-", "")
            if meaning_ref == token_ref:
                # This is the original text
                matches_original = True
            elif meaning_ref == suggestion_ref:
                # This is the suggestion
                matches_suggestion = True
            if not matches_suggestion and suggestlist:
                # Have a list of suggestions, meanings for each
                matches_suggestion = any(w.lower() == meaning_ref for w in suggestlist)
    return matches_original, matches_suggestion


def discard_by_parse(
    terminal: VariantHandler,
    token: BIN_Token,
    suggest: str,
    suggestlist: Optional[List[str]],
    keep_if_undecided: Optional[bool],
) -> bool:
    """Return True if a token-level correction should be discarded,
    given the terminal that the parser chose for the token"""
    if not token.is_word:
        # We only perform this check for word tokens
        return False
    matches_original, matches_suggestion = parse_matches(terminal, token, suggest, suggestlist)
    if keep_if_undecided is None or matches_original != matches_suggestion:
        # If the terminal matches the original word and not the
        # suggested one, return True to discard the suggestion
        return matches_original and not matches_suggestion
    # The original is a valid word form and the correction depends on
    # context, but the parse fits both (or neither) of them
    return not keep_if_undecided


@register_error_class
class RitmyndirError(Error):
    """A RitmyndirError is an error from Ritmyndir data. If the original
    is itself a valid word form, the error depends on context and is
    only kept if the parse supports it (see does_not_match())"""

    # Miscellaneous error codes, detailed here: https://bin.arnastofnun.is/gogn/storasnid/ritmyndir/

    def __init__(
        self,
        code: str,
        txt: str,
        detail: Optional[str],
        references: List[str],
        original: str,
        suggest: str,
        keep_if_undecided: Optional[bool] = None,
    ) -> None:
        super().__init__(code, original=original, suggest=suggest)
        self._txt = txt
        self._detail = detail
        self._references = references
        # None if the error does not depend on context, otherwise
        # whether to report it if the parse does not decide
        self._keep_if_undecided = keep_if_undecided

    @property
    def description(self) -> str:
        return self._txt

    @property
    def detail(self) -> Optional[str]:
        return self._detail

    @property
    def references(self) -> List[str]:
        return self._references

    def to_dict(self) -> Dict[str, Any]:
        d = super().to_dict()
        d["detail"] = self._detail
        d["references"] = self._references
        return d

    @property
    def keep_if_undecided(self) -> Optional[bool]:
        return getattr(self, "_keep_if_undecided", None)

    def does_not_match(self, terminal: VariantHandler, token: BIN_Token) -> bool:
        """Return True if the parse shows that the original word form
        was used correctly, so that this error should be discarded"""
        if self.keep_if_undecided is None:
            # The original is not a valid word form: the error stands
            return False
        assert self.suggest is not None
        return discard_by_parse(terminal, token, self.suggest, None, self.keep_if_undecided)


@register_error_class
class SpellingSuggestion(Error):

    """A SpellingSuggestion is an annotation suggesting that
    a word might be misspelled."""

    # W001: Replacement suggested.
    # W002: A list of suggestions is given.

    def __init__(
        self,
        code: str,
        txt: str,
        original: str,
        suggest: Optional[str],
        suggestlist: Optional[List[str]] = None,
        keep_if_undecided: Optional[bool] = None,
    ) -> None:
        # Spelling suggestion codes start with "W"
        super().__init__(
            "W" + code,
            is_warning=True,
            original=original,
            suggest=suggest,
        )
        self._suggestlist = suggestlist
        self._txt = txt
        # None for an ordinary suggestion, otherwise whether to report
        # the context-dependent suggestion if the parse does not decide
        self._keep_if_undecided = keep_if_undecided

    @property
    def description(self) -> str:
        return self._txt

    def to_dict(self) -> Dict[str, Any]:
        d = super().to_dict()
        d["suggest"] = self.suggest
        d["suggestlist"] = self._suggestlist
        return d

    def __str__(self) -> str:
        return "{0}: {1} | {2}->{3} | {4}".format(
            self.code,
            self.description,
            self._original,
            self._suggest,
            self._suggestlist,
        )

    @property
    def suggestlist(self) -> Optional[List[str]]:
        """Return a list of suggestions for correction, if available"""
        return self._suggestlist

    @property
    def keep_if_undecided(self) -> Optional[bool]:
        return getattr(self, "_keep_if_undecided", None)

    def does_not_match(self, terminal: VariantHandler, token: BIN_Token) -> bool:
        """Return True if this suggestion would not work
        grammatically within the parsed sentence and should
        therefore be discarded"""
        assert self.suggest is not None
        if terminal.has_variant("bh") and any(
            CLITIC_IMPERATIVE in m.beyging and m.ordmynd.lower() == token.lower and terminal.matches_token(token, m)
            for m in cast(Iterable[BIN_Tuple], token.t2)
        ):
            # The word is an imperative ('bittu') where the parse has one.
            # The suggestion is there because the word is rare, which
            # imperatives are in the texts behind the language model:
            # it is not a sign of a misspelling, even if the suggestion
            # is an imperative too ('bættu')
            return True
        return discard_by_parse(terminal, token, self.suggest, self.suggestlist, self.keep_if_undecided)


@register_error_class
class PhraseError(Error):

    """A PhraseError is a wrong multiword phrase, where a word is out
    of place in its context."""

    # P_xxx: Phrase error codes.

    def __init__(
        self,
        code: str,
        txt: str,
        original: str,
        suggest: str,
        span: int,
        is_warning: bool = False,
    ) -> None:
        # Phrase error codes start with "P", and are followed by
        # a string indicating the type of error, i.e. YI for y/i, etc.
        super().__init__(
            "P_" + code,
            is_warning=is_warning,
            span=span,
            original=original,
            suggest=suggest,
        )
        self._txt = txt

    @property
    def description(self) -> str:
        return self._txt


def parse_errors(
    token_stream: Iterator[Tok],
    db: GreynirBin,
    only_ci: bool,
    ignore_rules: FrozenSet[str],
    settings: Settings,
) -> Iterator[CorrectToken]:
    """This tokenization phase is done before BÍN annotation
    and before static phrases are identified. It finds duplicated words,
    and words that have been incorrectly split or should be split."""

    def get() -> CorrectToken:
        """Get the next token in the underlying stream and wrap it
        in a CorrectToken instance"""
        return CorrectToken.from_token(next(token_stream))

    # def is_split_compound(token: Tok, next_token: Tok) -> bool:
    #     """ Check whether the combination of the given token and the next
    #         token forms a split compound. Note that the latter part of
    #         a split compound is specified as a stem (lemma), so we need
    #         to check whether the next_token word form has a corresponding
    #         lemma. Also, a single first part may have more than one (i.e.,
    #         a set of) subsequent latter part stems.
    #     """
    #     txt = token.txt
    #     next_txt = next_token.txt
    #     if txt is None or next_txt is None or is_cap(next_txt):
    #         # If the latter part is capitalized, we don't see it
    #         # as a part of split compound
    #         return False
    #     if next_txt.isupper() and not txt.isupper():
    #         # Don't allow a combination of an all-upper-case
    #         # latter part with anything but an all-upper-case former part
    #         return False
    #     if txt.isupper() and not next_txt.isupper():
    #         # ...and vice versa
    #         return False
    #     next_stems = SplitCompounds.DICT.get(txt.lower())
    #     if not next_stems:
    #         return False
    #     _, meanings = db.lookup_g(next_txt.lower(), at_sentence_start=False)
    #     if not meanings:
    #         return False
    #     # If any meaning of the following word has a stem (lemma)
    #     # that fits the second part of the split compound, we
    #     # have a match
    #     return any(m.stofn.replace("-", "") in next_stems for m in meanings)

    token: CorrectToken = cast(CorrectToken, None)
    at_sentence_start = False
    try:
        # Maintain a one-token lookahead
        token = get()

        while True:
            next_token = get()

            if token.kind == TOK.S_BEGIN:
                yield token
                token = next_token
                at_sentence_start = True
                continue

            # Make the lookahead checks we're interested in

            # Check wrong abbreviations
            if (
                not only_ci
                and token.kind == TOK.WORD
                and token.val
                and token.txt in WRONG_ABBREVS
                and len(token.txt) > 1
            ):
                if "A001" not in ignore_rules:
                    original = token.txt
                    corrected = WRONG_ABBREVS[original]
                    token = CorrectToken.word(
                        corrected,
                        cast(BIN_TupleList, token.val),
                        original=token.original,
                    )
                    token.set_error(
                        AbbreviationError(
                            "001",
                            "Skammstöfunin '{0}' var leiðrétt í '{1}'".format(original, corrected),
                            original=original,
                            suggest=corrected,
                        )
                    )
                yield token
                token = next_token
                at_sentence_start = False
                continue

            # Check abbreviations with missing dots
            # If the missing dot leads to a word without periods that is
            # found in BÍN (token.val is truthy), it's not safe to assume
            # that it's an error.
            if (not token.val or "." in token.txt) and token.txt in Abbreviations.WRONGDOTS:
                # Multiple periods in original, some subset missing here
                # We suggest the first alternative meaning here, out of
                # potentially multiple such meanings
                original = token.txt
                corrected = Abbreviations.WRONGDOTS[original][0]
                if corrected.endswith(".") and not original.endswith(".") and next_token.txt == ".":
                    # If this is an abbreviation missing a period, and the
                    # correction is about adding a period to it, don't do
                    # it if the next token is a period
                    pass
                else:
                    _, token_m = db.lookup_g(original, at_sentence_start)
                    if not token_m and len(original) > 1:
                        # No meaning in BÍN: allow ourselves to correct it
                        # as an abbreviation
                        # !!! TODO: Amalgamate more than one potential correction
                        # !!! of the abbreviation (ma. -> 'meðal annars' or 'milljarðar')
                        am = Abbreviations.get_meaning(corrected)
                        if not am:
                            m = []
                        else:
                            m = list(map(BIN_Tuple._make, am))
                        if "A002" not in ignore_rules:
                            token = CorrectToken.word(corrected, m, original=token.original)
                            token.set_error(
                                AbbreviationError(
                                    "002",
                                    "Skammstöfunin '{0}' var leiðrétt í '{1}'".format(original, corrected),
                                    original=original,
                                    suggest=corrected,
                                )
                            )
                        yield token
                        token = next_token
                        at_sentence_start = False
                        continue

            # Word duplication (note that word case must also match)
            if not only_ci and token.txt and next_token.txt and token.txt == next_token.txt and token.kind == TOK.WORD:
                if token.txt.lower() in settings.allowed_multiples.SET:
                    if "C004/w" not in ignore_rules:
                        next_token.set_error(
                            CompoundError(
                                "004/w",
                                "'{0}' er að öllum líkindum ofaukið".format(next_token.txt),
                                original=token.txt.lower(),
                                suggest="",
                            )
                        )
                    yield token
                elif (is_cap(token.txt) and not at_sentence_start) or not db.lookup_g(token.txt, at_sentence_start)[1]:
                    # A name ('Gout Gout', 'Here Comes Honey Boo Boo') or a word
                    # that is not Icelandic ('cha cha cha'): not a slip of the hand
                    yield token
                elif "C001" not in ignore_rules:
                    # Step to next token
                    original = (token.original or "") + (next_token.original or "")
                    next_token = CorrectToken.word(token.txt, original=original)
                    next_token.set_error(
                        CompoundError(
                            "001",
                            "Endurtekið orð ('{0}') ætti að fella burt".format(token.txt),
                            original=token.txt + " " + next_token.txt,
                            suggest=token.txt,
                        )
                    )
                token = next_token
                at_sentence_start = False
                continue

            # Word duplication with different cases
            # Only provide a suggestion
            # No need to check AllowedMultiples
            if (
                not only_ci
                and token.txt
                and next_token.txt
                and token.txt.lower() == next_token.txt.lower()
                and token.kind == TOK.WORD
            ):
                # Set possible error on next token
                if "C004" not in ignore_rules:
                    next_token.set_error(
                        CompoundError(
                            "004",
                            "'{0}' er að öllum líkindum ofaukið".format(next_token.txt),
                            original=token.txt,
                            suggest="",
                        )
                    )
                yield token
                token = next_token
                at_sentence_start = False
                continue

            if token.txt and token.original and token.txt.endswith(("-og", "-eða")) and token.txt[0] != "-":
                # Coalesced word, such as 'fjármála-og'
                # # TODO Doesn't work here, picked up by S005 later
                first, second = token.txt.rsplit("-", maxsplit=1)

                if "C002" not in ignore_rules:
                    new_token = CorrectToken.word(first, original=token.original)
                    new_token.set_error(
                        CompoundError(
                            "002",
                            "Orðinu '{0}' var skipt upp".format(token.txt),
                            original=token.txt,
                            suggest=f"{first} {second}",
                            span=2,
                        )
                    )
                    new_token.original = token.original
                    yield new_token
                    token = CorrectToken.word("-" + second, original="")
                yield token
                token = next_token
                at_sentence_start = False
                continue

            # Splitting wrongly compounded words
            if token.txt and token.txt.lower() in settings.wrong_compounds.DICT:
                correct_phrase = list(settings.wrong_compounds.DICT[token.txt.lower()])
                # Make the split phrase emulate the case of
                # the original token
                if token.txt.isupper():
                    # All upper case
                    for ix, p in enumerate(correct_phrase):
                        correct_phrase[ix] = p.upper()
                else:
                    # First word might be capitalized
                    correct_phrase[0] = emulate_case(correct_phrase[0], template=token.txt)
                for ix, phrase_part in enumerate(correct_phrase):
                    if "C002" not in ignore_rules:
                        new_token = CorrectToken.word(phrase_part)
                        if ix == 0:
                            new_token.set_error(
                                CompoundError(
                                    "002",
                                    "Orðinu '{0}' var skipt upp".format(token.txt),
                                    original=token.txt,
                                    suggest=" ".join(correct_phrase),
                                    span=len(correct_phrase),
                                )
                            )
                            # Assign the entire original token text to the
                            # first corrected token
                            new_token.original = token.original
                        else:
                            new_token.original = ""
                        yield new_token
                    else:
                        yield token
                token = next_token
                at_sentence_start = False
                continue

            # Unite wrongly split compounds, or at least suggest uniting them
            if token.txt and (
                token.txt.lower() in settings.split_compounds.DICT or token.txt.lower() in settings.morphemes.BOUND_DICT
            ):
                if only_ci:
                    if token.txt.lower() in settings.split_compounds.DICT:
                        # Don't want to correct
                        yield token
                        token = next_token
                        at_sentence_start = False
                        continue
                    if token.txt.lower() in settings.morphemes.BOUND_DICT:
                        # Only want to mark as an error, can't fix in CI-mode.
                        if "S007" not in ignore_rules:
                            token.set_error(
                                SpellingError(
                                    "007",
                                    "Orðhlutinn '{0}' á ekki að standa stakur".format(token.txt),
                                    token.txt,
                                    "",
                                )
                            )
                    yield token
                    token = next_token
                    at_sentence_start = False
                    continue
                if not next_token.txt or is_cap(next_token.txt):
                    # If the latter part is capitalized, we don't see it
                    # as a part of a split compound
                    yield token
                    token = next_token
                    at_sentence_start = False
                    continue
                if next_token.txt.isupper() and not token.txt.isupper():
                    # Don't allow a combination of an all-upper-case
                    # latter part with anything but an all-upper-case former part
                    yield token
                    token = next_token
                    at_sentence_start = False
                    continue
                if token.txt.isupper() and not next_token.txt.isupper():
                    # ...and vice versa
                    yield token
                    token = next_token
                    continue
                next_stems = settings.split_compounds.DICT.get(token.txt.lower())
                if not next_stems:
                    yield token
                    token = next_token
                    at_sentence_start = False
                    continue
                _, meanings = db.lookup_g(next_token.txt.lower(), at_sentence_start=False)
                if not meanings:
                    # The latter part is not in BÍN
                    yield token
                    token = next_token
                    at_sentence_start = False
                    continue
                if any(m.stofn.replace("-", "") in next_stems for m in meanings):
                    if "C003" not in ignore_rules:
                        first_txt = token.txt
                        original = (token.original or "") + (next_token.original or "")
                        token = CorrectToken.word(token.txt + next_token.txt, original=original)
                        token.set_error(
                            CompoundError(
                                "003",
                                "Orðin '{0} {1}' voru sameinuð í eitt".format(first_txt, next_token.txt),
                                original="{} {}".format(first_txt, next_token.txt),
                                suggest="{}{}".format(first_txt, next_token.txt),
                            )
                        )
                        yield token
                        token = get()
                    else:
                        yield token
                        yield next_token
                        token = get()
                    at_sentence_start = False
                    continue
                next_pos = settings.morphemes.BOUND_DICT.get(token.txt.lower())
                if not next_pos:
                    yield token
                    token = next_token
                    at_sentence_start = False
                    continue
                poses = set(m.ordfl for m in meanings if m.ordfl in next_pos)
                notposes = set(m.ordfl for m in meanings if m.ordfl not in next_pos)
                if not poses:
                    # Stop searching
                    yield token
                    token = next_token
                    at_sentence_start = False
                    continue
                if not notposes:
                    # No other PoS available, most likely a compound error
                    if "C003" not in ignore_rules:
                        first_txt = token.txt
                        original = (token.original or "") + (next_token.original or "")
                        token = CorrectToken.word(token.txt + next_token.txt, original=original)
                        token.set_error(
                            CompoundError(
                                "003",
                                "Orðin '{0} {1}' voru sameinuð í eitt".format(first_txt, next_token.txt),
                                original="{} {}".format(first_txt, next_token.txt),
                                suggest="{}{}".format(first_txt, next_token.txt),
                            )
                        )
                        yield token
                        token = get()
                    else:
                        yield token
                        yield next_token
                        token = get()
                    at_sentence_start = False
                    continue
                if poses:
                    if "C005/w" not in ignore_rules:
                        transposes = list(set(POS[c] for c in poses))
                        if len(transposes) == 1:
                            tp = transposes[0]
                        else:
                            tp = ", ".join(transposes[:-1]) + " eða " + transposes[-1]
                        token.set_error(
                            CompoundError(
                                "005/w",
                                "Ef '{0}' er {1} á að sameina það '{2}'".format(token.txt, tp, next_token.txt),
                                original="{} {}".format(token.txt, next_token.txt),
                                suggest="{}{}".format(token.txt, next_token.txt),
                            )
                        )
                        yield token
                        token = next_token
                    else:
                        yield token
                        yield next_token
                        token = get()
                    at_sentence_start = False
                    continue

            if token.kind == TOK.PUNCTUATION and token.txt != cast(Tuple[str, str], token.val)[1]:
                ntxt = cast(Tuple[str, str], token.val)[1]
                if ntxt in "„“":
                    # TODO Could add normalize_quotation_marks as a parameter,
                    # should normalize automatically if chosen
                    if "N001" not in ignore_rules:
                        token.set_error(
                            PunctuationError(
                                "001",
                                "Gæsalappirnar {0} ættu að vera {1}".format(token.txt, ntxt),
                                token.txt,
                                ntxt,
                            )
                        )
                elif ntxt == "…":
                    if token.txt == "..":
                        # Assume user meant to write a single period
                        # Doesn't happen with current tokenizer behaviour
                        if "N002/w" not in ignore_rules:
                            token.set_error(
                                PunctuationError(
                                    "002/w",
                                    "Gæti átt að vera einn punktur (.)",
                                    token.txt,
                                    ".",
                                )
                            )
                    elif len(token.txt) > 3:
                        # Informal, should be standardized to an ellipsis
                        if "N002/w" not in ignore_rules:
                            token.set_error(
                                PunctuationError(
                                    "002/w",
                                    "Óformlegt; gæti átt að vera þrípunktur (…)",
                                    token.txt,
                                    ntxt,
                                )
                            )
                    else:
                        # Three periods found, used as an ellipsis
                        # Not pointed out, allowed as-is
                        # TODO could add normalize_ellipsis as a parameter here
                        pass
                elif ntxt == "?!":
                    # Changed automatically, pointed out as informal
                    if "N003/w" not in ignore_rules:
                        token.set_error(
                            PunctuationError(
                                "003/w",
                                "'{0}' er óformlegt, breytt í '{1}'".format(token.txt, ntxt),
                                token.txt,
                                ntxt,
                            )
                        )

            # Yield the current token and advance to the lookahead
            yield token
            if token.kind != TOK.PUNCTUATION and token.kind != TOK.ORDINAL:
                at_sentence_start = False
            token = next_token

    except StopIteration:
        # Final token (previous lookahead)
        if token:
            yield token


class MultiwordErrorStream(MatchingStream):

    """Class that filters a token stream looking for multi-word
    matches with the MultiwordErrors phrase dictionary,
    and inserting replacement phrases when matches are found"""

    def __init__(
        self,
        db: GreynirBin,
        token_ctor: TokenCtor,
        ignore_rules: FrozenSet[str],
        settings: Settings,
    ) -> None:
        super().__init__(settings.multiword_errors.DICT)
        self._token_ctor = token_ctor
        self._db = db
        self._ignore_rules = ignore_rules
        self.multiword_errors = settings.multiword_errors

    def length(self, ix: int) -> int:
        """Return the length (word count) of the original phrase
        that is being replaced"""
        return self.multiword_errors.get_phrase_length(ix)

    def match(self, tq: List[Tok], ix: int) -> Iterable[Tok]:
        """This is a complete match of an error phrase;
        yield the replacement phrase"""
        if "P_" + self.multiword_errors.get_code(ix) in self._ignore_rules:
            yield from tq
            return
        replacement = self.multiword_errors.get_replacement(ix)
        db = self._db
        token_ctor = self._token_ctor
        len_tq = len(tq)
        len_replacement = len(replacement)
        capfirst = False
        for i, replacement_word in enumerate(replacement):
            # !!! TODO: at_sentence_start
            _, m = db.lookup_g(replacement_word, False, False)
            if i == 0 and is_cap(tq[0].txt):
                # Fix capitalization of the first word
                # !!! TODO: handle all-uppercase
                capfirst = True
                replacement_word = replacement_word.capitalize()
            ct = token_ctor.Word(replacement_word, m)
            if i >= len_tq:
                # Replacement phrase is longer than original phrase:
                # the tokens that are added have no original text
                ct.original = ""
            elif i == len_replacement - 1 and len_tq > len_replacement:
                # Original phrase is longer than replacement phrase: the last
                # token in the replacement gets its own original and the overflow
                ct.original = "".join(t.original or "" for t in tq[i:])
            else:
                # Copy original text from corresponding phrase token
                ct.original = tq[i].original
            repstring = " ".join(replacement)
            if capfirst:
                repstring = repstring.capitalize()
                capfirst = False
            if i == 0:
                ct.set_error(
                    PhraseError(
                        self.multiword_errors.get_code(ix),
                        "Orðasambandið '{0}' var leiðrétt í '{1}'".format(" ".join(t.txt for t in tq), repstring),
                        span=len(replacement),
                        original=" ".join(t.txt for t in tq),
                        suggest=repstring,
                    )
                )
            else:
                # Set the error field of multiword phrase
                # continuation tokens to True, thus avoiding
                # further meddling with them
                ct.set_error(True)
            yield ct


def handle_multiword_errors(
    token_stream: Iterator[CorrectToken],
    db: GreynirBin,
    token_ctor: TokenCtor,
    ignore_rules: FrozenSet[str],
    settings: Settings,
) -> Iterator[CorrectToken]:
    """Parse a stream of tokens looking for multiword phrases
    containing errors.
    The algorithm implements N-token lookahead where N is the
    length of the longest phrase.
    """
    mwes = MultiwordErrorStream(db, token_ctor, ignore_rules, settings)
    tok_stream = cast(Iterator[Tok], token_stream)
    yield from cast(Iterator[CorrectToken], mwes.process(tok_stream))


# Compound word stuff

# Illegal prefixes that will be split off from the rest of the word
# Attn.: Make sure these errors are available as a prefix
NOT_FORMERS = frozenset(("allra", "alhliða", "fjölnota", "margnota", "ótal"))


def fix_compound_words(
    token_stream: Iterable[CorrectToken],
    db: GreynirBin,
    token_ctor: TokenCtor,
    only_ci: bool,
    ignore_rules: FrozenSet[str],
    settings: Settings,
) -> Iterator[CorrectToken]:
    """Fix incorrectly compounded words"""

    at_sentence_start = False
    WRONG_FORMERS = settings.wrong_formers.DICT
    WRONG_FORMERS_CI = settings.wrong_formers_cid.DICT
    for token in token_stream:
        if token.kind == TOK.S_BEGIN:
            yield token
            at_sentence_start = True
            continue
        if token.txt and token.txt.endswith("-og") and len(token.txt) > 3:
            # TODO Token has been split at this point (fjármála - og)
            if "C002" not in ignore_rules:
                prefix = token.txt[:-2]
                _, m = db.lookup_g(prefix, at_sentence_start)
                t1 = token_ctor.Word(prefix, m, token=token)
                t1.set_error(
                    CompoundError(
                        "002",
                        "Orðinu '{0}' var skipt upp".format(token.txt),
                        original=token.txt,
                        suggest=prefix + " og",
                        span=2,
                    )
                )
                t1.original = token.original
                yield t1
                suffix = "og"
                _, m = db.lookup_g(suffix, at_sentence_start=False)
                token = token_ctor.Word(suffix, m, token=token)
                token.original = ""
            at_sentence_start = False

        if token.kind == TOK.PUNCTUATION or token.kind == TOK.ORDINAL:
            yield token
            # Don't modify at_sentence_start in this case
            continue

        if token.kind == TOK.WORD and not token.has_meanings and "C002" not in ignore_rules:
            # Two words that have run together, the latter with a capital
            # ('segirGunnar' for 'segir Gunnar'): a space is missing
            parts = split_at_capital(token.txt)
            if parts is not None:
                prefix, suffix = parts
                _, m1 = db.lookup_g(prefix, at_sentence_start)
                _, m2 = db.lookup_g(suffix, at_sentence_start=False)
                if not m2:
                    # ('ferlinumHefur', where a sentence was to begin)
                    _, m2 = db.lookup_g(suffix.lower(), at_sentence_start=False)
                if any("-" not in m.stofn for m in m1) and any("-" not in m.stofn for m in m2):
                    t1 = token_ctor.Word(prefix, m1, token=token)
                    t1.set_error(
                        CompoundError(
                            "002",
                            "Orðinu '{0}' var skipt upp".format(token.txt),
                            original=token.txt,
                            suggest="{} {}".format(prefix, suffix),
                            span=2,
                        )
                    )
                    t1.original = token.original
                    yield t1
                    token = token_ctor.Word(suffix, m2, token=token)
                    token.original = ""
                    yield token
                    at_sentence_start = False
                    continue

        if token.kind != TOK.WORD or not token.has_meanings or "-" not in token.meanings[0].stofn:
            # Not a compound word
            yield token
            at_sentence_start = False
            continue
        # Compound word
        cw: List[str] = token.meanings[0].stofn.split("-")
        # Special case for the prefix "ótal" which the compounder
        # splits into ó-tal
        if len(cw) >= 3 and cw[0] == "ó" and cw[1] == "tal":
            cw = ["ótal"] + cw[2:]

        cw0: str = cw[0]
        if cw0 in NOT_FORMERS:
            # Prefix is invalid as such; should be split
            # into two words
            if "C002" not in ignore_rules:
                prefix = emulate_case(cw0, template=token.txt)
                suffix = token.txt[len(cw0) :]
                _, m = db.lookup_g(prefix, at_sentence_start)
                t1 = token_ctor.Word(prefix, m, token=token)
                t1.set_error(
                    CompoundError(
                        "002",
                        "Orðinu '{0}' var skipt upp".format(token.txt),
                        original=token.txt,
                        suggest="{} {}".format(prefix, suffix),
                        span=2,
                    )
                )
                yield t1
                at_sentence_start = False
                _, m = db.lookup_g(suffix, at_sentence_start)
                token = token_ctor.Word(suffix, m, token=token)
                token.original = ""

        elif cw0 in settings.morphemes.FREE_DICT:
            # Check which PoS, attachment depends on that
            at_sentence_start = False
            suffix = token.txt[len(cw0) :]
            prefix = emulate_case(cw0, template=token.txt)
            freepos = settings.morphemes.FREE_DICT.get(cw0)
            assert freepos is not None
            _, meanings2 = db.lookup_g(suffix, at_sentence_start)
            poses = set(m.ordfl for m in meanings2 if m.ordfl in freepos)
            if not poses:
                yield token
                continue
            notposes = set(m.ordfl for m in meanings2 if m.ordfl not in freepos)
            if not notposes:
                if "C002" not in ignore_rules:
                    # No other PoS available, we found an error
                    _, meanings1 = db.lookup_g(prefix, at_sentence_start)
                    t1 = token_ctor.Word(prefix, meanings1, token=token)
                    t1.set_error(
                        CompoundError(
                            "002",
                            "Orðinu '{0}' var skipt upp".format(token.txt),
                            original=token.txt,
                            suggest="{} {}".format(prefix, suffix),
                            span=2,
                        )
                    )
                    yield t1
                    token = token_ctor.Word(suffix, meanings2, token=token)
                    token.original = ""
            else:
                # Other possibilities but want to mark as a possible error
                # Often just weird forms in BÍN left
                if not only_ci and "C005" not in ignore_rules:
                    transposes = list(set(POS[c] for c in poses))
                    if len(transposes) == 1:
                        tp = transposes[0]
                    else:
                        tp = ", ".join(transposes[:-1]) + " eða " + transposes[-1]
                    token.set_error(
                        CompoundError(
                            "005",
                            "Ef '{0}' er {1} á að skipta orðinu upp".format(token.txt, tp),
                            original=token.txt,
                            suggest="{} {}".format(prefix, suffix),
                            span=2,
                        )
                    )
        elif cw0 in WRONG_FORMERS_CI:
            if "C006" not in ignore_rules:
                correct_former = WRONG_FORMERS_CI[cw0]
                corrected = correct_former + token.txt[len(cw0) :]
                corrected = emulate_case(corrected, template=token.txt)
                _, m = db.lookup_g(corrected, at_sentence_start)
                t1 = token_ctor.Word(corrected, m, token=token)
                t1.set_error(
                    CompoundError(
                        "006",
                        "Samsetta orðinu '{0}' var breytt í '{1}'".format(token.txt, corrected),
                        original=token.txt,
                        suggest=corrected,
                    )
                )
                token = t1

        elif not only_ci and cw0 in WRONG_FORMERS:
            # Splice a correct front onto the word
            # ('feyknaglaður' -> 'feiknaglaður')
            if "C006" not in ignore_rules:
                correct_former = WRONG_FORMERS[cw0]
                corrected = correct_former + token.txt[len(cw0) :]
                corrected = emulate_case(corrected, template=token.txt)
                _, m = db.lookup_g(corrected, at_sentence_start)
                t1 = token_ctor.Word(corrected, m, token=token)
                t1.set_error(
                    CompoundError(
                        "006",
                        "Samsetta orðinu '{0}' var breytt í '{1}'".format(token.txt, corrected),
                        original=token.txt,
                        suggest=corrected,
                    )
                )
                token = t1
        yield token
        at_sentence_start = False


def lookup_unknown_words(
    token_stream: Iterable[CorrectToken],
    token_ctor: TokenCtor,
    corrector: Corrector,
    only_ci: bool,
    ignore_rules: FrozenSet[str],
    apply_suggestions: bool,
    suppress_suggestions: bool,
    generate_suggestion_list: bool,
    suggest_not_correct: bool,
    settings: Settings,
) -> Iterator[CorrectToken]:
    """Try to identify unknown words in the token stream, for instance
    as spelling errors (character juxtaposition, deletion, insertion...)"""
    at_sentence_start = False
    context: Tuple[str, ...] = tuple()
    db = corrector.db
    # When entering parentheses, we push dict(closing=")", prefix=""),
    # where closing means the corresponding closing symbol (")", "]")
    # and prefix is the starting token within the parenthesis, if any,
    # such as "e." for "English"
    PARENS = {"(": ")", "[": "]", "{": "}"}
    parenthesis_stack: List[Dict[str, str]] = []

    def is_immune(token: CorrectToken) -> bool:
        """Return True if the token should definitely not be
        corrected"""
        if len(token.meanings) == 1 and token.meanings[0].beyging == "-":
            # This is probably an abbreviation, having a single meaning
            # and no declension information
            return True
        if token.txt.isupper():
            # Should not correct all uppercase words
            if token.error_code and token.error_code == "Z002" and at_sentence_start:
                # We have fixed capitalization, doesn't mean word is correct
                return False
            return True
        return False

    def replace_word(code: int, token: CorrectToken, corrected: str, corrected_display: Optional[str]) -> CorrectToken:
        """Return a token for a corrected version of token_txt,
        marked with a SpellingError if corrected_display is
        a string containing the corrected word to be displayed"""
        _, m = db.lookup_g(corrected, at_sentence_start)
        ct = token_ctor.Word(corrected, m, token=token if corrected_display else None)
        if corrected_display:
            if "." in corrected_display:
                text = "Skammstöfunin '{0}' var leiðrétt í '{1}'".format(token.txt, corrected_display)
            else:
                text = "Orðið '{0}' var leiðrétt í '{1}'".format(token.txt, corrected_display)
            ct.set_error(SpellingError("{0:03}".format(code), text, token.txt, corrected_display))
        else:
            # In a multi-word sequence, mark the replacement
            # tokens with a boolean value so that further
            # replacements will not be made
            ct.set_error(True)
        return ct

    def correct_word(code: int, token: CorrectToken, corrected: str, m: Sequence[BIN_Tuple]) -> CorrectToken:
        """Return a token for a corrected version of token_txt,
        marked with a SpellingError if corrected_display is
        a string containing the corrected word to be displayed"""
        ct = token_ctor.Word(corrected, m, token=token)
        if "." in corrected:
            text = f"Skammstöfunin '{token.txt}' var leiðrétt í '{corrected}'"
        else:
            text = f"Orðið '{token.txt}' var leiðrétt í '{corrected}'"
        ct.set_error(SpellingError("{0:03}".format(code), text, token.txt, corrected))
        # Add the original token meanings to the end of the corrected
        # token meanings, enabling the parser to revert to the original
        # if the corrected meanings do not fit grammatically
        ct.add_corrected_meanings(token.meanings)
        return ct

    def suggest_word(code: int, token: CorrectToken, corrected: str, m: Sequence[BIN_Tuple]) -> CorrectToken:
        """Mark the current token with an annotation but don't correct
        it, as we are not confident enough of the correction"""
        text = f"Orðið '{token.txt}' gæti átt að vera '{corrected}'"
        keep: Optional[bool] = None
        if {(mm.stofn, mm.ordfl) for mm in token.meanings} & {(mm.stofn, mm.ordfl) for mm in m}:
            # The suggestion is another inflectional form of the same word
            # ('sprytti' -> 'spretti'): which form is right is a question of
            # grammar, not of spelling, so the suggestion is only reported
            # if the parse supports it
            keep = False
        elif token.meanings and all(CLITIC_IMPERATIVE in mm.beyging for mm in token.meanings):
            # The word is an imperative and nothing else ('bittu'). Imperatives
            # are rare in the texts behind the language model, so that the
            # word is rare says little: the suggestion is only reported if
            # the parse has no imperative there ('Þeir bittu hana')
            keep = False
        token.set_error(SpellingSuggestion("{0:03}".format(code), text, token.txt, corrected, keep_if_undecided=keep))
        # Add the meanings of the potential correction to the token
        token.add_corrected_meanings(m)
        return token

    def standard_lemmas(txt: str) -> Set[Tuple[str, str]]:
        """Return the (lemma, category) pairs of which txt is a word form
        in BÍN proper (not only as a compound or a synthetic form), graded
        as correct both as a word and as a word form"""
        _, ks = db.lookup_ksnid(txt, at_sentence_start=at_sentence_start)
        return {
            (k.ord, k.ofl)
            for k in ks
            if k.bmynd.lower() == txt.lower()
            and k.einkunn == 1
            and k.beinkunn == 1
            and k.birting in ("K", "V")
            and "-" not in k.ord
        }

    def add_ritmyndir_error(token: CorrectToken) -> CorrectToken:
        """Add an error with corresponding correct value and details given info in Ritmyndir"""
        # TODO At the moment the code assumes only one correct value is available in data
        lemma = token.txt
        code = settings.ritmyndir.get_code(token.txt)
        if code in NEUTRAL_RITMYNDIR_CODES:
            # Not an error
            return token
        if code in ignore_rules:
            return token
        corrected = settings.ritmyndir.get_correct_form(token.txt)
        if (
            # Needed due to difference in title case for Icelandic and English in MWE
            token.txt[0].istitle()
            and not token.txt.isupper()
            and not token.cap_sentence_start
            and not corrected.istitle()
        ):
            # We only want to correct tokens in title case not at sentence start
            # if the correction is also in title case
            # Most likely a (foreign) named entity - Sky News → Ský News
            return token
        corrected = emulate_case(corrected, template=token.txt)
        if not corrected:
            # No correct value available
            return token
        if is_foreign_spelling(token.txt, corrected) and (
            prev_is_name
            or is_unknown_name(next_token)
            or (this_is_name and is_probably_name(token, corrected))
        ):
            # A name that is written without the accent of its Icelandic
            # counterpart ('Jon Hamm', 'Paris Saint-Germain', 'Simon'), or
            # such a word within a name ('Where I Belong', 'Puffin run').
            # Other forms in Ritmyndir are known misspellings ('Reykavík')
            return token
        _, m = db.lookup_g(corrected, at_sentence_start=at_sentence_start)
        if m:
            lemma = m[0].stofn
        text, details, refs = get_details(code, token.txt, corrected, lemma)
        try:
            assert details
            # Code not found in collection
        except AssertionError:
            return token
        row_lemma = (settings.ritmyndir.get_lemma(token.txt), settings.ritmyndir.get_cat(token.txt))
        lemmas = standard_lemmas(token.txt)
        if lemmas:
            # The 'wrong' form is a correct BÍN form in its own right:
            # 'hestana' is wrong only as a genitive, 'leyft' only as a form
            # of 'leifa'. Keep the original text and add the meanings of
            # the correction, and let the parse decide whether the error
            # is reported (see RitmyndirError.does_not_match()). Only the
            # meanings of the lemma in Ritmyndir count: 'fáni' as a form
            # of the verb 'fána' says nothing about 'fái' -> 'fáni'.
            m = [mm for mm in m if (mm.stofn, mm.ordfl) == row_lemma] or m
            # If the parse does not decide, a form of the lemma in Ritmyndir
            # stands ('hestana'), and so does a form of another word, unless
            # that form is rare compared to the correction and therefore
            # most likely a misspelling of it ('kleyft' -> 'kleift', but not
            # 'leyft' -> 'leift')
            keep = row_lemma not in lemmas and (
                corrector.freq(token.txt.lower()) * RITMYNDIR_MISSPELLING_RATIO < corrector.freq(corrected.lower())
            )
            token.set_error(RitmyndirError(code, text, details, refs, token.txt, corrected, keep))
        else:
            token.set_error(RitmyndirError(code, text, details, refs, token.txt, corrected))
            if corrected not in STOP_WORDS:
                # Exclude most common foreign stop words
                token.txt = emulate_case(corrected, template=token.txt)
        token.add_corrected_meanings(m)
        return token

    def get_details(code: str, txt: str, correct: str, lemma: str) -> Tuple[str, str, List[str]]:
        """Return short and detailed descriptions for the error category
        plus a link to grammar references where possible"""
        # text is the short version, about the category and the error.
        # details is the long version with references.
        try:
            standref, cat, det = settings.ritmyndir_details.DICT[code]
        except KeyError:
            return ("", "", [""])
        references: List[str] = []
        text = "{}: '{}' -> '{}'".format(cat, txt, correct)
        details = det
        details = details.format(original=txt, correct=correct, lemma=lemma)
        # Adding references to Ritreglur
        if standref:
            references = [get_reference(ref.strip()) for ref in standref.split(",")]
        return text, details, references

    def get_reference(ref: str) -> str:
        # We get references to ritreglur.arnastofnun.is from ritmyndir_details in GreynirCorrect.conf
        # TODO references to rettritun.arnastofnun.is
        # Skoða ritreglur.arnastofnun.is og rettritun.arnastofnun.is
        urltxt = RITREGLUR_URL
        if "." in ref:
            # Section of a chapter
            urltxt = urltxt + ref.strip(".")
        else:
            # Whole chapter
            urltxt = urltxt + ref + "."
        return urltxt

    def small_mend(a: str, b: str) -> bool:
        """Return True if the strings are the same but for accents
        ('fjar', 'fjár'), or one of them is the other with one letter
        added ('lista', 'listar'). The first letter does not count: there
        the difference makes another word ('leik', 'eik')"""
        if a.translate(WITHOUT_ACCENTS) == b.translate(WITHOUT_ACCENTS):
            return True
        if len(a) < len(b):
            a, b = b, a
        return len(a) == len(b) + 1 and any(a[:i] + a[i + 1 :] == b for i in range(1, len(a)))

    def linking_letter_mend(a: str, b: str) -> bool:
        """Return True if the strings differ only in a linking letter at
        the end: one of them has it and the other not ('landslið',
        'landsliðs'), or they have different ones ('pílagríma', 'pílagríms')"""
        if len(a) < len(b):
            a, b = b, a
        if len(b) < 3 or a[-1] not in LINKING_LETTERS:
            return False
        if len(a) == len(b):
            return a[:-1] == b[:-1] and a[-1] != b[-1] and b[-1] in LINKING_LETTERS
        return a[:-1] == b

    def mends_linking_letter(word: str, corrected: str, last_parts: Set[str]) -> bool:
        """Return True if the correction of a compound word changes nothing
        but the linking letter in front of its last part"""
        # The number of letters that the two words have in common at the end
        common = 0
        while common < min(len(word), len(corrected)) and word[-1 - common] == corrected[-1 - common]:
            common += 1
        for size in range(common, 0, -1):
            if not linking_letter_mend(word[:-size], corrected[:-size]):
                continue
            ending = word[-size:]
            if ending in last_parts:
                return True
            if size >= 4:
                # The last part that the compounder finds is the longest one
                # ('innan-húsmuni'), so the linking letter may be within it
                # ('innanhús-muni' -> 'innanhúss-muni'): any ending that is
                # a word in BÍN will do, unless it is very short
                _, em = db.lookup_g(ending, at_sentence_start=False)
                if any("-" not in mm.ordmynd for mm in em):
                    return True
        return False

    def only_suggest(token: CorrectToken, m: Sequence[BIN_Tuple]) -> bool:
        """Return True if we don't have high confidence in the proposed
        correction, so it will be suggested instead of applied"""
        if 2 <= len(token.txt) <= 4 and token.txt.isupper():
            # This is a 2 to 4-letter all-uppercase word:
            # it may be an unknown abbreviation, which we should not force-correct
            return True
        if set(token.txt.lower()) & NON_ICELANDIC_LETTERS_SET:
            # If the original word contains non-Icelandic letters, it is
            # probably a foreign word and in that case we only make a suggestion
            return True
        if not token.has_meanings:
            # The original word is not in BÍN, so we can
            # confidently apply the correction
            return False
        if "-" not in token.meanings[0].stofn:
            # The original word is in BÍN and not a compound word:
            # only suggest a correction
            return True
        # The word is a compound word: only suggest the correction if it is compound
        # too (or if no meaning is found for it in BÍN, which is an unlikely case)
        if (not m) or "-" in m[0].stofn:
            return True
        # The correction is a word in BÍN, and the compound may well be the word
        # that was meant: 'áætlunarstjóri' is not a misspelling of 'áætlunarstjórn'.
        # Apply the correction in three cases only, and otherwise suggest it
        word = token.txt.lower().replace("-", "")
        corrected = m[0].ordmynd.lower()
        last_parts = {mm.ordmynd.rsplit("-", 1)[-1].lower() for mm in token.meanings if "-" in mm.ordmynd}
        if mends_linking_letter(word, corrected, last_parts):
            # The linking letter in front of the last part is all that is
            # changed ('landsliðaþjálfari' -> 'landsliðsþjálfari')
            return False
        for last in last_parts:
            if not word.endswith(last):
                return True
            if corrected.endswith(last):
                # The last part of the compound is unchanged: the correction
                # should mend the first part, by adding or removing one letter
                # ('listarmenn' -> 'listamenn', 'borgarabúa' -> 'borgarbúa') or
                # an accent ('fjarlaga' -> 'fjárlaga'), and not make another word
                # of it ('vítaleikur' -> 'vígaleikur')
                if not small_mend(word[: -len(last)], corrected[: -len(last)]):
                    return True
            elif corrector.freq(last) >= max(corrector.freq(corrected), corrector.freq(m[0].ordmynd)):
                # The last part is changed, and it is not a rarer word than the
                # correction, which it is where it is a misspelling
                # ('fyrr-verndi' -> 'fyrrverandi', 'víð-fermt' -> 'víðfeðmt').
                # A name is counted as it is written ('Vil-hálmur' -> 'Vilhjálmur')
                return True
        return False

    def is_rare(token: CorrectToken) -> bool:
        """Returns True if token is low in frequency or marked as rare in corpora"""
        # TODO Use information from BÍN as well
        return corrector.is_rare(token.txt)

    def is_unknown_name(token: Optional[CorrectToken]) -> bool:
        """Return True if the token is a capitalised word that BÍN does not have"""
        return token is not None and token.kind == TOK.WORD and not token.val and token.txt[:1].isupper()

    def is_foreign_spelling(word: str, corrected: str) -> bool:
        """Return True if the word is the corrected one as it is written
        in languages that do not have the Icelandic letters"""
        return word.lower() == corrected.lower().translate(FOREIGN_SPELLING)

    def is_probably_name(token: CorrectToken, corrected_txt: str) -> bool:
        """Return True if the token, a capitalised word that BÍN does not have,
        is more likely to be a name than a misspelling of corrected_txt"""
        word = token.txt
        if has_inner_capital(word):
            # Capitals within the word ('KvF', 'McSweeney'): written with care
            return True
        is_known = corrector.is_known(word)
        is_long = len(word) >= NAME_CORRECTION_SURE_LENGTH
        if is_long and not is_known:
            # A long word that the language model has never seen
            # ('Hersöfðinginn Lucius Clay', 'Banndaríkjanna')
            return False
        if prev_is_name or is_unknown_name(next_token):
            # A part of a name that BÍN does not have ('Keir Starmer',
            # 'Helge Dahle'): not to be made into 'Geir' or 'Helgi'
            return True
        foreign_spelling = is_foreign_spelling(word, corrected_txt)
        if is_long and not foreign_spelling:
            # A common misspelling ('Seltjarnaness', 'Harðarsson')
            return False
        if not is_known and foreign_spelling and len(word) >= NAME_ACCENT_MIN_LENGTH:
            # An unseen word that lacks nothing but an accent ('Inuítar')
            return False
        freq = corrector.freq(corrected_txt)
        if at_sentence_start and not is_known:
            # The first word of a sentence, which the language model has not
            # seen with a capital: it may well be a misspelling of a word
            # that seldom begins a sentence ('Spenging' -> 'Sprenging')
            freq = max(freq, corrector.freq(corrected_txt.lower()))
        return freq < NAME_CORRECTION_MIN_RATIO * corrector.freq(word)

    def is_valid_suggestion(token: CorrectToken, m: Sequence[BIN_Tuple], corrected_txt: str) -> bool:
        # TODO Consider limiting to words under 15 characters
        if Settings.DEBUG:
            print("Checking rare word '{0}'".format(token.txt))
        # We have a candidate correction: take a closer look at it
        if corrected_txt == token.txt:
            # No need to 'correct' the word with itself
            return False
        if has_inner_capital(token.txt):
            # A name or a code ('easyJet', 'fMRI', 'd’Or'), not a misspelling
            return False
        if len(corrected_txt) < 2:
            return False
        if len(token.txt) < 2:
            return False
        if (token.txt[0].lower() == "ó" and corrected_txt == token.txt[1:]) or (
            corrected_txt[0].lower() == "ó" and token.txt == corrected_txt[1:]
        ):
            # The correction simply removed or added "ó" at the start of the
            # word: probably not a good idea
            return False
        elif token.txt[0] == "-" and corrected_txt == token.txt[1:]:
            # The correction simply removed "-" from the start of the
            # word: probably not a good idea
            return False
        elif not m and token.txt[0].isupper():
            # Don't correct uppercase words if the suggested correction
            # is not in BÍN
            return False
        elif "-" in token.txt and (token.txt.lower() == corrected_txt.lower() or " " in token.txt):
            # Don't correct PCR-próf to Pcr-próf,
            # or félags- og barnamálaráðherra to félags- og varnamálaráðherra
            return False
        elif token.txt[0].isupper() and not token.cap_sentence_start and not any(is_cap(mean.stofn) for mean in m):
            # We only want to correct tokens in title case not at sentence start
            #  if the correction appears in title case in the data,
            # Most likely a (foreign) named entity - Sky News -> Ský News
            return False
        elif is_unknown_name(token) and is_probably_name(token, corrected_txt):
            return False
        # elif len(token.txt) == 1 and (
        #    corrected_txt
        #    != SINGLE_LETTER_CORRECTIONS.get((at_sentence_start, token.txt))
        # ):
        #    # Only allow single-letter corrections of a->á and i->í
        #    return False
        return True

    # The token after the current one, and whether the one before it and the
    # current one are unknown names (as they come from the stream: a token
    # that gets a suggestion gets the meanings of the suggested word as well)
    next_token: Optional[CorrectToken] = None
    prev_is_name = this_is_name = False
    stream = iter(token_stream)
    lookahead = next(stream, None)

    while lookahead is not None:
        token = lookahead
        lookahead = next_token = next(stream, None)
        prev_is_name, this_is_name = this_is_name, is_unknown_name(token)
        if token.kind == TOK.S_BEGIN:
            yield token
            # A new sentence is starting
            at_sentence_start = True
            context = tuple()
            parenthesis_stack = []
            continue
        # Store the previous context in case we need to construct
        # a new current context (after token substitution)
        prev_context = context
        if token.txt:
            # Maintain a context trigram, ending with the current token
            context = (prev_context + tuple(token.txt.split()))[-3:]

        if token.kind == TOK.PUNCTUATION or token.kind == TOK.ORDINAL:
            # Manage the parenthesis stack
            if token.txt in PARENS:
                # Opening a new scope
                parenthesis_stack.append(dict(closing=PARENS[token.txt]))
            elif bool(parenthesis_stack) and token.txt == parenthesis_stack[-1]["closing"]:
                # Closing a scope
                parenthesis_stack.pop()
            # Don't modify at_sentence_start in this case
            yield token
            continue

        if token.kind != TOK.WORD or " " in token.txt:
            # No need to look at non-word tokens,
            # and we don't process multi-word composites
            yield token
            # We're now within a sentence
            at_sentence_start = False
            continue

        # The token is a word

        # Wrong word forms in Ritmyndir, more information than
        # in UniqueErrors
        # (not in acronyms: 'SKÍ' is not 'SKÝ', nor is 'PISA' 'PÍSA')
        if settings.ritmyndir.contains(token.txt) and not (len(token.txt) > 1 and token.txt.isupper()):
            rtok = add_ritmyndir_error(token)
            at_sentence_start = False
            # Update the context with the replaced token
            context = (prev_context + tuple(rtok.txt.split()))[-3:]
            yield rtok
            continue

        # Check unique errors - some of those may have
        # BÍN annotations via the compounder
        # Examples: 'kvenær' -> 'hvenær', 'starfssemi' -> 'starfsemi'
        # !!! TODO: Handle upper/lowercase
        if token.txt in settings.unique_errors.DICT:
            # Note: corrected is a tuple
            rtok = token
            corrected = settings.unique_errors.DICT[token.txt]
            assert isinstance(corrected, tuple)
            corrected_display = " ".join(corrected)
            if "S001" not in ignore_rules:
                for ix, corrected_word in enumerate(corrected):
                    if ix == 0:
                        rtok = replace_word(1, token, corrected_word, corrected_display)
                        at_sentence_start = False
                    else:
                        # In a multi-word sequence, we only mark the first
                        # token with a SpellingError
                        rtok = replace_word(1, token, corrected_word, None)
                    yield rtok
                    context = (prev_context + tuple(rtok.txt.split()))[-3:]
                    prev_context = context
            continue

        # Similarly, check Icelandic Error Corpus Nonwords
        if token.txt in settings.iec_nonwords.DICT:
            # Note: corrected is a tuple
            corrected = settings.iec_nonwords.DICT[token.txt]
            assert isinstance(corrected, tuple)
            corrected_display = " ".join(corrected)
            if "S001" not in ignore_rules:
                for ix, corrected_word in enumerate(corrected):
                    rtok = token
                    if ix == 0:
                        rtok = replace_word(1, token, corrected_word, corrected_display)
                        at_sentence_start = False
                    else:
                        # In a multi-word sequence, we only mark the first
                        # token with a SpellingError
                        rtok = replace_word(1, token, corrected_word, None)
                    yield rtok
                    context = (prev_context + tuple(rtok.txt.split()))[-3:]
                    prev_context = context
            else:
                yield token
            continue

        # And Icelandic Search Query Errors
        # NOTE removed due to worsened outcomes, look into further
        # if token.txt in Icesquer.DICT and "S001" not in ignore_rules:
        #    # Note: corrected is a tuple
        #    corrected = Icesquer.DICT[token.txt]
        #    assert isinstance(corrected, tuple)
        #    corrected_display = " ".join(corrected)
        #    for ix, corrected_word in enumerate(corrected):
        #        if ix == 0:
        #            rtok = replace_word(1, token, corrected_word, corrected_display)
        #            at_sentence_start = False
        #        else:
        #            # In a multi-word sequence, we only mark the first
        #            # token with a SpellingError
        #            rtok = replace_word(1, token, corrected_word, None)
        #        yield rtok
        #        context = (prev_context + tuple(rtok.txt.split()))[-3:]
        #        prev_context = context
        #    continue

        if token.error_code:
            # This token already has an associated error and eventual correction:
            # let it be
            if token.error_code in {"Z001", "Z002"}:
                pass
            else:
                yield token
                # We're now within a sentence
                at_sentence_start = False
                continue

        # Check wrong word forms, i.e. those that do not exist in BÍN
        # !!! TODO: Some error forms are present in BÍN but in a different
        # !!! TODO: case (for instance, 'á' as a nominative of 'ær').
        # !!! TODO: We are not handling those here.
        # !!! TODO: Handle upper/lowercase
        if not token.val and settings.cid_error_forms.contains(token.txt):
            rtok = token
            corr_txt = settings.cid_error_forms.get_correct_form(token.txt)
            if "S002" not in ignore_rules:
                rtok = replace_word(2, token, corr_txt, corr_txt)
            at_sentence_start = False
            # Update the context with the replaced token
            context = (prev_context + tuple(rtok.txt.split()))[-3:]
            yield rtok
            continue

        if is_immune(token):
            # Nothing more to do
            pass

        # Check rare (or nonexistent) words and see if we have a potential correction
        elif not token.val or is_rare(token):
            # Yes, this is a rare word that needs further attention
            if only_ci and token.txt[0].islower():  # TODO add check_caps here
                # Don't want to correct
                # Don't want to tag capitalized words, mostly foreign entities
                if "U001" not in ignore_rules:
                    token.set_error(
                        UnknownWordError(
                            code="001",
                            txt="Óþekkt orð: '{0}'".format(token.txt),
                            original=token.txt,
                            suggest=None,  # No suggest value available
                        )
                    )
                yield token
                at_sentence_start = False
                continue
            # We use context[-3:-1] since the current token is the last item
            # in the context tuple, and we want the bigram preceding it.
            if generate_suggestion_list:
                # The user wants to pick a correction so tokens should not be corrected automatically
                # except with wordlist candidates. No need to check apply_suggestions or suppress_suggestions
                # as they should be mutually exclusive. Same logic goes for not checking only_suggest
                suggestions = corrector.suggest_list(
                    token.txt,
                    context=tuple(context[-3:-1]),
                    at_sentence_start=at_sentence_start,
                )
                final_sugg_list: List[str] = []
                m_list: List[List[BIN_Tuple]] = []
                for sugg, _ in suggestions:
                    _, m = db.lookup_g(sugg, at_sentence_start=at_sentence_start)
                    if is_valid_suggestion(token, m, sugg):
                        if sugg in final_sugg_list:
                            # Sometimes we get the same value twice as a candidate
                            continue
                        final_sugg_list.append(sugg)
                        m_list.append(m)
                    continue
                # Check if we got any hits:
                if final_sugg_list:
                    best_cand = final_sugg_list[0]
                    text = f"Orðið '{token.txt}' gæti átt að vera '{best_cand}'"
                    # We add the most likely candidate as the suggest value
                    if "S002" not in ignore_rules:
                        token.set_error(
                            SpellingSuggestion(
                                "002",
                                text,
                                token.txt,
                                best_cand,
                                final_sugg_list,
                            )
                        )
                        # NOTE: We add each meaning. When the user picks a suggestion,
                        # the other suggestions and meanings need to be deleted
                        # if the parser hasn't already done so, and the sentence possibly reparsed.
                        for mx in m_list:
                            token.add_corrected_meanings(mx)
                    yield token
                    at_sentence_start = False
                    continue
            corrected_txt = corrector.correct(
                token.txt,
                context=tuple(context[-3:-1]),
                at_sentence_start=at_sentence_start,
            )
            _, m = db.lookup_g(corrected_txt, at_sentence_start=at_sentence_start)
            if is_valid_suggestion(token, m, corrected_txt):
                # We have a candidate correction: take a closer look at it
                if not apply_suggestions and only_suggest(token, m):
                    # We have a candidate correction but the original word does
                    # exist in BÍN, so we're not super confident: yield a suggestion
                    # or no annotation if suppress_suggestions is True
                    if suppress_suggestions or token.error_code:
                        # If the token already contains an error and we're not so certain
                        # about this new one, we yield no annotation
                        yield token
                    else:
                        rtok = token
                        if "W001" not in ignore_rules:
                            rtok = suggest_word(1, token, corrected_txt, m)
                        yield rtok
                    # We do not update the context in this case
                    at_sentence_start = False
                    continue
                else:
                    # We have a better candidate and are confident that
                    # it should replace the original word: yield it
                    if Settings.DEBUG:
                        print("Corrected '{0}' to '{1}'".format(token.txt, corrected_txt))
                    ctok = token
                    if suggest_not_correct and "W001" not in ignore_rules:
                        # Only suggest_word, not correct
                        ctok = suggest_word(1, token, corrected_txt, m)
                    elif "S004" not in ignore_rules:
                        ctok = correct_word(4, token, corrected_txt, m)
                    yield ctok
                    # Update the context with the corrected token
                    context = (prev_context + tuple(ctok.txt.split()))[-3:]
                    at_sentence_start = False
                    continue

        # Check for completely unknown and uncorrectable words
        if not token.val and not token.error_code:
            # No annotation and not able to correct:
            # mark the token as an unknown word
            # (but only as a warning if it is an uppercase word or
            # if we're within parentheses). A word with a capital inside
            # it is a name ('easyJet', 'iHerb'), as a capitalized one is.
            if token.txt[0].islower() and not has_inner_capital(token.txt) and "U001" not in ignore_rules:
                token.set_error(
                    UnknownWordError(
                        code="001",
                        txt=f"Óþekkt orð: '{token.txt}'",
                        original=token.txt,
                        suggest=None,  # No suggest value available
                    )
                )

        if token.error is True:
            # Erase the boolean error continuation marker:
            # we no longer need it
            token.set_error(None)

        yield token
        at_sentence_start = False


def fix_capitalization(
    token_stream: Iterable[CorrectToken],
    db: GreynirBin,
    token_ctor: TokenCtor,
    only_ci: bool,
    ignore_rules: FrozenSet[str],
    settings: Settings,
    corrector: Corrector,
) -> Iterator[CorrectToken]:
    """Annotate tokens with errors if they are capitalized incorrectly"""
    stems = settings.capitalization_errors.SET_REV
    wrong_stems = settings.capitalization_errors.SET
    lower_case_stems = settings.capitalization_errors.SET_LOWER

    # This variable must be defined before is_wrong() because
    # the function closes over it
    # The states are ("sentence_start", "after_ordinal", "in_sentence")
    state = "sentence_start"
    # True if the last token was a colon. A capital letter is optional
    # after a colon, unless direct speech follows (ritreglur, 1.2.1):
    # 'Ég þarf að kaupa þrennt: mjólk, brauð og smjör.'
    after_colon = False

    def is_mostly_capitalized(capitalized: str, word: str) -> bool:
        """Return True if the language model has seen the capitalized form
        of the word far more often than the one in lower case"""
        freq = corrector.freq(capitalized)
        return corrector.is_known(capitalized) and freq >= NAME_CAPITALIZATION_MIN_RATIO * max(corrector.freq(word), 1)

    def is_wrong(token: CorrectToken) -> bool:
        """Return True if the token's text is wrongly capitalized"""
        word = token.txt
        lower = True
        if is_cap(word):
            if state != "in_sentence":
                # An uppercase word at the beginning of a sentence can't be wrong
                return False
            if word in WRONG_ACRONYMS:
                return True
            if token.val and any(is_cap(m.stofn) and "-" not in m.stofn for m in cast(Iterable[BIN_Tuple], token.val)):
                # The token has a proper BÍN meaning as-is, i.e. upper case:
                # it's probably correct
                return False
            # Sænskur -> sænskur
            rev_word = word.lower()
            lower = False
        elif word.islower():
            if state == "sentence_start" and not after_colon:
                # A lower case word at the beginning of a sentence is definitely wrong
                return True
            if len(word) >= 3 and word[1] == "-":
                if word[0] in "abcdefghijklmnopqrstuvwxyz":
                    # Something like 'b-deildin' or 'a-flokki' which should probably
                    # be 'B-deildin' or 'A-flokki'
                    return True
            if "-" in word:
                # norður-kórea -> Norður-Kórea
                rev_word = "-".join(part.capitalize() for part in word.split("-"))
            else:
                # íslendingur -> Íslendingur
                # finni -> Finni
                rev_word = word.capitalize()
        else:
            # All upper case or other strange/mixed capitalization:
            # don't bother
            return False
        rev_meanings = db.meanings(rev_word) or []
        # If this is a word without BÍN meanings ('ástralía') but
        # an reversed-case version is in BÍN (without being a compound),
        # consider that an error. Also, we don't correct to a
        # (fist) person name in this way; that would be too broad, and,
        # besides, the current person name logic in bintokenizer.py
        # would erase the error annotation on the token.
        tval = cast(Iterable[BIN_Tuple], token.val or [])
        # Names of people are not considered
        other_names = {"ism", "erm"}
        if tval and not is_mostly_capitalized(rev_word, word):
            # Neither are names of companies and the like, where the word in
            # lower case is a compound of known words and is not much rarer
            # than the name: 'viðskiptaþróun' is also the name of a company
            # (but 'sjálfstæðisflokksins' is hardly ever seen in lower case)
            other_names = {"ism", "erm", "fyr", "heö"}
        if lower and any("-" not in m.stofn and m.fl not in other_names for m in rev_meanings):
            # We find reversed-case meanings in BÍN: do a further check
            if all(m.stofn.islower() != lower or "-" in m.stofn for m in cast(Iterable[BIN_Tuple], token.val)):
                # If the word has no non-composite meanings
                # in its original case, this is probably an error
                return True
        # If we find any of the 'wrong' capitalizations in the error set,
        # this is definitely an error
        if any(emulate_case(m.stofn, template=word) in wrong_stems for m in rev_meanings):
            if not (lower and any(m.stofn in lower_case_stems for m in tval)):
                return True
            # 'Alþingismaður' is given as an error, and BÍN has that form
            # as well as 'alþingismaður': the word in lower case is right
        # If we don't find any of the stems of the "corrected"
        # meanings in the corrected error set (SET_REV),
        # the word was correctly capitalized
        if all(m.stofn not in stems for m in rev_meanings):
            return False
        # Potentially wrong, but check for a corner
        # case: the original word may exist in its
        # original case in a non-noun/adjective category,
        # such as "finni" and "finna" as a verb
        if lower and any(m.ordfl not in {"kk", "kvk", "hk", "lo"} for m in tval):
            # Not definitely wrong
            return False
        # Definitely wrong
        return True

    for token in token_stream:
        if token.kind == TOK.S_BEGIN or token.kind == TOK.P_BEGIN:
            token.set_capitalization(state)
            yield token
            state = "sentence_start"
            continue
        # !!! TODO: Consider whether to overwrite previous error,
        # !!! if token.error is not None
        if token.kind in {TOK.WORD, TOK.PERSON, TOK.ENTITY}:
            if is_wrong(token):
                if token.txt.islower() or "-" in token.txt and token.txt.split("-")[0].islower():
                    if "Z002" not in ignore_rules:
                        # Token is lowercase but should be capitalized
                        original_txt = token.txt
                        # !!! TODO: Maybe the following should be just token.txt.capitalize()
                        if "-" in token.txt:
                            correct = "-".join(part.capitalize() for part in token.txt.split("-"))
                        elif " " in token.txt and token.kind != TOK.WORD:
                            # For person and entity names, convert each part of
                            # a multi-part name to upper case
                            correct = token.txt.title()
                        else:
                            correct = token.txt.capitalize()
                        _, m = db.lookup_g(correct, True)
                        token = token_ctor.Word(correct, m, token=token)
                        token.set_error(
                            CapitalizationError(
                                "002",
                                "Orð á að byrja á hástaf: '{0}'".format(original_txt),
                                original=original_txt,
                                suggest=correct,
                            )
                        )
                elif token.txt in WRONG_ACRONYMS:
                    if "Z006" not in ignore_rules:
                        original_txt = token.txt
                        correct = token.txt.upper()
                        _, m = db.lookup_g(correct, False)
                        token = token_ctor.Word(correct, m, token=token)
                        token.set_error(
                            CapitalizationError(
                                "006",
                                "Hánefni á að samanstanda af hástöfum: '{0}'".format(original_txt),
                                original=original_txt,
                                suggest=original_txt.upper(),
                            )
                        )
                else:
                    if "Z001" not in ignore_rules:
                        # Token is capitalized but should be lower case
                        # NOTE: We skip checks for adjectives as they are in most cases a part of
                        # a named entity (Danska ríkisútvarpið, Íslensk erfðagreining) that
                        # the system does not recognize. In the case of better NER, this should
                        # be reverted.
                        original_txt = token.txt
                        correct = token.txt.lower()
                        _, m = db.lookup_g(correct, False)
                        token = token_ctor.Word(correct, m, token=token)
                        token.set_error(
                            CapitalizationError(
                                "001",
                                "Orð á að byrja á lágstaf: '{0}'".format(original_txt),
                                original=original_txt,
                                suggest=token.txt.lower(),
                            )
                        )
        elif token.kind in {TOK.DATEREL, TOK.DATEABS}:
            if any(m in token.txt for m in MONTH_NAMES_CAPITALIZED) and "Z003" not in ignore_rules:
                # There is a capitalized month name within the token: suspicious
                if token.txt.upper() == token.txt:
                    # ALL-CAPS: don't worry about it
                    pass
                elif state == "sentence_start" and token.txt.startswith(MONTH_NAMES_CAPITALIZED):
                    # At the sentence start, it's OK to have a capitalized month name.
                    # Note that after an ordinal (state='after_ordinal'), a capitalized
                    # month name is not allowed.
                    pass
                else:
                    # Wrong capitalization of month name: replace it
                    if state == "sentence_start":
                        lower = token.txt.capitalize()
                    else:
                        lower = token.txt.lower()
                    original_txt = token.txt
                    original = token.original
                    tval = cast(Tuple[int, int, int], token.val)
                    if token.kind == TOK.DATEREL:
                        token = token_ctor.Daterel(lower, tval[0], tval[1], tval[2])
                    else:
                        assert token.kind == TOK.DATEABS
                        token = token_ctor.Dateabs(lower, tval[0], tval[1], tval[2])
                    token.original = original
                    token.set_error(
                        CapitalizationError(
                            "003",
                            "Í dagsetningunni '{0}' á mánaðarnafnið " "að byrja á lágstaf".format(original_txt),
                            original=original_txt,
                            suggest=original_txt.lower(),
                        )
                    )
        token.set_capitalization(state)
        yield token
        if state == "sentence_start" and token.kind == TOK.ORDINAL:
            # Special state if we've only seen ordinals at the start
            # of a sentence. In this state, both upper and lower case
            # words are allowed.
            state = "after_ordinal"
        elif token.kind != TOK.PUNCTUATION:
            # Punctuation is not enough to change the state, but
            # all other tokens do change it to in_sentence
            state = "in_sentence"
            after_colon = False
        elif token.kind == TOK.PUNCTUATION and token.txt == ":":
            # Assume we're back at sentence start after a colon
            state = "sentence_start"
            after_colon = True
        elif after_colon and token.txt in OPENING_QUOTES:
            # Direct speech after the colon: a sentence starts here
            after_colon = False


def late_fix_capitalization(
    token_stream: Iterable[CorrectToken],
    db: GreynirBin,
    token_ctor: TokenCtor,
    only_ci: bool,
    ignore_rules: FrozenSet[str],
    suppress_suggestions: bool,
    settings: Settings,
) -> Iterator[CorrectToken]:
    """Annotate final, coalesced tokens with errors
    if they are capitalized incorrectly"""

    def number_error(token: CorrectToken, replace: str, code: str, instruction_txt: str) -> CorrectToken:
        """Mark a number token with a capitalization error"""
        original_txt = token.txt
        num, cases, genders = cast(NumberTuple, token.val)
        ct = token_ctor.Number(replace, num, cases, genders)
        assert isinstance(ct, CorrectToken)
        ct.original = token.original
        ct.set_error(
            CapitalizationError(
                code,
                "Töluna eða fjárhæðina '{0}' á að rita {1}".format(original_txt, instruction_txt),
                original=original_txt,
                suggest=replace,
            )
        )
        return ct

    at_sentence_start = False
    stems = settings.capitalization_errors.SET
    for token in token_stream:
        if token.kind == TOK.S_BEGIN:
            yield token
            at_sentence_start = True
            continue
        if (
            isinstance(token, CorrectToken)  # type: ignore
            and token.error_code == "Z002"
            and " " in token.txt
            and token.original
            and " " not in token.error_original
        ):
            # 'félags- og barnamálaráðherra datt':
            # The capitalization error in the first word of sentence has been corrected ('Félags-').
            # The compound is then amalgamated at later stages but the error is not updated there.
            new_error_original = emulate_case(token.original, template=token.error_original)
            new_error_suggest = emulate_case(token.txt, template=token.error_suggest)
            token.set_error(
                CapitalizationError(
                    token.error_code[1:],
                    "Orð á að byrja á hástaf: '{}'".format(token.txt),
                    new_error_original,
                    new_error_suggest,
                )
            )
        elif token.kind == TOK.WORD:
            if token.cap_in_sentence and " " in token.txt:
                # Special check for compounds such as 'félags- og barnamálaráðherra'
                # that were not checked in fix_capitalization because compounds hadn't
                # been amalgamated at that point
                if any(m.stofn in stems for m in token.meanings):
                    if token.txt[0].isupper():
                        code = "001"
                        case = "lág"
                        correct = token.txt.lower()
                    else:
                        code = "002"
                        case = "há"
                        correct = token.txt.capitalize()
                    _, m = db.lookup_g(correct, True)
                    if "Z" + code not in ignore_rules:
                        token = token_ctor.Word(correct, m, token=token)
                        token.set_error(
                            CapitalizationError(
                                code,
                                "Rita á '{0}' með {1}staf".format(token.txt, case),
                                original=token.txt,
                                suggest=correct,
                            )
                        )
            if (
                suppress_suggestions
                and token.error_code == "Z001"
                and isinstance(token.val, list)
                and any(getattr(v, "ordfl") == "lo" for v in token.val)
            ):
                orig = token.original.strip() if token.original else token.txt
                token.remove_error(orig)

        elif token.kind == TOK.NUMBER:
            if re.match(r"[0-9.,/-]+$", token.txt) or token.txt.isupper():
                # '1.234,56' or '3/4' or "-6" or '24 MILLJÓNIR' is always OK
                pass
            elif at_sentence_start:
                if token.txt[0].isnumeric() and not token.txt[1:].islower():
                    # '500 Milljónir' at sentence start
                    if "Z004" not in ignore_rules:
                        token = number_error(token, token.txt.lower(), "004", "með lágstöfum")
                elif token.txt[0].isupper() and not token.txt[1:].islower():
                    # 'Fimm Hundruð milljónir' at sentence start
                    if "Z005" not in ignore_rules:
                        token = number_error(
                            token,
                            token.txt.capitalize(),
                            "005",
                            "með hástaf aðeins í upphafi",
                        )
                elif token.txt[0].islower():
                    # 'fimm hundruð milljónir' at sentence start
                    # TODO that case is picked up by Z002 earlier, can't find
                    # a case picked up here
                    if "Z006" not in ignore_rules:
                        token = number_error(token, token.txt.capitalize(), "006", "með hástaf")
            elif token.txt.islower():
                # All lower case: OK
                pass
            else:
                # Mixed case: something strange going on
                if "Z004" not in ignore_rules:
                    token = number_error(token, token.txt.lower(), "004", "með lágstöfum")
        elif token.kind == TOK.AMOUNT:
            if token.txt.islower() or token.txt.isupper():
                # All lower case or ALL-CAPS: don't worry about it
                pass
            else:
                # Mixed case: something strange going on
                original = token.original
                original_txt = token.txt
                lower = token.txt.lower()
                # token.val tuple: (n, iso, cases, genders)
                tval2 = cast(Tuple[float, str, Any, Any], token.val)
                token = token_ctor.Amount(lower, tval2[1], tval2[0], tval2[2], tval2[3])
                token.original = original
                assert isinstance(token, CorrectToken)
                if "Z005" not in ignore_rules:
                    token.set_error(
                        CapitalizationError(
                            "005",
                            "Fjárhæðina '{0}' á að rita " "með lágstöfum".format(original_txt),
                            original=original_txt,
                            suggest=lower,
                            is_warning=True,
                        )
                    )
        elif token.kind == TOK.MEASUREMENT:
            # !!! TODO
            pass
        yield token
        if token.kind != TOK.PUNCTUATION and token.kind != TOK.ORDINAL:
            # !!! TODO: This may need to be made more intelligent
            at_sentence_start = False


def unicode_replacement(txt: str) -> str:
    """Replace some composite glyphs with single code points"""
    return re.sub(
        UNICODE_REGEX,
        lambda match: UNICODE_REPLACEMENTS[match.group()],
        txt,
    )


def substitute(txt: str, span: Tuple[int, int], new: str) -> str:
    """Substitute a span with a single or empty character 'new'."""
    return txt[: span[0]] + new + txt[span[1] :]


def late_fix_merges(
    token_stream: Iterable[CorrectToken],
    ignore_wordlist: Set[str],
    ignore_rules: FrozenSet[str],
) -> Iterator[CorrectToken]:
    """Annotate tokens where error annotation has disappeared due to token
    merging and delete annotations for tokens in ignore wordlist"""
    # Number of tokens to come that are within the span of an error
    # which suggests a replacement for the whole span
    covered = 0
    for token in token_stream:
        # A token within the span of a corrected phrase ('af hjartans list' ->
        # 'af hjartans lyst') is accounted for by the annotation of the phrase
        in_corrected_span = covered > 0
        if in_corrected_span:
            covered -= 1
        elif isinstance(token, CorrectToken) and token.error_span > 1 and token.error_suggest:
            covered = token.error_span - 1
        # Add annotations if token text has been changed, excluding soft hyphen deletion
        if (
            token.original
            and token.txt.strip() != unicode_replacement(token.original.strip())
            and isinstance(token, CorrectToken)  # type: ignore
            and not token.error
            and not in_corrected_span
        ):
            if token.error_code in ignore_rules or "S005" in ignore_rules:
                token.remove_error(token.original)
            else:
                token.set_error(
                    SpellingError(
                        "005",
                        "Rita á '{}' sem '{}'".format(token.original.strip(), token.txt).strip(),
                        original=token.original.strip(),
                        suggest=token.txt,
                    ),
                )
        elif (
            isinstance(token, CorrectToken)  # type: ignore
            and token.error
            and " " in token.txt
            and token.error_suggest
            and " " not in token.error_suggest
            and token.original
        ):
            # An error was added to a word before it was merged with others
            # into this token ('gospel- og popppsöngkona')
            if token.txt.strip() == unicode_replacement(token.original.strip()):
                # The word was not changed, so this is a suggestion or a warning
                # about it ('þrúgu- og víniðnaðinum': 'þrúgu' -> 'hrúgu'?;
                # 'hægra megin á': 'megin á' -> 'meginá'?). It was not certain
                # to begin with, the parse can no longer confirm it, and it
                # cannot be shown as a correction of the whole token
                token.remove_error(token.txt)
            elif token.error_code in ignore_rules or "S005" in ignore_rules:
                token.remove_error(token.original.strip())
            else:
                # The word was corrected: the correction is of the token
                token.set_error(
                    SpellingError(
                        "005",
                        "Rita á '{}' sem '{}'".format(token.original.strip(), token.txt).strip(),
                        original=token.original.strip(),
                        suggest=token.txt,
                    ),
                )

        # Remove all annotations and revert corrections for tokens in whitelist/wordlist
        # NOTE: Only checks for the case present in the whitelist
        if token.original and token.original.strip() in ignore_wordlist:
            token.remove_error(token.original.strip())
        yield token


def create_template_dict(
    explanation: str,
    explanation_w_sugg: str,
    error_warning: Type[ToneOfVoiceWarning] | Type[TabooWarning],
    words: Dict[str, Tuple[str, str]],
) -> TemplateDict:
    return TemplateDict(
        explanation=explanation,
        explanation_w_sugg=explanation_w_sugg,
        error_warning=error_warning,
        words=words,
    )


def check_wording(
    token_stream: Iterable[CorrectToken],
    settings: Settings,
    db: GreynirBin,
    suggest_not_correct: bool,
) -> Iterator[CorrectToken]:
    """Annotate words to be flagged, with warnings. Here we check for both taboo words and
    tone of voice issues as determined by an additional config, if given."""
    taboo_data = create_template_dict(
        "Óheppilegt eða óviðurkvæmilegt orð",
        "Óheppilegt eða óviðurkvæmilegt orð, skárra væri t.d. ",
        TabooWarning,
        settings.taboo_words.DICT,
    )
    tone_of_voice_data = create_template_dict(
        "Orðið er ekki í samræmi við raddblæ okkar",
        "Orðið er ekki í samræmi við raddblæ okkar, í staðinn gætirðu notað",
        ToneOfVoiceWarning,
        settings.tone_of_voice_words.DICT,
    )

    def handle_template_data(token_stream: Iterable[CorrectToken], tdict: TemplateDict) -> Iterator[CorrectToken]:
        for token in token_stream:
            # Check taboo words
            if token.val is not None and token.has_meanings and token.txt not in NOT_TABOO:
                # We skip checks for tokens already containing an error, as the flagged word
                # might be the system's invention.
                for m in token.meanings:
                    key = m.stofn.replace("-", "")
                    # First, look up the lemma + _ + word category
                    t = tdict["words"].get(key + "_" + m.ordfl)
                    if t is None:
                        # Then, look up the lemma only
                        t = tdict["words"].get(key)
                    if t is not None:
                        # Flagged word
                        replacement, detail = t
                        # There can be multiple suggested replacements,
                        # for instance 'þungunarrof_hk/meðgöngurof_hk'
                        sw = replacement.split("/")
                        suggestion = ""
                        suggest = None

                        suggest, sugg_cat = sw[0].split("_")
                        sugglist: List[str] = []
                        if len(sw) == 1 and sw[0].split("_")[0] == key:
                            # We have a single suggested word, which is the same as the
                            # flagged word: there is no suggestion, only a notification
                            explanation = tdict["explanation"]
                        else:
                            suggestion = ", ".join(f"'{w.split('_')[0]}'" for w in sw)
                            # Trick to replace the last ", " with " eða ":
                            # replace the first " ," with " aðe " in a reversed string,
                            # then re-reverse it
                            suggestion = suggestion[::-1].replace(" ,", " aðe ", 1)[::-1]
                            explanation = f'{tdict["explanation_w_sugg"]} {suggestion}'
                            sugglist = list(w.split("_")[0] for w in sw)
                        if (
                            token.error_code
                            and token.original
                            and token.error_code[0] == "W"
                            and token.txt.strip() != token.original.strip()
                        ):
                            # The system seems to have used automatic methods to 'correct'
                            # to a flagged word: remove the error
                            orig = token.original.strip() if token.original else token.txt.strip()
                            token.remove_error(orig)
                        else:
                            val = token[2]
                            beyging = ""
                            if isinstance(val, list) and len(val) > 0:
                                val0 = val[0]
                                if isinstance(val0, BIN_Tuple):
                                    beyging = val0.beyging
                            if beyging:
                                suggest_object = db.lookup_variants(suggest, sugg_cat, beyging, lemma=suggest)
                                if suggest_object:
                                    bmynd = suggest_object[0].bmynd
                                    suggest = emulate_case(bmynd, template=token.txt)
                                # Word not found in BÍN
                                # else:
                                token.set_error(
                                    tdict["error_warning"](
                                        "001",
                                        explanation,
                                        detail or None,
                                        token.txt,
                                        suggest,
                                        sugglist,
                                    )
                                )
                        break
            yield token

    token_stream = handle_template_data(token_stream, taboo_data)
    token_stream = handle_template_data(token_stream, tone_of_voice_data)
    yield from token_stream


def check_style(
    token_stream: Iterable[CorrectToken],
    db: GreynirBin,
    ignore_rules: FrozenSet[str],
) -> Iterator[CorrectToken]:
    """Annotate context-independent, word-level style errors"""

    for token in token_stream:
        # Check style
        if token.has_meanings and not token.has_error:
            # Check whether the token meanings are all marked with
            # style warnings in BÍN
            _, k_meanings = db.lookup_ksnid(token.txt)
            if k_meanings and all(style_warning(k) for k in k_meanings) and "Y001/w" not in ignore_rules:
                # Every meaning has a style warning in BÍN: Annotate it.
                # We use the first meaning only, but theoretically there could
                # be different annotations for different meanings.
                k = k_meanings[0]
                warning = STYLE_WARNINGS[style_warning(k)]
                # Check whether we have a suggestion in BÍN
                suggestion = None
                suffix = ""

                if k.millivisun:
                    # Cross-reference to another word
                    k_suggestions = db.lookup_id(k.millivisun)
                    # Find the same inflection form as the original word, if available
                    k_sugg = next((s for s in k_suggestions if s.mark == k.mark), None)
                    if k_sugg is not None:
                        # Found a suggestion: emulate its case
                        suggestion = emulate_case(k_sugg.bmynd, template=token.txt)
                        suffix = f", en '{suggestion}' er lagt til í staðinn"
                token.set_error(
                    StyleWarning(
                        code="001",
                        txt=f"Orðið gæti verið {warning}",
                        detail=(
                            f"'{token.txt}' er merkt sem '{warning}' " f"í Beygingarlýsingu íslensks nútímamáls{suffix}"
                        ),
                        original=token.txt,
                        suggest=suggestion,
                    )
                )
        yield token


class Correct_TOK(Bin_TOK):

    """A derived class to override token construction methods
    as required to generate CorrectToken instances instead of
    tokenizer.TOK instances"""

    @staticmethod
    def Word(
        t: Union[Tok, str],
        m: Optional[BIN_TupleList] = None,
        token: Union[None, Tok, Sequence[Tok]] = None,
    ) -> CorrectToken:
        """Override the TOK.Word constructor to create a CorrectToken instance"""
        assert isinstance(t, str)
        ct = CorrectToken.word(t, m)
        if token is not None:
            # This token is being constructed in reference to a previously
            # generated token, or a list of tokens, which might have had
            # an associated error: make sure that it is preserved
            ct.copy(token)
            ct.copy_capitalization(token)
        return ct

    @staticmethod
    def Number(
        t: Union[Tok, str],
        n: float,
        cases: Optional[List[str]] = None,
        genders: Optional[List[str]] = None,
        token: Optional[Tok] = None,
    ) -> CorrectToken:
        """Override the TOK.Number constructor to create a CorrectToken instance"""
        assert isinstance(t, str)
        ct = CorrectToken(TOK.NUMBER, t, (n, cases, genders))
        if token is not None:
            # This token is being constructed in reference to a previously
            # generated token, or a list of tokens, which might have had
            # an associated error: make sure that it is preserved
            ct.copy(token, coalesce=True)
        return ct

    @staticmethod
    def Amount(
        t: Union[Tok, str],
        iso: str,
        n: float,
        cases: Optional[List[str]] = None,
        genders: Optional[List[str]] = None,
        token: Optional[Tok] = None,
    ) -> CorrectToken:
        """Override the TOK.Amount constructor to create a CorrectToken instance"""
        assert isinstance(t, str)
        ct = CorrectToken(TOK.AMOUNT, t, (n, iso, cases, genders))
        if token is not None:
            # This token is being constructed in reference to a previously
            # generated token, or a list of tokens, which might have had
            # an associated error: make sure that it is preserved
            ct.copy(token, coalesce=True)
        return ct

    @staticmethod
    def Currency(
        t: Union[Tok, str],
        iso: str,
        cases: Optional[List[str]] = None,
        genders: Optional[List[str]] = None,
        token: Optional[CorrectToken] = None,
    ) -> CorrectToken:
        """Override the TOK.Currency constructor to create a CorrectToken instance"""
        assert isinstance(t, str)
        ct = CorrectToken(TOK.CURRENCY, t, (iso, cases, genders))
        if token is not None:
            # This token is being constructed in reference to a previously
            # generated token, or a list of tokens, which might have had
            # an associated error: make sure that it is preserved
            ct.copy(token, coalesce=True)
        return ct

    @staticmethod
    def Person(
        t: Union[Tok, str],
        m: Optional[PersonNameList] = None,
        token: Optional[Tok] = None,
    ) -> CorrectToken:
        """Override the TOK.Person constructor to create a CorrectToken instance"""
        assert isinstance(t, str)
        ct = CorrectToken(TOK.PERSON, t, m)
        if token is not None:
            # This token is being constructed in reference to a previously
            # generated token, or a list of tokens, which might have had
            # an associated error: make sure that it is preserved
            ct.copy(token)
        return ct

    @staticmethod
    def Entity(t: Union[Tok, str], token: Optional[Tok] = None) -> CorrectToken:
        """Override the TOK.Entity constructor to create a CorrectToken instance"""
        assert isinstance(t, str)
        ct = CorrectToken(TOK.ENTITY, t, None)
        if token is not None:
            # This token is being constructed in reference to a previously
            # generated token, or a list of tokens, which might have had
            # an associated error: make sure that it is preserved
            ct.copy(token)
        return ct

    @staticmethod
    def Dateabs(t: Union[Tok, str], y: int, m: int, d: int, token: Optional[Tok] = None) -> CorrectToken:
        """Override the TOK.Dateabs constructor to create a CorrectToken instance"""
        assert isinstance(t, str)
        ct = CorrectToken(TOK.DATEABS, t, (y, m, d))
        if token is not None:
            # This token is being constructed in reference to a previously
            # generated token, or a list of tokens, which might have had
            # an associated error: make sure that it is preserved
            ct.copy(token)
        return ct

    @staticmethod
    def Daterel(t: Union[Tok, str], y: int, m: int, d: int, token: Optional[Tok] = None) -> CorrectToken:
        """Override the TOK.Daterel constructor to create a CorrectToken instance"""
        assert isinstance(t, str)
        ct = CorrectToken(TOK.DATEREL, t, (y, m, d))
        if token is not None:
            # This token is being constructed in reference to a previously
            # generated token, or a list of tokens, which might have had
            # an associated error: make sure that it is preserved
            ct.copy(token)
        return ct

    @classmethod
    def before_composition(cls, tq: List[Tok]) -> None:
        """Overridable function to look at and eventually
        modify a token queue before it is amalgamated
        into a composite word"""
        # We roll back any spelling corrections up to the
        # last word in the token sequence
        for ix, t in enumerate(tq[0:-1]):
            if isinstance(t, CorrectToken) and t.error_code == "S004":
                # Spelling error: roll back correction
                tq[ix] = CorrectToken(TOK.WORD, t.error_original, t.val, t.original, t.origin_spans)


class CorrectionPipeline(DefaultPipeline):

    """Override the default tokenization pipeline defined in bintokenizer.py
    in GreynirPackage, adding a correction phase"""

    # Use the Correct_TOK class to construct tokens, instead of
    # TOK (tokenizer.py) or Bin_TOK (bintokenizer.py)
    _token_ctor = cast(TokenConstructor, Correct_TOK)

    def __init__(
        self,
        text_or_gen: StringIterable,
        settings: Settings,
        **options: Any,
    ) -> None:
        super().__init__(text_or_gen, **options)
        self._corrector: Optional[Corrector] = None
        # If only_ci is True, we only correct context-independent errors
        self._only_ci = options.pop("only_ci", False)
        # If apply_suggestions is True, we are aggressive in modifying
        # tokens with suggested corrections, i.e. not just suggesting them
        self._apply_suggestions = options.pop("apply_suggestions", False)
        # If generate_suggestion_list is True, we get a list of suggestions from
        # the spelling suggestion module
        self._generate_suggestion_list = options.pop("generate_suggestion_list", False)
        # Skip spelling suggestions
        self._suppress_suggestions = options.pop("suppress_suggestions", False)
        # Only give suggestions, don't correct everything automatically.
        # Currently only applies to lookup_unknown_words and check_wording.
        self._suggest_not_correct = options.pop("suggest_not_correct", False)
        # Wordlist for words that should not be marked as errors or corrected
        self._ignore_wordlist = options.pop("ignore_wordlist", set())
        self._ignore_rules = cast(frozenset[str], options.pop("ignore_rules", frozenset()))
        self.settings = settings

    def clone(
        self,
        text_or_gen: StringIterable,
        *,
        ignore_rules: Optional[frozenset[str]] = None,
        suppress_suggestions: Optional[bool] = None,
    ) -> "CorrectionPipeline":
        """Return a pipeline with the options of this one, for the given text.
        A pipeline holds the text that it is tokenizing, so an object that
        is shared between threads (GreynirCorrect, GreynirCorrectAPI) must
        tokenize each text with a pipeline of its own."""
        pipeline = copy.copy(self)
        pipeline._text_or_gen = text_or_gen
        pipeline._db = None
        if ignore_rules is not None:
            pipeline._ignore_rules = ignore_rules
        if suppress_suggestions is not None:
            pipeline._suppress_suggestions = suppress_suggestions
        # The phases are bound methods of this pipeline: bind them to the copy
        pipeline._phases = [
            getattr(pipeline, phase.__name__) if getattr(phase, "__self__", None) is self else phase
            for phase in self._phases
        ]
        return pipeline

    def correct_tokens(self, stream: TokenIterator) -> TokenIterator:
        """Add a correction pass just before BÍN annotation"""
        assert self._db is not None
        return parse_errors(stream, self._db, self._only_ci, self._ignore_rules, self.settings)

    def check_spelling(self, stream: TokenIterator) -> TokenIterator:
        """Attempt to resolve unknown words"""
        # Create a Corrector on the first invocation
        assert self._db is not None
        if self._corrector is None:
            self._corrector = Corrector(self._db)
        only_ci = self._only_ci
        ignore_rules = self._ignore_rules

        # Shenanigans to satisfy mypy
        token_ctor = cast(TokenCtor, self._token_ctor)
        ct_stream = cast(Iterator[CorrectToken], stream)
        # Fix compound words
        ct_stream = fix_compound_words(ct_stream, self._db, token_ctor, only_ci, ignore_rules, self.settings)
        # Fix multiword error phrases
        if not only_ci:
            ct_stream = handle_multiword_errors(ct_stream, self._db, token_ctor, ignore_rules, self.settings)
        # Fix capitalization
        ct_stream = fix_capitalization(
            ct_stream, self._db, token_ctor, only_ci, ignore_rules, self.settings, self._corrector
        )
        # Fix single-word errors
        ct_stream = lookup_unknown_words(
            ct_stream,
            token_ctor,
            self._corrector,
            only_ci,
            ignore_rules,
            self._apply_suggestions,
            self._suppress_suggestions,
            self._generate_suggestion_list,
            self._suggest_not_correct,
            self.settings,
        )
        # Check taboo words and tone of voice words
        err_codes = {"T001/w", "T001", "V001/w", "V001"}
        if not only_ci and all(code not in ignore_rules for code in err_codes):
            ct_stream = check_wording(ct_stream, self.settings, self._db, self._suggest_not_correct)
        # Check context-independent style errors, indicated in BÍN
        ct_stream = check_style(ct_stream, self._db, ignore_rules)
        return ct_stream

    def final_correct(self, stream: TokenIterator) -> TokenIterator:
        """Final correction pass"""
        assert self._db is not None
        # Fix capitalization of final, coalesced tokens, such
        # as numbers ('24 Milljónir') and amounts ('3 Þúsund Dollarar')
        ct_stream = cast(Iterator[CorrectToken], stream)
        token_ctor = cast(TokenCtor, self._token_ctor)
        ct_stream = late_fix_capitalization(
            ct_stream,
            self._db,
            token_ctor,
            self._only_ci,
            self._ignore_rules,
            self._suppress_suggestions,
            self.settings,
        )
        ct_stream = late_fix_merges(ct_stream, self._ignore_wordlist, self._ignore_rules)
        return ct_stream


def settings_or_default(settings: Optional[Settings] = None) -> Settings:
    """Return the given settings or a cached default if not given"""
    if settings is not None:
        # If a settings object is provided, use it
        return settings
    global _cached_settings
    cached = _cached_settings
    if cached is None:
        # Create a new default settings object and cache it. The lock is
        # there so that threads that start at the same time load it once.
        with _cached_settings_lock:
            cached = _cached_settings
            if cached is None:
                _cached_settings = cached = load_config()
    return cached


def tokenize(
    text_or_gen: StringIterable, *, settings: Optional[Settings] = None, **options: Any
) -> Iterator[CorrectToken]:
    """Tokenize text using the correction pipeline,
    overriding a part of the default tokenization pipeline"""
    settings = settings_or_default(settings)
    pipeline = CorrectionPipeline(text_or_gen, settings, **options)
    return cast(Iterator[CorrectToken], pipeline.tokenize())
