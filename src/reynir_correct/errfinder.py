"""

    Greynir: Natural language processing for Icelandic

    Error finder for parse trees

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


    This module implements the ErrorFinder class. The class is used
    in checker.py to find occurrences of error-marked nonterminals within
    parse trees and annotate the associated error or warning.

    Specifically, ErrorFinder finds nonterminals that are marked with $tag(error)
    in the CFG (Greynir.grammar). These nonterminals give rise to error
    or warning annotations for their respective token spans.

"""

from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple, Union, cast
from typing_extensions import Protocol, TypedDict

import re

from reynir import TOK, Sentence, Tok, correct_spaces
from reynir.bindb import GreynirBin
from reynir.binparser import BIN_Terminal, BIN_Token
from reynir.fastparser import Node, ParseForestNavigator
from reynir.settings import Prepositions, VerbSubjects
from reynir.simpletree import SimpleTree
from reynir.verbframe import VerbErrors, VerbFrame

from .annotation import Annotation
from .errtokenizer import emulate_case
from .pattern import BIN, MISSING_AÐ_AFTER_UM, QUANTITY_NOUNS, PatternMatcher, is_stranded_um


# Typing stuff
class AnnotationDict(TypedDict):
    """The annotation for a sentence"""

    text: str
    detail: str
    start: int
    end: int
    original: Optional[str]
    suggest: Optional[str]


AnnotationTuple2 = Tuple[str, str]
AnnotationTuple4 = Tuple[str, int, int, str]
AnnotationTuple6 = Tuple[str, str, int, int, str, str]
AnnotationReturn = Union[None, str, AnnotationTuple2, AnnotationTuple4, AnnotationTuple6, AnnotationDict]
AnnotationFunc = Callable[[str, str, Node], AnnotationReturn]


class CastFunction(Protocol):
    """Type annotation protocol for a case casting function"""

    def fget(self, tree: SimpleTree) -> str:
        ...


# Case name prefixes
CASE_NAMES = {"nf": "nefni", "þf": "þol", "þgf": "þágu", "ef": "eignar"}

# The marks of the cases in the inflection strings of BÍN
BIN_CASE_MARKS = {"nf": "NF", "þf": "ÞF", "þgf": "ÞGF", "ef": "EF"}
# ...and the case that each mark stands for
CASE_OF_BIN_MARK = {mark: case for case, mark in BIN_CASE_MARKS.items()}

# The categories of place names in BÍN: place names, street names, farm
# names, villages, countries and foreign place names
PLACE_NAME_FL = frozenset(("örn", "göt", "bær", "þor", "lönd", "erl"))

# Adjective inflection variants other than case, kept unchanged when
# suggesting a corrected case form. Note that strong/weak declension
# variants ('sb'/'vb'/'esb'/'evb') are deliberately not included, as
# BinPackage's lookup_variants() does not map them onto the FSB/FVB/
# ESB/EVB inflection marks; BÍN returns strong (FSB) forms first,
# which is the standard declension in this construction anyway.
ADJECTIVE_NON_CASE_VARIANTS = frozenset(("et", "ft", "kk", "kvk", "hk", "mst"))

# Replacements for numeric ordinals, in the various genders and cases
ORDINALS = {
    1: {
        "kk": {"nf": "fyrsti", "þf": "fyrsta", "þgf": "fyrsta", "ef": "fyrsta"},
        "kvk": {"nf": "fyrsta", "þf": "fyrstu", "þgf": "fyrstu", "ef": "fyrstu"},
        "hk": {"nf": "fyrsta", "þf": "fyrsta", "þgf": "fyrsta", "ef": "fyrsta"},
    },
    2: {
        "kk": {"nf": "annar", "þf": "annan", "þgf": "öðrum", "ef": "annars"},
        "kvk": {"nf": "önnur", "þf": "aðra", "þgf": "annarri", "ef": "annarrar"},
        "hk": {"nf": "annað", "þf": "annað", "þgf": "öðru", "ef": "annars"},
    },
    3: {
        "kk": {"nf": "þriðji", "þf": "þriðja", "þgf": "þriðja", "ef": "þriðja"},
        "kvk": {"nf": "þriðja", "þf": "þriðju", "þgf": "þriðju", "ef": "þriðju"},
        "hk": {"nf": "þriðja", "þf": "þriðja", "þgf": "þriðja", "ef": "þriðja"},
    },
    4: {
        "kk": {"nf": "fjórði", "þf": "fjórða", "þgf": "fjórða", "ef": "fjórða"},
        "kvk": {"nf": "fjórða", "þf": "fjórðu", "þgf": "fjórðu", "ef": "fjórðu"},
        "hk": {"nf": "fjórða", "þf": "fjórða", "þgf": "fjórða", "ef": "fjórða"},
    },
    5: {
        "kk": {"nf": "fimmti", "þf": "fimmta", "þgf": "fimmta", "ef": "fimmta"},
        "kvk": {"nf": "fimmta", "þf": "fimmtu", "þgf": "fimmtu", "ef": "fimmtu"},
        "hk": {"nf": "fimmta", "þf": "fimmta", "þgf": "fimmta", "ef": "fimmta"},
    },
    6: {
        "kk": {"nf": "sjötti", "þf": "sjötta", "þgf": "sjötta", "ef": "sjötta"},
        "kvk": {"nf": "sjötta", "þf": "sjöttu", "þgf": "sjöttu", "ef": "sjöttu"},
        "hk": {"nf": "sjötta", "þf": "sjötta", "þgf": "sjötta", "ef": "sjötta"},
    },
    7: {
        "kk": {"nf": "sjöundi", "þf": "sjöunda", "þgf": "sjöunda", "ef": "sjöunda"},
        "kvk": {"nf": "sjöunda", "þf": "sjöundu", "þgf": "sjöundu", "ef": "sjöundu"},
        "hk": {"nf": "sjöunda", "þf": "sjöunda", "þgf": "sjöunda", "ef": "sjöunda"},
    },
    8: {
        "kk": {"nf": "áttundi", "þf": "áttunda", "þgf": "áttunda", "ef": "áttunda"},
        "kvk": {"nf": "áttunda", "þf": "áttundu", "þgf": "áttundu", "ef": "áttundu"},
        "hk": {"nf": "áttunda", "þf": "áttunda", "þgf": "áttunda", "ef": "áttunda"},
    },
    9: {
        "kk": {"nf": "níundi", "þf": "níunda", "þgf": "níunda", "ef": "níunda"},
        "kvk": {"nf": "níunda", "þf": "níundu", "þgf": "níundu", "ef": "níundu"},
        "hk": {"nf": "níunda", "þf": "níunda", "þgf": "níunda", "ef": "níunda"},
    },
}


class ErrorDetectionToken(BIN_Token):

    """A subclass of BIN_Token that adds error detection behavior
    to the base class"""

    _VERB_ERROR_SUBJECTS = VerbSubjects.VERBS_ERRORS

    def __init__(self, t: Tok, original_index: int) -> None:
        """original_index is the index of this token in
        the original token list, as submitted to the parser,
        including not-understood tokens such as quotation marks"""
        super().__init__(t, original_index)
        # Store the capitalization state, carried over from CorrectToken instances.
        # The state is one of (None, "sentence_start", "after_ordinal", "in_sentence").
        # Since some token objects may be instances of Tok, not CorrectToken,
        # we tread carefully here.
        self._cap = getattr(t, "_cap", None)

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

    @classmethod
    def verb_is_strictly_impersonal(cls, verb: str, form: str) -> bool:
        """Return True if the given verb should not be allowed to match
        with a normal (non _op) verb terminal"""
        if "OP" in form and not VerbSubjects.is_strictly_impersonal(verb):
            # We have a normal terminal, but an impersonal verb form. However,
            # that verb is not marked with an error correction from nominative
            # case to another case. We thus return True to prevent token-terminal
            # matching, since we don't have this specified as a verb error.
            return True
        # For normal terminals and impersonal verbs, we allow the match to
        # proceed if we have a specified error correction from a nominative
        # subject case to a different subject case.
        # Example: 'Tröllskessan dagaði uppi' where 'daga' is an impersonal verb
        # having a specified correction from nominative to accusative case.
        return False

    @classmethod
    def verb_cannot_be_impersonal(cls, verb: str, form: str) -> bool:
        """Return True if this verb cannot match an so_xxx_op terminal"""
        # We have a relaxed condition here because we want to catch
        # verbs being used impersonally that shouldn't be. So we don't
        # check for "OP" (impersonal) in the form, but we're not so relaxed
        # that we accept "BH" (imperative) or "NH" (infinitive) forms.
        # We also don't accept plural forms, as those errors would be
        # very improbable ("okkur hlökkum til jólanna").
        return any(f in form for f in ("BH", "NH", "FT"))

    # Variants that must be present in the verb form if they
    # are present in the terminal. We cut away the "op"
    # element of the tuple, since we want to allow impersonal
    # verbs to appear as normal verbs.
    _RESTRICTIVE_VARIANTS = ("sagnb", "lhþt", "bh")

    @classmethod
    def verb_subject_matches(cls, verb: str, subj: str) -> bool:
        """Returns True if the given subject type/case is allowed
        for this verb or if it is an erroneous subject
        which we can flag"""
        return subj in cls._VERB_SUBJECTS.get(verb, set()) or subj in cls._VERB_ERROR_SUBJECTS.get(verb, dict())

    @classmethod
    def verb_matches_arguments(cls, key: str) -> bool:
        """Return True if the given arguments are allowed for this verb
        or if these are erroneous arguments which we can flag"""
        # This function overrides BIN_Token.verb_matches_arguments()
        return VerbFrame.matches_arguments(key) or VerbFrame.matches_error_arguments(key)


class ErrorFinder(ParseForestNavigator):

    """Utility class to find nonterminals in parse trees that are
    tagged as errors in the grammar, and terminals matching
    verb forms marked as errors"""

    _CAST_FUNCTIONS: Dict[str, CastFunction] = {
        "nf": cast(CastFunction, SimpleTree.nominative_np),
        "þf": cast(CastFunction, SimpleTree.accusative_np),
        "þgf": cast(CastFunction, SimpleTree.dative_np),
        "ef": cast(CastFunction, SimpleTree.genitive_np),
    }

    _NON_OP_VERB_FORMS: Mapping[str, Tuple[str, str]] = {
        "lýst": (
            "líst",
            "'Lýst' á sennilega að vera 'líst', þ.e. sögnin 'að líta(st)' " "í stað sagnarinnar 'að ljósta'.",
        ),
    }

    def __init__(self, ann: List[Annotation], sent: Sentence) -> None:
        super().__init__(visit_all=True)
        # Annotation list
        self._ann = ann
        # The original sentence object
        self._sent = sent
        # Token list
        self._tokens = sent.tokens
        # Terminal node list
        self._terminal_nodes = sent.terminal_nodes
        # Token spans of noun phrases that are not parsed as they were meant
        self._misparsed: List[Tuple[int, int]] = []
        # The index of a token where the parse of the sentence depends on an
        # error that was turned down on a closer look, so that the sentence
        # has in fact not been parsed
        self.rejected_at: Optional[int] = None

    def run(self) -> Any:
        """Start navigating the deep tree structure of the sentence"""
        result = super().go(self._sent.deep_tree)
        if self._misparsed:
            # A noun phrase where a concord error was found by the grammar
            # but turned down on a closer look has not been parsed as it
            # was meant. The other errors of that kind which the grammar
            # found within it are no more to be relied on ('Þessi óvissa
            # hvað verði um...', parsed as one noun phrase with 'hvað' in
            # the wrong case).
            self._ann[:] = [
                a
                for a in self._ann
                if a.code not in {"P_NT_Einkunn", "P_NT_Sambeyging"}
                or not any(first <= a.start <= last for first, last in self._misparsed)
            ]
        return result

    @staticmethod
    def node_span(node: Node) -> Tuple[int, int]:
        """Return the start and end indices of the tokens
        spanned by the given node"""
        first_token, last_token = node.token_span
        return (first_token.index, last_token.index)

    # The characters that SimpleTree._np_form() cuts off the end of a noun phrase
    _NP_CUT_AT_END = frozenset((",", ":", ";", "!", "-", "."))

    def cast_to_case(self, case: str, tree: SimpleTree) -> str:
        """Return the contents of a noun phrase node inflected in the given
        case. The result stands for all the tokens of the node, so that it
        can replace them: an annotation of a noun phrase has the span of the
        node and this text as its suggestion."""
        form: str = self._CAST_FUNCTIONS[case].fget(tree)
        if tree.is_terminal or not form or not tree.match_tag("NP"):
            return form
        # SimpleTree leaves two things out of the forms of a noun phrase,
        # which suits a phrase on its own but not a replacement for its
        # tokens ('Einnig Páli, vini mínum, langaði heim' became 'Pál, vin
        # minn langaði heim'). Both are put back here; the conditions are
        # those of SimpleTree._np_form().
        # 1) Adverbs in front, if the phrase has no adjective
        children = list(tree.children)
        if not any(ch.is_terminal and ch.tcat == "lo" for ch in children):
            adverbs: List[str] = []
            for ch in children:
                if not (ch.is_terminal and ch.tcat == "eo"):
                    break
                adverbs.append(ch.text)
            if adverbs and len(adverbs) < len(children):
                form = " ".join(adverbs) + " " + form
        # 2) Punctuation at the end, cut two characters at a time: a
        # punctuation token and the space before it, but also the end of an
        # abbreviation ('Samherja hf.' became 'Samherja h'). What was cut
        # is not inflected, so it is at the end of the original text.
        text = tree.text
        end = len(text)
        while end >= 2 and text[end - 1] in self._NP_CUT_AT_END:
            end -= 2
        form += text[end:]
        return correct_spaces(form)

    def _simple_tree(self, node: Node) -> Optional[SimpleTree]:
        """Return a SimpleTree instance spanning the deep tree
        of which node is the root"""
        first, last = self.node_span(node)
        toklist = self._tokens[first : last + 1]
        return SimpleTree.from_deep_tree(node, toklist, first_token_index=first)

    def node_text(self, node: Node, original_case: bool = False) -> str:
        """Return the text within the span of the node"""

        def text(t: Tok) -> str:
            """If the token t is a word token, return a lower case
            version of its text, unless we have a reason to keep
            the original case, i.e. if it is a lemma that is upper case
            in BÍN"""
            if t.kind != TOK.WORD:
                # Not a word token: keep the original text
                return t.txt
            if len(t.txt) > 1 and t.txt.isupper():
                # All uppercase: keep it that way
                return t.txt
            if t.val and any(m.stofn[0].isupper() for m in t.meanings):
                # There is an uppercase lemma for this word in BÍN:
                # keep the original form
                return t.txt
            # No uppercase lemma in BÍN: return a lower case copy
            return t.txt.lower()

        first, last = self.node_span(node)
        text_func: Callable[[Tok], str] = (lambda t: t.txt) if original_case else text
        return correct_spaces(" ".join(text_func(t) for t in self._tokens[first : last + 1] if t.txt))

    # Functions used to explain grammar errors associated with
    # nonterminals with error tags in the grammar

    def AðvörunHeldur(self, txt: str, variants: str, node: Node) -> AnnotationDict:
        # 'heldur' er ofaukið
        orig_txt = self.node_text(node, original_case=True)
        start, end = self.node_span(node)
        return AnnotationDict(
            text="'{0}' er sennilega ofaukið".format(txt),
            detail="Yfirleitt nægir að nota 'en' í þessu samhengi, 'heldur en' telst frekar óformlegt. "
            "Það á þó stundum rétt hjá sér í löngum setningum ef langt er frá upphaflega samanburðarliðnum til seinni "
            "samanburðarliðarins til að auka skýrleika textans.",
            original=orig_txt,
            start=start,
            end=end,
            suggest="",  # Word should be deleted
        )

    def AðvörunSíðan(self, txt: str, variants: str, node: Node) -> AnnotationDict:
        # 'fyrir tveimur mánuðum síðan'
        orig_txt = self.node_text(node, original_case=True)
        start, end = self.node_span(node)
        return AnnotationDict(
            text="'síðan' er sennilega ofaukið",
            detail=("Yfirleitt er óþarfi að nota orðið 'síðan' í samhengi á borð við " "'fyrir tveimur dögum (síðan)'"),
            start=start,
            end=end,
            original=emulate_case("síðan", template=orig_txt),
            suggest="",
        )

    def VillaVístAð(self, txt: str, variants: str, node: Node) -> AnnotationDict:
        # 'víst að' á sennilega að vera 'fyrst að'
        ch0, _ = node.enum_child_nodes()
        start, end = self.node_span(node)
        orig = self.node_text(node)
        if ch0:
            start, end = self.node_span(ch0)
            orig = self.node_text(ch0, original_case=True)
        return AnnotationDict(
            text="'{0}' á sennilega að vera 'fyrst'".format(orig),
            detail=("Rétt er að nota 'fyrst að' fremur en 'víst að' " " til að tengja saman atburð og forsendu."),
            start=start,
            end=end,
            original=orig,
            suggest=emulate_case("fyrst", template=orig),
        )

    def VillaFráÞvíAð(self, txt: str, variants: str, node: Node) -> AnnotationDict:
        # '(allt) frá því' á sennilega að vera '(allt) frá því að'
        children = list(node.enum_child_nodes())
        start, end = self.node_span(node)
        orig_txt = self.node_text(node)
        ch = children[-1]
        if ch:
            start, end = self.node_span(ch)
            orig_txt = self.node_text(ch, original_case=True)
        return AnnotationDict(
            text="'{0}' á sennilega að vera '{0} að'".format(txt),
            detail=(
                "Rétt er að nota samtenginguna 'að' í þessu samhengi, " "til dæmis 'allt frá því að Anna hóf námið'."
            ),
            start=start,
            end=end,
            original=orig_txt,
            suggest=f"{orig_txt} að",
        )

    def VillaAnnaðhvort(self, txt: str, variants: str, node: Node) -> AnnotationDict:
        # Í stað 'annaðhvort' á sennilega að standa 'annað hvort'
        orig_txt = self.node_text(node, original_case=True)
        start, end = self.node_span(node)
        return AnnotationDict(
            text="Í stað '{0}' á sennilega að standa 'annað hvort'".format(txt),
            detail=(
                "Rita á 'annað hvort' þegar um er að ræða fornöfn, til dæmis "
                "'annað hvort systkinanna'. Rita á 'annaðhvort' í samtengingunni "
                "'annaðhvort eða', til dæmis 'Annaðhvort fer ég út eða þú'."
            ),
            start=start,
            end=end,
            original=orig_txt,
            suggest=emulate_case("annað hvort", template=orig_txt),
        )

    def VillaAnnaðHvort(self, txt: str, variants: str, node: Node) -> AnnotationDict:
        # Í stað 'annað hvort' á sennilega að standa 'annaðhvort'
        orig_txt = self.node_text(node, original_case=True)
        start, end = self.node_span(node)
        return AnnotationDict(
            text="Í stað '{0}' á sennilega að standa 'annaðhvort'".format(txt),
            detail=(
                "Rita á 'annaðhvort' í samtengingu, til dæmis "
                "'Annaðhvort fer ég út eða þú'. "
                "Rita á 'annað hvort' í tveimur orðum þegar um er að ræða fornöfn, "
                "til dæmis 'annað hvort systkinanna'."
            ),
            start=start,
            end=end,
            original=orig_txt,
            suggest=emulate_case("annaðhvort", template=orig_txt),
        )

    def VillaTvípunkturFs(self, txt: str, variants: str, node: Node) -> AnnotationDict:
        # Tvípunktur milli forsetningar og nafnliðar
        _, ch1, _ = node.enum_child_nodes()
        start, end = self.node_span(node)
        correct = re.sub(r"\s*:", "", txt)
        if ch1:
            start, end = self.node_span(ch1)
            correct = ""
        return AnnotationDict(
            text="Tvípunktur er óþarfi",
            detail=("Óþarft er að hafa tvípunkt milli forsetningar og nafnliðarins " "sem hún stýrir falli á."),
            start=start,
            end=end,
            original=txt,
            suggest=correct,
        )

    def VillaAnnara(self, txt: str, variants: str, node: Node) -> AnnotationDict:
        # Í stað fornafnsins 'annarra' í eignarfalli fleirtölu er ritað 'annara'
        d = {"annara": ("annar", "annarra"), "nokkura": ("nokkur", "nokkurra")}
        lemma, correct = d[txt.lower()]
        start, end = self.node_span(node)
        return AnnotationDict(
            text=f"Á líklega að vera '{correct}'",
            detail=f"Fornafnið '{lemma}' er ritað '{correct}' í eignarfalli fleirtölu.",
            start=start,
            end=end,
            original=txt,
            suggest=correct,
        )

    def VillaAnnari(self, txt: str, variants: str, node: Node) -> AnnotationDict:
        # Í stað fornafnsins 'annarri' í þágufalli eintölu er ritað 'annari'
        d = {"annari": ("annar", "annarri"), "nokkuri": ("nokkur", "nokkurri")}
        lemma, correct = d[txt.lower()]
        start, end = self.node_span(node)
        return AnnotationDict(
            text=f"Á líklega að vera '{correct}'",
            detail=f"Fornafnið '{lemma}' er ritað '{correct}' " "í þágufalli, eintölu, kvenkyni.",
            start=start,
            end=end,
            original=txt,
            suggest=correct,
        )

    def VillaAnnarar(self, txt: str, variants: str, node: Node) -> AnnotationDict:
        # Í stað fornafnsins 'annarrar' í þágufalli eintölu er ritað 'annarar'
        d = {"annarar": ("annar", "annarrar"), "nokkurar": ("nokkur", "nokkurrar")}
        lemma, correct = d[txt.lower()]
        start, end = self.node_span(node)
        return AnnotationDict(
            text=f"Á líklega að vera '{correct}'",
            detail=f"Fornafnið '{lemma}' er ritað '{correct}' " "í eignarfalli, eintölu, kvenkyni.",
            start=start,
            end=end,
            original=txt,
            suggest=correct,
        )

    def singular_error(self, txt: str, variants: str, node: Node, detail: str) -> AnnotationReturn:
        """Annotate a mismatch between singular and plural
        in subject vs. verb"""
        tnode = self._terminal_nodes[node.start]
        # Find the enclosing inflected phrase
        ip = tnode.enclosing_tag("IP")
        vp: Optional[SimpleTree] = None
        if ip is not None:
            try:
                # Found it: try to locate the main verb
                vp = ip.VP.VP
            except AttributeError:
                try:
                    vp = ip.VP
                except AttributeError:
                    pass
        so = None if vp is None else vp.first_match("so_ft")

        if so is not None:
            start, end = so.span
            vars = set(so.all_variants) - {"ft"}
            vars.add("et")
            suggest = PatternMatcher.get_wordform(so.text.lower(), so.lemma, so.cat, vars)
            return AnnotationDict(
                text=("Sögnin '{0}' á sennilega að vera í eintölu, ekki fleirtölu".format(so.tidy_text)),
                detail=detail,
                start=start,
                end=end,
                original=so.tidy_text,
                suggest=suggest,
            )
        return f"Sögn sem á við '{txt}' á sennilega að vera í eintölu, ekki fleirtölu"

    def VillaFjöldiHluti(self, txt: str, variants: str, node: Node) -> AnnotationReturn:
        # Sögn sem á við 'fjöldi Evrópuríkja' á að vera í eintölu
        # 'mikill:lo'_et_kk/fall? FjöldiHluti_et_kk/fall EfLiður_ft/kyn
        tnode = self._terminal_nodes[node.start]
        # Find the closing inflected phrase
        ip = tnode.enclosing_tag("IP")
        if ip is None:
            return "Sögnin á sennilega að vera í eintölu eins og frumlagið"
        verb = ip.first_match("so_ft")
        if verb is None:
            return "Sögnin á sennilega að vera í eintölu eins og frumlagið"
        start, end = verb.span
        children = list(node.enum_child_nodes())
        _, ch1, ch2 = children
        if ch1 is None or ch2 is None:
            return "Sögnin á sennilega að vera í eintölu eins og frumlagið"
        subjtext = self.node_text(ch1) + " " + self.node_text(ch2)
        vars = set(verb.all_variants) - {"ft"}
        vars.add("et")
        suggestion = PatternMatcher.get_wordform(verb.text.lower(), verb.lemma, verb.cat, vars)
        return AnnotationDict(
            text=f"Sögnin '{verb.tidy_text}' á sennilega að vera í eintölu eins og frumlagið '{subjtext}'",
            detail=f"Orðið '{self.node_text(ch1)}' stjórnar tölu sagnarinnar svo hún á að vera í eintölu.",
            start=start,
            end=end,
            original=verb.tidy_text,
            suggest=suggestion,
        )

    def VillaEinnAf(self, txt: str, variants: str, node: Node) -> AnnotationReturn:
        # Sögn sem á við 'einn af drengjunum' á að vera í eintölu
        return self.singular_error(
            txt,
            variants,
            node,
            f"Nafnliðurinn '{txt}' er í eintölu " f"og með honum á því að vera sögn í eintölu.",
        )

    def VillaEinkunn(self, txt: str, variants: str, node: Node) -> AnnotationDict:
        # Fornafn í einkunn er ekki í sama falli og nafnorð,
        # t.d. 'þessum mann'
        wrong_pronoun = self.node_text(node, original_case=True)
        correct_case = variants.split("_")[0]
        pronoun_node = next(node.enum_child_nodes())
        assert pronoun_node is not None
        p = self._simple_tree(pronoun_node)
        assert p is not None
        correct_pronoun = self.cast_to_case(correct_case, p)
        start, end = self.node_span(pronoun_node)
        return AnnotationDict(
            text="'{0}' á sennilega að vera '{1}'".format(wrong_pronoun, correct_pronoun),
            detail=(
                "Fornafnið '{0}' á að vera í {1}falli, eins og " "nafnliðurinn sem fylgir á eftir".format(
                    wrong_pronoun, CASE_NAMES[correct_case]
                )
            ),
            start=start,
            end=end,
            original=wrong_pronoun,
            suggest=correct_pronoun,
        )

    # The word classes of words that stand with a noun and are inflected as it is
    _INFLECTED_WITH_NOUN = frozenset(("lo", "fn", "gr", "to", "rt"))
    # The word classes of a word that is often something else than a noun
    _NOT_NOUNS = frozenset(("so", "fs", "st", "ao", "pfn", "fn", "nhm", "uh", "to", "rt", "abfn"))

    @staticmethod
    def _inflections(entries: Iterable[Any]) -> Set[Tuple[str, str, str]]:
        """The genders, cases and numbers of forms in BÍN, as in its marks"""
        result: Set[Tuple[str, str, str]] = set()
        for e in entries:
            m = re.search(r"(NF|ÞF|ÞGF|EF)(ET|FT)", e.mark)
            gender = e.ofl.upper() if e.ofl in ("kk", "kvk", "hk") else ""
            gender = gender or next((p for p in e.mark.split("-") if p in ("KK", "KVK", "HK")), "")
            if m and gender:
                result.add((gender, m.group(1), m.group(2)))
        return result

    def VillaSambeyging(self, txt: str, variants: str, node: Node) -> Optional[AnnotationDict]:
        # Fornafn í einkunn er ekki í sama kyni, tölu og falli og
        # nafnorðið, t.d. 'á þessu tímapunkti', 'hin vestræni heimur'.
        # The rule is in ErrorDetectingGrammar, see checker.py
        tnode = self._terminal_nodes[node.start]
        start, end = tnode.span
        suggest = self._determiner_for_noun(tnode, variants)
        if not suggest:
            # Not a concord error after all: the noun phrase is misparsed
            phrase = tnode.parent
            self._misparsed.append(phrase.span if phrase is not None else (start, end))
            return None
        word = tnode.text
        noun = self._noun_after(tnode)
        return AnnotationDict(
            text="'{0}' á sennilega að vera '{1}', eins og '{2}'".format(word, suggest, noun.text if noun else ""),
            detail="Fornafn sem stendur með nafnorði er í sama kyni, sömu tölu og sama falli og það.",
            start=start,
            end=end,
            original=word,
            suggest=suggest,
        )

    def VillaUmÁnAð(self, txt: str, variants: str, node: Node) -> Optional[AnnotationDict]:
        # Það vantar 'að' á eftir 'um', t.d. 'ákvörðun um veita leyfi'
        # The rule is in ErrorDetectingGrammar, see checker.py. It finds the
        # error where the sentence has no other parse; see also
        # PatternMatcher.missing_að_after_um()
        tnode = self._terminal_nodes[node.start]
        start, _ = tnode.span
        if is_stranded_um(self._tokens, start) or not self._has_clause_after(start):
            # The parser had no better reading, but this one is not right either
            self.rejected_at = start
            return None
        return AnnotationDict(
            text="Á sennilega að vera '{0} að'".format(tnode.text),
            detail=MISSING_AÐ_AFTER_UM,
            start=start,
            end=start,
            original=tnode.text,
            suggest=tnode.text + " að",
        )

    def _has_clause_after(self, ix: int) -> bool:
        """Return True if what comes after the preposition with index ix is
        surely an infinitive or the subject of a clause, and not a noun
        phrase that the preposition governs"""
        following = [t for t in self._terminal_nodes if t.span[0] > ix][:4]
        if not following:
            return False
        first = following[0]
        before = next((t for t in reversed(self._terminal_nodes) if t.span[1] < ix), None)
        if first.tcat in {"person", "pfn"}:
            # After an adjective or a verb, a name or a pronoun with a verb
            # after it is the subject of that verb: 'viss um Jón komi', 'hún
            # talaði um Jón kæmi'. After a noun, it
            # may be what 'um' governs ('umræðan um Jón kom á óvart'), unless
            # it can only be in the nominative ('fréttir um Sigurður komi').
            if len(following) < 2 or following[1].tcat != "so":
                return False
            if before is not None and before.tcat in {"lo", "so"}:
                return True
            return any(self._is_nominative_only(BIN.lookup(part)[1]) for part in first.text.split())
        if not first.text.islower():
            return False
        if first.tcat == "so":
            if before is None or not PatternMatcher.can_govern_um(before):
                # 'sig létu um dreyma'
                return False
            _, entries = BIN.lookup(first.text)
            return "nh" in first.all_variants and not any(
                "ÞF" in e.mark or e.ofl in {"ao", "fs", "to", "töl"} for e in entries if e.ofl != "so"
            )
        for t in following:
            if t.tcat == "no":
                return PatternMatcher._is_nominative_after_um(t)
            if t.tcat not in {"lo", "fn"}:
                break
        return False

    @staticmethod
    def _noun_after(tnode: SimpleTree) -> Optional[SimpleTree]:
        """The noun that a pronoun stands in front of, in its noun phrase"""
        start = tnode.span[0]
        return next(
            (
                ch
                for ch in (tnode.parent.children if tnode.parent is not None else [])
                if ch.is_terminal and ch.tcat == "no" and ch.span[0] > start
            ),
            None,
        )

    def _determiner_for_noun(self, tnode: SimpleTree, variants: str) -> str:
        """The form of a determiner that goes with its noun, where the
        grammar has found one that does not (VillaSambeyging). An empty
        string if it is not a concord error on a closer look."""
        start = tnode.span[0]
        token = self._tokens[start]
        word = tnode.text
        if getattr(token, "error_code", ""):
            # The word has been corrected, and may be a foreign word that
            # was made into an Icelandic one ('hinner' > 'hinnar')
            return ""
        if word[:1].isupper() and any(t.kind != TOK.PUNCTUATION for t in self._tokens[:start]):
            # A name, not a pronoun
            return ""
        gender, number, case = variants.split("_")
        wanted = (gender.upper(), case.upper(), number.upper())
        _, entries = BIN.lookup(word.lower())
        determiner = self._inflections(e for e in entries if e.ofl in {"fn", "gr"})
        if not determiner or wanted in determiner:
            return ""
        if case == "ef" and not any(c == "EF" for _, c, _ in determiner):
            # A noun in the genitive belongs to what follows it, more often
            # than to the pronoun: 'þessar fræðimanna stöður'
            return ""
        if start + 1 < len(self._tokens):
            following = self._tokens[start + 1]
            if getattr(following, "error_code", ""):
                return ""
            _, entries_next = BIN.lookup(following.txt)
            if following.kind != TOK.WORD or any(e.ofl == "to" for e in entries_next):
                # A numeral: 'þær hafa skorað báðar þrjú mörk'
                return ""
            if determiner & self._inflections(e for e in entries_next if e.ofl in self._INFLECTED_WITH_NOUN):
                # The next word is an adjective, an ordinal or a pronoun in
                # the form of this one, although it has been taken for a
                # noun or for an adjective in another form: 'Karl hinn
                # áræðni', 'hinn áttunda', 'þessu tvennu'
                return ""
        noun = self._noun_after(tnode)
        if noun is None or noun.text[:1].isupper():
            # No noun, or a name: 'þessum Matthías'
            return ""
        _, entries_noun = BIN.lookup(noun.text)
        if any(e.ofl in self._NOT_NOUNS for e in entries_noun):
            # A word that is more often something else than a noun: 'það
            # vill enginn greiða þá', 'menn taka þessu vel'
            return ""
        noun_forms = self._inflections(e for e in entries_noun if e.ofl in self._GENDERS)
        between = self._tokens[start + 1 : noun.span[0]]
        if len(between) > 2:
            return ""
        for t in between:
            # Only adjectives and pronouns that go with the noun may stand
            # between the two: 'hin vestræni heimur', 'báðir þessar keppnir'
            _, entries_between = BIN.lookup(t.txt)
            if not entries_between or any(e.ofl not in self._INFLECTED_WITH_NOUN for e in entries_between):
                return ""
            if not (noun_forms & self._inflections(entries_between)):
                return ""
        if determiner & noun_forms:
            # The two go together as they stand, in another case or number
            # than the parse has for them: what is wrong, if anything, is
            # not their concord ('tóku þessu tækifæri fagnandi', where the
            # parser expects an object in the accusative)
            return ""
        mark = "{0}-{1}{2}".format(*wanted)
        suggest = next(
            (
                v.bmynd
                for e in entries
                if e.ofl in {"fn", "gr"}
                for v in BIN.lookup_variants(word.lower(), e.ofl, (wanted[0], wanted[1] + wanted[2]), lemma=e.ord)
                if v.mark == mark and v.ord == e.ord
            ),
            "",
        )
        if not suggest or suggest == word.lower():
            return ""
        return emulate_case(suggest, template=word)

    def VillaLoEftirNlMeðAndlagi(self, txt: str, variants: str, node: Node) -> Optional[AnnotationDict]:
        # Lýsingarorð með fallstýrðu andlagi, á eftir nafnlið sem það
        # sambeygist ekki í falli, t.d.
        # 'móðurfélag fleiri félaga tengdum rekstri' -> 'tengdra'
        correct_case = variants.split("_")[0]
        # The offending adjective is the first terminal within the error phrase
        tnode = self._terminal_nodes[node.start]
        wrong_adj = tnode.text
        # Preserve the adjective's other inflection features,
        # replacing only the case
        keep = [v for v in tnode.all_variants if v in ADJECTIVE_NON_CASE_VARIANTS]
        suggestion = PatternMatcher.get_wordform(
            wrong_adj.lower(), tnode.lemma, tnode.cat, keep + [correct_case]
        )
        if not suggestion or suggestion == wrong_adj.lower():
            # Can't find a correct form, or it's identical to the original:
            # don't annotate
            return None
        suggestion = emulate_case(suggestion, template=wrong_adj)
        start, end = tnode.span
        return AnnotationDict(
            text="'{0}' á sennilega að vera '{1}'".format(wrong_adj, suggestion),
            detail=(
                "Lýsingarorðið '{0}' á að vera í {1}falli, í samræmi við "
                "nafnliðinn á undan".format(wrong_adj, CASE_NAMES[correct_case])
            ),
            start=start,
            end=end,
            original=wrong_adj,
            suggest=suggestion,
        )

    def AðvörunSemOg(self, txt: str, variants: str, node: Node) -> AnnotationDict:
        # 'sem' er sennilega ofaukið
        ch1, ch2 = self._terminal_nodes[node.start : node.end]
        start, _ = ch1.span
        _, end = ch2.span
        return AnnotationDict(
            text="'{0}' er að öllum líkindum ofaukið".format(ch1.text),
            detail=("Oft fer betur á að rita 'og', 'og einnig', 'og jafnframt' " " eða 'og auk þess' í stað 'sem og'."),
            start=start,
            end=end,
            original=txt,
            suggest="og einnig",
        )

    def AðvörunAð(self, txt: str, variants: str, node: Node) -> AnnotationDict:
        # 'að' er sennilega ofaukið
        start, end = self.node_span(node)
        return AnnotationDict(
            text="'{0}' er að öllum líkindum ofaukið".format(txt),
            detail=("'að' er yfirleitt ofaukið í samtengingum á " "borð við 'áður en', 'síðan', 'enda þótt' o.s.frv."),
            start=start,
            end=end,
            original=txt,
            suggest="",  # Token should be deleted
        )

    def AðvörunKomma(self, txt: str, variants: str, node: Node) -> AnnotationDict:
        start, end = self.node_span(node)
        return AnnotationDict(
            text="Komma er líklega óþörf",
            detail=(
                "Kommu er yfirleitt ofaukið milli frumlags og umsagnar, "
                "milli forsendu og meginsetningar "
                "('áður en ég fer [,] má sækja tölvuna') o.s.frv."
            ),
            start=start,
            end=end,
            original=",",
            suggest="",  # Token should be deleted
        )

    def VillaNé(self, txt: str, variants: str, node: Node) -> AnnotationDict:
        start, end = self.node_span(node)
        return AnnotationDict(
            text="'né' gæti átt að vera 'eða'",
            detail="'né' er hluti af margorða samtengingunni 'hvorki né' en getur ekki "
            "staðið ein og sér sem aðaltenging.",
            original="né",
            start=start,
            end=end,
            suggest="eða",
        )

    def VillaÞóAð(self, txt: str, variants: str, node: Node) -> AnnotationDict:
        # [jafnvel] þó' á sennilega að vera '[jafnvel] þó að
        suggestion = f"{txt} að"
        start, end = self.node_span(node)
        return AnnotationDict(
            text="'{0}' á sennilega að vera '{1}' (eða 'þótt')".format(txt, suggestion),
            detail=(
                "Réttara er að nota samtenginguna 'að' í samhengi á borð við " "'jafnvel þó að von sé á sólskini'."
            ),
            start=start,
            end=end,
            original=txt,
            suggest=suggestion,
        )

    # Terminal categories of numbers
    _NUMERALS = frozenset(("töl", "to", "tala"))
    # Terminal categories of words that go with a noun
    _MODIFIERS = frozenset(("lo", "töl", "to", "tala", "ao", "eo", "raðnr"))
    # Terminal categories of nouns and names
    _NOUNS = frozenset(("no", "person", "sérnafn", "entity", "fyrirtæki", "gata"))
    _GENDERS = frozenset(("kk", "kvk", "hk"))
    _CONJUNCTIONS = frozenset(("og", "en", "eða", "né"))
    # Words that begin a clause
    _CLAUSE_WORDS = frozenset(("að", "hvort", "þegar", "ef"))
    # 'vera að finna': the noun phrase in front of these is their object
    _VERA_AÐ_VERBS = frozenset(("finna", "fá", "hafa", "heyra", "ræða", "sjá", "vænta"))
    _PERSONAL_PRONOUNS_NF = {
        "et": frozenset(("ég", "þú", "hann", "hún", "það")),
        "ft": frozenset(("við", "þið", "þeir", "þær", "þau")),
    }

    @staticmethod
    def _is_proper_name(node: SimpleTree) -> bool:
        """Return True if the terminal is a name: an entity or person token,
        or a word that BÍN has as a proper name and as nothing else"""
        if node.kind in {"ENTITY", "PERSON"} or node.tcat in {"sérnafn", "person", "entity"}:
            return True
        _, entries = BIN.lookup(node.text)
        return bool(entries) and all(e.hluti != "alm" for e in entries)

    # Common verbs whose plural is the form of a noun as well, but seldom is one
    _VERBS_RARELY_NOUNS = frozenset(("benda", "fara", "gera", "geta", "hafa", "koma", "segja", "taka", "verða"))

    def _starts_sentence(self, subj_start: int, subj_nodes: List[SimpleTree], so: SimpleTree, verb_index: int) -> bool:
        """Return True if the subject begins the sentence with a noun that
        is a form of the nominative only, and the verb, which is not a form
        of a noun as well, comes right after the subject"""
        if subj_start != 0 or verb_index != len(subj_nodes) or so.text[:1].isupper():
            return False
        head = subj_nodes[0]
        if head.tcat != "no" or head.lemma.split("-")[-1] in QUANTITY_NOUNS:
            return False
        _, entries = BIN.lookup(head.text.lower())
        if not entries or any(e.ofl not in self._GENDERS or not e.mark.startswith("NFET") for e in entries):
            return False
        if so.lemma in self._VERBS_RARELY_NOUNS:
            return True
        _, verb_entries = BIN.lookup(so.text.lower())
        return all(e.ofl == "so" for e in verb_entries)

    @staticmethod
    def _may_be_infinitive(so: SimpleTree) -> bool:
        """Return True if the form of the verb is that of its infinitive as
        well, as the third person plural of the present tense is"""
        if so.lemma in {"munu", "skulu"}:
            # The infinitives of these are hardly ever seen
            return False
        _, entries = BIN.lookup(so.text.lower())
        return any(e.ofl == "so" and e.mark.endswith("NH") for e in entries)

    def _is_nominative_subject(self, token: Tok, so: SimpleTree) -> bool:
        """Return True if the token, which follows the verb, is a name,
        a personal pronoun or a noun with the article, in the nominative
        and in the number of the verb"""
        number = "ft" if "ft" in so.all_variants else "et"
        if token.kind == TOK.PERSON:
            return number == "et" and any(pn.case == "nf" for pn in token.person_names)
        if token.kind == TOK.ENTITY or (token.kind == TOK.WORD and token.txt[:1].isupper() and not token.val):
            # A name that BÍN does not have: 'Kökurnar bakar Phil sjálfur'
            return number == "et"
        if token.kind != TOK.WORD:
            return False
        if token.txt.lower() in self._PERSONAL_PRONOUNS_NF[number]:
            return True
        mark = "NF" + number.upper() + "gr"
        _, entries = BIN.lookup(token.txt)
        return any(e.ofl in self._GENDERS and e.mark == mark for e in entries)

    def _plural_words(self, subj_nodes: List[SimpleTree]) -> List[SimpleTree]:
        """Return the words of a subject that make it a plural one: the
        words in the nominative plural, other than numbers ('Fjörutíu og
        einn Íslendingur er...'), words whose form is that of the singular
        as well, and words that have a name after them ('Emin Kadri
        Eminsson'). If the subject ends with a conjunction and a phrase
        with a noun, only that phrase is looked at: a verb often agrees
        with the last of the things that are listed."""
        last_conj = max((ix for ix, n in enumerate(subj_nodes) if n.text.lower() in self._CONJUNCTIONS), default=-1)
        if last_conj >= 0 and any(n.tcat in self._NOUNS for n in subj_nodes[last_conj + 1 :]):
            first = last_conj + 1
        else:
            first = 0
        result: List[SimpleTree] = []
        for ix in range(first, len(subj_nodes)):
            n = subj_nodes[ix]
            if not {"ft", "nf"} <= set(n.all_variants) or n.tcat in self._NUMERALS:
                continue
            if ix + 1 < len(subj_nodes) and subj_nodes[ix + 1].tcat in {"entity", "sérnafn", "person"}:
                continue
            if n.text.lower() != "fleiri":
                # ('Fleiri en einn slasaðist': the form is that of the
                # singular, but the word means more than one)
                _, entries = BIN.lookup(n.text)
                if n.tcat in {"lo", "fn"}:
                    # An adjective or a pronoun, which the parser has made
                    # agree with its noun: the forms of its gender count
                    # ('slík' is a singular of the feminine, but a plural
                    # of the neuter in 'slík atvik')
                    gender = next((v.upper() for v in n.all_variants if v in self._GENDERS), "")
                    entries = [e for e in entries if gender in e.mark]
                if any("NFET" in e.mark for e in entries) or not any("NFFT" in e.mark for e in entries):
                    continue
            result.append(n)
        return result

    def VillaÍTölu(self, txt: str, variants: str, node: Node) -> Optional[AnnotationDict]:
        # Sögn á að vera í sömu tölu og frumlag
        children = list(node.enum_child_nodes())
        ch0, ch1 = children
        assert ch0 is not None
        subject = self.node_text(ch0)
        number = "eintölu" if "et" in variants else "fleirtölu"
        # Find the verb
        ch1node = cast(Node, ch1)
        vptree: Optional[SimpleTree] = self._simple_tree(ch1node)
        so: Optional[SimpleTree] = None
        if vptree is not None:
            vp: Optional[SimpleTree] = vptree.first_match("VP >> so")
            if vp is not None:
                so = vp.first_match("so")
        if so is None:
            # No verb to point at: the parse is not to be relied on
            return None
        # Annotate the verb
        assert ch1 is not None
        start, _ = self.node_span(ch1)
        sostart, soend = so.span
        end = start + soend
        start = start + sostart
        if so.text.lower() == "á":
            # The preposition, far more often than not: '2,9 milljónir dala á mánuði'
            return None
        subj_tree = self._simple_tree(cast(Node, ch0))
        subj_nodes = [] if subj_tree is None else [n for n in subj_tree.descendants if n.is_terminal]
        if any(n.text.lower() in self._CLAUSE_WORDS for n in subj_nodes):
            # A clause within the subject ('Mikilvægt að staðreyndir séu sagðar')
            return None
        relative = max((ix for ix, n in enumerate(subj_nodes) if n.text.lower() == "sem"), default=-1)
        if relative >= 0 and not any(n.tcat == "so" for n in subj_nodes[relative + 1 :]):
            # The verb is that of a relative clause, which is about the noun
            # in front of it and not about the first one: 'þeir komu í
            # kjölfar stríðsins sem þá stóð'
            return None
        subj_start, _ = self.node_span(cast(Node, ch0))
        word_before = self._tokens[subj_start - 1].txt.lower() if subj_start > 0 else ""
        if word_before in self._CASE_PREPOSITIONS:
            # Not a subject but what a preposition governs: 'Meðal
            # tónlistarmanna sem komu fram voru Herra Hnetusmjör og Daníel Ágúst'
            return None
        if so.text.lower() == "sé" and start > 0 and self._tokens[start - 1].txt.lower() == "þökk":
            # 'þökk sé öflugu hæðarsvæði'
            return None
        _, verb_entries = BIN.lookup(so.text.lower())
        if "ft" in variants:
            # The subject is in the plural and the verb in the singular
            if not self._plural_words(subj_nodes):
                # No word of the subject is surely in the plural, or none
                # of its last part: it is singular words joined by 'og', or
                # ends with one. They may have a verb in the singular
                # ('Mikil ró og sjálfstraust ríkti', 'Söngkonan og
                # Íslandsvinurinn Bonnie Tyler er látin', 'þar sem kennarar
                # og annað fagfólk fær svigrúm'), unless they are two
                # persons or more ('Ég og þú er vinir')
                persons = sum(
                    1
                    for n in subj_nodes
                    if n.tcat in {"person", "pfn"} and "nf" in n.all_variants
                )
                if persons < 2:
                    return None
            if len(subj_nodes) == 1 and self._is_proper_name(subj_nodes[0]):
                # A name with the form of a plural: 'Samkaup er dótturfélag Dranga'
                return None
            if any(e.ofl == "so" and "LHÞT" in e.mark and "NFFT" in e.mark for e in verb_entries):
                # A participle that goes with the subject, in a sentence
                # without a verb: 'Skemmdarvargarnir sendir í þrif'
                return None
            if subj_nodes[-1].tcat in self._MODIFIERS and any(
                e.ofl in self._GENDERS and "NFFT" in e.mark for e in verb_entries
            ):
                # An adjective and its noun: 'gufubað og heitir pottar'
                return None
        else:
            # The subject is in the singular and the verb in the plural
            if subj_nodes[-1].text.lower() == "það":
                # 'Það eru margir á ferðinni'
                return None
            if self._may_be_infinitive(so) and not self._starts_sentence(subj_start, subj_nodes, so, start):
                # The form is that of the infinitive, and that is what it
                # is, more often than not: after another verb ('hann hafi
                # viljað rýma til', 'segir fólk hafa áhyggjur'), with a
                # verb left out ('myndi áhættan minnka og kostnaður
                # lækka') or in a heading ('Ekki hræðast að blanda saman
                # áferðum'). Not so where a noun in the nominative begins
                # the sentence and the verb comes right after the subject
                # ('Framburður vitna benda til þess')
                return None
        following = [t.txt.lower() for t in self._tokens[end + 1 : end + 3]]
        if so.lemma == "vera" and following[:1] == ["að"] and following[1:2] and following[1] in self._VERA_AÐ_VERBS:
            # 'Slíkar auðlindir er að finna á Grænlandi'
            return None
        if end + 1 < len(self._tokens) and self._is_nominative_subject(self._tokens[end + 1], so):
            # The subject follows the verb, and what stands in front of
            # it is the object: 'Kökurnar bakar Phil sjálfur'
            return None
        detail: str = f"Nafnliðurinn '{subject}' er í {number} og með honum á því að vera sögn í {number}."
        origin = so.tidy_text
        v = set(so.all_variants)
        if "et" in v:
            v -= {"et"}
            v.add("ft")
        elif "ft" in v:
            v -= {"ft"}
            v.add("et")
        # 'hefur' is a form of 'hefja' as well, but hardly ever in a text
        lemma = "hafa" if any(e.ofl == "so" and e.ord == "hafa" for e in verb_entries) else so.lemma
        suggest = PatternMatcher.get_wordform(so.text.lower(), lemma, "so", v)
        suggest = emulate_case(suggest, template=origin)
        if suggest == origin or not suggest:
            # Avoid meaningless annotation
            return None
        return AnnotationDict(
            text="Sögnin á sennilega að vera í {1}, þ.e. '{0}'".format(suggest, number),
            detail=detail,
            start=start,
            end=end,
            original=origin,
            suggest=suggest,
        )

    @staticmethod
    def _is_place_name_in_case(token: Tok, case: str) -> bool:
        """Return True if the token is a person name of one word, and that
        word is also a form of a place name in the given case. The tokenizer
        makes a person name token of a word that is a first name in BÍN,
        and its other readings are then out of the parser's sight: 'Lundi'
        is a first name in the nominative, but in 'Hún býr í Lundi' it is
        the dative of the place name 'Lundur', and not an error."""
        if token.kind != TOK.PERSON or " " in token.txt:
            return False
        mark = BIN_CASE_MARKS.get(case)
        if mark is None:
            return False
        _, meanings = GreynirBin.get_db().lookup_g(token.txt)
        # Note: an entry can be in more than one category ('bær,erl')
        return any(mark in m.beyging and not PLACE_NAME_FL.isdisjoint(m.fl.split(",")) for m in meanings)

    # The prepositions that the rule about the case of their noun phrase is
    # applied to. Adverbs that the grammar has as prepositions too ('upp',
    # 'út', 'jafnframt') are most often something else where the noun phrase
    # after them is in another case ('skjóta upp kollinum', 'segja upp störfum').
    _CASE_PREPOSITIONS = frozenset(
        (
            "af", "án", "auk", "á", "ásamt", "eftir", "frá", "fyrir", "gegn", "gegnum", "handa",
            "hjá", "innan", "í", "kringum", "með", "meðal", "milli", "sökum", "til", "um",
            "umhverfis", "undan", "undir", "utan", "úr", "vegna", "við", "yfir",
        )
    )  # fmt: skip
    # Verbs with a particle that has the form of a preposition, and an object
    # in the case that the verb takes: 'búa til síðuna', 'lifa af flóðið'
    _PARTICLE_VERBS = frozenset((("búa", "til"), ("lifa", "af"), ("taka", "til"), ("leggja", "af")))
    # The categories of names of persons in BÍN
    _PERSON_NAME_PARTS = frozenset(("ism", "erm", "föð", "móð", "ætt", "gæl", "ffl", "heö"))
    # Terminal categories that a simple noun phrase is made of
    _NP_WORDS = frozenset(("no", "lo", "fn", "pfn", "abfn", "gr", "to", "töl", "tala", "raðnr", "person", "fs", "ao", "eo"))

    @staticmethod
    def _is_nominative_only(entries: Sequence[Any]) -> bool:
        """Return True if the BÍN entries of a word are forms in the
        nominative, and none of them in another case"""
        cases = {case for e in entries if e.ofl != "so" for case in ("NF", "ÞF", "ÞGF", "EF") if case in e.mark}
        return cases == {"NF"}

    @staticmethod
    def _reflexive_pronoun(word: str, case: str) -> Optional[str]:
        """If the word is a form of the reflexive pronoun 'sig' in the given
        case when it is written with 'í' for 'ý' ('sýn' for 'sín' after
        'til'), return it in that spelling"""
        if "ý" not in word.lower():
            return None
        candidate = word.lower().replace("ý", "í")
        _, entries = BIN.lookup(candidate)
        if not any(e.ofl == "afn" and e.mark == case.upper() for e in entries):
            return None
        return emulate_case(candidate, template=word)

    def _is_sure_preposition_error(self, pp: SimpleTree, obj: SimpleTree, case: str) -> bool:
        """Return True if a noun phrase that the parser found in the wrong
        case after a preposition is a clear case of that. The parser comes
        up with this reading when it finds no other for the sentence, so that
        much of what it finds in this way is something else: a conjunction
        ('að Jón hefði fengið greitt'), the particle of a verb ('bjó ég til
        síðuna'), a verb ('Til stóð að...'), or a name that is not declined
        ('frá Esja Legal', 'af Steve Jobs')."""
        preposition = pp.P.text.lower()
        if preposition.split()[-1] not in self._CASE_PREPOSITIONS:
            return False
        nodes = [n for n in obj.descendants if n.is_terminal]
        if not nodes:
            return False
        for n in nodes:
            if n.tcat not in self._NP_WORDS or n.kind == "PUNCTUATION":
                # A verb, a conjunction, a clause, a comma or a name that
                # is not in BÍN: not a simple noun phrase
                return False
            if n.kind == "PERSON" and not all(BIN.lookup(part)[1] for part in n.text.split()):
                # A name of a person that has a part which is not declined
                return False
        head = nodes[0]
        _, entries = BIN.lookup(head.text)
        if not entries and head.kind != "PERSON":
            return False
        if (len(nodes) == 1 or head.tcat == "no") and any(
            e.ofl == "so" and ("ÞT" in e.mark or "SAGNB" in e.mark or e.mark.endswith("NH")) for e in entries
        ):
            # The word, or the first one if it was taken for a noun, may be
            # a verb in the past tense or the infinitive: 'Til stóð að vísa
            # honum úr landi', 'tilbúið að hlusta á tilboð'. (The present
            # tense is seldom what a word after a preposition is: 'sá ekki
            # til stólar' is not about the verb 'stóla')
            return False
        if head.tcat in self._NUMERALS:
            # The time of day: 'frá fjögur í nótt til átta í fyrramálið'
            return False
        if case in head.all_variants:
            # The first word is in the case of the preposition, so that it
            # is not the phrase as a whole that is wrong: 'til verndar almenningi'
            return False
        if (len(nodes) == 1 and head.tcat == "lo") or nodes[-1].tcat in {"ao", "eo"}:
            # 'sluppu svo til ómeiddar', 'til viðgerðar þá'
            return False
        if head.tcat == "pfn" and "ef" in head.all_variants:
            # The owner of what comes next: 'í hennar tilviki'
            return False
        if head.text[:1].isupper() and head.kind != "PERSON" and any(e.hluti in self._PERSON_NAME_PARTS for e in entries):
            # A name of a place or a company that is the name of a person
            # in BÍN, and is declined as such there ('í Atlanta', 'hjá Kalmar')
            return False
        p_start, _ = pp.P.span
        before = [n for n in self._terminal_nodes if n.index is not None and p_start - 4 <= n.index < p_start]
        if any((n.lemma, preposition) in self._PARTICLE_VERBS for n in before):
            return False
        word_before = before[-1].text.lower() if before else ""
        if preposition == "til":
            if word_before in {"þangað", "þar", "hingað", "helst"}:
                # The conjunction ('þeytið þangað til áferðin er eins og
                # rjómi') or an adverb ('hingað til', 'helst til óvenjulegt')
                return False
            if "nf" in head.all_variants and head.lemma != "staður" and any(n.lemma == "vera" for n in before):
                # 'Það er ekki til einhver réttur tími' (but 'er til staður'
                # is 'er til staðar')
                return False
        if (word_before, preposition) in {("á", "meðal"), ("lengst", "af")}:
            # Adverbs: 'þar á meðal mörg hundruð erlendir ríkisborgarar',
            # 'lengst af þó þurrt um landið norðaustanvert'
            return False
        if preposition == "við" and {"nf", "ft"} <= set(head.all_variants):
            # The pronoun: 'jafnvel við kjörnir fulltrúar'
            return False
        if preposition == "á" and head.text.lower() == "fætur":
            # 'hvert erindið á fætur öðru'
            return False
        if preposition in {"í", "á"} and head.kind == "PERSON" and " " not in head.text:
            # A place or a company more likely than a person ('í Atlanta',
            # 'á Barbara kaffibar'): not to be declined as the name of a person
            return False
        _, obj_end = obj.span
        if obj_end + 1 < len(self._tokens) and self._is_nominative_only(entries):
            # A noun phrase that can only be in the nominative, with a verb
            # after it, is the subject of that verb: 'mér finnst heilt yfir
            # umræðan hafa verið holl'
            next_word = self._tokens[obj_end + 1].txt.lower()
            _, next_entries = BIN.lookup(next_word)
            if next_word == "hafa" or any(e.ofl == "so" and ("FH" in e.mark or "VH" in e.mark) for e in next_entries):
                return False
        return True

    def VillaFsMeðFallstjórn(self, txt: str, variants: str, node: Node) -> Optional[AnnotationDict]:
        # Forsetningin z á að stýra x-falli en ekki y-falli
        tnode = self._terminal_nodes[node.start]
        pp = tnode.enclosing_tag("PP")
        obj = None
        if pp is not None:
            try:
                obj = pp.NP
            except AttributeError:
                pass
        if obj:
            assert pp is not None
            preposition = pp.P.text
            if not self._is_sure_preposition_error(pp, obj, variants):
                return None
            start, end = obj.span
            if start == end:
                reflexive = self._reflexive_pronoun(obj.tidy_text, variants)
                if reflexive:
                    # 'Hún fór heim til sýn': the reflexive pronoun, not the noun 'sýn'
                    return AnnotationDict(
                        text="Á sennilega að vera '{0}'".format(reflexive),
                        detail=(
                            "Afturbeygða fornafnið '{0}' er ritað með 'í'. "
                            "Orðið '{1}', með 'ý', er nafnorð sem merkir sjón eða útsýn.".format(
                                reflexive.lower(), obj.tidy_text.lower()
                            )
                        ),
                        start=start,
                        end=end,
                        original=obj.tidy_text,
                        suggest=reflexive,
                    )
            correct_np = self.cast_to_case(variants, obj)
            if correct_np == obj.tidy_text:
                # Avoid suggesting the original text
                return None
            if start == end and self._is_place_name_in_case(self._tokens[start], variants):
                # The word is already in the right case, as a place name
                # and not the person name that it was taken for
                return None
            return AnnotationDict(
                text="Á sennilega að vera '{0}'".format(correct_np),
                detail=(
                    "Forsetningin '{0}' stýrir {1}falli.".format(
                        preposition.lower(),
                        CASE_NAMES[variants],
                    )
                ),
                start=start,
                end=end,
                original=obj.tidy_text,
                suggest=correct_np,
            )
        # In this case, there's no suggested correction
        # and it is likely a wrong annotation causing false positives
        return None
        # return dict(
        #    text="Forsetningin '{0}' stýrir {1}falli.".format(
        #        txt.split()[0].lower(), CASE_NAMES[variants]
        #    ),
        # )

    def AðvörunSvigaInnihaldNl(self, txt: str, variants: str, node: Node) -> AnnotationDict:
        """Explanatory noun phrase in a different case than the noun phrase
        that it explains"""
        np = self._simple_tree(node)
        assert np is not None
        suggest = self.cast_to_case(variants, np)
        start, end = self.node_span(node)
        return AnnotationDict(
            text="Gæti átt að vera '{0}'".format(suggest),
            detail="Fall liðarins stjórnast af öðru utan liðarins",
            start=start,
            end=end,
            original=np.tidy_text,
            suggest=suggest,
        )

    def VillaSíðastLiðinn(self, txt: str, variants: str, node: Node) -> AnnotationDict:
        """'síðast liðinn' written in two words instead of one"""
        correct = txt.replace(" ", "")
        start, end = self.node_span(node)
        return AnnotationDict(
            text="Venjulega er ritað '{0}'".format(correct),
            detail="'Síðastliðinn' er sjálfstætt og gilt lýsingarorð.",
            start=start,
            end=end,
            original=txt,
            suggest=correct,
        )

    def VillaEndingIR(self, txt: str, variants: str, node: Node) -> AnnotationDict:
        # 'læknirinn' á sennilega að vera 'lækninn'
        # In this case, we need the accusative form
        # of the token in self._tokens[node.start]
        tnode = self._terminal_nodes[node.start]
        suggestion = tnode.accusative_np
        correct_np = correct_spaces(suggestion)
        article = " með greini" if "gr" in tnode.all_variants else ""
        start, end = self.node_span(node)
        return AnnotationDict(
            text="Á sennilega að vera '{0}'".format(correct_np),
            detail=(
                "Karlkyns orð sem enda á '-ir' í nefnifalli eintölu, "
                "eins og '{0}', eru rituð "
                "'{1}' í þolfalli{2}.".format(tnode.canonical_np, correct_np, article)
            ),
            start=start,
            end=end,
            original=txt,
            suggest=suggestion,
        )

    def VillaEndingANA(self, txt: str, variants: str, node: Node) -> AnnotationDict:
        # 'þingflokkana' á sennilega að vera 'þingflokkanna'
        # In this case, we need the genitive form
        # of the token in self._tokens[node.start]
        tnode = self._terminal_nodes[node.start]
        suggestion = tnode.genitive_np
        correct_np = correct_spaces(suggestion)
        canonical_np = tnode.canonical_np
        if canonical_np.endswith("ar"):
            # This might be something like 'landsteinar' which is only plural
            detail = (
                "Karlkyns orð sem enda á '-ar' í nefnifalli fleirtölu, "
                "eins og '{0}', eru rituð "
                "'{1}' með tveimur n-um í eignarfalli fleirtölu, "
                "ekki '{2}' með einu n-i."
            ).format(canonical_np, correct_np, txt)
        else:
            detail = (
                "Karlkyns orð sem enda á '-{3}' í nefnifalli eintölu, "
                "eins og '{0}', eru rituð "
                "'{1}' með tveimur n-um í eignarfalli fleirtölu, "
                "ekki '{2}' með einu n-i."
            ).format(canonical_np, correct_np, txt, canonical_np[-2:])
        start, end = self.node_span(node)
        return AnnotationDict(
            text="Á sennilega að vera '{0}'".format(correct_np),
            detail=detail,
            start=start,
            end=end,
            original=txt,
            suggest=suggestion,
        )

    def VillaManns(self, txt: str, variants: str, node: Node) -> Optional[AnnotationDict]:
        # Sögn á að vera í fleirtölu, líkt og frumlagið
        child = list(node.enum_child_nodes())
        ch0node = child[0]
        assert ch0node is not None
        subject = self.node_text((ch0node))
        # Find the verb
        subjtree: Optional[SimpleTree] = self._simple_tree(ch0node)
        if subjtree is None:
            return None
        if self._sent.tree is None:
            return None
        subjwhole = self._sent.tree.first_match('NP-SUBJ >> { "manns" }')
        if subjwhole is None:
            return None
        ip = subjwhole.enclosing_tag("IP")
        if ip is None:
            return None
        # The finite verb of the clause itself, not one in a clause within
        # it ('45 manns létust þegar lest fór út af sporinu')
        so = next(
            (
                leaf
                for vp in ip.children
                if vp.match_tag("VP") and not vp.is_terminal
                for ch in vp.children
                if ch.match_tag("VP") and not ch.is_terminal
                for leaf in ch.descendants
                if leaf.is_terminal and leaf.tcat == "so"
            ),
            None,
        )
        if so is None or "et" not in so.all_variants:
            return None
        start, end = so.span
        vars = set(so.all_variants) - {"et"}
        vars.add("ft")
        suggest = PatternMatcher.get_wordform(so.text.lower(), so.lemma, so.cat, vars)
        if not suggest or suggest == so.text.lower():
            return None
        return AnnotationDict(
            text=f"Sögn á að vera í fleirtölu líkt og frumlagið '{subject}'",
            detail="Sögnin á að vera í fleirtölu, þrátt fyrir 'manns' í frumlagi.",
            start=start,
            end=end,
            original=so.tidy_text,
            suggest=suggest,
        )

    # The nominative of the reciprocal 'hvor' (of two) and 'hver' (of more
    # than two), by number and gender. BÍN also has 'hvað' for 'hver' in the
    # neuter singular, which is not the reciprocal ('hvert öðru')
    _RECIPROCAL_NF: Mapping[str, Mapping[Tuple[str, str], str]] = {
        "hvor": {
            ("et", "kk"): "hvor",
            ("et", "kvk"): "hvor",
            ("et", "hk"): "hvort",
            ("ft", "kk"): "hvorir",
            ("ft", "kvk"): "hvorar",
            ("ft", "hk"): "hvor",
        },
        "hver": {
            ("et", "kk"): "hver",
            ("et", "kvk"): "hver",
            ("et", "hk"): "hvert",
            ("ft", "kk"): "hverjir",
            ("ft", "kvk"): "hverjar",
            ("ft", "hk"): "hver",
        },
    }

    # Adverbs that form one preposition with the preposition after them: the
    # reciprocal pronoun goes in front of both ('pössuðu hvor upp á annan')
    _RECIPROCAL_PREP_ADVERBS = frozenset(
        ("upp", "niður", "inn", "út", "fram", "utan", "ofan", "innan", "neðan", "framan", "aftan")
    )

    @staticmethod
    def _clause_nodes(clause: SimpleTree) -> List[SimpleTree]:
        """Return the nodes of a clause, without those of the clauses
        within it"""
        result: List[SimpleTree] = []
        stack = list(clause.children)
        while stack:
            n = stack.pop()
            result.append(n)
            if not n.is_terminal and not (n.match_tag("IP") or n.match_tag("CP") or n.match_tag("S")):
                stack.extend(n.children)
        return result

    def _reciprocal_antecedent(self, tnode: SimpleTree) -> Optional[str]:
        """The reciprocal 'hvor/hver ... annar' starts at the terminal tnode.
        If its antecedent is the subject of its clause, in the nominative
        and plural, return the gender of the subject ('' if not known);
        otherwise return None. 'hvor' should then be in the nominative.
        Where the subject is in an oblique case ('Þeim líkar vel hvorum við
        annan'), or an object may be the antecedent ('kynnti þá hvorn fyrir
        öðrum'), the oblique form is right, and None is returned too."""
        start = tnode.span[0]
        clause = tnode.enclosing_tag("IP")
        if clause is None:
            return None
        # The reciprocal follows a verb of its clause, and no object: this
        # leaves out questions ('Hverju öðru leyna þau?') and object antecedents
        nodes = self._clause_nodes(clause)
        if not any(n.is_terminal and n.tcat == "so" and n.span[0] < start for n in nodes):
            return None
        if any((n.match_tag("NP-OBJ") or n.match_tag("NP-IOBJ")) and n.span[1] < start for n in nodes):
            return None
        # The subject of an infinitive clause is that of the clause above it
        ip: Optional[SimpleTree] = clause
        subj: Optional[SimpleTree] = None
        while ip is not None:
            subj = next((n for n in self._clause_nodes(ip) if n.match_tag("NP-SUBJ")), None)
            if subj is not None or not ip.match_tag("IP-INF"):
                break
            ip = ip.enclosing_tag("IP")
        if subj is None:
            return None
        # The terminals of the subject, also those of coordinated noun phrases
        terminals: List[SimpleTree] = []
        coordinated = False
        for ch in subj.children:
            if ch.is_terminal:
                terminals.append(ch)
            elif ch.tag == "NP":
                terminals.extend(c for c in ch.children if c.is_terminal)
            elif ch.tag == "C":
                coordinated = True
        cases = {v for t in terminals for v in t.variants if v in CASE_NAMES}
        if cases != {"nf"}:
            return None
        if not coordinated and not any("ft" in t.variants for t in terminals):
            return None
        genders = {v for t in terminals for v in t.variants if v in ("kk", "kvk", "hk")}
        if len(genders) > 1:
            # 'Jón og Anna': neuter
            return "hk"
        return genders.pop() if genders else ""

    def _reciprocal_nominative(
        self, hvor: SimpleTree, annar: SimpleTree, case: Optional[str], gender: str
    ) -> Optional[str]:
        """Return the nominative of the reciprocal pronoun at the terminal
        hvor, in a number and gender that both it (in the given case, if any)
        and 'annar' have, and that the subject has; None if that is not clear"""
        lemma = hvor.lemma
        forms = self._RECIPROCAL_NF.get(lemma)
        if forms is None:
            return None

        def readings(t: SimpleTree, lemma: str, case: Optional[str]) -> set[Tuple[str, str]]:
            """The (number, gender) pairs of the readings of a word in BÍN"""
            result: set[Tuple[str, str]] = set()
            for m in self._tokens[t.span[0]].meanings:
                if m.ordfl == "fn" and m.stofn == lemma and "-" in m.beyging:
                    g, rest = m.beyging.split("-", 1)
                    c = CASE_OF_BIN_MARK.get(rest[:-2])
                    if c is not None and (case is None or c == case) and rest[-2:] in ("ET", "FT"):
                        result.add((rest[-2:].lower(), g.lower()))
            return result

        annar_case = next((v for v in annar.variants if v in CASE_NAMES), None)
        if annar_case is None:
            return None
        candidates = {
            x
            for x in readings(hvor, lemma, case) & readings(annar, "annar", annar_case)
            if not gender or x[1] == gender
        }
        word = hvor.text.lower()
        if word in {forms[x] for x in candidates}:
            # Already in the nominative ('á móti hvor öðrum')
            return word
        if len({g for _, g in candidates}) != 1:
            # No reading, or the gender is not clear ('hvora aðra' can be
            # feminine singular or masculine plural)
            return None
        # Singular of individuals, plural of groups: singular if both are there
        number = "et" if any(n == "et" for n, _ in candidates) else "ft"
        return forms[(number, next(iter(candidates))[1])]

    def AðvörunGagnkvæmt(self, txt: str, variants: str, node: Node) -> Optional[AnnotationDict]:
        """The reciprocal pronoun in the case of the object, as in
        'Þeir hjálpuðu hvorum öðrum', instead of the case of the subject:
        'Þeir hjálpuðu hvor öðrum'"""
        start, end = self.node_span(node)
        if end != start + 1:
            return None
        # The terminal nodes are indexed by the position of the token in the
        # parse, which leaves out some punctuation; the span is in tokens
        tnode = self._terminal_nodes[node.start]
        annar = self._terminal_nodes[node.start + 1]
        parent = tnode.parent
        if parent is None or not (parent.match_tag("NP-OBJ") or parent.match_tag("NP-IOBJ")):
            # Not as a possessive ('lásu bækur hvors annars'): that form
            # is common, and left alone
            return None
        if node.start > 0:
            prev = self._terminal_nodes[node.start - 1]
            word = prev.text.lower()
            if (
                prev.tcat not in ("so", "pfn")
                and variants in Prepositions.PP.get(word, ())
                and word not in self._RECIPROCAL_PREP_ADVERBS
            ):
                # A preposition that the parser did not read as one ('standa
                # andspænis hvorum öðrum'): the preposition should go between
                # the pronouns, and changing the case alone is not right
                return None
        gender = self._reciprocal_antecedent(tnode)
        if gender is None:
            return None
        hvor = self._reciprocal_nominative(tnode, annar, variants, gender)
        if hvor is None or hvor == tnode.text.lower():
            return None
        original = self.node_text(node, original_case=True)
        suggest = emulate_case(f"{hvor} {annar.text}", template=original)
        return AnnotationDict(
            text=f"Á sennilega að vera '{suggest}'",
            detail=(
                f"Í gagnkvæmu fornafni stendur '{tnode.lemma}' í sama falli og gerandinn, "
                "hér frumlagið í nefnifalli, en 'annar' í því falli sem sögnin stýrir, "
                f"til dæmis 'Þeir hjálpuðu {tnode.lemma} öðrum'."
            ),
            start=start,
            end=end,
            original=original,
            suggest=suggest,
        )

    def AðvörunGagnkvæmtFs(self, txt: str, variants: str, node: Node) -> Optional[AnnotationDict]:
        """A preposition in front of the reciprocal pronoun, as in
        'Þeir töluðu við hvorn annan', instead of between its two parts:
        'Þeir töluðu hvor við annan'"""
        # The terminal nodes are indexed by the position of the token in the
        # parse, which leaves out some punctuation; the span is in tokens
        first = node.start
        tnode = self._terminal_nodes[first]
        hvor_node = self._terminal_nodes[node.end - 2]
        annar = self._terminal_nodes[node.end - 1]
        if annar.span[0] - tnode.span[0] != node.end - 1 - first:
            # Punctuation within ('„versla við“ hvort annað')
            return None
        pp = tnode.enclosing_tag("PP")
        if pp is None or (pp.parent is not None and pp.parent.match_tag("NP")):
            # Within a noun phrase ('skilningur aðilanna á hvor öðrum'), the
            # antecedent is often not the subject
            return None
        if first > 0:
            prev = self._terminal_nodes[first - 1]
            word = prev.text.lower()
            if (
                prev.tcat == "ao"
                and (
                    word in self._RECIPROCAL_PREP_ADVERBS
                    or (word == "á" and tnode.text.lower() == "móti" and hvor_node is self._terminal_nodes[first + 1])
                )
                and prev.span[0] == tnode.span[0] - 1
            ):
                # 'pössuðu upp á hvorn annan': 'hvor upp á annan';
                # 'léku á móti hvort öðru': 'hvort á móti öðru'
                tnode = prev
        start, end = tnode.span[0], annar.span[0]
        gender = self._reciprocal_antecedent(tnode)
        if gender is None:
            return None
        hvor = self._reciprocal_nominative(hvor_node, annar, None, gender)
        if hvor is None:
            return None
        lemma = hvor_node.lemma
        prep = " ".join(t.txt for t in self._tokens[start : hvor_node.span[0]])
        original = correct_spaces(" ".join(t.txt for t in self._tokens[start : end + 1]))
        suggest = emulate_case(f"{hvor} {prep} {annar.text}", template=original)
        return AnnotationDict(
            text=f"Á sennilega að vera '{suggest}'",
            detail=(
                f"Í gagnkvæmu fornafni stendur forsetningin á milli '{lemma}' og 'annar', "
                f"til dæmis 'Þeir töluðu {lemma} við annan'. '{lemma.capitalize()}' er "
                "í sama falli og gerandinn, hér frumlagið í nefnifalli, en forsetningin "
                "stýrir falli 'annar'."
            ),
            start=start,
            end=end,
            original=original,
            suggest=suggest,
        )

    @staticmethod
    def find_verb_subject(tnode: SimpleTree) -> Optional[SimpleTree]:
        """Starting with a verb terminal node, attempt to find
        the verb's subject noun phrase"""
        subj: Optional[SimpleTree] = None
        # TODO does this belong in pattern.py?
        # First, check within the enclosing verb phrase
        # (the subject may be embedded within it, as in
        # ?'Í dag langaði Páli bróður að fara í sund')
        vp = tnode.enclosing_tag("VP")
        p = None if vp is None else vp.enclosing_tag("VP")
        if p is not None:
            try:
                subj = p.NP_SUBJ
            except AttributeError:
                pass
        if subj is None:
            # If not found there, look within the
            # enclosing IP (inflectional phrase) node, if any
            p = tnode.enclosing_tag("IP")
            if p is not None:
                # Found the inflectional phrase:
                # find the NP-SUBJ node, if any
                try:
                    subj = p.NP_SUBJ
                except AttributeError:
                    pass
        return subj

    @staticmethod
    def find_verb_direct_object(tnode: SimpleTree) -> Optional[SimpleTree]:
        """Starting with a verb terminal node, attempt to find the
        verb's direct object noun phrase"""
        obj: Optional[SimpleTree] = None
        vp = tnode.enclosing_tag("VP")
        if vp is None:
            return obj
        obj = vp.first_match("NP-OBJ")
        if obj is None:
            # The object could have been moved to the front
            p = vp.enclosing_tag("VP")
            if p is not None:
                try:
                    obj = p.NP_OBJ
                except AttributeError:
                    pass
            if obj is None:
                # Not found in VP, look within enclosing
                # IP node, if any
                p = tnode.enclosing_tag("IP")
                if p is not None:
                    # Found the IP, find NP-OBJ if any
                    try:
                        obj = p.NP_OBJ
                    except AttributeError:
                        pass
        return obj

    def _annotate_ordinal(self, node: Node) -> None:
        """Check for errors in ordinal number terminals ("2.") and annotate them"""
        token = cast(Optional[ErrorDetectionToken], node.token)
        if token is None or token.t0 != TOK.ORDINAL:
            # The matched token is not a numeric ordinal: no complaint
            return
        num = cast(int, token.t2)
        if not (1 <= num <= 9):
            # We only want to correct 1. - 9.
            return
        if token.t1[0] not in "0123456789":
            # Probably a Roman numeral - we don't mess with those
            return
        if "." in token.t1[:-1]:
            # Looks like more than one period (2.4.1): leave as-is
            return
        terminal = cast(BIN_Terminal, node.terminal)
        assert terminal is not None
        if len(terminal.variants) < 2:
            # We can only annotate if we have the case and the gender
            return
        correct = ORDINALS[num][terminal.gender or ""][terminal.case or ""]
        if token.cap_sentence_start:
            # The token is at the start of a sentence: suggest an uppercase word
            correct = correct.capitalize()
        self._ann.append(
            Annotation(
                text="Betra væri '{0}'".format(correct),
                detail=("Æskilegt er að rita lágar raðtölur " "með bókstöfum fremur en tölustöfum."),
                start=node.start,
                end=node.start,
                code="number4word",
                original=self.node_text(node),
                suggest=correct,
            )
        )

    def _annotate_verb(self, node: Node) -> None:
        """Annotate a verb (so) terminal"""
        # TODO does this belong in pattern.py?
        terminal = cast(BIN_Terminal, node.terminal)
        tnode = self._terminal_nodes[node.start]
        verb = tnode.lemma

        def annotate_wrong_subject_case(subj_case_abbr: str, correct_case_abbr: str) -> None:
            """Create an annotation that describes a verb having a subject
            in the wrong case"""
            wrong_case = CASE_NAMES[subj_case_abbr]
            # Retrieve the correct case
            correct_case = CASE_NAMES[correct_case_abbr]
            # Try to recover the verb's subject
            subj = self.find_verb_subject(tnode)
            code = "P_WRONG_CASE_" + subj_case_abbr + "_" + correct_case_abbr
            personal = "persónuleg" if correct_case_abbr == "nf" else "ópersónuleg"
            if subj is not None:
                # We know what the subject is: annotate it
                start, end = subj.span
                subj_text = subj.tidy_text
                suggestion = self.cast_to_case(correct_case_abbr, subj)
                correct_np = correct_spaces(suggestion)
                correct_np = emulate_case(correct_np, template=subj_text)
                # Skip the annotation if it suggests the same text as the
                # original one; this can happen if the word forms for two
                # cases are identical
                if subj_text != correct_np:
                    self._ann.append(
                        Annotation(
                            start=start,
                            end=end,
                            code=code,
                            text="Á líklega að vera '{0}'".format(correct_np),
                            detail="Sögnin 'að {0}' er {3}. "
                            "Frumlag hennar á að vera "
                            "í {1}falli í stað {2}falls.".format(verb, correct_case, wrong_case, personal),
                            original=subj_text,
                            suggest=correct_np,
                        )
                    )
            else:
                # We don't seem to find the subject, so just annotate the verb.
                # In this case, there's no suggested correction.
                assert node.token is not None
                index = node.token.index
                self._ann.append(
                    Annotation(
                        start=index,
                        end=index,
                        code=code,
                        text="Frumlag sagnarinnar 'að {0}' " "á að vera í {1}falli".format(verb, correct_case),
                        detail="Sögnin 'að {0}' er {3}. "
                        "Frumlag hennar á að vera "
                        "í {1}falli í stað {2}falls.".format(verb, correct_case, wrong_case, personal),
                        original=verb,
                        suggest=None,  # No suggest value available
                    )
                )

        def annotate_wrong_op_verb_form(verb: str, correct: str, detail: str) -> None:
            """Annotate wrong impersonal verb forms, such as 'Mér lýst'"""
            token = node.token
            assert token is not None
            index = token.index
            self._ann.append(
                Annotation(
                    text="Sögnin '{0}' á sennilega að vera '{1}'".format(verb.lower(), correct),
                    detail=detail,
                    start=index,
                    end=index,
                    code="P_WRONG_OP_FORM",
                    original=verb,
                    suggest=emulate_case(correct, template=verb),
                )
            )

        def annotate_wrong_obj_case(obj_case_abbr: str, correct_case_abbr: str) -> None:
            """Create an annotation that describes a verb having a direct object
            in the wrong case"""
            wrong_case = CASE_NAMES[obj_case_abbr]
            # Retrieve the correct case
            correct_case = CASE_NAMES[correct_case_abbr]
            # Try to recover the verb's direct object
            objtree = self.find_verb_direct_object(tnode)
            code = "P_WRONG_CASE_" + obj_case_abbr + "_" + correct_case_abbr
            if objtree is not None:
                # We know what the object is: annotate it
                start, end = objtree.span
                obj_text: str = objtree.tidy_text
                suggestion: str = self.cast_to_case(correct_case_abbr, objtree)
                correct_np = correct_spaces(suggestion)
                correct_np = emulate_case(correct_np, template=obj_text)
                # Skip the annotation if it suggests the same text as the
                # original one; this can happen if the word forms for two
                # cases are identical
                if obj_text != correct_np:
                    self._ann.append(
                        Annotation(
                            text="Á líklega að vera '{0}'".format(correct_np),
                            detail="Andlag sagnarinnar {0} á að vera " "í {1}falli í stað {2}falls.".format(
                                verb, correct_case, wrong_case
                            ),
                            start=start,
                            end=end,
                            code=code,
                            original=obj_text,
                            suggest=correct_np,
                        )
                    )
            else:
                # We don't seem to find the object, so just annotate the verb.
                # In this case, there's no suggested correction.
                assert node.token is not None
                index = node.token.index
                self._ann.append(
                    Annotation(
                        text="Andlag sagnarinnar 'að {0}' " "á að vera í {1}falli".format(verb, correct_case),
                        detail="Andlag sagnarinnar {0} á að vera " "í {1}falli í stað {2}falls.".format(
                            verb, correct_case, wrong_case
                        ),
                        start=index,
                        end=index,
                        code=code,
                        original=verb,
                        suggest=None,  # No suggest value available
                    )
                )

        def check_obj() -> None:
            obj: str = ""
            if len(terminal._vparts) < 1 or terminal.variant(0) == "0":  # type: ignore[reportPrivateUsage]
                # No objects to check
                pass
            else:
                obj = "" if len(terminal._vparts) < 2 else terminal.variant(1)  # type: ignore[reportPrivateUsage]
            if not obj:
                return
            obj_errors = VerbErrors.OBJ_ERRORS.get(verb, dict())
            if obj in obj_errors:
                annotate_wrong_obj_case(obj, obj_errors[obj])

        def check_subj() -> None:
            if not terminal.is_subj:
                # Check whether we had to match an impersonal verb
                # with this "normal" (non _subj) terminal
                # Check whether the verb is present in the VERBS_ERRORS
                # dictionary, with an 'nf' entry mapping to another case
                errors = VerbSubjects.VERBS_ERRORS.get(verb, dict())
                if "nf" in errors:
                    # We are using an impersonal verb as a normal verb,
                    # i.e. with a subject in nominative case:
                    # annotate an error
                    annotate_wrong_subject_case("nf", errors["nf"])
                return

            # This is a so_subj terminal
            if not (terminal.is_op or terminal.is_sagnb or terminal.is_nh):
                return
            # This is a so_subj_op, so_subj_sagnb or so_subj_nh terminal
            # Check whether the associated verb is allowed
            # with a subject in this case
            # node points to a fastparser.Node instance
            # tnode points to a SimpleTree instance
            subj_case_abbr = terminal.variant(-1)  # so_1_þgf_subj_op_et_þf
            if subj_case_abbr == "none":
                # so_subj_nh_none or similar:
                # hidden subject ('Í raun þyrfti að yfirfara alla ferla')
                return
            assert subj_case_abbr in {"nf", "þf", "þgf", "ef"}, "Unknown case in " + terminal.name

            # Check whether this is a verb form that is forbidden from
            # impersonal use, such as 'lýst' which cannot be used impersonally
            # as a form of 'ljósta' ('Eldingunni laust niður')
            token = node.token
            assert token is not None
            if token.lower in self._NON_OP_VERB_FORMS:
                correct, detail = self._NON_OP_VERB_FORMS[token.lower]
                annotate_wrong_op_verb_form(token.text, correct, detail)
                return

            # Check whether this verb has an entry in the VERBS_ERRORS
            # dictionary, and whether that entry then has an item for
            # the present subject case
            # TODO: This will get more complex when all arguments are in the same frame
            subj_errors = VerbSubjects.VERBS_ERRORS.get(verb, dict())
            if subj_case_abbr in subj_errors:
                # Yes, this appears to be an erroneous subject case
                annotate_wrong_subject_case(subj_case_abbr, subj_errors[subj_case_abbr])

        check_obj()
        check_subj()

    def visit_token(self, level: int, w: Node) -> None:
        """Entering a terminal/token match node"""
        terminal = cast(BIN_Terminal, w.terminal)
        if terminal.category == "so":
            self._annotate_verb(w)
        # TODO: The following actually reduces GreynirCorrect's score on the
        # iceErrorCorpus test set, so we comment it out for the time being.
        # elif terminal.category == "raðnr":
        #    self._annotate_ordinal(w)

    def visit_nonterminal(self, level: int, node: Node) -> Any:
        """Entering a nonterminal node"""
        if node.is_interior or node.nonterminal is None or node.nonterminal.is_optional:
            # Not an interesting node
            return None
        if not node.nonterminal.has_tag("error"):
            return None
        # This node has a nonterminal that is tagged with $tag(error)
        # in the grammar file (Greynir.grammar)
        suggestion = None
        original = None
        ann_text: str = ""
        ann_detail = None
        start, end = self.node_span(node)
        span_text = self.node_text(node)
        # See if we have a custom text function for this
        # error-tagged nonterminal
        name = node.nonterminal.name
        variants = ""
        if "_" in name:
            # Separate the variants
            ix = name.index("_")
            variants = name[ix + 1 :]
            name = name[:ix]
        # Find the text function by dynamic dispatch
        text_func: Optional[AnnotationFunc] = getattr(self, name, None)
        # The error code in this case is P_NT_ + the name of the error-tagged
        # nonterminal, however after cutting 'Villa'/'Aðvörun' from its front
        is_warning = False
        if name.startswith("Aðvörun"):
            # Warning
            code = "P_NT_" + name[7:]
            is_warning = True
        elif name.startswith("Villa"):
            # Error
            code = "P_NT_" + name[5:]
        else:
            code = "P_NT_" + name
        if text_func is not None:
            # Yes: call it with the nonterminal's spanned text as argument
            ann = text_func(span_text, variants, node)
            if isinstance(ann, str):
                ann_text = ann
            elif isinstance(ann, tuple):
                if len(ann) == 2:
                    ann_text, suggestion = ann
                elif len(ann) == 4:
                    ann_text, start, end, suggestion = ann
                elif len(ann) == 6:
                    ann_text, ann_detail, start, end, original, suggestion = ann
            else:
                if not ann:
                    # Empty or no dict: this means that upon closer inspection,
                    # there was no need to annotate
                    return None
                ann_text = ann.get("text") or ""
                ann_detail = ann.get("detail") or ""
                original = ann.get("original") or ""
                suggestion = ann.get("suggest") or ""
                start = ann.get("start", start)
                end = ann.get("end", end)
        else:
            # No: use a default text
            ann_text = "'{0}' er líklega rangt".format(span_text)
            ann_detail = "Regla {0}".format(node.nonterminal.name)
        self._ann.append(
            # P_NT_ + nonterminal name: Probable grammatical error.
            Annotation(
                start=start,
                end=end,
                code=code,
                text=ann_text,
                detail=ann_detail,
                original=original,
                suggest=suggestion,
                is_warning=is_warning,
            )
        )
        return None
