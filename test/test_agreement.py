"""

    test_agreement.py

    Tests for agreement of verbs and complements with the subject

    Copyright © 2026 by Miðeind ehf.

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


    A verb is in the number of its subject, and an adjective or a participle
    that stands with 'vera' or 'verða' is in its gender and number. The
    grammar of the parser does not require either one in all sentences, so
    that sentences where they do not agree are parsed without complaint.
    The rules tested here find the plainest ones. Each test has sentences
    with the error next to sentences that a rule is to leave alone.

"""

from typing import List, Tuple

import pytest

import reynir_correct


@pytest.fixture(scope="module")
def api() -> reynir_correct.GreynirCorrectAPI:
    """Provide a module-scoped GreynirCorrectAPI instance as a test fixture"""
    return reynir_correct.GreynirCorrectAPI.from_options()


def corrections(api: reynir_correct.GreynirCorrectAPI, text: str, code: str) -> List[Tuple[str, str]]:
    """The (original, suggestion) pairs of the annotations with a code"""
    result = api.correct(text)
    return [
        (a.original or "", a.suggest or "")
        for sent in result.sentences
        for a in sent.annotations or []
        if a.code == code
    ]


def test_complement_agrees_with_subject(api: reynir_correct.GreynirCorrectAPI) -> None:
    """An adjective or a participle with 'vera' and 'verða' is in the gender
    and number of the subject"""
    for sentence, original, suggest in [
        ("Konan er góður.", "góður", "góð"),
        ("Stefnan var tekinn á háskólann.", "tekinn", "tekin"),
        ("Kosningar voru haldnir í maí.", "haldnir", "haldnar"),
        ("Kirkja þessi var rifinn á 16. öld.", "rifinn", "rifin"),
        ("Mýrdalsjökull er áfram skilgreint sem hættusvæði.", "skilgreint", "skilgreindur"),
        ("Björgunarsveitir voru kallað út til aðstoðar.", "kallað", "kallaðar"),
        ("Nokkrir mælikvarðar eru svo notaðar til að meta þetta.", "notaðar", "notaðir"),
        # A noun of quantity with a verb in its own number: the complement follows it
        ("Fjöldi kvenna var neyddar í þrælkun.", "neyddar", "neyddur"),
        # In a relative clause
        (
            "Þetta kemur fram í fjárhagsupplýsingum flokksins sem birt eru á vef Ríkisendurskoðunar.",
            "birt",
            "birtar",
        ),
    ]:
        assert corrections(api, sentence, "P_PRED_AGREEMENT") == [(original, suggest)], sentence


def test_complement_that_agrees(api: reynir_correct.GreynirCorrectAPI) -> None:
    """Complements that are right, or may be"""
    for sentence in [
        "Konan er góð.",
        "Kosningar voru haldnar í maí.",
        "Þeir eru sammála.",  # not inflected
        "Það er gott að búa hér.",
        "Honum var kalt.",  # no subject in the nominative
        "Ráðherra var viðstödd fundinn.",  # a woman with a masculine title
        "Hún er mikil hetja og var hyllt af öllum.",
        "Hringtorg voru stöðluð á Bretlandi.",  # 'hringtorg' is the plural as well
        "Aldrei hafa fleiri tíst verið send út.",
        "Foreldrar hans voru trúuð og kirkjurækin.",  # a man and a woman
        "Hann var ítrekað kærður til lögreglu.",  # an adverb
        "Þingið er í raun frekar valdalaust.",
        "Fjöldi kvenna var neyddur í þrælkun.",
        "Hagstofan gaf út spá og er ráðgert að gefa út næstu spá í nóvember.",  # no subject
        "Honum var sleppt að lokinni yfirheyrslu.",
        "Í dag eru margir þakklátir fyrir þau.",
        # A team: the verb is annotated ('voru' > 'var'), and the complement
        # would follow it, but the gender of a name is not to be relied on
        "Kólumbía voru frábærir á mótinu.",
    ]:
        assert corrections(api, sentence, "P_PRED_AGREEMENT") == [], sentence
    assert corrections(api, "Kólumbía voru frábærir á mótinu.", "P_NT_ÍTölu") == [("voru", "var")]


def test_two_persons_have_verb_in_plural(api: reynir_correct.GreynirCorrectAPI) -> None:
    """Two persons joined by 'og' have a verb in the plural, in the person
    of the first one that is 'ég' or 'þú'"""
    for sentence, original, suggest in [
        ("Jón og Gunna fór heim.", "fór", "fóru"),
        ("Ég og þú fór heim.", "fór", "fórum"),
        ("Jón og Gunna sagðist ætla heim.", "sagðist", "sögðust"),
        ("Hann og hún væri góð saman.", "væri", "væru"),
        ("Jón og Gunna hefur farið heim.", "hefur", "hafa"),
        ("Sigurður og Anna keypti hús.", "keypti", "keyptu"),  # parsed with the two as an object
    ]:
        assert corrections(api, sentence, "P_NT_ÍTölu") == [(original, suggest)], sentence
    for sentence in [
        "Jón og Gunna fóru heim.",
        "Jón og Gunna fara heim.",
        "Sigurður og Anna keyptu hús.",
        "Mikil ró og friður ríkti í salnum.",  # not persons: a warning only, see below
        "Jón og Guðrúnu sá Pétur í gær.",  # an object
    ]:
        assert corrections(api, sentence, "P_NT_ÍTölu") == [], sentence


def test_two_nouns_have_verb_in_plural(api: reynir_correct.GreynirCorrectAPI) -> None:
    """Two nouns in the singular joined by 'og' may have a verb in the
    singular where they are thought of as one, but the plural is the rule:
    a warning, with the plural as a suggestion"""
    for sentence, original, suggest in [
        ("Mikil ró og friður ríkti í salnum.", "ríkti", "ríktu"),
        ("Hungur og þorsti þjakaði þá.", "þjakaði", "þjökuðu"),
    ]:
        assert corrections(api, sentence, "P_NT_ÍTölu/w") == [(original, suggest)], sentence
    for sentence in [
        "Mikil ró og friður ríktu í salnum.",
        # The two may be one and the same
        "Stofnandi og forstjóri félagsins er ánægður með árangurinn.",
        "Söngkonan og Íslandsvinurinn Bonnie Tyler er látin.",
    ]:
        assert corrections(api, sentence, "P_NT_ÍTölu/w") == [], sentence
        assert corrections(api, sentence, "P_NT_ÍTölu") == [], sentence


def test_verb_in_number_of_subject(api: reynir_correct.GreynirCorrectAPI) -> None:
    """The verb is in the number of the noun phrase in front of it, where
    that one is the subject, although the parser may take what follows the
    verb for the subject"""
    for sentence, original, suggest in [
        ("Hækkun skatta hafa mikil áhrif.", "hafa", "hefur"),
        ("Framburður vitna benda til þess.", "benda", "bendir"),
        ("Nýjar reglur tekur gildi í dag.", "tekur", "taka"),
        ("Þessar breytingar hefur mikil áhrif.", "hefur", "hafa"),  # not 'hefja'
        ("Breytingarnar hefur áhrif á marga.", "hefur", "hafa"),
    ]:
        assert corrections(api, sentence, "P_NT_ÍTölu") == [(original, suggest)], sentence
    for sentence in [
        "Hækkun skatta hefur mikil áhrif.",
        "Athygli vöktu ummæli ráðherrans.",  # the object is in front
        "Mikla athygli vöktu orð hans.",
        "Sigurmarkið skoruðu gestirnir.",
        "Hann hafi viljað rýma til.",  # an infinitive, not a plural
    ]:
        assert corrections(api, sentence, "P_NT_ÍTölu") == [], sentence


def test_verb_with_manns(api: reynir_correct.GreynirCorrectAPI) -> None:
    """The rule on 'manns' looks at the verb of its own clause, not at one
    in a clause that follows"""
    assert corrections(api, "Fjörutíu og fimm manns létust þegar lest fór út af sporinu.", "P_NT_Manns") == []


def test_determiner_in_form_of_noun(api: reynir_correct.GreynirCorrectAPI) -> None:
    """A determiner in front of a noun is in its gender, number and case.
    An error rule of the grammar (VillaSambeyging, in ErrorDetectingGrammar)
    gives such a sentence a parse, so that it is annotated with the right
    form of the determiner, not as a sentence without a parse."""
    for sentence, original, suggest in [
        ("Hin vestræni heimur er í haldreipum.", "Hin", "Hinn"),
        ("Þingið hefur samt í raun enginn völd.", "enginn", "engin"),
        ("Þessari hljómsveitir tóku sinn innblástur frá Blink.", "Þessari", "Þessar"),
        ("Á þessu tímapunkti áttaði hún sig.", "þessu", "þessum"),
        ("Hann kom með kenningu um miðja þessu öld.", "þessu", "þessa"),
        ("Við erum að horfa á báðir þessar keppnir.", "báðir", "báðar"),
        ("Gísli náði þessum myndbandinu í kvöld.", "þessum", "þessu"),
    ]:
        assert corrections(api, sentence, "P_NT_Sambeyging") == [(original, suggest)], sentence
        assert corrections(api, sentence, "E001") == [], sentence
    for sentence in [
        "Þessir menn eru góðir.",
        "Ég sá þessa menn í gær.",
        "Hann gaf þessum bækur.",  # two noun phrases
        "Hún sagði engum sannleikann.",
        "Þær skoruðu báðar mörk í leiknum.",
        "Þær hafa skorað báðar þrjú mörk fyrir liðið.",
        "Sprengistjórinn segir þetta mistök.",  # 'þetta' stands on its own
        "Karl hinn áræðni birtist þá aftur með her.",  # an adjective, not the noun 'áræðni'
        "Til viðbótar þessu tvennu koma svo trúarljóð hins kristna safnaðar.",
        "Pílagrímsathafnir hefjast hinn áttunda og ljúka tólfta eða þrettánda dag.",
    ]:
        assert corrections(api, sentence, "P_NT_Sambeyging") == [], sentence
