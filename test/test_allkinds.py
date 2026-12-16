# type: ignore
"""

    test_allkinds.py

    Tests for GreynirCorrect module

    Copyright © 2025 by Miðeind ehf.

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


    This module tests both the token-level error detection and correction
    and the sentence-level annotation functionality of GreynirCorrect.

"""
from typing import Optional, Set

from reynir_correct import GreynirCorrectAPI, check_single, detokenize

from .utils import check_sentence, correct_grammar_format

# Global settings object for the tests
api = GreynirCorrectAPI.from_options(one_sent=False)


def dump(tokens):
    print("\n{0} tokens:\n".format(len(tokens)))
    for token in tokens:
        print("{0}".format(token))
        err = token.error_description
        if err:
            print("   {0}: {1}".format(token.error_code, err))


def normalize(g):
    """Return a corrected, normalized string form of the token list in g"""
    return detokenize(g, normalize=True)


def check(p: str, ignore_rules: Optional[Set[str]] = None, suppress_suggestions: bool = False):
    """Return a corrected, normalized string form of the input along with the tokens"""
    return correct_grammar_format(
        text=[p], api=api, ignore_rules=ignore_rules, suppress_suggestions=suppress_suggestions
    )


def test_punctuation(verbose=False):
    # Quotation marks
    s, g = check('Hann var kallaður ,,pottormur" og var "hrekkjusvín".')
    assert "„pottormur“" in s
    assert "„hrekkjusvín“" in s

    # Ellipsis
    s, g = check("Ég veit ekki...")
    assert "..." not in s
    # Ath. þetta finnst í s, en í viðmótinu birtist þetta ekki í hríslutrénu.
    assert "…" in s


def test_multiple_spaces(verbose=False):
    s, g = check("Hér         er langt bil.")
    assert "Hér er" in s
    assert "  " not in s


def test_doubling(verbose=False):
    """Test words that are erroneously written twice or more often"""
    # Simple instance
    s, g = check("Ég hélt mér mér fast í sætið.")
    assert "hélt mér fast" in s
    assert "mér mér" not in s
    assert len(g) == 9
    assert g[3].error_code == "C001"  # mér

    # Test many instances in same sentence
    s, g = check("Potturinn kom ekki ekki í ljós ljós fyrr en en í dag dag.")
    assert "kom ekki í" in s
    assert "ekki ekki" not in s
    assert "í ljós fyrr" in s
    assert "ljós ljós" not in s
    assert "fyrr en í" in s
    assert "en en" not in s
    assert "í dag." in s
    assert "dag dag" not in s
    assert len(g) == 12
    errors = {3, 5, 7, 9}
    for ix in range(len(g)):
        if ix in errors:
            assert g[ix].error_code == "C001"  # ekki, ljós, en, dag
        else:
            assert not g[ix].error_code

    # Here the first word is just an uppercase version of the following common noun. This should be corrected.
    s, g = check("Slysið slysið átti sér stað í gærkvöldi.")
    assert g[2].error_code == "C004/w"  # slysið, bara uppástunga, ekki leiðrétt

    # Testing multiple words in a row. This should be corrected.
    s, g = check("Það er stanslaust fjör fjör fjör fjör fjör fjör fjör fjör í sveitinni.")
    assert len(g) == 9
    assert "stanslaust fjör í" in s
    assert "fjör fjör" not in s
    assert g[4].error_code == "C001"

    # 'á' has different meanings here, 'á á' should be marked as a possible error
    # 'en en' should not be accepted
    s, g = check("Ég á á sem heitir Lína langsokkur en en en hún kann ekki að jarma.")
    assert len(g) == 16 or len(g) == 15  # á á is corrected but is marked differently
    # assert "á á" in s  # Now corrected by default, but can be handled differently with a special option
    # assert "Ég á sem" not in s
    assert "langsokkur en hún" in s
    assert "en en" not in s
    assert g[3].error_code == "C004/w"  # á
    assert g[8].error_code == "C001" or g[7].error_code == "C001"  # en


def test_accepted_doubling(verbose=False):
    # Test examples with a comma between. This should be accepted.
    s, g = check("Lífið, sem er flokkar, flokkar potta.")
    assert len(g) == 11
    assert "flokkar, flokkar" in s
    assert not g[4].error_code

    # Another example with a comma between. This should be accepted.
    s, g = check("Lífið er svaka, svaka gaman.")
    assert len(g) == 9
    assert "svaka, svaka" in s
    assert not g[3].error_code

    # Test whether lowercase instance following uppercase instance is corrected
    # First, these are separate words and should be accepted but possible error pointed out.
    # 'í í' should be pointed out but not corrected, as 'í í' can occur,
    # for instance as a particle and then a preposition.
    s, g = check("Finnur finnur gull í í Tálknafirði.")
    assert len(g) == 9 or len(g) == 7
    # assert "Finnur finnur" in s
    # assert not "Finnur gull" in s
    assert g[2].error_code == "C004/w"  # Finnur
    assert g[4].error_code == "C004/w" or g[5].error_code == "C004/w"

    # Same example except now the common noun is capitalized in the beginning,
    # followed by the proper noun. This should be accepted.
    s, g = check("Finnur Finnur gull í Tálknafirði?")
    # assert len(g) == 8        # TODO útfæra að þetta er ekki leiðrétt
    # assert "Finnur Finnur" in s

    # Here are separate words, as Gaukur is a proper noun. This should be accepted.
    s, g = check("Gaukur gaukur slasaðist í slysinu.")
    assert len(g) == 8
    # TODO þetta á líklega frekar heima í checker.py, ath. hvort þetta er bæði
    # sérnafn og samnafn og þannig.
    # assert "Gaukur gaukur" in s
    # assert "Gaukur slasaðist" not in s
    assert g[2].error_code == "C004/w"  # gaukur

    # 'heldur' is allowed to appear more than once in a row. This should be accepted.
    s, g = check("Kvikan heldur heldur mikið í jörðina.")
    assert len(g) == 9
    # assert "Kvikan heldur heldur mikið" in s
    # assert "Kvikan heldur mikið" not in s
    assert g[3].error_code == "C004/w"  # heldur

    # 'gegn' has different meanings here, should be accepted
    s, g = check("Hún var góð og gegn gegn Svíum í úrslitaleiknum.")
    # assert len(g) == 12
    # assert "og gegn gegn Svíum" in s
    # assert "og gegn Svíum" not in s
    assert g[6].error_code == "C004/w"


def test_wrong_compounds(verbose=False):
    s, g = check(
        "Fötin koma í margskonar litum og fara afturábak afþvíað annarstaðar "
        "eru fjögurhundruð mikilsháttar hestar."
    )
    assert len(g) == 23
    assert "margs konar" in s
    assert "aftur á bak" in s
    assert "af því að" in s
    assert "annars staðar" in s
    assert "fjögur hundruð" in s
    assert "mikils háttar" in s
    errors = {4, 9, 12, 15, 17, 18}
    for ix in range(len(g)):
        if ix in errors:
            assert (
                g[ix].error_code == "C002"
            )  # margs konar, aftur á bak, af því að, annars staðar, fjögur hundruð, mikils háttar
        else:
            assert not g[ix].error_code

    s, g = check("Vagninn fór niðrá torg og svo ofan í níuhundruð samskonar seinnihluta.")
    assert "niður á" in s
    assert "níu hundruð" in s
    assert "sams konar" in s
    assert "seinni hluta" in s
    errors = {3, 10, 11, 13}
    for ix, t in enumerate(g):
        if ix in errors:
            assert t.error_code == "C002"  # niður á, níu hundruð, sams konar, seinni hluta
        else:
            assert not t.error_code


def test_split_compounds(verbose=False):
    s, g = check("Aðal inngangur að auka herbergi er gagn stæður öðrum gangi.")
    g = list(g)
    assert len(g) == 10
    assert "Aðalinngangur" in s
    assert "Aðal inngangur" not in s
    assert "aukaherbergi" in s
    assert "auka herbergi" not in s
    assert "gagnstæður" in s
    assert "gagn stæður" not in s
    errors = {1, 3, 5}
    for ix in range(len(g)):
        if ix in errors:
            assert g[ix].error_code == "C003"  # Aðalinngangur, aukaherbergi, gagnstæður
        else:
            assert not g[ix].error_code

    s, g = check("Myndar drengurinn er hálf undarlegur kvenna megin.")
    assert len(g) == 7
    assert "Myndardrengurinn" in s
    assert "Myndar drengurinn" not in s
    assert "hálfundarlegur" in s
    assert "hálf undarlegur" not in s
    assert "kvennamegin" in s
    assert "kvenna megin" not in s
    errors = {1, 3, 4}
    for ix, t in enumerate(g):
        if ix in errors:
            assert t.error_code == "C003"  # Myndardrengurinn, hálfundarlegur, kvennamegin
        else:
            assert not t.error_code

    s, g = check("Hann var full fljótur á sér, en það var líka full ástæða til að fá full réttindi.")
    assert len(g) == 20
    assert "fullfljótur" in s
    assert "full fljótur" not in s
    assert "full ástæða" in s
    assert "fullástæða" not in s
    assert "full réttindi" in s
    assert "fullréttindi" not in s
    errors = {3}
    for ix, t in enumerate(g):
        if ix in errors:
            assert t.error_code == "C003"  # fullfljótur
        else:
            assert not t.error_code


def test_unique_context_independent_errors(verbose=False):
    # Known, unique, context independent spelling errors - S001
    s, g = check("Fomaður fór til fljúgjandi augnæknis í liltu andyri Svíþjóðar.")
    assert "Formaður" in s
    assert "Fomaður" not in s
    assert "fljúgandi" in s
    assert "fljúgjandi" not in s
    assert "augnlæknis" in s
    assert "augnæknis" not in s
    assert "litlu" in s
    assert "liltu" not in s
    assert "anddyri" in s
    assert "andyri" not in s
    assert g[1].error_code in frozenset(["S004", "ASLSTAFVANTAR"])  # Fomaður
    assert g[4].error_code in frozenset(["S001", "ASLAUKASTAF"])  # fljúgjandi
    assert g[5].error_code in frozenset(["S001", "ASLSTAFVANTAR"])  # augnæknis
    assert g[7].error_code in frozenset(["S001", "ASLVIXL"])  # liltu
    assert g[8].error_code in frozenset(["S001", "EKKIORD"])  # andyri

    s, g = check("Mér tóskt að fá áfarm ókeipis ríkistjórn.")
    assert "tókst" in s
    assert "tóskt" not in s
    assert "áfram" in s
    assert "áfarm" not in s
    assert "ókeypis" in s
    assert "ókeipis" not in s
    assert "ríkisstjórn" in s
    assert "ríkistjórn" not in s
    assert g[2].error_code in frozenset(["S001", "ASLVIXL"])  # tóskt
    assert g[5].error_code in frozenset(["S001", "ASLVIXL"])  # áfarm
    assert g[6].error_code in frozenset(["S001", "EI4EY"])  # ókeipis
    assert g[7].error_code in frozenset(["S001", "EKKIORD"])  # ríkistjórn

    s, g = check("Þar sat Gunan og fyldist með framistöðu liðisins í framlenginunni mikklu.")
    assert "sat Gunna og" in s
    assert "sat Gunan og" not in s
    assert " Gunna " in s
    assert " Gunan " not in s
    assert " fylgdist " in s
    assert " fyldist " not in s
    assert " frammistöðu " in s
    assert " framistöðu " not in s
    assert " liðsins " in s
    assert " liðisins " not in s
    assert " framlengingunni " in s
    assert " framlenginunni " not in s
    assert " miklu." in s
    assert " mikklu." not in s
    assert g[3].error_code in frozenset(["S001", "S005"])  # Gunan
    assert g[5].error_code == "S004"  # fyldist; TODO Á að vera S001?
    assert g[7].error_code in frozenset(["S001", "M4MM"])  # framistöðu
    assert g[8].error_code in frozenset(["S001", "ASLAUKASTAF"])  # liðisins
    assert g[10].error_code in frozenset(["S001", "ASLSTAFVANTAR"])  # framlenginunni
    assert g[11].error_code == "S004"  # mikklu; TODO Á að vera S001?


def test_other_context_independent_spelling_errors(verbose=False):
    # aðrar ósamhengisháðar, einskiptisvillur og bullorð
    # S002 ef þetta er leiðréttanlegt;
    # S003 ef aðeins uppástunga finnst;
    # U001 ef ekkert finnst
    # TODO Fæ ég einhvern tímann W001??
    s, g = check("Ég fyldist með fóboltanum í sjóvvarpinu í gærköldi.")
    # TODO breytir þessu í fylgist, er aðeins líklegra út af tíðni. Bæta við þekktar villur/heil beygingardæmi?
    # assert "Ég fylgdist með" in s
    # assert "Ég fyldist með" not in s
    assert "með fótboltanum í" in s
    assert "með fóboltanum í" not in s
    assert "í sjónvarpinu í" in s
    assert "í sjóvvarpinu í" not in s
    # TODO getur leiðrétt gærköld→gærkvöld, en gærkvöldi virðist ekki vera í safninu.
    assert "í gærkvöldi" in s
    assert "í gærköldi" not in s

    # assert g[2].error_code == "S002"  # TODO endar sem S004; "Checking rare word 'fyldist'"
    # assert g[4].error_code == "S002"  # TODO endar sem S004
    # assert g[6].error_code == "S002"  # TODO endar sem S004
    # assert g[8].error_code == "S002"  # TODO endar sem S004

    s, g = check("Ég fór í ljós tisvar í vigu og mædi regullega í lígamsrætt.")
    # Current output (2020-09-08):
    # 'Ég fór í ljós tvisvar í viku og mæli regullega í lígamsrætt .'
    assert "ljós tvisvar í" in s
    assert "í viku og" in s
    # assert "og mæti" in s
    # assert "reglulega í" in s     # TODO leiðréttist ekki, kemur með uppástungu
    # assert "í líkamsrækt" in s    # TODO leiðréttist ekki, of flókin villa.

    # assert g[5].error_code == "S002"      # TODO endar sem S004
    # assert g[7].error_code == "S002"      # TODO endar sem S004
    # assert g[9].error_code == "S002"      # TODO endar sem S004
    # assert g[10].error_code == "S002"     # TODO endar sem W001/w
    assert g[12].error_code == "U001"


def test_context_dependent_spelling_errors(verbose=False):
    # Context dependent spelling errors - P_xxx

    s, g = check("Alla sýna lífdaga hljóp hún allt kvað fætur toga af ástæðulausu.")
    assert "Alla sína lífdaga" in s
    assert "allt hvað fætur" in s
    assert "toga að ástæðulausu" in s
    # TODO fæ villukóðana á fyrsta orðið í fasta frasanum en ætti að fá á villuorðið sjálft.
    assert g[1].error_code == "P_yyii"
    assert not g[2].error_code  # sína
    assert g[6].error_code == "P_kvhv"
    assert not g[7].error_code  # hvað
    assert g[10].error_code == "P_afað"  # að

    # Context dependent spelling errors - P_xxx
    s, g = check("Kvað sem á bjátar lifir en í glæðunum.")
    assert "Hvað sem" in s
    assert "lifir enn í" in s
    # TODO villan kemur í fyrsta orðið í fasta frasanum en ætti að fá á villuorðið sjálft.
    assert g[1].error_code == "P_kvhv"  # Hvað
    assert g[5].error_code == "P_nn"  # enn


def test_valid_forms_in_ritmyndir(verbose=False):
    # Word forms that Ritmyndir marks as errors but that are correct BÍN forms
    # in their own right are only flagged where the parse needs the correction
    # 'hestana' is wrong only as a genitive (#73)
    check_sentence(api, "Ég sá hestana í gær.", [])
    check_sentence(api, "Ég veit ekkert um hestana.", [])
    check_sentence(api, "Mamma spurði mig um hestana.", [])
    check_sentence(api, "Við fórum að skoða hestana.", [])
    s = "Þegar ég var lítill fannst mér alltaf skemmtilegast að horfa á hestana á sumrin."
    check_sentence(api, s, [])
    check_sentence(api, "Hann fór til hestana.", [(3, 3, "N4NN-END")])
    check_sentence(api, "Ég sakna hestana.", [(2, 2, "N4NN-END")])
    check_sentence(api, "Eigandi hestana var reiður.", [(1, 1, "N4NN-END")])
    # 'vill' and 'sent' are wrong only in another person or gender
    check_sentence(api, "Hann vill fara heim.", [])
    check_sentence(api, "Kakan var sent heim.", [(2, 2, "BEYGVILLA")])
    # 'fái' is a form of 'fá', not a typo for 'fáni'
    check_sentence(api, "Ég vona að hann fái bréfið.", [])
    # 'leyft' is wrong only as a form of 'leifa' (#74)
    s = (
        "Kennarinn sagði að þeim sem skiluðu verkefninu á réttum tíma "
        "yrði leyft að velja sér efni í næstu ritgerð."
    )
    check_sentence(api, s, [])
    check_sentence(api, "Hann hefur ekki leyft mér að fara.", [])
    # Where the parse fits both, a form that is rare compared to the
    # correction is taken to be a misspelling of it
    check_sentence(api, "Þetta gerði honum kleyft að fara.", [(3, 3, "EY4EI")])
    check_sentence(api, "Starfsmenn stofnunnar mættu.", [(1, 1, "NN4N-END")])


def test_homophones(verbose=False):
    # ruglingsmengin
    s, g = check("Hann heyrði lágvært kvísl í myrkrinu.")
    # s = normalize(g)
    # assert "hvísl" in s       # TODO eftir að útfæra
    # assert "kvísl" not in s   # TODO eftir að útfæra
    # assert g[4].error_code == "S006"  # TODO eftir að útfæra villukóða

    s, g = check("Kirtillinn flæktist fyrir fótum hennar í fermingunni.")
    # s = normalize(g)
    # assert "Kyrtillinn" in s          # TODO eftir að útfæra
    # assert "Kirtillinn" not in s      # TODO eftir að útfæra
    # assert g[0].error_code == "S006"  # TODO eftir að útfæra

    s, g = check("Tímanum líkur á því að kvatt er til þess að kvika ekki frá sinni stöðu.")
    # assert "lýkur" in s       # TODO eftir að útfæra
    # assert "líkur" not in s   # TODO eftir að útfæra
    # assert "hvatt" in s       # TODO eftir að útfæra
    # assert "kvatt" not in s   # TODO eftir að útfæra
    # assert "hvika" in s       # TODO eftir að útfæra
    # assert "kvika" not in s
    # assert g[2].error_code == "S006"
    # assert g[6].error_code == "S006"
    # assert g[11].error_code == "S006"

    s, g = check("Við rímum húsið til að leifa eldinum ekki að hvelja fólkið.")
    # assert "rýmum" in s       # TODO eftir að útfæra
    # assert "rímum" not in s
    # assert "leyfa" in s       # TODO eftir að útfæra
    # assert "leifa" not in s
    # assert "kvelja" in s      # TODO eftir að útfæra
    # assert "hvelja" not in s
    # assert g[2].error_code == "S006"
    # assert g[6].error_code == "S006"
    # assert g[10].error_code == "S006"


def test_paradigm_spelling_errors(verbose=False):
    # Unique errors in whole paradigm - S001
    s, g = check("Það var leiðilegt en þæginlegt að koma tímalega á áfangastað um fjögurleitið.")
    # assert "leiðinlegt" in s   # TODO er þetta ekki í þekktu villunum sem á eftir að koma inn?
    assert "þægilegt" in s  # TODO sama
    # assert "tímanlega" in s     # TODO sama
    assert "fjögurleytið" in s  # TODO sama
    assert g[3].error_code == "W001/w"
    assert g[5].error_code == "S001"
    # assert g[8].error_code == "W001/w"  # TODO 'tímalega' er ekki lengur sjaldgæft í Icegrams-líkaninu frá 2026 (437 dæmi)
    assert g[12].error_code == "S004"

    s, g = check(
        "Barnið var fjagra ára þegar það fór janframt til ýmissra annara landa að "
        "leita að síðastu kúinni en það var til einskins."
    )
    assert "fjögurra" in s
    assert "jafnframt" in s
    assert "ýmissa" in s
    # assert "annarra" in s          # TODO leiðréttist ekki, er í ErrorForms en er samhengisháð villa
    assert "síðustu" in s
    assert "kúnni" in s
    # assert "einskis" in s         # TODO leiðréttist ekki.
    # assert "einskins" not in s

    # errors = {3, 8, 10, 11, 16, 17, 22}
    # for ix in range(len(g)):                 # TODO virkar ekki, eftir að útfæra villukóðann og skipta villunum upp eftir eðli
    #    if ix in errors:                       # TODO þarf þá að uppfæra dæmin.
    #        assert g[ix].error_code == "S007"  # fjagra, janframt, ýmissra, annara, síðastu, kúinni, einskins
    #    else:
    #        assert not g[ix].error_code


def test_rare_word_errors(verbose=False):
    # S004, spelling.py
    s, g = check("Hann finur fyri alls kins verkjum.")
    # assert "Hann finnur" in s         # TODO Fæ uppástungu en ekki nógu sterka leiðréttingu
    # assert "fyrir" in s               # TODO Virkar ekki
    assert "kyns" in s
    # assert g[2].error_code == "S004"  # TODO virkar ekki, fæ S001
    # assert g[3].error_code == "S004"  # TODO virkar ekki, fæ W001 virðist vera.
    assert g[5].error_code == "S004"

    s, g = check("Hann skoðaði arða gluggs en leists ekki vel á neinn.")
    # assert g[3].error_code == "W001/w"  # arða  # TODO ekki lengur sjaldgæft í Icegrams-líkaninu frá 2026 (148 dæmi)
    assert g[4].error_code == "W001/w"  # gluggs
    assert g[6].error_code == "W001/w"  # leists

    # A suggestion of another form of the same word is a question of grammar:
    # it is only made where the parse needs it (#75)
    s = (
        "Bóndinn sagði að ef sumarið yrði þurrt þyrfti hann að vökva túnin "
        "á hverjum degi svo að grasið sprytti."
    )
    check_sentence(api, s, [])
    check_sentence(api, "Hann vonaði að grasið sprytti.", [])
    check_sentence(api, "Umfang truflananna liggur ekki fyrir.", [])
    check_sentence(api, "Haft var samband við björgunarmiðstöðin í Nuuk.", [(4, 4, "W001/w")])


def test_imperatives_are_not_rare_words(verbose=False):
    # Imperatives are rare in the texts behind the language model, so an
    # imperative got a suggestion of a commoner one: 'Bittu' -> 'Bættu',
    # 'Vendu' -> 'Sendu'
    check_sentence(api, "Bittu hana fast.", [])
    check_sentence(api, "Bintu hana fast.", [])
    check_sentence(api, "Komdu og bittu hana.", [])
    check_sentence(api, "Vendu þig á þetta.", [])
    # An imperative without anything with it was taken to be another
    # form of the verb, in a clause without a subject ('Þagnaði nú')
    check_sentence(api, "Þagnaðu nú.", [])
    check_sentence(api, "Farðu heim og þagnaðu.", [])
    # Where the parse has no imperative, the suggestion is made
    check_sentence(api, "Þeir bittu hana fast.", [(1, 1, "W001/w")])
    check_sentence(api, "Hann þagnaðu nú.", [(1, 1, "W001/w")])
    check_sentence(api, "Hann skoraðu mark.", [(1, 1, "W001/w")])
    # Without a parse, there is no suggestion for a word that is an
    # imperative and nothing else
    sent = check_single("Í guðanna bænum bittu hana fast.")
    assert sent is not None and sent.tree is None
    assert [a.code for a in sent.annotations] == ["E001"]
    # A word that is not in BÍN gets its suggestion as before
    check_sentence(api, "Þetta er twang.", [(2, 2, "W001/w")])


def test_wrong_abbreviations(verbose=False):
    # S005
    s, g = check("Karlinn datt þ.á.m. í amk. fimm polla.")
    assert "þ. á m." in s
    assert "þ.á.m." not in s
    assert "a.m.k. " in s
    assert "amk. " not in s
    assert g[3].error_code == "A001"
    assert g[5].error_code == "A002"

    s, g = check("Eftir ca 10 mínútur datt hann í pollinn.")
    assert "ca. " in s
    assert "ca " not in s
    assert g[2].error_code == "A001"

    s, g = check("Forsetinn ofl. gengu út um dyrnar.")
    assert "o.fl. " in s  # TODO býr þetta til en setur aukapunkt aftan við!
    assert "ofl. " not in s
    assert g[2].error_code == "A002"

    s, g = check("Ríkissjóður tók m.a 30 ma lán.")
    assert "m.a. " in s
    assert "m.a " not in s
    assert g[3].error_code == "A002"


def test_capitalization(verbose=False):
    # NOTE "Eskimói" has now been added to BÍN, and as an error in Storasnid_ord.csv, but not to Storasnid_ritm.csv.
    s, g = check(
        "Einn Aríi, Búddisti, Eskimói, Gyðingur, sjálfstæðismaður, " "Múslími og Sjíti gengu inn á bar í evrópu."
    )
    assert "aríi" in s
    assert "búddisti" in s
    # assert "eskimói" in s or "inúíti" in s  # both the cap and taboo error are corrected.
    # assert "gyðingur" in s
    assert "Sjálfstæðismaður" in s
    assert "múslími" in s
    assert "sjíti" in s
    assert "Evrópu" in s
    assert g[2].error_code == "Z001"  # aríi
    assert g[4].error_code == "Z001"  # búddisti
    # assert g[6].error_code == "Z001" or g[6].error_code == "T001/w"  # eskimói/inúíti
    # assert g[8].error_code == "Z001"  # gyðingur
    assert g[10].error_code == "Z002"  # Sjálfstæðismaður
    assert g[12].error_code == "Z001"  # múslími
    assert g[14].error_code == "Z001"  # sjíti

    s, g = check("Á íslandi búa íslendingar og í danmörku búa Danskir danir í Nóvember en ekki fríslendingar.")
    assert "Íslandi" in s
    assert "Íslendingar" in s
    assert "Danmörku" in s
    # assert "danskir" in s            # Most likely an adjective at the start of a named entity (Danska ríkisútvarpið, Íslensk erfðagreining)
    assert "Danir" in s
    assert "nóvember" in s
    assert "Nóvember" not in s
    assert "Fríslendingar" in s
    assert g[2].error_code == "Z002"  # Íslandi
    assert g[4].error_code == "Z002"  # Íslendingar
    assert g[7].error_code == "Z002"  # Danmörku
    # assert g[9].error_code == "Z001"  # danskir
    assert g[10].error_code == "Z002"  # Danir
    assert g[12].error_code == "Z003"  # nóvember
    assert g[15].error_code == "Z002"  # Fríslendingar

    s, g = check("Í norður-belfast og norður-Belfast er rigning en ekki í suður-afríku hjá suður-afríkumönnum.")
    # assert "Norður-Belfast" in s
    assert "Suður-Afríku" in s
    assert "Suður-Afríkumönnum" in s
    # assert g[2].error_code == "Z002"  # Norður-Belfast
    # assert g[4].error_code == "Z002"  # Norður-Belfast
    assert g[10].error_code == "Z002"  # Suður-Afríku
    assert g[12].error_code == "Z002"  # Suður-Afríkumönnum

    s, g = check("Þau gengu frá suður-kóreu og þaðan á norður-hliðina og norður- og suðurhlutann.")
    assert "Suður-Kóreu" in s
    assert "norðurhliðina" in s
    assert "norður-" in s
    assert g[4].error_code == "Z002"  # Suður-Kóreu

    s, g = check("Í norður-kóreu er menningin önnur en í suður-kóreu og allt önnur á nýja-sjálandi.")
    assert "Norður-Kóreu" in s
    assert "Suður-Kóreu" in s
    assert "Nýja-Sjálandi" in s
    assert g[2].error_code == "Z002"  # Norður-Kóreu
    assert g[8].error_code == "Z002"  # Suður-Kóreu
    assert g[13].error_code == "Z002"  # Nýja-Sjálandi

    s, g = check("Í karíbahafi eru Karabísk mál töluð.")
    assert "Karíbahafi" in s
    assert "karabísk" in s
    assert g[2].error_code == "Z002"  # Karíbahafi
    assert g[4].error_code == "Z001"  # karabísk

    s, g = check("Á internetinu finna Súnnítar ýmsar Upplýsingar.")
    assert "súnnítar" in s
    # assert "upplýsingar" in s
    assert g[4].error_code == "Z001"  # súnnítar

    s, g = check(
        "Ég er með Alzheimers-sjúkdóm en Félags- og Barnamálaráðherra ekki og heldur ekki Ferðamála-, iðnaðar- og nýsköpunarráðherra."
    )
    assert "alzheimers-sjúkdóm" in s
    assert "félags- og barnamálaráðherra" in s
    assert "ferðamála-, iðnaðar- og nýsköpunarráðherra" in s
    assert g[4].error_code == "Z001"  # alzheimers-sjúkdóm
    assert g[6].error_code == "Z001"  # félags- og barnamálaráðherra
    assert g[11].error_code == "Z001"  # ferðamála-, iðnaðar- og nýsköpunarráðherra

    s, g = check(
        "Þau gengu laugaveg í sumar og fóru á þingvelli, heimsóttu austur-evrópu, vestur-evrópu, Austurevrópskt fólk, mið-austurlönd og litla-hraun."
    )
    assert "Laugaveg" in s
    assert "Þingvelli" in s
    assert "Austur-Evrópu" in s
    assert "Vestur-Evrópu" in s
    assert "austurevrópskt" in s
    assert "Mið-Austurlönd" in s
    assert "Litla-Hraun" in s
    assert g[3].error_code == "Z002"  # Laugaveg
    assert g[9].error_code == "Z002"  # Þingvelli
    assert g[12].error_code == "Z002"  # Austur-Evrópu
    assert g[14].error_code == "Z002"  # Vestur-Evrópu
    assert g[16].error_code == "Z001"  # austurevrópskt
    assert g[19].error_code == "Z002"  # Mið-Austurlönd
    assert g[21].error_code == "Z002"  # Litla-Hraun

    s, g = check("Þjóðin tók þátt í vetrarólympíuleikunum og sumarólympíuleikunum en líbanar ekki.")
    assert "Vetrarólympíuleikunum" in s
    assert "Sumarólympíuleikunum" in s
    assert "Líbanar" in s
    assert g[5].error_code == "Z002"  # Vetrarólympíuleikunum
    assert g[7].error_code == "Z002"  # Sumarólympíuleikunum
    assert g[9].error_code == "Z002"  # Líbanar

    s, g = check(
        "Nýr Loftslagsráðherra, Innviðaráðherra og Umhverfisráðherra er Afróasískur, "
        "talar Dravídamál, fylgir Lútherstrú og er miðflokksmaður."
    )
    assert "loftslagsráðherra" in s
    assert "innviðaráðherra" in s
    assert "umhverfisráðherra" in s
    assert "afróasískur" in s
    assert "dravídamál" in s
    assert "lútherstrú" in s
    assert "Miðflokksmaður" in s
    assert g[2].error_code == "Z001"  # loftslagsráðherra
    assert g[4].error_code == "Z001"  # innviðaráðherra
    assert g[6].error_code == "Z001"  # umhverfisráðherra
    assert g[8].error_code == "Z001"  # afróasískur
    assert g[11].error_code == "Z001"  # dravídamál
    assert g[14].error_code == "Z001"  # lútherstrú
    assert g[17].error_code == "Z002"  # Miðflokksmaður

    s, g = check(
        "Hann er Suðurkákasískur, tínir Unnarfald, býr í neðra-breiðholti og elskar Múmínálfa og óskarsverðlaunin."
    )
    assert "suðurkákasískur" in s
    assert "unnarfald" in s
    assert "Neðra-Breiðholti" in s
    assert "múmínálfa" in s
    assert "Óskarsverðlaunin" in s
    assert g[3].error_code == "Z001"  # suðurkákasískur
    assert g[6].error_code == "Z001"  # unnarfald
    assert g[10].error_code == "Z002"  # Neðra-Breiðholti
    assert g[13].error_code == "Z001"  # múmínálfa
    assert g[15].error_code == "Z002"  # Óskarsverðlaunin

    s, g = check("Í Seinni Heimsstyrjöldinni gerðist meira en í Kalda Stríðinu.")
    assert "heimsstyrjöldinni" in s
    assert "stríðinu" in s
    assert g[3].error_code == "Z001"  # heimsstyrjöldinni
    assert g[9].error_code == "Z001"  # stríðinu

    s, g = check(
        "Ég tala Víetnömsku, Indónesísku, er Afrísk-amerísk, karíbi, Karíbskur, austur-evrópubúi og vestur-evrópubúi"
    )
    assert "víetnömsku" in s
    assert "indónesísku" in s
    assert "afrísk-amerísk" in s
    assert "Karíbi" in s
    assert "karíbskur" in s
    assert "Austur-Evrópubúi" in s
    assert "Vestur-Evrópubúi" in s
    assert g[3].error_code == "Z001"  # heimsstyrjöldinni
    assert g[5].error_code == "Z001"  # indónesísku
    assert g[8].error_code == "Z001"  # afrísk-amerísk
    assert g[10].error_code == "Z002"  # Karíbi
    assert g[12].error_code == "Z001"  # karíbskur
    assert g[14].error_code == "Z002"  # Austur-Evrópubúi
    assert g[16].error_code == "Z002"  # Vestur-Evrópubúi


def test_acronyms(verbose=False):
    s, g = check("Hún skrifar fyrir Dv og Rúv.")
    assert "DV" in s
    assert "RÚV" in s
    assert g[4].error_code == "Z006"  # DV
    assert g[6].error_code == "Z006"  # RÚV

    s, g = check("Guðrún lék hlutverk Ms. Abercrombie í þáttunum")
    assert "Ms." in s
    assert g[4].error_code != "Z006"

    s, g = check("Sigurður lék hlutverk Mr. Smith í leikritinu")
    assert "Mr." in s
    assert g[4].error_code != "Z006"

    s, g = check("Hr. Hnetusmjör hélt tónleika í Kópavogi í kvöld")
    assert "Hr." in s
    assert g[1].error_code != "Z006"

    s, g = check("Hann er Suðurkóreskur og er suður-kóreumaður frá suður-kóreu.")
    assert "suðurkóreskur" in s
    assert "Suður-Kóreumaður" in s
    assert "Suður-Kóreu" in s

    s, g = check("Hann er Norðurkóreskur og er norður-kóreumaður frá norður-kóreu.")
    assert "norðurkóreskur" in s
    assert "Norður-Kóreumaður" in s
    assert "Norður-Kóreu" in s

    s, g = check("Hann er Nýsjálenskur og er nýsjálendingur frá nýja-sjálandi.")
    assert "nýsjálenskur" in s
    assert "Nýsjálendingur" in s
    assert "Nýja-Sjálandi" in s

    s, g = check("Hann er Suðurafrískur og er suður-afríkumaður frá suður-afríku.")
    assert "suðurafrískur" in s
    assert "Suður-Afríkumaður" in s
    assert "Suður-Afríku" in s

    s, g = check("Þau heimsóttu norðurland og hittu norðlendinga í Meistaradeild.")
    assert "Norðurland" in s
    assert "Norðlendinga" in s
    # assert "meistaradeild" in s

    s, g = check("Haldið er upp á Páskadag, Verslunarmannahelgina, Jólin og Bóndadag.")
    assert "páskadag" in s
    assert "verslunarmannahelgina" in s
    assert "jólin" in s
    assert "bóndadag" in s
    assert g[5].error_code == "Z001"  # páskadag
    assert g[7].error_code == "Z001"  # verslunarmannahelgina
    assert g[9].error_code == "Z001"  # jólin
    assert g[11].error_code == "Z001"  # bóndadag

    s, g = check(
        "Talað var við Dómsmálaráðherra, Ríkissaksóknara, Biskupinn og Doktorinn " "á Mánudögum og Þriðjudögum."
    )
    assert "dómsmálaráðherra" in s
    # assert "ríkissaksóknara" in s
    # assert "biskupinn" in s
    assert "doktorinn" in s
    assert "mánudögum" in s
    assert "þriðjudögum" in s
    assert g[4].error_code == "Z001"  # dómsmálaráðherra
    # assert g[6].error_code == "Z001"    #ríkissaksóknara
    # assert g[8].error_code == "Z001"  # biskupinn
    assert g[10].error_code == "Z001"  # doktorinn
    assert g[12].error_code == "Z001"  # mánudögum
    assert g[14].error_code == "Z001"  # þriðjudögum

    s, g = check(
        "Þau læra Íslensku og Landafræði með Allsherjarþinginu og Öryggisráðinu en líka um Indóevrópsk mál og Óðinshana."
    )
    assert "íslensku" in s
    assert "landafræði" in s
    assert "allsherjarþinginu" in s
    assert "öryggisráðinu" in s
    assert "indóevrópsk" in s
    assert g[3].error_code == "Z001"  # íslensku
    assert g[5].error_code == "Z001"  # landafræði
    assert g[7].error_code == "Z001"  # allsherjarþinginu
    assert g[9].error_code == "Z001"  # öryggisráðinu
    assert g[13].error_code == "Z001"  # indóevrópsk
    assert g[16].error_code == "Z001"  # óðinshana

    s, g = check("Í Vín má kaupa Vínartertu og Rínarvín en Póstmódernismi og Maríutásur eru vinsælar.")
    assert "Vín" in s
    assert "vínartertu" in s
    assert "rínarvín" in s
    assert "póstmódernismi" in s
    assert "maríutásur" in s
    assert g[5].error_code == "Z001"  # vínartertu
    assert g[7].error_code == "Z001"  # rínarvín
    assert g[9].error_code == "Z001"  # póstmódernismi
    assert g[11].error_code == "Z001"  # maríutásur


def test_inflectional_errors(verbose=False):
    # beygingarvillur
    # sama og test_error_forms í test_tokenizer.py
    s, g = check("Tréið gekk til rekstar rúmmsins.")
    assert "Tréð" in s
    assert "rekstrar" in s
    assert "rúmsins" in s
    assert g[1].error_code == "S002"  # tréð
    assert g[4].error_code == "S002" or g[4].error_code == "ASLSTAFVANTAR"  # rekstrar
    assert g[5].error_code == "S002"  # rúmsins

    s, g = check("Þér finndist víðfermt í árverkni.")
    assert "fyndist" in s
    assert "víðfeðmt" in s  # TODO greinir sem so. víð-ferma!
    assert "árvekni" in s
    assert g[2].error_code in frozenset(["S001", "I4Y"])  # fyndist
    assert g[3].error_code == "S004"  # víðfeðmt
    assert g[5].error_code in frozenset(["S001", "EKKIORD"])  # árvekni

    s, g = check("Ein kúin kom aldrei til baka vegna eldingunnar.")
    assert "kýrin" in s
    assert "eldingarinnar" in s
    assert g[2].error_code == "BEYGVILLA"  # kýrin
    assert g[7].error_code == "S002"  # eldingarinnar

    s, g = check("Lítum til áttunda áratugsins til upplýsingu.")
    assert "áratugarins" in s
    assert "upplýsingar" in s
    assert g[4].error_code == "S001"  # áratugarins
    # assert g[6].error_code == "P_NT_FsMeðFallstjórn"  # TODO Picked up in sentence-level annotation, not available in the tokens

    s, g = check("Nánar tiltekið árins 1978, fjóru og hálfu ári fyrir byltinguna.")
    assert "ársins" in s
    assert "fjórum" in s
    assert g[2].error_code == "S001"  # ársins
    assert g[5].error_code in frozenset(["S001", "ASLSTAFVANTAR"])  # fjórum

    s, g = check("Frumkvöðullinn aldist upp í litlu sjávarþorpi án föðurs og ýmsra þæginda.")
    assert "ólst upp" in s
    assert "föður" in s
    assert "ýmissa" in s
    assert g[2].error_code in frozenset(["S002", "S001"])  # ólst
    assert g[8].error_code == "BEYGVILLA"  # föður
    assert g[10].error_code == "S002"  # ýmissa

    s, g = check(
        "Friðsælari leið hefði verið að hundruðir leituðu í geiminum að kílómeter " "af féinu vegna ástandins."
    )
    assert "Friðsælli" in s
    assert "hundruð" in s
    assert "geimnum" in s
    # assert "kílómetra" in s # TODO Parsing chooses 'kílómetri'
    # assert "fénu" in s # TODO cut out of sentence for now
    assert "ástandsins" in s
    assert g[1].error_code == "S002"  # friðsælli
    assert g[6].error_code in frozenset(["S001", "BEYGVILLA"])  # hundruð
    assert g[9].error_code in frozenset(["S001", "I40-ÞGF"])  # geimnum
    assert g[11].error_code == "S001"  # kílómetra
    assert g[13].error_code == "S002"  # fénu
    assert g[15].error_code == "S002"  # ástandsins

    s, g = check("Loks gekk hann til Selfosss tuttugusta dag samningins.")
    assert "Selfoss" in s
    assert "tuttugasta" in s
    assert "samningsins" in s
    assert g[5].error_code == "S002"  # Selfoss
    assert g[6].error_code in frozenset(["S001", "BEYGVILLA"])  # tuttugasta
    assert g[8].error_code in frozenset(["S001", "S-EFGR"])  # samningsins


def test_wrong_first_parts(verbose=False):
    # C004: Rangur fyrri hluti í samsetningu    (heyrna-laus, náms-skrá)

    s, g = check("Kvenngormar eru feyknaskemmtilegir en ekki fyrnauppteknir.")
    assert "Kvengormar" in s
    assert "Kvenngormar" not in s
    # assert "feiknaskemmtilegir" in s      # TODO virkar ekki eins og er
    # assert "feyknaskemmtilegir" not in s
    assert "firnauppteknir" in s
    assert "fyrnauppteknir" not in s

    # assert g[1].error_code == "C004"    # Fæ C002; eftir að útfæra villukóða
    # assert g[3].error_code == "C004"    # Virkar ekki
    # assert g[6].error_code == "C004"    # TODO fæ C002

    s, g = check("Ég fékk heyrnatól hjá eyrnarlækninum.")
    assert "heyrnartól" in s
    assert "heyrnatól" not in s
    # assert "eyrnalækninum" in s       # TODO Ætti að virka þegar geri ný orðanet
    # assert "eyrnarlækninum" not in s
    assert g[3].error_code == "C006"
    # assert g[5].error_code == "C006"  # TODO virkar ekki

    s, g = check("Lundúnarloftið er næringaríkt í ár.")
    # assert "Lundúnaloftið" in s
    # assert "Lundúnarloftið" not in s
    assert "næringarríkt" in s
    assert "næringaríkt" not in s
    # assert g[1].error_code == "C006"
    assert g[3].error_code == "C006"

    s, g = check("Öldungardeildarþingmaðurinn keyrði díselbíl á hringveginum.")
    # assert "Öldungadeildarþingmaðurinn" in s      # TODO Ætti að virka þegar ný orðanet
    # assert "Öldungardeildarþingmaðurinn" not in s
    # assert "dísilbíl" in s                        # TODO Ætti að virka þegar ný orðanet
    # assert "díselbíl" not in s
    # assert g[1].error_code == "C006"
    # assert g[3].error_code == "C006"


def test_single_first_parts(verbose=False):
    # C003: Stakir fyrri hlutar í setningu sem alveg viss um      (all kaldur, )
    # C005: Mögulega stakir fyrri hlutar en ekki viss, uppástunga um sameiningu
    s, g = check("Hann var all kaldur þegar hann fannst enda var hann hálf ber.")
    # assert "allkaldur" in s           # Sameina ekki, því 'kaldur' gæti verið no.
    # assert "all kaldur" not in s
    assert "hálfber" in s
    assert "hálf ber" not in s
    assert g[3].error_code in frozenset(["C005/w", "S001"])  # all
    assert g[11].error_code == "C003"  # hálfber

    s, g = check("Hún setti honum afar kosti í for vinnunni.")
    assert "afarkosti" in s
    assert "afar kosti" not in s
    assert "forvinnunni" in s
    assert "for vinnunni" not in s
    assert g[4].error_code == "C003"
    assert g[6].error_code == "C003"

    s, g = check("Hér er afbragðs matur fyrir allsherjar gesti í langtíma gistingu.")
    assert "afbragðsmatur" in s
    assert "allsherjargesti" in s
    assert "langtímagistingu" in s
    assert g[3].error_code == "C003"
    assert g[5].error_code == "C003"
    assert g[7].error_code == "C003"


def test_single_last_parts(verbose=False):
    # M003: Stakir seinni hlutar í setningu     (græn keri, arf beri, barn dómur)

    s, g = check("Hann gekk í barn dóm þegar hann komst að því að hún var líka í hópi græn kera.")
    # assert "barndóm" in s                 # TODO Eftir að útfæra
    # assert "barn dóm" not in s
    # assert "grænkeri" in s                # TODO Eftir að útfæra
    # assert "græn keri" not in s
    # assert g[4].error_code == "C003"      # TODO Eftir að útfæra villukóða
    # assert g[16].error_code == "C003"     # TODO Eftir að útfæra villukóða


def test_wrong_parts(verbose=False):
    # M004: Rangt orð finnst í samsetningu      (trukkalessa, kúardella)
    # Getur verið tabúorð, röng beygingarmynd, ...
    s, g = check("Loftlagsmál eru vandamál skráningastarfsmanna.")
    assert "Loftslagsmál" in s
    assert "Loftlagsmál" not in s
    assert "skráningarstarfsmanna" in s
    assert "skráningastarfsmanna" not in s
    # assert g[1].error_code == "M004"      # TODO Eftir að útfæra villukóða, fæ C002
    # assert g[4].error_code == "M004"      # TODO Eftir að útfæra villukóða, fæ C002

    s, g = check("Trukkalessur þola ekki kúardellu.")
    # assert "kúadellu" in s            # TODO Virkar ekki eins og er.
    # assert "kúardellu" not in s
    # assert g[1].error_code == "T001"    # TODO Eftir að útfæra. Tabúorð ætti að merkja sem slík.
    # assert g[4].error_code == "M004"    # TODO Eftir að útfæra, fæ U001. En beygingarvillur?


def test_non_single_first_parts(verbose=False):
    # C002: Fyrri hluti á að vera stakur        (fjölnotapappír, ótalmargir)
    s, g = check("Það er alhliðavandamál hvað ótalmargir fjölnotahestar eru afarleiðinlegir.")
    assert "alhliða vandamál" in s
    assert "alhliðavandamál" not in s
    # assert "ótal margir" in s         # TODO virkar ekki því "ótalmargur" er í BÍN!
    # assert "ótalmargir" not in s      # TODO Ætla að merkja slíkar færslur sem villur í CID/CD_error_forms
    assert "fjölnota hestar" in s
    assert "fjölnotahestar" not in s
    # assert "afar leiðinlegir" in s    # TODO virkar ekki af því að "afarleiðinlegur" er í BÍN!
    # assert "afarleiðinlegir" not in s # TODO Ætla að merkja slíkar færslur sem villur í CID/CD_error_forms
    assert g[3].error_code == "C002"  # TODO Eftir að útfæra, fæ C002
    # assert g[5].error_code == "C002"  # TODO Eftir að útfæra
    # assert g[6].error_code == "C002"  # TODO Eftir að útfæra, fæ C002
    # assert g[8].error_code == "C002"  # TODO Virkar ekki

    s, g = check("Það er betra að vera ofgóður en ofursvalur.")
    # assert "of góður" in s        # TODO Virkar ekki eins og er
    # assert "ofgóður" not in s
    # assert "ofur svalur" in s       # TODO Reglurnar segja til um að þetta sé réttara en ég er bara ekki sammála!
    # assert "ofursvalur" not in s
    # assert g[6].error_code == "C002"  # TODO
    # assert g[8].error_code == "C002"  # TODO

    s, g = check("Það er allrabest að eiga ótalhesta í margnotapokanum.")
    assert "allra best" in s
    assert "allrabest" not in s
    assert "ótal hesta" in s
    assert "ótalhesta" not in s
    # assert "margnota pokanum" in s  # TODO: Þetta er í BÍN en merkt sem rangur rithtáttur. Hugsanleg eitthvað sem við getum gert?
    # assert "margnotapokanum" not in s
    assert g[3].error_code == "C002"
    # assert g[6].error_code == "C002"  # TODO Ætti að virka...
    # assert g[8].error_code == "C002"

    s, g = check("Það er lágmarkskurteisi að tebollinn sé velsætur.")
    assert "lágmarkskurteisi" in s
    assert "lágmarks kurteisi" not in s
    # assert "vel sætur" in s           # TODO virkar ekki
    # assert "velsætur" not in s            # TODO virkar ekki
    assert not g[3].error_code
    # assert g[7].error_code == "C002"


def test_inquiry_verb_forms(verbose=False):
    # athuga hvort eintöluform séu til staðar?
    # athuga hvort fleirtala sé leiðrétt
    s, g = check("Þegar þið hafið hrært deigið setjiði það í ofninn.")
    # assert "setjið " in s      # TODO eftir að útfæra
    # assert "setjið þið" in s   # TODO eftir að útfæra
    # assert g[6].error_code == "Q001"   # TODO eftir að útfæra villukóða

    s, g = check("Eftir að kakan kemur úr ofninum náiði í kremið.")
    # assert "náið þið" in s    # TODO eftir að útfæra, spelling.py virðist taka á þessu
    # assert "náiði" not in s     # TODO eftir að útfæra
    # assert g[7].error_code == "Q001"    # TODO eftir að útfæra villukóða


def test_taboo_words(verbose=False):
    # Simple test
    s, g = check("Júðarnir og hommatittirnir hoppuðu ásamt halanegrunum.")
    assert g[1].error_code == "T001/w"
    assert g[3].error_code == "T001/w"
    assert g[6].error_code == "T001/w"

    s, g = check("Jón ætlaði að afhomma Pál en Múhameðstrúarmennirnir komu í veg fyrir það.")
    assert g[4].error_code == "T001/w"
    assert g[7].error_code == "T001/w"

    # Should not be allowed in compounds
    s, g = check("Merartussan henti mér af kuntubaki.")
    assert g[1].error_code == "T001" or g[1].error_code == "Y001/w"
    # assert g[5].error_code == "T001" or g[5].error_code == "Y001/w" # TODO Finnst ekki


def test_wrong_whitespace(verbose=False):
    s, g = check("Þetta var gert ti lað vekja hrútinn ein sog til stóð.")
    # assert "til að" in s      # TODO eftir að bæta við
    # assert "ti lað" not in s  # TODO eftir að bæta við
    # assert "eins og" in s
    # assert "ein sog" not in s
    # assert g[4].error_code == "S005"
    # assert g[8].error_code == "S005"


def test_correct_words(verbose=False):
    # Athuga hvort hér greinist nokkuð villa
    s, g = check("Ég fann nokkurs konar skógardverg ofan í skúffunni en David " "Schwimmer vissi allt um mannætuapana.")
    assert s == "Ég fann nokkurs konar skógardverg ofan í skúffunni en David " "Schwimmer vissi allt um mannætuapana."
    assert not any(w.error_code for w in g)

    s, g = check(
        "Ökumaður bílaleigubíls komst í hann krappan á Grandanum í Reykjavík skömmu " "fyrir klukkan 11 í dag."
    )
    assert s == "Ökumaður bílaleigubíls komst í hann krappan á Grandanum í " "Reykjavík skömmu fyrir klukkan 11 í dag."
    assert not any(w.error_code for w in g)

    s, g = check(
        "Þá telur hann kjarasamninga stuðla að stöðugleika sem einnig undirbyggi " "frekari stýrivaxtalækkanir."
    )
    assert s == "Þá telur hann kjarasamninga stuðla að stöðugleika sem einnig " "undirbyggi frekari stýrivaxtalækkanir."
    assert not any(w.error_code for w in g)


# Tests for checker.py


def test_NP_agreement(verbose=False):
    # Beygingarsamræmi
    # fjöldi X gerðu... P_NT_FjöldiHluti
    # einn af X gerðu

    # Sambeyging / rétt orðmynd notuð
    s = "Ég fór frá Pétur Páli um miðnætti."
    # TODO Fæ ekki villu, 'Pétur Páli' er sameinað í nafn áður en
    # fallið er tékkað virðist vera.
    # check_sentence(api, s, [(3, 5, "P_NT_X")])
    s = "Hann hélt utan um dóttir sína."
    check_sentence(api, s, [(3, 4, "P_NT_FsMeðFallstjórn")])
    s = "Barnið var með kaldar fingur en heitar fætur."
    # TODO villurnar greinast ekki, vantar líklega reglur.
    # check_sentence(api, s, [(4, 6, "P_NT_KynInnanNafnliðar"), (6, 8, "P_NT_Fall")])
    s = "Miklar umræður eiga sér stað innan verkalýðsfélagsins Eflingu."
    # TODO  FsMeFallstjórn greinir villu, en nær ekki yfir Eflingu,
    # eitthvað skrýtið á ferðinni!
    # Vil fá reglu sem heitir FallInnanNafnliðar og á að ná yfir 5, 8.
    # check_sentence(api, s, [(5, 7, "P_NT_FsMeðFallstjórn")])
    s = "Fyrirtækið er rekið með fimm prósent halla en verðið er sjö prósent lægra."
    # TODO hvorug villan greinist. Vil reglu sem heitir Prósent...
    # eða eitthvað í þá áttina.
    # Ath. hvort það sé nokkuð regla sem heitir það núna.
    # check_sentence(api, s, [(5, 7, "P_NT_Prósent"), (11, 13, "P_NT_Prósent")])
    s = "Stúlkan kom ásamt fleirum konum í bæinn."
    # TODO villan greinist ekki, eftir að höndla
    # check_sentence(api, s, [(3, 5, "P_NT_Fleirum")])
    s = "Þetta er einhvert mesta óheillaráð sem ég hef heyrt."
    # TODO villan greinist sem S001, viljum við höndla þetta sem beygingarsamræmisvillu
    # frekar? Þetta er ósamhengisháð.
    # check_sentence(api, s, [(2, 2, "P_NT_Einhver")])
    s = "Hún heyrði einhvað frá háaloftinu."
    # TODO villan greinist sem S001, viljum við höndla þetta frekar sem
    # beygingarsamræmisvillu? Þetta er ósamhengisháð.
    # check_sentence(api, s, [(2, 2, "P_NT_Einhver")])


def test_preposition_place_name_is_not_person(verbose=False):
    # 'Lundi' is a first name in the nominative (in BÍN since islenska-data
    # 5.0.1), which the tokenizer makes a person name of, but here it is the
    # dative of the place name 'Lundur': the suggestion was 'Lunda'
    check_sentence(api, "Hún býr í Lundi.", [])
    check_sentence(api, "Hann kom frá Lundi í gær.", [])
    check_sentence(api, "Guðrún frá Lundi skrifaði Dalalíf.", [])
    # The same goes for 'Ögri' (the farm Ögur) and 'Eyja' (Vestmannaeyjar),
    # where the suggestions were 'Ögra' and 'Eyju'
    check_sentence(api, "Þau Ari bjuggu alla tíð í Ögri.", [])
    check_sentence(api, "Hundrað manns komu með Herjólfi til Eyja undir morgun.", [])
    # A person name that has no reading in the case of the preposition
    # is still an error...
    check_sentence(api, "Hann talaði við Sigurður.", [(3, 3, "P_NT_FsMeðFallstjórn")])
    # ...and so is one whose only such reading is not a place name
    # ('Pál' is an alternative dative of the company name 'Páll' in BÍN)
    check_sentence(api, "Magnús tók við af Pál.", [(4, 4, "P_NT_FsMeðFallstjórn")])


def test_number_agreement(verbose=False):
    # Tala
    s = "Fleiri en einn slasaðist í árekstrinum."
    check_sentence(api, s, [(3, 3, "P_NT_ÍTölu")])
    s = "Hann er einn þeirra sem slasaðist í árekstrinum."
    # check_sentence(api, s, [(5, 6, "P_NT_Þeirra")])        # TODO engin villa finnst.
    s = "Minnihluti starfsmanna samþykktu samninginn."
    check_sentence(api, s, [(2, 2, "P_NT_FjöldiHluti")])
    # TODO villan greinist, en ætti að vera staðsett á sögninni
    # til að hægt sé að leiðrétta hana... Hvernig er þetta leiðrétt? Er bara ábending?
    s = "Helmingur landsmanna horfðu á barnaefnið."
    check_sentence(api, s, [(2, 2, "P_NT_FjöldiHluti")])
    # TODO villan greinist en ætti að vera staðsett á sögninni svo hægt sé
    # að leiðrétta hana. Skoða hvernig/hvort villan er leiðrétt.
    s = "Hér eru tuttugu og ein appelsínur."
    # check_sentence(api, s, [()])


def test_gender_agreement(verbose=False):
    # Kyn
    # s = "Foreldrar hans voru skildir."
    # TODO þetta mætir afgangi en væri gott að koma inn.
    # check_sentence(api, s, [(4, 5, "P_NT_Foreldrar")])
    # s = "Stúlkan varð ekki var við hávaðann."
    # TODO fæ enga villu, eftir að útfæra.
    # check_sentence(api, s, [(3, 4, "P_NT_SagnfyllingKyn")])
    pass


def test_verb_agreement(verbose=False):
    # Sagnir
    s = "Konunni vantar að kaupa rúðusköfu."
    check_sentence(api, s, [(0, 0, "P_WRONG_CASE_þgf_þf")])
    s = "Mér kvíðir fyrir að byrja í skólanum."
    check_sentence(api, s, [(0, 0, "P_WRONG_CASE_þgf_nf")])
    s = "Ég dreymi um skjaldbökur sem synda um hafið."
    check_sentence(api, s, [(0, 0, "P_WRONG_CASE_nf_þf")])
    s = "Feimni drengurinn hélt sig til hlés þar til þolinmæðin þraut."
    # TODO: Engin villa greinist; er þetta í Verbs.conf?
    # check_sentence(api, s, [(3, 3, "P_WRONG_CASE_þf_þgf"), (8, 8, "P_WRONG_CASE_nf_þf")])
    s = "Kúrekinn hafði upp á kúnum á sléttunni."
    # TODO greinist ekki, þetta á algerlega eftir að útfæra betur þegar þetta er
    # komið inn í Verbs.conf. Þetta er líklega ekki réttur villukóði.
    # check_sentence(api, s, [(2, 2, "P_WRONG_PARTICLE_uppi")])
    s = "Maðurinn dáðist af málverkinu."
    check_sentence(api, s, [(2, 2, "P_WRONG_PREP_AF")])
    s = "Barnið á hættu á að detta í brunninn."
    # TODO erfitt að eiga við, líklega ekki réttur villukóði, bæta við Verbs.conf.
    # check_sentence(api, s, [(1, 1, "P_WRONG_FORM")])
    s = "Hetjan á heiður að björguninni."
    check_sentence(api, s, [(3, 3, "P_WRONG_PREP_AÐ")])
    s = "Ferðafólkið fór erlendis að leita lamba."
    # TODO villan greinist ekki. Komið í Verbs.conf? Líklega ekki réttur villukóði.
    # check_sentence(api, s, [(2, 3, "P_WRONG_PARTICLE_til_útlanda")])
    s = "Túlkurinn gaf í skin að mælandi hefði misskilið túlkinn."
    # TODO villan greinist ekki. Komið í Verbs.conf? Líklega ekki réttur villukóði.
    # check_sentence(api, s, [(2, 4, "P_WRONG_PP_í_skyn")])


def test_hvor_annar(verbose=False):
    # The reciprocal in the case of the object, not that of the subject
    s = "Jón og Gunnar hjálpuðu hvorum öðrum með verkefnið."
    check_sentence(api, s, [(4, 5, "P_NT_Gagnkvæmt/w")])
    s = "Anna og Sigga sakna hvorrar annarrar."
    check_sentence(api, s, [(4, 5, "P_NT_Gagnkvæmt/w")])
    s = "Þær gáfu hvorri annarri gjafir."
    check_sentence(api, s, [(2, 3, "P_NT_Gagnkvæmt/w")])
    s = "Menn eru tilbúnir að bakka upp hvern annan."
    check_sentence(api, s, [(6, 7, "P_NT_Gagnkvæmt/w")])
    # A preposition in front of the reciprocal, not between its parts
    s = "Systurnar tvær horfðu á hvora aðra og hlógu."
    check_sentence(api, s, [(3, 5, "P_NT_GagnkvæmtFs/w")])
    s = "Drengirnir héldu fast utan um hvorn annan."
    check_sentence(api, s, [(3, 6, "P_NT_GagnkvæmtFs/w")])
    s = "Hringirnir voru í hvorum öðrum."
    check_sentence(api, s, [(2, 4, "P_NT_GagnkvæmtFs/w")])
    # The standard forms
    s = "Jón og Gunnar hjálpuðu hvor öðrum með verkefnið."
    check_sentence(api, s, [])
    s = "Tvíburarnir töluðu hvor við annan allt kvöldið."
    check_sentence(api, s, [])
    s = "Gestir sýndu hver öðrum virðingu."
    check_sentence(api, s, [])
    # The possessive is left alone
    s = "Þeir lásu bækur hvors annars."
    check_sentence(api, s, [])
    # The subject is not in the nominative, so 'hvor' is not either
    s = "Þeim líkar vel hvorum við annan."
    check_sentence(api, s, [])
    s = "Okkur þykir vænt um hvort annað."
    check_sentence(api, s, [])
    # An object may be the antecedent
    s = "Ég kynnti mennina fyrir hvorum öðrum."
    check_sentence(api, s, [])
    # Questions, and 'annar hvor'
    s = "Við hvern annan ætti hann að tala?"
    check_sentence(api, s, [])
    s = "Annar hvor þeirra kom."
    check_sentence(api, s, [])
    s = "Hann kemur annan hvern dag."
    check_sentence(api, s, [])
    # Not a reciprocal
    s = "Hann talaði við hvern annan mann."
    check_sentence(api, s, [])


def test_correct_sentences_are_parsed(verbose=False):
    # Correct sentences that were not parsed, and got E001 (issue #77):
    # the reciprocal 'hvor öðrum' in its standard form...
    for s in [
        "Jón og Gunnar hjálpuðu hvor öðrum með verkefnið.",
        "Anna og Sigga sakna hvor annarrar.",
        "Vinirnir tveir treysta hvor öðrum.",
        # ...and verbs with the clitic '-tu'
        "Viltu rétta mér höndina?",
        "Viltu sýna mér myndirnar?",
        "Að sjálfsögðu máttu koma með.",
        "Fyrst þú ert búinn að læra máttu fara út.",
    ]:
        check_sentence(api, s, [])


def test_corrections_that_change_the_number_of_words(verbose=False):
    """A corrected phrase has one annotation, and where the correction adds or
    removes a word, the original text is still what the tokens add up to"""
    import json

    from reynir_correct.wrappers import check_errors

    for original, phrase, corrected, annotations in [
        # A word is added
        ("Hann bjó þar um margra árabil.", "margra árabil", "margra ára bil", [(4, 6, "P_wrong_word")]),
        ("Afhverju fór hann ekki heim?", "Afhverju", "Af hverju", [(0, 1, "C002")]),
        # A word is removed
        ("Þau komu öll sömul í gær.", "öll sömul", "öllsömul", [(2, 2, "P_wrong_word")]),
        (
            "Þeir komu hvaðanæva að af landinu.",
            "hvaðanæva að af landinu",
            "hvaðanæva af landinu",
            [(2, 4, "P_redundant_word")],
        ),
        # A word is changed that is not the first word of the phrase
        ("Hún söng af hjartans list.", "af hjartans list", "af hjartans lyst", [(2, 4, "P_iy")]),
    ]:
        check_sentence(api, original, annotations)
        sent = api.correct(original).sentences[0]
        assert sent.original_str() == original
        # The JSON output has character offsets into the original text
        result = json.loads(check_errors(input=[original], format="json", annotations=True, all_errors=True))
        assert result["original"] == original
        assert corrected in result["corrected"]
        assert "".join(t["o"] for t in result["tokens"]) == original
        assert [t["i"] for t in result["tokens"]] == sorted(t["i"] for t in result["tokens"])
        a = result["annotations"][0]
        assert (a["start"], a["end"], a["code"]) == annotations[0]
        first, last = result["tokens"][a["start"]], result["tokens"][a["end"]]
        assert a["start_char"] == first["i"]
        assert a["end_char"] == last["i"] + len(last["o"]) - 1
        # The annotation has the text that it replaces, and the tokens their own text
        assert a["original"] == phrase
        assert a["suggest"] == corrected
        assert original[a["start_char"] : a["end_char"] + 1].strip() == phrase
        assert " ".join(t["x"] for t in result["tokens"][a["start"] : a["end"] + 1]) == corrected


def test_applying_annotations_leaves_the_sentence_as_it_is(verbose=False):
    """corrected_str(apply_annotations=True) wrote the suggestions into the tokens
    of the sentence, and turned the list of annotations around"""
    sent = api.correct("Páli, vini mínum, langaði að horfa á sjónvarpið.").sentences[0]
    tokens = [t.txt for t in sent.tokens]
    assert sent.annotations is not None
    annotations = [(a.start, a.end, a.code) for a in sent.annotations]
    assert annotations == [(0, 4, "P_WRONG_CASE_þgf_þf")]
    assert sent.corrected_str() == "Páli, vini mínum, langaði að horfa á sjónvarpið."
    for _ in range(2):
        assert sent.corrected_str(apply_annotations=True) == "Pál, vin minn, langaði að horfa á sjónvarpið."
        assert [t.txt for t in sent.tokens] == tokens
        assert [(a.start, a.end, a.code) for a in sent.annotations] == annotations
        assert sent.corrected_str() == "Páli, vini mínum, langaði að horfa á sjónvarpið."
    # The order of the annotations is kept where there are more than one
    sent = api.correct("Ég kláraði verkefnið þrátt fyrir að ég var þreittur.").sentences[0]
    assert sent.annotations is not None
    annotations = [(a.start, a.end, a.code) for a in sent.annotations]
    assert len(annotations) == 2
    assert sent.corrected_str(apply_annotations=True) == "Ég kláraði verkefnið þrátt fyrir að ég væri þreyttur."
    assert [(a.start, a.end, a.code) for a in sent.annotations] == annotations


def test_phrasing(verbose=False):
    s = "Ég vill ekki gera mál úr þessu."
    # The phrase is annotated; the word that is changed within it is not annotated as well
    check_sentence(api, s, [(0, 1, "P_wrong_person")])
    s = "Konur vilja í auknu mæli koma að sjúkraflutningum."
    # TODO á kannski að greina þetta öðruvísi? Fastur frasi? Skoða líka lengdina.
    check_sentence(api, s, [(2, 4, "P_wrong_gender")])
    s = "Ég veit ekki hvort að ég komi í kvöld."
    check_sentence(api, s, [(4, 4, "P_NT_Að/w")])
    s = "Meðan veislunni stendur verður frítt áfengi í boði."
    # check_sentence(api, s, [(0, 3, "P_NT_MeðanStendur")])      # TODO engin villa finnst; hér þarf merkingargreiningu!


def test_munu(verbose=False):
    # s = "Ég mun aldrei gleyma þessu."
    # check_sentence(api, s, [(1, 1, "P_NT_Munu")])
    # s = "Hundurinn mun verða vinur minn að eilífu."
    # check_sentence(api, s, [(1, 1, "P_NT_Munu")])
    pass


def test_vera(verbose=False):
    # vera að + so.nh.
    s = "Ég er ekki að skilja þetta."
    # The span includes the pronoun object, which goes in front of the negation ('skil þetta ekki')
    check_sentence(api, s, [(1, 5, "P_VeraAð")])
    s = "Ég er að fara í sund þegar ég fæ símtalið."
    # check_sentence(api, s, [(1, 3, "P_VeraAð")])
    s = "Hún er að skrifa vel."
    # check_sentence(api, s, [(1, 3, "P_VeraAð")]) # Greinist ekki lengur sem villa, undanskil 3.p. pfn. því geta verið ómannleg.
    s = "Kristín er að skrifa vel."
    check_sentence(api, s, [(1, 3, "P_VeraAð")])

    s = "Það gekk mikið á þegar Jack Valentine var ekki að sofa."
    # check_sentence(api, s, [(7, 10, "P_VeraAð")])   # TODO 'Jack Valentine' is an entity, like Ikea. Should it be allowed to fire an error rule?


def test_nhm(verbose=False):
    # s = "Ég ætla fara í búð."
    # check_sentence(api, s, [(2, 3, "P_Að")])        # TODO villan greinist ekki, eftir að útfæra. Ætti að vera í Verbs.conf
    # s = "Hún ætlar að fara lesa um skjaldbökur."
    # check_sentence(api, s, [(3, 4, "P_Að")])        # TODO villan greinist ekki, eftir að útfæra. Ætti að vera í Verbs.conf
    pass


def test_new_passive(verbose=False):
    # s = "Það var gert grein fyrir stöðu mála."
    # check_sentence(api, s, [(2, 2, "P_NT_NýjaÞolmynd")])         # TODO villan greinist ekki, eftir að útfæra villureglu
    # s = "Lagt verður áhersla á að skoða reikningana."
    # check_sentence(api, s, [(0, 0, "P_NT_NýjaÞolmynd")])         # TODO villan greinist ekki, eftir að útfæra villureglu
    # s = "Það verður lagt áherslu á að skoða reikningana."
    # check_sentence(api, s, [(2, 4, "P_NT_NýjaÞolmynd")])         # TODO villan greinist ekki, eftir að útfæra villureglu
    pass


def test_verb_arguments(verbose=False):
    # TODO breyta prófuninni svo falli að mynsturgreininum.
    s, g = check("Vefurinn bíður upp á bestu fréttirnar.")
    g = list(g)
    if verbose:
        dump(g)
    s = normalize(g)
    # assert "Vefurinn býður" in s  # TODO eftir að útfæra
    # assert "Vefurinn bíður" not in s  # TODO eftir að útfæra
    # assert g[2].error_code == "V001"  # TODO eftir að ákveða villukóða

    s = "Kirkjuna bar við himinn þegar við komum þar um morguninn."
    # TODO Verbs.conf ætti að dekka þetta -- útfæra goggunarröð?
    check_sentence(api, s, [(3, 3, "P_NT_FsMeðFallstjórn")])


def test_vegna_case(verbose=False):
    # 'vegna' governs the genitive. With another case after it, the
    # reading of 'vegna' as a form of the adjective 'veginn' (or as an
    # adverb) used to win over the error rule (issue #78).
    check_sentence(api, "Leiknum var frestað vegna rigningu.", [(4, 4, "P_NT_FsMeðFallstjórn")])
    result = api.correct("Leiknum var frestað vegna rigningu.")
    a = result.sentences[0].annotations[0]
    assert a.text == "Á sennilega að vera 'rigningar'"
    assert a.suggest == "rigningar"
    check_sentence(api, "Gatan var breikkuð vegna aukningu á umferð.", [(4, 6, "P_NT_FsMeðFallstjórn")])
    check_sentence(api, "Skólanum var lokað vegna bilun í hitakerfinu.", [(4, 6, "P_NT_FsMeðFallstjórn")])
    check_sentence(api, "Leiknum var frestað vegna mikla rigningu.", [(4, 5, "P_NT_FsMeðFallstjórn")])
    check_sentence(api, "Leiknum var frestað vegna snjó.", [(4, 4, "P_NT_FsMeðFallstjórn")])
    check_sentence(api, "Leiknum var frestað vegna Guðrún.", [(4, 4, "P_NT_FsMeðFallstjórn")])
    # Where the noun agrees with 'vegna' as a form of the adjective 'veginn',
    # the parser finds a reading without an error ('the weighed traffic' as
    # the object of the verb); these are annotated by PatternMatcher.vegna_case()
    for s, start, end, suggest in (
        ("Ég kom of seint vegna umferðina.", 5, 5, "umferðarinnar"),
        ("Vegna umferðina kom ég of seint.", 1, 1, "umferðarinnar"),
        ("Hann missti vinnuna vegna kreppuna.", 4, 4, "kreppunnar"),
        ("Leiknum var frestað vegna veðrið.", 4, 4, "veðursins"),
        ("Við hættum við vegna storminn.", 4, 4, "stormsins"),
        ("Hann komst ekki vegna vinnuna.", 4, 4, "vinnunnar"),
        ("Ég kom of seint vegna mikla umferð.", 5, 6, "mikillar umferðar"),
        ("Hún komst ekki vegna veiku börnin.", 4, 5, "veiku barnanna"),
        # ...or reads 'vegna' as standing after a word that does not show
        # its case ('heima vegna', as 'barnanna vegna')
        ("Hún var heima vegna veikindum.", 4, 4, "veikinda"),
        ("Hann var fjarverandi vegna veikindum.", 4, 4, "veikinda"),
    ):
        check_sentence(api, s, [(start, end, "P_NT_FsMeðFallstjórn")])
        a = api.correct(s).sentences[0].annotations[0]
        assert a.suggest == suggest
        assert a.detail == "Forsetningin 'vegna' stýrir eignarfalli."
    # Correct uses, including the postposed preposition, nouns whose
    # genitive is the same as another case, the verb 'vegna' and names
    for s in (
        "Leiknum var frestað vegna rigningar.",
        "Gatan var breikkuð vegna aukinnar umferðar.",
        "Hún kom ekki vegna þess að hún var veik.",
        "Fluginu var aflýst vegna veðurs.",
        "Fundinum var frestað vegna hans.",
        "Leiknum var frestað vegna mikillar rigningar í gær.",
        "Hann var heima vegna veiki.",
        "Hún grét vegna gleði.",
        "Þess vegna fór hann heim.",
        "Hvers vegna fór hann heim?",
        "Hann spurði hvers vegna Jón kom ekki.",
        "Mín vegna máttu fara.",
        "Einhverra hluta vegna kom hann ekki.",
        "Hann gerði þetta barnanna vegna.",
        "Tré voru beggja vegna vegarins.",
        "Honum vegnar vel í nýja starfinu.",
        "Henni hefur vegnað vel.",
        "Fundinum var frestað vegna Jóns.",
        "Fundinum var frestað vegna Guðrúnar Helgadóttur.",
        "Leiknum var frestað vegna Covid.",
        "Ég kom of seint vegna umferðarinnar.",
        "Hún var heima vegna veikinda.",
        "Hann var fjarverandi vegna veikinda.",
        "Öryggis vegna er börnum bannað að fara inn.",
        "Hann spurði hvers vegna umferðin væri svona mikil.",
        # 'vegna' as a form of the adjective 'veginn'
        "Vextirnir miðast við vegna meðalvexti bankanna.",
        "Vegna meðaltalið var hærra en í fyrra.",
    ):
        check_sentence(api, s, [])


def test_um_case(verbose=False):
    # 'um' governs the accusative. With the nominative after it, the reading
    # of 'um' as an adverb ('approximately') used to win over the error rule
    # (issue #81); these are annotated by PatternMatcher.um_case()
    for s, start, end, suggest in (
        ("Bókin er um hestur.", 3, 3, "hest"),
        ("Bókin er um hestar.", 3, 3, "hesta"),
        ("Hann talaði um hestur.", 3, 3, "hest"),
        ("Bókin er um Sigurður.", 3, 3, "Sigurð"),
        ("Bókin er um gamall hestur.", 3, 4, "gamlan hest"),
        ("Bókin er um gamli hesturinn.", 3, 4, "gamla hestinn"),
        ("Bókin er um þessi hestur.", 3, 4, "þennan hest"),
        ("Sagan er um lítil stelpa sem týndist.", 3, 4, "litla stelpu"),
        ("Bókin er um hestur og hundur.", 3, 5, "hest og hund"),
        ("Hér er um misskilningur að ræða.", 3, 3, "misskilning"),
        ("Tillagan um aðildarumsóknin hlýtur brautargengi.", 2, 2, "aðildarumsóknina"),
        # The grammar rule finds these, but gives only simple noun phrases
        ("Ég veit um maður sem getur þetta.", 3, 3, "mann"),
        ("Ég las bók um hestur og hundur.", 4, 6, "hest og hund"),
    ):
        check_sentence(api, s, [(start, end, "P_NT_FsMeðFallstjórn")])
        a = api.correct(s).sentences[0].annotations[0]
        assert a.suggest == suggest
        assert a.detail == "Forsetningin 'um' stýrir þolfalli."
    for s in (
        "Bókin er um hest.",
        "Bókin er um Jón Sigurðsson.",
        # The adverb, with a quantity
        "Þetta er um helmingur.",
        "Um þriðjungur landsins er þakinn skógi.",
        "Um hálftími var eftir.",
        "Það er um metri á breidd.",
        "Það er um hálfur milljarður króna.",
        "Það er um vika síðan.",
        "Í þetta fer um bolli af hveiti.",
        "Þetta er um tvöföld landsframleiðsla.",
        "Það er gott og um leið skemmtileg áminning.",
        # An indirect question, and a clause that ends with 'um'
        "Deilt er um hver réttur þeirra er.",
        "Það sem hann talaði um kom á óvart.",
        # A compound that is not in BÍN, and is the same in both cases
        "Spurningar vöknuðu um titilhugarfar Arsenal.",
    ):
        check_sentence(api, s, [])


def test_missing_að_after_um(verbose=False):
    # 'að' is missing after 'um', in front of an infinitive or a clause. Found
    # by the grammar rule VillaUmÁnAð where the sentence has no other parse,
    # and otherwise by PatternMatcher.missing_að_after_um() and um_case()
    for s, ix in (
        ("Kosningalögin kveða á um munurinn megi ekki vera meiri.", 3),
        ("Reglurnar kveða á um munurinn megi ekki vera meiri.", 3),
        ("Hann talaði um strákurinn væri veikur.", 2),
        ("Ákvörðun um leikarnir verði ekki haldnir á næsta ári var tekin.", 1),
        ("Ákvörðun um leikarnir verði ekki haldnir á næsta ári", 1),
        ("Hann kveðst vongóður um hagsmunagæsla muni skila góðum árangri.", 3),
        ("Ákvörðun um veita leyfi.", 1),
        ("Ákvörðun um veita leyfi til að breyta húsinu stendur því óhögguð.", 1),
        ("Þrýstingur um binda enda á stríðið", 1),
        ("Hann er sakaður um hafa stolið bílnum.", 3),
        ("Hann gerðist sekur um hafa stolið bílnum.", 3),
        ("Hann bað hana um fara út í búð.", 3),
        ("Við vorum sammála um fara heim.", 3),
        # A name or a pronoun is the subject after an adjective or a verb...
        ("Hún er viss um Jón komi á morgun.", 3),
        ("Hún er viss um Jón Sigurðsson komi á morgun.", 3),
        ("Hún er viss um hann komi á morgun.", 3),
        ("Hún talaði um Jón kæmi á morgun.", 2),
        ("Við erum sannfærð um Guðrún vinni kosningarnar.", 3),
        # ...and after a noun, if it can only be in the nominative
        ("Fréttir um Sigurður komi á morgun reyndust rangar.", 1),
    ):
        check_sentence(api, s, [(ix, ix, "P_NT_UmÁnAð")])
        a = api.correct(s).sentences[0].annotations[0]
        assert a.suggest == "um að"
    result = api.correct("Ákvörðun um veita leyfi stendur.")
    assert result.sentences[0].corrected_str(apply_annotations=True) == "Ákvörðun um að veita leyfi stendur."
    for s in (
        "Kosningalögin kveða á um að munurinn megi ekki vera meiri.",
        "Ákvörðun um að veita leyfi stendur.",
        "Fréttastofu barst ábending um að lögreglubílar væru í götunni.",
        # 'um' belongs to what comes before it
        "Forsætisráðherrann lét sér fátt um finnast og kallaði þá hugleysingja.",
        "Aðeins þeir bestu sem sækja um komast inn í skólana.",
        "Líkt og Vísir hefur fjallað um hafa átökin haft mikil áhrif.",
        "Maðurinn sem um ræðir heitir Sölvi.",
        "Þar um má kenna ýmsu.",
        # 'um' governs the name
        "Umræðan um Jón kom á óvart.",
        "Hann sagði að umræðan um Jón kæmi á óvart.",
        "Ef þú ert viss um Jón kemur hann með.",
        "Þegar talað er um Jón verður hann reiður.",
        # 'átta' is a numeral, not the verb
        "Um átta tonn af sprengiefni fundust í húsinu.",
        "Bíllinn valt á hliðina um klukkan átta í kvöld.",
        "Liðið fékk víti þegar um stundarfjórðungur var liðinn af leiknum.",
    ):
        check_sentence(api, s, [])
    # Not flagged because of 'sem', but no noun in the wrong case ('veitu') either
    s = "Nefndin sem tók ákvörðun um veita leyfi hefur lokið störfum."
    assert all(a.suggest != "veitu" for a in api.correct(s).sentences[0].annotations)
    # The grammar rule gives this sentence a parse, but the error is turned
    # down, as 'um' governs 'Steraleikana': the sentence counts as not parsed
    # and no corrections are based on the parse
    s = (
        "Umræða um Steraleikana var á sínum stað sú tilraun virðist hafa misheppnast "
        "hrapallega enda ekki vakið neina sérstaka athygli."
    )
    assert [a.code for a in api.correct(s).sentences[0].annotations] == ["E001"]


def test_complex_sentences(verbose=False):
    _ = (
        "Drengurinn dreif sig inn þegar hann heyrði í bjöllunni af því að hann "
        "vildi sjá hvort það væri kominn nýr kennari en sem betur fer var gamli "
        "kennarinn á sínum stað svo að hann settist niður í rólegheitum og tók "
        "upp bækurnar."
    )
    # check_sentence(api, s, [0, 0, "P_COMPLEX"])      # TODO eftir að útfæra
    _ = (
        "Tromman sem var í skápnum sem hafði brotnað í óveðrinu sem var daginn "
        "sem þau keyptu kexið sem var ónýtt þegar þau komu úr búðinni sem þau "
        "keyptu það í hafði skekkst."
    )
    # check_sentence(api, s, [0, 0, "P_COMPLEX"])      # TODO eftir að útfæra


def test_tense_mood(verbose=False):
    s = "Ég kláraði verkefnið þrátt fyrir að ég var syfjaður."
    check_sentence(api, s, [(6, 6, "P_MOOD_ACK")])
    s = "Hann kemur ef hann geti."
    check_sentence(api, s, [(4, 4, "P_MOOD_COND")])
    # Indicative in an 'að' clause after a verb of belief, hope, wish or doubt
    for s, ix, suggest in (
        ("Ég vona að þú kemur í afmælið mitt.", 4, "komir"),
        ("Ég held að hann er heima.", 4, "sé"),
        ("Ég hélt að hann var heima.", 4, "væri"),  # Past tense governing verb
        ("Ég hélt að hann er heima.", 4, "væri"),
        ("Hún hélt að hann kom ekki.", 4, "kæmi"),
        ("Heldur þú að hann er heima?", 4, "sé"),
        ("Ég held ekki að hann er heima.", 5, "sé"),
        ("Ég hafði haldið að hann var heima.", 5, "væri"),
        ("Ég held að maðurinn sem kom í gær er veikur.", 7, "sé"),
        ("Ég held að hann kemst ekki.", 4, "komist"),
        ("Lögreglan telur að maðurinn er látinn.", 4, "sé"),
        ("Ég vil að þú kemur.", 4, "komir"),
        ("Ég vonast til að hann kemur.", 5, "komi"),
        ("Ég efast um að hann veit það.", 5, "viti"),
        ("Búist er við að veðrið verður gott.", 5, "verði"),
        ("Ég bjóst við að hann kemur.", 5, "kæmi"),
        ("Ég held að hann var heima í gær.", 4, None),  # 'hafi verið'
        ("Ég vona að þú hefur það gott.", 4, None),  # 'hafa' or 'hefja'
    ):
        check_sentence(api, s, [(ix, ix, "P_MOOD_THT")])
        a = api.correct(s).sentences[0].annotations[0]
        assert a.suggest == suggest, s
    for s in (
        "Ég held að hann sé heima.",
        "Ég vona að þú komir í afmælið mitt.",
        # Forms that are also subjunctive
        "Ég vona að við komum.",
        "Ég hélt að hann talaði.",
        # A verb in a clause nested in the 'að' clause
        "Ég held að maðurinn sem kom í gær sé veikur.",
        "Ég held að hann viti að hún er heima.",
        # Other senses of 'halda' and verbs that take the indicative
        "Hann heldur því fram að jörðin er flöt.",
        "Hann heldur fram að jörðin er flöt.",
        "Hann hélt að sér höndum.",
        "Haltu að þér höndum.",
        "Ég veit að hann er heima.",
        "Svo vildi til að hann var heima.",
        "Ég tel víst að hann kemur.",
        "Ég efast ekki um að hann kemur.",
        "Ég vona það.",
        # The conjunction 'heldur', parsed as a verb
        "Það þýðir ekki að allt sé verra, heldur að við erum virkari.",
    ):
        check_sentence(api, s, [])
    # s = "Hún kemur ef það sé gott veður."
    # check_sentence(api, s, [(2, 7, "P_NT_TíðHáttur")])     # TODO villan finnst ekki, eftir að útfæra
    # s = "Hún segir að veðrið var gott í dag."
    # check_sentence(api, s, [(1, 8, "P_NT_TíðHáttur")])     # TODO villan finnst ekki, eftir að útfæra
    # s = "Hann sagði að veðrið er gott í dag."
    # check_sentence(api, s, [(1, 8, "P_NT_TíðHáttur")])     # TODO villan finnst ekki, eftir að útfæra
    pass


def test_noun_style(verbose=False):
    # Ekki í forgangi
    # nafnorðastíll
    # s = "Stofnunin framkvæmdi könnun á aðstæðum á vinnustað."
    # check_sentence(api, s, [(1, 3, "P_Nafnorðastíll")])        # TODO greinist ekki, eftir að útfæra -- þetta gæti virkað vel í Verbs.conf!
    pass


def test_missing_word(verbose=False):
    # Ekki í forgangi
    # s = "Það er mjög mikilvægt þið lesið þennan póst."
    # check_sentence(api, s, [(4, 4, "P_NT_Að")])    # TODO engin villa finnst, eftir að útfæra
    # s = "Það mjög mikilvægt að þið lesið þennan póst."
    # check_sentence(api, s, [(1, 1, "P_NT_SögnVantar")])     # TODO engin villa finnst, eftir að útfæra
    pass


def test_foreign_sentences(verbose=False):
    s = (
        "Brooks Koepka lék hringinn á þremur undir pari og er því "
        "líkt og Thomas og Schauffele á tíu höggum undir pari."
    )
    # check_sentence(api, s, [(14, 14, "U001/w")])        # Changed so capitalized unknown words are not marked as errors
    s = (
        "If you asked people to try to picture hunting for truffles, the "
        "expensive subterranean fungi, many would no doubt imagine men "
        "with dogs going through woodlands in France or Italy."
    )
    check_sentence(api, s, [(0, 31, "E004")], is_foreign=True)
    s = "Rock and roll er rollicking great fun."
    check_sentence(api, s, [(0, 6, "E004")], is_foreign=True)


def test_conjunctions(verbose=False):
    s = "Ef að pósturinn kemur ekki á morgun missi ég vitið."
    check_sentence(api, s, [(1, 1, "P_NT_Að/w")])
    s = "Hafsteinn vissi svarið þótt að hann segði það ekki upphátt."
    check_sentence(api, s, [(4, 4, "P_NT_Að/w")])
    s = "Hafsteinn vissi svarið þó hann segði það ekki upphátt."
    check_sentence(api, s, [(3, 3, "P_NT_ÞóAð")])
    s = "Ég kem á hátíðina víst að pabbi þinn kemst ekki."
    check_sentence(api, s, [(4, 4, "P_NT_VístAð")])
    s = "Ég kem á hátíðina fyrst að pabbi þinn kemst ekki."
    check_sentence(api, s, [(5, 5, "P_NT_Að/w")])
    s = "Hatturinn passar á höfuðið nema að það sé eyrnaband undir honum."
    check_sentence(api, s, [(5, 5, "P_NT_Að/w")])
    s = "Hún grét þegar að báturinn sást ekki lengur."
    check_sentence(api, s, [(3, 3, "P_NT_Að/w")])
    s = "Hún hélt andliti á meðan að hann horfði til hennar."
    check_sentence(api, s, [(4, 4, "P_NT_Að/w")])
    s = "Annaðhvort ferðu í buxurnar núna."
    # check_sentence(api, s, [(5, 5, "P_NT_AnnaðhvortEða")])     # TODO engin villa finnst, eftir að útfæra
    s = "Hvorki hatturinn passaði á höfuðið."
    # check_sentence(api, s, [(0, 0, "P_NT_HvorkiNé")])          # TODO engin villa finnst, eftir að útfæra


def test_impersonal_verbs(verbose=False):
    s = "Ég dreymdi að það væri hundur í fiskabúrinu mínu."
    check_sentence(api, s, [(0, 0, "P_WRONG_CASE_nf_þf")])
    s = "Hestinum dreymdi að það væri hundur í fiskabúrinu."
    check_sentence(api, s, [(0, 0, "P_WRONG_CASE_þgf_þf")])
    s = "Mér klæjar undan áburðinum."
    check_sentence(api, s, [(0, 0, "P_WRONG_CASE_þgf_þf")])
    # s = "Hann sagði að konan hefði misminnt að potturinn væri með loki."
    # check_sentence(api, s, [(3, 3, "P_WRONG_CASE_nf_þf")])
    s = "Bréfberinn spurði hvort Páli vantaði fleiri frímerki."
    check_sentence(api, s, [(3, 3, "P_WRONG_CASE_þgf_þf")])
    s = "Lögfræðingnum sem ég fékk til þess að verja mig í jarðaberjastuldarmálinu " "hlakkaði til að losna við mig."
    # TODO greinist, en spanið gæti verið réttara.
    check_sentence(api, s, [(0, 10, "P_WRONG_CASE_þgf_nf")])
    s = "Tröllskessan dagaði uppi."
    check_sentence(api, s, [(0, 0, "P_WRONG_CASE_nf_þf")])
    s = "Báturinn rak á land."
    # check_sentence(api, s, [(0, 0, "P_SUBJ_CASE")])        # TODO erfitt að ráða við þar sem 'rak' er líka persónuleg sögn


def test_correct_sentences(verbose=False):
    s = "Ráðist var í úttektina vegna ábendinga sem bárust embættinu " "frá notendum þjónustunnar."
    check_sentence(api, s, [])
    s = "Upp úr krafsinu hafði maðurinn samtals 51 pakka af kjúklingabringum " "og 9,2 kíló að auki."
    check_sentence(api, s, [])
    s = "Á göngudeild gigtar á Landspítalanum sé tilvísunum forgangsraðað " "og er meðalbiðtími innan marka."
    check_sentence(api, s, [])


def test_correction_is_valid(verbose=False):
    # Check that 'Ferðavefir' is not corrected (or suggested) to 'Ferðavefur',
    # which doesn't work grammatically
    pass
    # TODO this is corrected, why does that happen?
    # check_sentence(api, s, [])
    # Check that 'hátekju' is not corrected (or suggested) to 'hátekjum'
    # within a hyphenated composite word
    # TODO this is corrected, why?
    # sent = rc.check_single(s)
    # check_sentence(api, s, [])


def test_corrected_sentences(verbose=False):
    # Setningar sem þáttast ekki upprunalega út af villum.
    # Villurnar eru svo leiðréttar í errtokenizer.py.
    # Hér vil ég athuga hvort setningin er þáttuð aftur.
    # TODO prófa hér.
    # s = "Alla sína lífdaga hljóp hún allt hvað fætur toga að ástæðulausu."
    pass


def test_compounds():
    s = "Ég hitti fjármála-og efnahagsráðherra."
    check_sentence(api, s, [(2, 2, "S005")])


def test_styles():
    # result = api.correct("Spanendurnir afdjöfluðu á afarorðunum.")
    # a = result.sentences[0]
    # assert len(a.annotations) == 3
    # assert a.annotations[0].code == "Y001/w"
    # assert "úrelt" in a.annotations[0].detail
    # assert a.annotations[1].code == "Y001/w"
    # assert "sjaldgæft" in a.annotations[1].detail
    # assert a.annotations[2].code == "Y001/w"
    # assert "úrelt" in a.annotations[2].detail
    # result = api.correct("Jón átti höfundarétt og spaghetti fyrir sveitastjórnarkosningarnar.")
    # a = result.sentences[0]
    # assert len(a.annotations) == 3
    # assert a.annotations[0].code == "Y001/w"
    # assert "villa" in a.annotations[0].detail
    # assert "höfundarétt" in a.annotations[0].detail
    # assert "spagettí" in a.annotations[1].text
    # assert a.annotations[2].code == "Y001/w"
    # assert "villa" in a.annotations[2].detail
    # assert "sveitastjórnarkosningarnar" in a.annotations[2].detail
    result = api.correct("Kamesið mitt er ferlega óhreint.")
    a = result.sentences[0]
    assert len(a.annotations) == 1
    assert a.annotations[0].code == "Y001/w"
    assert "úrelt" in a.annotations[0].detail
    assert "Kamesið" in a.annotations[0].detail
    assert "Kamersið" in a.annotations[0].detail
    assert a.annotations[0].suggest == "Kamersið"
    result = api.correct("Páll kyngdi belgverska konfektinu.")
    a = result.sentences[0]
    assert len(a.annotations) == 1
    assert a.annotations[0].code == "Y001/w"
    assert "gamalt" in a.annotations[0].detail
    assert "belgverska" in a.annotations[0].detail
    assert "belgíska" in a.annotations[0].detail
    assert a.annotations[0].suggest == "belgíska"


def test_né():
    # Attn. error codes 'P_Né' and 'P_NT_Né' are used,
    # depending on where the error is handled
    s = "Ég fór út né gekk heim."
    check_sentence(api, s, [(3, 3, "P_NT_Né")])
    s = "Ég hvorki fór út né gekk heim."
    check_sentence(api, s, [])
    s = "Við keyptum brauð né ost."
    check_sentence(api, s, [(3, 3, "P_Né")])
    s = "Við keyptum annaðhvort brauð né ost."
    check_sentence(api, s, [(4, 4, "P_Né")])
    # GreynirEngine 4.2 joins the two question clauses, so the error is
    # found by the pattern (P_Né) and not by the grammar (P_NT_Né)
    s = "Ég hugsa ekki um hvað Bretland gerir né hvað Ísland gerir."
    check_sentence(api, s, [(7, 7, "P_Né")])
    s = "Hann er sakaður um kynþáttafordóma en eftir því sem ég best veit eru fylgdarlaus ungmenni ekki kynþáttur, þjóð né þjóðarbrot."
    check_sentence(api, s, [(19, 19, "P_Né")])
    s = "Alþjóðaheilbrigðisstofnunin hefur gefið út að suðurafríska afbrigði kórónuveirunnar leiði ekki til verri veikinda né sé það banvænna en önnur."
    check_sentence(api, s, [(13, 13, "P_NT_Né")])

    # Some false positives to watch out for
    s = "Hvorki þarf sýnatöku vegna loka sóttkvíar í dag né í lok smitgátar."
    check_sentence(api, s, [])
    s = "Við erum búnir að vera hér í sólarhring og það er ekki enn búið að bæta eitt né neitt."
    check_sentence(api, s, [])
    s = "Læknarnir sögðu að símanum hafi verið smyglað inn í fangelsið en lögreglan vildi hvorki staðfesta né tjá sig um fréttina."
    check_sentence(api, s, [])


def test_ignore_rules(verbose=False):
    """Test error annotation deletion. In some cases, when a certain error type is skipped, another similar error type is applied."""
    # doubling - C001
    ignore_rules = {"C001"}
    s, g = check("Ég hélt mér mér fast í sætið.", ignore_rules=ignore_rules)
    assert not g[3].error_code

    # wrong compounds - C002
    ignore_rules = {"C002"}
    s, g = check(
        "Fötin koma í margskonar litum og fara afturábak afþvíað annarstaðar " "eru fjögurhundruð mikilsháttar hestar.",
        ignore_rules=ignore_rules,
    )
    for ix in range(len(g)):
        # Setningin þáttast ekki fyrst villurnar finnast ekki
        assert not g[ix].error_code or g[ix].error_code in {"E001"}

    # split compounds
    ignore_rules = {"C003", "C005/w"}
    s, g = check("Aðal inngangur að auka herbergi er gagn stæður öðrum gangi.", ignore_rules=ignore_rules)
    for ix in range(len(g)):
        assert not g[ix].error_code or g[ix].error_code in {"E001"}

    # unique_context_independent_errors
    ignore_rules = {
        "S001",
        "S004",
        "ASLSTAFVANTAR",
        "ASLAUKASTAF",
        "ASLVIXL",
        "EKKIORD",
    }
    s, g = check("Fomaður fór til fljúgjandi augnæknis í liltu andyri Svíþjóðar.", ignore_rules=ignore_rules)

    # Errors in fixed phrases (multiword errors)
    for ix in range(len(g)):
        assert not g[ix].error_code or g[ix].error_code in {"E001"}
    ignore_rules = {"S005", "P_yyii", "P_kvhv", "P_afað"}
    s, g = check("Alla sýna lífdaga hljóp hún allt kvað fætur toga af ástæðulausu.", ignore_rules=ignore_rules)
    for ix in range(len(g)):
        assert not g[ix].error_code or g[ix].error_code in {"E001"}

    # subject case
    ignore_rules = {"P_WRONG_CASE_nf_þf"}
    s, g = check("Ég dreymdi að það væri hundur í fiskabúrinu mínu.", ignore_rules=ignore_rules)
    for ix in range(len(g)):
        assert not g[ix].error_code or g[ix].error_code in {"E001"}

    # Pattern errors
    ignore_rules = {"P_NT_Heldur"}
    s, g = check("Gíraffi er stærri heldur en fíll.", ignore_rules=ignore_rules)
    for ix in range(len(g)):
        assert not g[ix].error_code or g[ix].error_code in {"E001"}

    # check_style - Y001/w
    # TODO 'æxling' fær W001/w (uppástunga 'æxlinu') með Icegrams-líkaninu frá 2026 í stað Y001/w
    # ignore_rules = {"Y001/w"}
    # s, g = check("Hún er æxling og labbaði um herbergið.", ignore_rules=ignore_rules)
    # for ix in range(len(g)):
    #     assert not g[ix].error_code or g[ix].error_code in {"E001"}

    # check_taboo_words - T001/w
    ignore_rules = {"T001/w"}
    s, g = check("Hann er typpalingur og labbaði um herbergið.", ignore_rules=ignore_rules)
    for ix in range(len(g)):
        assert not g[ix].error_code or g[ix].error_code in {"E001"}

    # late_fix_merges - S005
    ignore_rules = {"S005"}
    s, g = check("Hún á fimm miljónir króna og labbaði um herbergið.", ignore_rules=ignore_rules)
    for ix in range(len(g)):
        assert not g[ix].error_code or g[ix].error_code in {"E001"}
    s, g = check("Það er 1,8 millarður króna sem labbaði um herbergið.", ignore_rules=ignore_rules)
    for ix in range(len(g)):
        assert not g[ix].error_code or g[ix].error_code in {"E001"}

    # late_fix_capitalization
    # Z001
    ignore_rules = {"Z001"}
    s, g = check("Hann var Félags- og barnamálaráðherra og labbaði um herbergið.", ignore_rules=ignore_rules)
    for ix in range(len(g)):
        assert not g[ix].error_code or g[ix].error_code in {"E001", "S005"}

    # Z002
    ignore_rules = {"Z002"}
    s, g = check("félags- og barnamálaráðherra labbaði um herbergið.", ignore_rules=ignore_rules)
    for ix in range(len(g)):
        assert not g[ix].error_code or g[ix].error_code in {"E001", "S005"}

    # Z004
    ignore_rules = {"Z004"}
    s, g = check("500 Milljónir löbbuðu um herbergið.", ignore_rules=ignore_rules)
    for ix in range(len(g)):
        assert not g[ix].error_code or g[ix].error_code in {"E001"}

    # Z005
    ignore_rules = {"Z005"}
    s, g = check("Fimm Hundruð milljónir löbbuðu um herbergið.", ignore_rules=ignore_rules)
    for ix in range(len(g)):
        assert not g[ix].error_code or g[ix].error_code in {"E001"}

    # fix_capitalization
    # Z002
    ignore_rules = {"Z002"}
    # TODO 'hrafnhildur' is corrected (S004) to 'rafnhildur' with the 2026 Icegrams model,
    # in which 'rafnhildur' occurs 53 times; that is a bad correction, not an ignore_rules issue
    # s, g = check("Hún heitir hrafnhildur benediktsdóttir og labbaði um herbergið.", ignore_rules=ignore_rules)
    # for ix in range(len(g)):
    #     assert not g[ix].error_code or g[ix].error_code in {"E001", "U001"}
    s, g = check("Hann heitir ásþór harðarson og labbaði um herbergið.", ignore_rules=ignore_rules)
    for ix in range(len(g)):
        assert not g[ix].error_code or g[ix].error_code in {"E001", "U001"}

    # Z006
    ignore_rules = {"Z006"}
    s, g = check("Hann var í Así og labbaði um herbergið.", ignore_rules=ignore_rules)
    for ix in range(len(g)):
        assert not g[ix].error_code or g[ix].error_code in {"E001", "S004"}

    # Z003
    ignore_rules = {"Z003"}
    s, g = check("Hann datt 15. Apríl og labbaði um herbergið.", ignore_rules=ignore_rules)
    for ix in range(len(g)):
        assert not g[ix].error_code or g[ix].error_code in {"E001"}

    # lookup_unknown_words
    # Ritmyndir errors - EI4EY
    ignore_rules = {"EI4EY"}
    s, g = check("Gíraffi er stærri heldur en fíll.", ignore_rules=ignore_rules)
    for ix in range(len(g)):
        assert not g[ix].error_code or g[ix].error_code in {"E001"}

    # S001 - Icelandic error corpus nonwords
    ignore_rules = {"S001"}
    s, g = check("Hann á þriðjun í starfsemi og labbaði um herbergið.", ignore_rules=ignore_rules)
    for ix in range(len(g)):
        assert not g[ix].error_code or g[ix].error_code in {"E001"}

    # S002 - CIDErrorForms
    ignore_rules = {"S002"}
    s, g = check("Hann saknar aðalspurningunnar og labbaði um herbergið.", ignore_rules=ignore_rules)
    for ix in range(len(g)):
        assert not g[ix].error_code or g[ix].error_code in {"E001"}

    # U001
    ignore_rules = {"U001"}
    s, g = check("Hún er blurbilosiru og labbaði um herbergið.", ignore_rules=ignore_rules)
    for ix in range(len(g)):
        assert not g[ix].error_code or g[ix].error_code in {"E001"}

    # C006
    ignore_rules = {"C006"}
    s, g = check("Hún var kvennmaður og labbaði um herbergið.", ignore_rules=ignore_rules)
    for ix in range(len(g)):
        assert not g[ix].error_code or g[ix].error_code in {"E001", "NN4N-ORD"}
    s, g = check("Hann var feyknaglaður og labbaði um herbergið.", ignore_rules=ignore_rules)
    for ix in range(len(g)):
        assert not g[ix].error_code or g[ix].error_code in {"E001"}


def test_suppress_suggestions(verbose=False):
    x, y = check(
        "Það var leiðilegt en þæginlegt að koma tímalega á áfangastað um fjögurleitið.",
        suppress_suggestions=False,
    )
    s, g = check(
        "Það var leiðilegt en þæginlegt að koma tímalega á áfangastað um fjögurleitið.",
        suppress_suggestions=True,
    )
    assert y != g


if __name__ == "__main__":
    pass
