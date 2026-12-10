# type: ignore
"""

    test_patterns.py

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


    This module tests the grammatical pattern annotation functionality
    of GreynirCorrect.

"""

import pytest

import reynir_correct

from .utils import check_sentence


@pytest.fixture(scope="module")
def api() -> reynir_correct.GreynirCorrectAPI:
    """Provide a module-scoped GreynirCorrect instance as a test fixture"""
    r = reynir_correct.GreynirCorrectAPI.from_options()
    yield r


def test_verb_af(api):
    s = "Ráðherrann dáðist af hugrekki stjórnarandstöðunnar."
    check_sentence(api, s, [(2, 2, "P_WRONG_PREP_AF")])

    s = "Mig langaði að leita af bílnum, en dáðist svo af hugrekki lögreglukonunnar " "að ég gerði það ekki."
    check_sentence(api, s, [(4, 4, "P_WRONG_PREP_AF"), (10, 10, "P_WRONG_PREP_AF")])

    s = "Við höfum leitað í allan dag af kettinum, en fundum hann ekki."
    check_sentence(api, s, [(4, 4, "P_WRONG_PREP_AF")])

    s = "Allan daginn höfum við leitað af kettinum."
    check_sentence(api, s, [(5, 5, "P_WRONG_PREP_AF")])

    s = "Páll brosti af töktunum í Gunnu."
    check_sentence(api, s, [(2, 2, "P_WRONG_PREP_AF")], ignore_warnings=True)

    s = "Ég var leitandi af kettinum í allan dag."
    check_sentence(api, s, [(3, 3, "P_WRONG_PREP_AF")])

    s = "Ég vildi leita af mér allan grun."
    check_sentence(api, s, [])

    s = "Hver leitar af skrifstofuhúsnæði?"
    check_sentence(api, s, [(2, 2, "P_WRONG_PREP_AF")])

    s = "Hann dáist endalaust af þeim."
    check_sentence(api, s, [(3, 3, "P_WRONG_PREP_AF")])

    s = "Hann hefur lengi dáðst af þeim."
    check_sentence(api, s, [(4, 4, "P_WRONG_PREP_AF")])

    s = "Jón gerir grín af því."
    check_sentence(api, s, [(3, 3, "P_WRONG_PREP_AF")])

    s = "Þetta er mesta vitleysa sem ég hef gert grín af."
    check_sentence(api, s, [(9, 9, "P_WRONG_PREP_AF")])

    s = "Jón kann það ekki utan af."
    check_sentence(api, s, [(5, 5, "P_WRONG_PREP_AF")])

    s = "Jón leggur hann ekki af velli."
    check_sentence(api, s, [(4, 4, "P_WRONG_PREP_AF")])

    s = "Jón hefur ekki lagt hann af velli."
    # TODO "af velli" ends up under "hann"
    # check_sentence(rc, s, [(1, 6, "P_WRONG_PREP_AF")])

    s = "Jón leiðir líkur af því."
    check_sentence(api, s, [(3, 3, "P_WRONG_PREP_AF")])

    s = "Jón leiðir ekki líkur af því."
    check_sentence(api, s, [(4, 4, "P_WRONG_PREP_AF")])

    s = "Jón leiðir rök af því."
    check_sentence(api, s, [(3, 3, "P_WRONG_PREP_AF")])

    s = "Jón leitar af því."
    check_sentence(api, s, [(2, 2, "P_WRONG_PREP_AF")])

    s = "Tíminn markar upphaf af því."
    check_sentence(api, s, [(3, 3, "P_WRONG_PREP_AF")])

    s = "Tíminn markar ekki upphaf af því."
    check_sentence(api, s, [(4, 4, "P_WRONG_PREP_AF")])

    s = "Það markar upphafið af því."
    check_sentence(api, s, [(3, 3, "P_WRONG_PREP_AF")])

    s = "Það markar ekki upphafið af því."
    check_sentence(api, s, [(4, 4, "P_WRONG_PREP_AF")])

    s = "Það hefur ekki markað upphafið af því."
    check_sentence(api, s, [(5, 5, "P_WRONG_PREP_AF")])

    s = "Jón spyr af því."
    # TODO not picked up
    # check_sentence(rc, s, [(1, 2, "P_WRONG_PREP_AF")])

    s = "Það sem Jón spurði ekki af var óljóst."
    check_sentence(api, s, [(5, 5, "P_WRONG_PREP_AF")])

    s = "Jón stuðlar af því."
    # TODO not picked up
    # check_sentence(rc, s, [(2, 2, "P_WRONG_PREP_AF")])

    s = "Honum varð af ósk sinni."
    check_sentence(api, s, [(2, 2, "P_WRONG_PREP_AF")])

    s = "Honum hafði orðið af ósk sinni."
    check_sentence(api, s, [(3, 3, "P_WRONG_PREP_AF")])

    s = "Honum varð ekki af ósk sinni."
    check_sentence(api, s, [(3, 3, "P_WRONG_PREP_AF")])

    s = "Hann varð ekki uppvís af því."
    check_sentence(api, s, [(4, 4, "P_WRONG_PREP_AF")])

    s = "Jón varð vitni af þessu."
    check_sentence(api, s, [(1, 3, "P_afað")])

    s = "Hún er ólétt af sínu þriðja barni."
    check_sentence(api, s, [(3, 3, "P_WRONG_PREP_AF")])
    #    s = "Það kom henni á óvart að hún væri ólétt af strák." # Annotation variable depending on parse
    #    check_sentence(rc, s, [(8, 9, "P_WRONG_PREP_AF")])
    s = "Að öllu leyti eru öll ólétt af stelpum."
    check_sentence(api, s, [(4, 4, "P_WRONG_PREP_AF")])


def test_noun_af(api):
    s = "Hann gerði þetta af beiðni hennar."
    check_sentence(api, s, [(3, 3, "P_WRONG_PREP_AF")])
    s = "Af beiðni hennar gerði hann þetta."
    check_sentence(api, s, [(0, 0, "P_WRONG_PREP_AF")])
    s = "Það var gert af þeirri fyrirmynd."
    check_sentence(api, s, [(3, 3, "P_WRONG_PREP_AF")])
    s = "Þau gera þetta af heiðnum sið."
    check_sentence(api, s, [(3, 3, "P_WRONG_PREP_AF")])
    s = "Ég baka köku af því tilefni."
    check_sentence(api, s, [(3, 3, "P_WRONG_PREP_AF")])
    s = "Þau veittu mér aðgang af kerfinu."
    check_sentence(api, s, [(4, 4, "P_WRONG_PREP_AF")])
    s = "Aðgangur af kerfinu var veittur."
    check_sentence(api, s, [(1, 1, "P_WRONG_PREP_AF")])
    s = "Drög af verkefninu eru tilbúin."
    check_sentence(api, s, [(1, 1, "P_WRONG_PREP_AF")])
    #    s = "Þau kláruðu drög af verkefninu."
    #    check_sentence(rc, s, [(2, 3, "P_WRONG_PREP_AF")])
    s = "Grunnur af verkefninu er tilbúinn."
    check_sentence(api, s, [(1, 1, "P_WRONG_PREP_AF")])
    #    s = "Hann lagði ekki grunninn af verkefninu."
    #    check_sentence(rc, s, [(3, 4, "P_WRONG_PREP_AF")])
    #    s = "Þau gerðu leit af dótinu."
    #    check_sentence(rc, s, [(2, 3, "P_WRONG_PREP_AF")])
    s = "Leit af dótinu hefur ekki skilað árangri."
    check_sentence(api, s, [(1, 1, "P_WRONG_PREP_AF")])
    s = "Þetta er lykillinn af velgengni."
    check_sentence(api, s, [(3, 3, "P_WRONG_PREP_AF")])
    s = "Hann gaf mér uppskriftina af réttinum."
    check_sentence(api, s, [(4, 4, "P_WRONG_PREP_AF")])


def test_verb_að(api):
    s = "Ég er ekki hluti að heildinni."
    check_sentence(api, s, [(4, 4, "P_WRONG_PREP_AÐ")])
    s = "Við höfum öll verið hluti að heildinni."
    check_sentence(api, s, [(5, 5, "P_WRONG_PREP_AÐ")])
    s = "Vissulega er hægt að vera hluti að heildinni."
    check_sentence(api, s, [(6, 6, "P_WRONG_PREP_AÐ")])
    #    s = "Þeir sögðu að ég hefði verið hluti að heildinni."   # Annotation variable depending on parsing
    #    check_sentence(rc, s, [(6, 8, "P_WRONG_PREP_AÐ")])
    s = "Að öllu óbreyttu er hann hluti að heildinni."
    check_sentence(api, s, [(6, 6, "P_WRONG_PREP_AÐ")])
    s = "Ég vildi vera hluti að heildinni að mestu leyti."
    check_sentence(api, s, [(4, 4, "P_WRONG_PREP_AÐ")])
    s = "Þar að leiðandi virkar þetta."
    check_sentence(api, s, [(0, 2, "P_aðaf")])
    s = "Þar að leiðandi virkar þetta að mestu leyti."
    check_sentence(api, s, [(0, 2, "P_aðaf")])
    s = "Þetta virkar þar að leiðandi."
    check_sentence(api, s, [(2, 4, "P_aðaf")])
    s = "Ég hef ekki áhyggjur að honum."
    # check_sentence(rc, s, [(2, 5, "P_WRONG_PREP_AÐ")])
    s = "Ég hef áhyggjur að því að honum líði illa."
    # check_sentence(rc, s, [(2, 8, "P_WRONG_PREP_AÐ")])
    s = "Ég lagði ekki mikið að mörkum."
    check_sentence(api, s, [(4, 4, "P_WRONG_PREP_AÐ")])
    s = "Ég hafði lagt mikið að mörkum."
    check_sentence(api, s, [(4, 4, "P_WRONG_PREP_AÐ")])
    s = "Sama hvað ég gerði lagði ég mikið að mörkum."
    check_sentence(api, s, [(7, 7, "P_WRONG_PREP_AÐ")])
    s = "Að hans mati lagði hann mikið að mörkum."
    check_sentence(api, s, [(6, 6, "P_WRONG_PREP_AÐ")])
    s = "Ég heillast að þannig fólki."
    check_sentence(api, s, [(2, 2, "P_WRONG_PREP_AÐ")])
    s = "Það að heillast að þannig fólki er algengt."
    check_sentence(api, s, [(3, 3, "P_WRONG_PREP_AÐ")])
    s = "Ég lét gott að mér leiða."
    check_sentence(api, s, [(3, 3, "P_WRONG_PREP_AÐ")])
    s = "Að mínu mati lét ég ekki gott að mér leiða."
    check_sentence(api, s, [(7, 7, "P_WRONG_PREP_AÐ")])
    s = "Hún á heiðurinn að þessu."
    check_sentence(api, s, [(3, 3, "P_WRONG_PREP_AÐ")])
    s = "Hún hafði ekki átt heiðurinn að þessu en fékk heiðurinn að þessu."
    check_sentence(api, s, [(5, 5, "P_WRONG_PREP_AÐ"), (10, 10, "P_WRONG_PREP_AÐ")])
    s = "Hún hlaut heiðurinn að þessu."
    check_sentence(api, s, [(3, 3, "P_WRONG_PREP_AÐ")])
    s = "Að endingu hljótum við öll heiðurinn að því."
    check_sentence(api, s, [(5, 5, "P_WRONG_PREP_AÐ")])
    s = "Hún á heilan helling að börnum."
    check_sentence(api, s, [(4, 4, "P_WRONG_PREP_AÐ")])
    s = "Hún á marga að."
    check_sentence(api, s, [])
    s = "Að mínu mati eigum við mikið að mat."
    check_sentence(api, s, [(6, 6, "P_WRONG_PREP_AÐ")])
    s = "Hún á ekki aðild að málinu."
    check_sentence(api, s, [])
    s = "Hún hefur ekki haft gagn að þessu."
    check_sentence(api, s, [(5, 5, "P_WRONG_PREP_AÐ")])
    s = "Að mínu mati hef ég ekki gagn að þessu."
    # check_sentence(rc, s, [(3, 8, "P_WRONG_PREP_AÐ")])
    s = "Þetta hafði ekki komið að sjálfu sér."
    check_sentence(api, s, [(4, 6, "P_aðaf")])
    s = "Fréttir bárust seint að slysinu."
    check_sentence(api, s, [(3, 3, "P_WRONG_PREP_AÐ")])
    s = "Að endingu berast fréttir að slysinu."
    check_sentence(api, s, [(3, 3, "P_WRONG_PREP_AÐ")])
    s = "Þetta er afgreitt mál að minni hálfu."
    check_sentence(api, s, [(4, 4, "P_WRONG_PREP_AÐ")])
    s = "Hætta hefur aldrei stafað að þessu."
    check_sentence(api, s, [(4, 4, "P_WRONG_PREP_AÐ")])
    #    s = "Að mínu mati stafar ekki hætta að þessu."  # Annotation variable depending on parse
    #    check_sentence(rc, s, [(3, 7, "P_WRONG_PREP_AÐ")])
    s = "Hann hefur ekki heyrt að lausa starfinu."
    check_sentence(api, s, [(4, 4, "P_WRONG_PREP_AÐ")])
    s = "Að endingu heyrði ég að starfinu."
    check_sentence(api, s, [(3, 3, "P_WRONG_PREP_AÐ")])
    s = "Ég hef aldrei haft gaman að henni."
    check_sentence(api, s, [(5, 5, "P_WRONG_PREP_AÐ")])
    #    s = "Ég sagði að ég hefði gaman að henni."  # Annotation variable depending on parse
    #    check_sentence(rc, s, [(5, 7, "P_WRONG_PREP_AÐ")])
    s = "Þau voru sérstaklega valin að stjórninni."
    check_sentence(api, s, [(4, 4, "P_WRONG_PREP_AÐ")])
    #    s = "Þú ert valinn að guði að okkar mati."  # Annotation variable depending on parse
    #    check_sentence(rc, s, [(1, 7, "P_WRONG_PREP_AÐ")])
    s = "Það er til mjög lítið að mjólk."
    check_sentence(api, s, [(5, 5, "P_WRONG_PREP_AÐ")])
    s = "Ekki er mikið til að mjólk."
    check_sentence(api, s, [(4, 4, "P_WRONG_PREP_AÐ")])
    s = "Að öllu leyti er til fullt að mjólk."
    check_sentence(api, s, [(4, 4, "P_WRONG_PREP_AÐ")])
    s = "Ég hef ekki unnið verkefni að þessu tagi."
    check_sentence(api, s, [(5, 5, "P_WRONG_PREP_AÐ")])
    s = "Verkefni að þessum toga eru erfið."
    check_sentence(api, s, [(1, 1, "P_WRONG_PREP_AÐ")])
    s = "Að mínu mati gerði ég þetta að krafti."
    check_sentence(api, s, [(6, 6, "P_WRONG_PREP_AÐ")])
    s = "Hann gerði það að sjálfsdáðum."
    check_sentence(api, s, [(3, 4, "P_aðaf")])
    s = "Að sjálfsögðu gerði ég þetta að sjálfsdáðum."
    check_sentence(api, s, [(4, 5, "P_aðaf")])
    s = "Hún hefur ekki gert þetta að miklum krafti."
    check_sentence(api, s, [(5, 5, "P_WRONG_PREP_AÐ")])


def test_placename_pp(api):
    s = "Ég hef búið á Hafnarfirði alla mína tíð en flyt nú í Akureyri."
    check_sentence(api, s, [(3, 4, "P_WRONG_PLACE_PP"), (9, 10, "P_WRONG_PLACE_PP")])
    s = "Ég hef veitt í Vopnafirði undanfarin ár en búið á Vopnafirði."
    check_sentence(api, s, [])
    s = "Það eru mörg náttúruvætti á Reykjanesi en ekki í Húsavík."
    check_sentence(api, s, [(8, 9, "P_WRONG_PLACE_PP")])
    # A word in front of the name does not hide it
    s = "Hún býr í gömlu Akureyri."
    check_sentence(api, s, [(2, 4, "P_WRONG_PLACE_PP")])
    # The preposition goes with the head of the noun phrase, not with a
    # place name in a possessor or in a phrase that hangs on the head
    s = "Þetta er á vegum Reykjavíkurborgar."
    check_sentence(api, s, [])
    s = "Hann var á fundi Kópavogs."
    check_sentence(api, s, [])
    s = "Höfundur skipar 4. sæti á lista Viðreisnar í Reykjavík."
    check_sentence(api, s, [])
    s = "Eldur kviknaði í verslun Bónuss á Egilsstöðum á laugardagsmorgun."
    check_sentence(api, s, [])
    # ...nor with the last part of a longer name
    s = "Rannsókn á bruna á Center Hotel Skjaldbreið er enn í gangi."
    check_sentence(api, s, [])


def test_verb_líst(api):
    s = "Jóni veiðimanni lýst ekki á þetta mál."
    # check_sentence(rc, s, [(2, 2, "P_WRONG_OP_FORM")])
    check_sentence(api, s, [(2, 2, "Ý4Í")])
    s = "Eins og fram hefur komið lýst mér vel á þetta."
    check_sentence(api, s, [(5, 5, "P_WRONG_OP_FORM")])
    # 'lýst' is a correct form of 'lýsa': the Ritmyndir error 'lýst' -> 'líst'
    # is only reported where the parse needs 'líst'
    s = "Jón hefur lýst sinni afstöðu til málsins."
    check_sentence(api, s, [])
    s = "Þegar leið á kvöldið var gangstéttin lýst með ljósum."
    check_sentence(api, s, [])
    # TODO: The following gets no annotation, as 'lýst' is parsed as an adjective:
    # "Ég verð að segja að mér lýst ekkert á þetta."


def test_dir_loc(api):
    s = "Börnin voru út á túni allan daginn."
    check_sentence(api, s, [(2, 4, "P_DIR_LOC")])
    # 'útá' and 'inná' are frequent in the 2026 Icegrams model (315 and 11,899
    # occurrences), so they no longer get the W001/w rare-word warning
    s = "Börnin voru útá túni allan daginn."
    check_sentence(api, s, [(2, 3, "P_DIR_LOC")])
    #    check_sentence(api, s, [(2, 3, "P_DIR_LOC"), (2, 2, "W001/w")])
    #    s = "Út í heimi er þetta öðruvísi."
    #    check_sentence(rc, s, [(0, 2, "P_DIR_LOC")])
    #    s = "Útí heimi er þetta öðruvísi."
    #    check_sentence(rc, s, [(0, 1, "P_DIR_LOC")])
    s = "Börnin voru inn á vellinum allan daginn."
    check_sentence(api, s, [(2, 4, "P_DIR_LOC")])
    s = "Börnin voru inná vellinum allan daginn."
    check_sentence(api, s, [(2, 3, "P_DIR_LOC")])
    #    check_sentence(api, s, [(2, 3, "P_DIR_LOC"), (2, 2, "W001/w")])
    #    s = "Hann var oft upp á hestinum."
    #    check_sentence(rc, s, [(3, 5, "P_DIR_LOC")])
    s = "Málið liggur í augum upp."
    check_sentence(api, s, [(2, 4, "P_DIR_LOC")])
    #    s = "Þau eru alltaf uppí bústað."
    #    check_sentence(rc, s, [(1, 4, "P_DIR_LOC"), (3, 3, "W001/w")])
    # Span is either 1,4 or 3,4 (depending on parsing), but always corrected.
    s = "Hún var niður í bæ í gær."
    check_sentence(api, s, [(1, 5, "P_DIR_LOC")])
    #    s = "Ég varð mér út um smá mat."
    #    check_sentence(rc, s, [(3, 6, "P_DIR_LOC")])
    #    s = "Þegar upp er staðið erum við öll eins."
    #    check_sentence(rc, s, [(1, 3, "P_DIR_LOC")])
    #    s = "Út í heimi er þetta öðruvísi."
    #    check_sentence(rc, s, [(0, 2, "P_DIR_LOC")])
    s = "Börnin safnast saman inn í búð."
    check_sentence(api, s, [(3, 5, "P_DIR_LOC")])
    # After a pronoun, GreynirEngine 4.2 attaches the prepositional phrase
    # to the verb; after a noun it can be inside the object
    s = "Ég keypti þetta út í búð."
    check_sentence(api, s, [(3, 5, "P_DIR_LOC")])
    s = "Ég keypti brauðið út í búð."
    check_sentence(api, s, [(3, 5, "P_DIR_LOC")])
    s = "Hann geymdi þetta inn í skáp."
    check_sentence(api, s, [(3, 5, "P_DIR_LOC")])
    s = "Hann geymdi bókina inn í skáp."
    check_sentence(api, s, [(3, 5, "P_DIR_LOC")])
    # 'út um allt' and the like ('everywhere'): 'út' where something goes,
    # 'úti' where something is (issue #76). Only a verb of state is annotated.
    for s, span in [
        ("Illgresið er út um allt.", (2, 4)),
        ("Bækurnar voru út um allt.", (2, 4)),
        ("Í íbúðinni var drasl út um allt.", (4, 6)),
        ("Það var drasl út um allt í íbúðinni.", (3, 5)),
        ("Út um allt var drasl.", (0, 2)),
        ("Bækurnar hafa verið út um allt.", (3, 5)),
        ("Bækurnar voru út um allan bæ.", (2, 5)),
        ("Það eru mýs út um allt hús.", (3, 6)),
        ("Hann á vini út um allt land.", (3, 6)),
    ]:
        check_sentence(api, s, [(span[0], span[1], "P_DIR_LOC")])
    for s in [
        # Where something is: 'úti'
        "Í íbúðinni var drasl úti um allt.",
        "Bækurnar voru úti um allt.",
        "Úti um allt var drasl.",
        # Where something goes: 'út'
        "Innihaldið fór út um allt.",
        "Vatnið sullaðist út um allt.",
        "Vatnið flæddi út um allt gólf.",
        "Krakkarnir hlupu út um allt.",
        "Hann dreifði bókunum út um allt.",
        "Bókunum var dreift út um allt.",
        "Bækurnar voru komnar út um allt.",
        "Bækurnar voru dreifðar út um allt.",
        "Fréttin barst út um allan bæ.",
        "Umræðan fór út um víðan völl.",
        "Vatnið er að sullast út um allt.",
        "Hann hefur verið að þvælast út um allt.",
        "Hann var á ferðinni út um allt land.",
        "Út um allt hafði vatnið flætt.",
        # The idioms keep 'út' in both senses
        "Bækurnar voru út um allar trissur.",
        "Umræðan var út um víðan völl.",
        # Verbs that can be either are left alone
        "Vegir liggja út um allt.",
        "Hárið á honum stóð út um allt.",
        # Not the verb's own phrase
        "Hann sendi bréf til fólks út um allt land.",
        "Fólk út um allt land fór á kjörstað.",
    ]:
        check_sentence(api, s, [])
    s = "Nú er út um hann."
    check_sentence(api, s, [(2, 4, "P_DIR_LOC")])
    s = "Hann var oft út um nætur."
    check_sentence(api, s, [(3, 5, "P_DIR_LOC")])
    # A verb of motion or a particle verb takes 'út', 'inn', 'upp' or
    # 'niður', and the phrase after it is not where the adverb points
    # (issue #76)
    for s in [
        "Allir krakkarnir fóru út í frímínútum.",
        "Krakkarnir gengu út í frímínútum.",
        "Krakkarnir hlupu inn í frímínútum.",
        "Krakkarnir fóru niður í frímínútum.",
        "Krakkarnir fóru út í rigningunni.",
        "Hann hafði farið út í frímínútum.",
        "Ég ætla að fara út í frímínútum.",
        "Átök brutust út í borginni.",
        "Bókin var gefin út í Frakklandi.",
        "Þyrlan var kölluð út um leið.",
        "Honum var sagt upp á skrifstofunni.",
        "Við vorum komin niður í bæ klukkan sjö.",
        "Tollurinn var lækkaður niður í tíu prósent.",
    ]:
        check_sentence(api, s, [])
    # With verbs of state and activity it is still an error, whatever
    # the phrase after it
    s = "Krakkarnir voru út í frímínútum."
    check_sentence(api, s, [(2, 4, "P_DIR_LOC")])
    s = "Krakkarnir léku sér út í frímínútum."
    check_sentence(api, s, [(3, 5, "P_DIR_LOC")])
    s = "Hann er út í garði."
    check_sentence(api, s, [(2, 4, "P_DIR_LOC")])
    s = "Börnin leika sér út á túni."
    check_sentence(api, s, [(3, 5, "P_DIR_LOC")])
    s = "Sjúkraflutningamenn fundu hjónin inn á baðherbergi."
    check_sentence(api, s, [(3, 5, "P_DIR_LOC")])
    # A phrase between the verb and the adverb: the adverb is not the verb's
    s = "Hann hafi komist í snertingu við harðari efni inn á heimilinu."
    check_sentence(api, s, [(8, 10, "P_DIR_LOC")])
    #    s = "Hann læsti sig inn í gær."
    #    check_sentence(rc, s, [(1, 4, "P_DIR_LOC")])
    s = "Hún gaf það upp í fréttum."
    check_sentence(api, s, [])
    s = "Ég ólst upp í Breiðholtinu."
    check_sentence(api, s, [])


def test_missing_word(api, monkeypatch):
    # 'upp á eigin spýtur': the phrase without 'upp' gets a warning
    # that suggests the phrase with the word
    sent = api.correct("Hún gerði þetta á eigin spýtur.").sentences[0]
    ann = [a for a in sent.annotations if a.code == "P_MISSING_WORD/w"]
    assert len(ann) == 1
    assert (ann[0].start, ann[0].end) == (3, 5)
    assert ann[0].original == "á eigin spýtur"
    assert ann[0].suggest == "upp á eigin spýtur"
    # The text itself is left as it is
    assert sent.corrected_str() == "Hún gerði þetta á eigin spýtur."

    def missing(s):
        sent = api.correct(s).sentences[0]
        assert sent.parsed
        return [(a.start, a.end, a.suggest) for a in sent.annotations if a.code == "P_MISSING_WORD/w"]

    assert missing("Nú ertu á eigin spýtur.") == [(2, 4, "upp á eigin spýtur")]
    assert missing("Hún vann þetta á sínar eigin spýtur.") == [(3, 6, "upp á sínar eigin spýtur")]
    # At the start of a sentence, the word takes the capital letter
    assert missing("Á eigin spýtur komst hann heim.") == [(0, 2, "Upp á eigin spýtur")]
    # Another 'upp' in the sentence does not count
    assert missing("Þau fóru upp á fjallið á eigin spýtur.") == [(5, 7, "upp á eigin spýtur")]
    # No warning where the word is there...
    assert missing("Hún gerði þetta upp á eigin spýtur.") == []
    assert missing("Upp á eigin spýtur komst hann heim.") == []
    # ...or in other phrases
    assert missing("Hún komst áfram á eigin verðleikum.") == []
    assert missing("Hann stóð á eigin spýtu.") == []

    # The handler is driven by a table: an entry with a word that goes
    # inside the phrase (made up for this test)
    from reynir_correct import pattern

    entry = pattern.MissingWord(
        trigger="verðleikur",
        pattern="PP > { P > { \"á\" } NP > { 'eigin' 'verðleikur' } }",
        word="sínum",
        detail="",
        before="'eigin'",
    )
    monkeypatch.setattr(pattern, "MISSING_WORDS", pattern.MISSING_WORDS + [entry])
    assert missing("Hún komst áfram á eigin verðleikum.") == [(3, 5, "á sínum eigin verðleikum")]
    assert missing("Hún komst áfram á sínum eigin verðleikum.") == []
    assert missing("Nú ertu á eigin spýtur.") == [(2, 4, "upp á eigin spýtur")]
