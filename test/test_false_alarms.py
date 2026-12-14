"""

    test_false_alarms.py

    Tests for what the checker is to leave alone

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


    Text that is right as it stands was annotated by several rules, far
    more often than they found a mistake: names that BÍN does not have were
    made into Icelandic words that resemble them, the subjunctive of reported
    speech was taken for a wrong mood, and so on. Each test here has sentences
    that a rule is to leave alone, next to sentences where it still applies.

"""

from typing import List, Set, Tuple

import pytest

import reynir_correct


@pytest.fixture(scope="module")
def api() -> reynir_correct.GreynirCorrectAPI:
    """Provide a module-scoped GreynirCorrectAPI instance as a test fixture"""
    return reynir_correct.GreynirCorrectAPI.from_options()


def annotations(api: reynir_correct.GreynirCorrectAPI, text: str) -> List[Tuple[str, str, str]]:
    """Check a text. Return (code, original, suggestion) for each annotation."""
    result = api.correct(text)
    return [
        (a.code, a.original or "", a.suggest or "") for sent in result.sentences for a in sent.annotations or []
    ]


def codes(api: reynir_correct.GreynirCorrectAPI, text: str) -> Set[str]:
    """The codes of the annotations of a text"""
    return {code for code, _, _ in annotations(api, text)}


def corrections(api: reynir_correct.GreynirCorrectAPI, text: str) -> List[Tuple[str, str]]:
    """The (original, suggestion) pairs of the annotations that change the text"""
    return [(original, suggest) for _, original, suggest in annotations(api, text) if suggest and suggest != original]


def test_names_are_not_corrected(api: reynir_correct.GreynirCorrectAPI) -> None:
    """A capitalised word that BÍN does not have is a name more often than a
    misspelling, when the language model has seen it or it stands with another one"""
    for sentence in [
        "Þar ræddi Keir Starmer við fréttamenn.",  # not 'Geir' or 'Þeir'
        "Markið skoraði Gerd Müller á síðustu mínútu.",  # not 'Gera'
        "Formaðurinn Helge Dahle sagði frá þessu.",  # not 'Helga' or 'Helgi'
        "Leikarinn Jon Hamm lék í myndinni.",  # not 'Jón'
        "Liðið mætir Paris Saint-Germain á morgun.",  # not 'París'
        "Þau horfðu á þáttinn Here Comes Honey Boo Boo.",
    ]:
        assert corrections(api, sentence) == [], sentence


def test_misspelled_names_are_corrected(api: reynir_correct.GreynirCorrectAPI) -> None:
    """...but a word that the language model has not seen, and that differs
    by a letter from a common one, is still corrected"""
    for sentence, original, suggest in [
        ("Þar ræddi Einar Sigurðusson við fréttamenn.", "Einar Sigurðusson", "Einar Sigurðsson"),
        ("Þar ræddi Jón Jónson við fréttamenn.", "Jón Jónson", "Jón Jónsson"),
        ("Hann býr á Seltjarnanesi og vinnur í Reykavík.", "Reykavík", "Reykjavík"),
        # The first word of a sentence, which is seldom seen with a capital letter
        ("Spenging átti sér stað á vinnusvæði við Borgartún.", "Spenging", "Sprenging"),
        ("Úgáfu blaðsins var þó hætt að einu ári liðnu.", "Úgáfu", "Útgáfu"),
    ]:
        assert (original, suggest) in corrections(api, sentence), sentence


def test_names_with_inner_capitals(api: reynir_correct.GreynirCorrectAPI) -> None:
    """A word with a capital letter inside it is a name or a code, not a misspelling"""
    for sentence in [
        "Hún flaug heim með easyJet í gær.",
        "Það er hægt að panta hjá iHerb og eBay.",
        "Hún fékk Ballon d’Or í fyrra.",
        "Niðurstöður úr fMRI voru góðar.",
        "Gagnaver Advania, síðar atNorth, hóf rekstur.",
        "Hún ræddi þetta í hlaðvarpinu SmartLess í gær.",
    ]:
        assert annotations(api, sentence) == [], sentence
    # Two words that have run together are another matter
    for sentence, original, suggest in [
        ("Þetta er rétt, segirGunnar Jónsson.", "segirGunnar", "segir Gunnar"),
        ("Hún fór með söngkonunniÞórunni í bæinn.", "söngkonunniÞórunni", "söngkonunni Þórunni"),
    ]:
        assert ("C002", original, suggest) in annotations(api, sentence), sentence
        result = api.correct(sentence)
        assert suggest in result.sentences[0].corrected_str(apply_annotations=True), sentence


def test_acronyms_are_not_corrected(api: reynir_correct.GreynirCorrectAPI) -> None:
    """The list of known misspellings is not applied to acronyms"""
    for sentence in [
        "Fréttastofan AP greindi frá þessu í gær.",  # not 'AÐ'
        "Þetta kom fram á fundi SA í gær.",  # not 'SÁ'
        "Formaður SKÍ sagði frá þessu.",  # not 'SKÝ'
    ]:
        assert corrections(api, sentence) == [], sentence


def test_abbreviations(api: reynir_correct.GreynirCorrectAPI) -> None:
    """E006 is for abbreviations of words and phrases that are written out in one
    way, which is then suggested. Acronyms, names and the abbreviations that go
    with amounts, references and names are not to be written out."""
    assert annotations(api, "Fundurinn var haldinn hjá ESB og RÚV sýndi frá honum.") == []
    assert annotations(api, "Bókin kostar 500 kr. hjá Marel hf. og er eftir dr. Jón Jónsson.") == []
    assert annotations(api, "Þetta er t.d. gott.") == [("E006", "t.d.", "til dæmis")]
    assert annotations(api, "T.d. er þetta gott skv. lögum.") == [
        ("E006", "T.d.", "Til dæmis"),
        ("E006", "skv.", "samkvæmt"),
    ]
    # 'meðal annars' or 'meðal annarra': no suggestion
    assert annotations(api, "Þetta er m.a. gott.") == [("E006", "m.a.", "")]


def test_repeated_words(api: reynir_correct.GreynirCorrectAPI) -> None:
    """A name may consist of the same word twice, and 'það það' is seldom a slip"""
    assert codes(api, "Hlauparinn Gout Gout setti met í gær.").isdisjoint({"C001", "C004/w"})
    assert "C001" not in codes(api, "Var það það sem þú vildir segja?")
    assert "C001" in codes(api, "Ég fór fór í búðina.")


def test_words_from_error_corpus(api: reynir_correct.GreynirCorrectAPI) -> None:
    """The list of nonwords from the Icelandic Error Corpus is applied to a word wherever
    it stands, so that words which are right in other contexts are left out of it"""
    for sentence in [
        "Hann var kallaður til fundar í ráðuneytinu.",  # not 'fund'
        "Þetta er gert vegna áforma eigenda hússins.",  # not 'eiganda'
        "Alls voru þar þrír menn.",
        "Þar þarf að koma upp salernum og fleiru.",  # not 'fleira'
        "Ég neita að trúa því.",  # not 'neyta'
    ]:
        assert annotations(api, sentence) == [], sentence
    # A nonword of the list is still corrected
    assert ("afhverju", "af hverju") in corrections(api, "Ég veit ekki afhverju hann fór.")


def test_merged_tokens(api: reynir_correct.GreynirCorrectAPI) -> None:
    """A suggestion for a word that is later merged with others into one token is not
    turned into a correction of that token"""
    assert corrections(api, "Húsið er hægra megin á myndinni.") == []
    assert corrections(api, "Hún starfar í þrúgu- og víniðnaðinum.") == []


def test_double_definite(api: reynir_correct.GreynirCorrectAPI) -> None:
    """P_DOUBLE_DEFINITE is for a demonstrative pronoun that stands with its noun"""
    for sentence, original, suggest in [
        ("Þessi maðurinn er góður.", "Þessi maðurinn", "Þessi maður"),
        ("Ég sá þennan stóra bílinn í gær.", "þennan stóra bílinn", "þennan stóra bíl"),
        ("Sú spurningin hljómaði svona.", "Sú spurningin", "Sú spurning"),
    ]:
        assert ("P_DOUBLE_DEFINITE", original, suggest) in annotations(api, sentence), sentence
    for sentence in [
        "Í þetta skiptið var það Einar sem bauð upp á veitingar.",
        "Þau hjónin fóru á braut.",
        "Eða verður það orðið of seint?",
        "Hann var sigursæll í þessum keppnum.",
        "Lögreglan tók þann kostinn að bíða.",
        "Þá er það metið að viðkomandi hafi ekki heilsu til þess.",
    ]:
        assert "P_DOUBLE_DEFINITE" not in codes(api, sentence), sentence


def test_mood_in_reported_speech(api: reynir_correct.GreynirCorrectAPI) -> None:
    """The subjunctive of a subclause is right within reported speech, and after
    a negated or indefinite antecedent of a relative clause"""
    for sentence in [
        "Hún segir að maðurinn sem komi á morgun sé góður.",
        "Hann telur að ef veðrið verði gott mæti margir.",
        "Ástæðan sé sú að skipin hafi verið bókuð áður en fjöldinn hafi verið samþykktur, segir Gylfi.",
        "Ég þekki engan sem geti þetta.",
        "Ég fer ekki nema hann komi.",
        "Við förum áður en hann komi heim.",
        "Hann beið eftir að hún hafi lokið verkinu.",
    ]:
        assert not any(code.startswith("P_MOOD") for code in codes(api, sentence)), sentence
    for sentence, code, original, suggest in [
        ("Maðurinn sem komi á morgun er góður.", "P_MOOD_REL", "komi", "kemur"),
        ("Ég fer ef hann komi.", "P_MOOD_COND", "komi", "kemur"),
        ("Ef hann sé góður þá fer ég.", "P_MOOD_COND", "sé", "er"),
        ("Hann fór eftir að hún hafi komið.", "P_MOOD_TEMP/w", "hafi", "hefur"),
        ("Það verður gaman þegar hann komi heim.", "P_MOOD_TEMP/w", "komi", "kemur"),
    ]:
        assert (code, original, suggest) in annotations(api, sentence), sentence


def test_mood_of_other_words(api: reynir_correct.GreynirCorrectAPI) -> None:
    """A word that the parser took for a verb in the subjunctive may be a noun, or
    another form of a verb"""
    for sentence in [
        "Má taka ummælin um Sigmar sem dæmi um einmitt slíkt.",
        "Ef svo ólíklega færi að þeir kæmust í umspilið þá væri það gott.",
        "Ef ráðist er gegn Alþingi geta viðurlög orðið þyngri.",
        "Félagið hefur þegar samþykkt tilboð um að fá hann á láni í janúar.",
    ]:
        assert not any(code.startswith("P_MOOD") for code in codes(api, sentence)), sentence


def test_mood_after_concessive_and_result_conjunctions(api: reynir_correct.GreynirCorrectAPI) -> None:
    """'þó' is an adverb as well as a conjunction, 'enda' takes the indicative,
    and so does a clause of result that begins with 'svo'"""
    for sentence in [
        "Ljóst er þó að stóri örlagavaldurinn verður veðurspáin.",
        "Hann segir þó að önnur hætta kunni að vera fyrir hendi.",
        "Hann kom, enda hefur hann gaman af þessu.",
        "En síminn minn var inni í svefnherbergi svo ég komst ekki til baka.",
        "Hún var veik svo að hún kom ekki.",
        "Málið vatt svo upp á sig og fjölgaði í hópi aðstandenda.",
    ]:
        assert not any(code.startswith("P_MOOD") for code in codes(api, sentence)), sentence
    for sentence, original, suggest in [
        ("Hún kom þótt hún var veik.", "var", "væri"),
        ("Þó að hann fékk verðlaun var hann óánægður.", "fékk", "fengi"),
        ("Þrátt fyrir að hann er veikur kom hann.", "er", "sé"),
        # The auxiliary verb 'hafa', not 'hefja'
        ("Þrátt fyrir að Ísrael hefur ekki stjórnarskrá hefur ríkið grunnlög.", "hefur", "hafi"),
    ]:
        assert ("P_MOOD_ACK", original, suggest) in annotations(api, sentence), sentence


def test_vera_að_with_verbs_of_activity(api: reynir_correct.GreynirCorrectAPI) -> None:
    """'Vera að' with a verb of activity is how the language tells of what is going
    on. P_VeraAð is for verbs of state and for 'vera að' with an adverb of success."""
    for sentence in [
        "Kristín er að skrifa bréf.",
        "Við erum núna að opna gáma sem eru komnir hingað.",
        "Ég er að fara að banka á dyrnar hjá dómurunum.",
        "Ég er ekki að halda því fram að hann komi.",
        "Mikilvægt er að skilja þetta.",
        "Okkar hlutverk er að skilja þær þarfir og aðstoða þá.",
        "Með því að innleiða skýr viðmið erum við að styrkja grunn náttúruverndar á Íslandi.",
        "Hvernig er þá hægt að borða, klæða sig og allt það?",
    ]:
        assert "P_VeraAð" not in codes(api, sentence), sentence
    for sentence, original, suggest in [
        ("Ég er ekki að skilja þetta.", "er ekki að skilja þetta", "skil þetta ekki"),
        ("Við erum að sjá meiri hörku en áður.", "erum að sjá", "sjáum"),
        ("Kristín er að skrifa vel.", "er að skrifa", "skrifar"),
        ("Við erum að standa okkur vel.", "erum að standa", "stöndum"),
        # The form of 'vera' that the infinitive goes with, not the first one of the sentence
        ("Við erum með lögreglu þarna og erum að sjá hvað við getum gert.", "erum að sjá", "sjáum"),
    ]:
        assert ("P_VeraAð", original, suggest) in annotations(api, sentence), sentence


def test_number_of_verb(api: reynir_correct.GreynirCorrectAPI) -> None:
    """P_NT_ÍTölu is for a verb that is not in the number of its subject, where the
    subject is clearly in the singular or the plural and the verb is clearly a verb"""
    for sentence in [
        # Singular nouns joined by 'og' may have a verb in the singular
        "Rooney bætti við að mikil ró og sjálfstraust ríkti á æfingasvæðinu.",
        "Söngkonan og Íslandsvinurinn Bonnie Tyler er látin, 75 ára að aldri.",
        "Skapa þarf umhverfi þar sem kennarar og annað fagfólk fær svigrúm.",
        # A name with the form of a plural
        "Samkaup er dótturfélag Dranga.",
        # A number
        "Fjörutíu og einn Íslendingur er 100 ára og eldri.",
        # Not verbs: a noun, an infinitive, a preposition
        "Víða snjókoma fyrir norðan, en þurrt og bjart veður um landið sunnanvert.",
        "Í byrjun mánaðarins sagðist hann hafa beðist afsökunar en viljað rýma til fyrir yngri leikmönnum.",
        "Ekki hræðast að blanda saman áferðum.",
        # The subject follows the verb
        "Kökurnar sem fara út í ísinn bakar Phil sjálfur í búðinni.",
        "En fáum hefur eflaust dottið í hug að slíkar auðlindir sé að finna á Grænlandi.",
    ]:
        assert "P_NT_ÍTölu" not in codes(api, sentence), sentence
    for sentence, original, suggest in [
        ("Hundarnir er úti.", "er", "eru"),
        ("Engir sambærilegir hlutir væri notaðir í starfsemi bílaleigunnar.", "væri", "væru"),
        ("Umræðan um brot mannsins komu upp á yfirborðið.", "komu", "kom"),
        ("Hækkun á virðisaukaskatti munu hafa afdrifaríkar afleiðingar.", "munu", "mun"),
        ("Ég og þú er vinir.", "er", "erum"),
        ("Fleiri en einn slasaðist í árekstrinum.", "slasaðist", "slösuðust"),
    ]:
        assert ("P_NT_ÍTölu", original, suggest) in annotations(api, sentence), sentence


def test_case_after_preposition(api: reynir_correct.GreynirCorrectAPI) -> None:
    """P_NT_FsMeðFallstjórn is for a simple noun phrase in the wrong case after a
    preposition. The parser has this reading for much else, where it finds no other."""
    for sentence in [
        # A conjunction, a particle of a verb, a verb
        "Hann sagði í dag að Jón Gnarr hefði fengið greitt fyrir innslagið.",
        "Fyrir nokkrum árum bjó ég til síðuna og byrjaði að selja.",
        "Ég lifði sjálf af flóðið og missti systur mína í því.",
        "Til stóð að vísa honum úr landi.",
        "Þeytið þangað til áferðin er eins og léttþeyttur rjómi.",
        # Names of places and companies
        "Hún ræddi myndina á miklu þingi stjörnufræðinga í Atlanta í Bandaríkjunum.",
        "Í tilkynningu frá Esja Legal kemur þetta fram.",
        # The time of day
        "Viðvörunin stendur skemur yfir, frá fjögur í nótt til átta í fyrramálið.",
        "Áföll geta lagst á líkamann og í hennar tilviki birtist þetta í eyrunum.",
    ]:
        assert "P_NT_FsMeðFallstjórn" not in codes(api, sentence), sentence
    for sentence, original, suggest in [
        ("Leiknum var frestað vegna rigningu.", "rigningu", "rigningar"),
        ("Leiknum var frestað vegna mikla rigningu.", "mikla rigningu", "mikillar rigningar"),
        ("Hann var rekinn úr starf.", "starf", "starfi"),
        ("Bankinn boðar til fréttamannafundur í dag.", "fréttamannafundur", "fréttamannafundar"),
        ("Lögreglan hafði afskipti af einstakling í gærkvöldi.", "einstakling", "einstaklingi"),
    ]:
        assert ("P_NT_FsMeðFallstjórn", original, suggest) in annotations(api, sentence), sentence


def test_reflexive_pronoun_after_preposition(api: reynir_correct.GreynirCorrectAPI) -> None:
    """'til sýn' is a misspelling of the reflexive pronoun, not the noun 'sýn' in the wrong case"""
    result = api.correct("Hún fór heim til sýn.")
    assert annotations(api, "Hún fór heim til sýn.") == [("P_NT_FsMeðFallstjórn", "sýn", "sín")]
    assert result.sentences[0].corrected_str(apply_annotations=True) == "Hún fór heim til sín."
    # The noun in the right case is left alone
    assert annotations(api, "Hann beið eftir góðri sýn.") == []


def test_capitalization(api: reynir_correct.GreynirCorrectAPI) -> None:
    """Z002 is for a word that is to have a capital letter: not for a word after a
    colon, where the capital is optional, nor for a word that is also a name"""
    for sentence in [
        # After a colon (ritreglur, 1.2.1)
        "Ég þarf að kaupa þrennt: mjólk, brauð og smjör.",
        "Markmiðið er skýrt: að halda verðbólgu niðri.",
        # A title, in lower case although it is derived from 'Alþingi' (ritreglur, 1.3.2)
        "Halla Logadóttir, alþingismaður og frambjóðandi, birti mynd í dag.",
        # Also the name of a company
        "Hún leiðir viðskiptaþróun félagsins.",
    ]:
        assert not codes(api, sentence) & {"Z001", "Z002"}, sentence
    for sentence, original, suggest in [
        ("Lögreglumaður svaraði: „það held ég ekki, vinur.“", "það", "Það"),
        ("þetta er ekki rétt.", "þetta", "Þetta"),
        ("Hann fór til ástralíu í fyrra.", "ástralíu", "Ástralíu"),
        ("Á íslandi búa margir demókratar.", "íslandi", "Íslandi"),
        ("Á íslandi búa margir demókratar.", "demókratar", "Demókratar"),
        # The name of a party and of a place, hardly ever common nouns
        ("Hann er þingmaður sjálfstæðisflokksins.", "sjálfstæðisflokksins", "Sjálfstæðisflokksins"),
        ("Þar eru stúdentaíbúðir í vatnsmýrinni við Aragötu.", "vatnsmýrinni", "Vatnsmýrinni"),
    ]:
        assert ("Z002", original, suggest) in annotations(api, sentence), sentence
    # The follower of a political movement is in lower case
    assert ("Z001", "Sósíalista", "sósíalista") in annotations(api, "Oddviti Sósíalista í borginni tók til máls.")
