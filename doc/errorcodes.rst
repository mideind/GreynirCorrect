.. _errorcodes:

Error codes
=================

New error codes are frequently added, as the tool is still a work in progress.
Error codes are documented in the code as soon as they are added.

Errors codes can have ``_w`` attached, which indicates the annotation should only be reported as a warning.

For categories retrieved from Ritmyndir, see `here <https://bin.arnastofnun.is/gogn/storasnid/ritmyndir/>`__.
Other categories currently covered are:


+------------+----------------------------------------------------------------------------------------------+
| | Error code                          | Description                                                       |
+------------+----------------------------------------------------------------------------------------------+
|| ``A001``  |  Abbreviation corrected.                                                                     |
+------------+----------------------------------------------------------------------------------------------+
|| ``A002``  |  Token corrected as an acronym.                                                              |
+------------+----------------------------------------------------------------------------------------------+
|| ``C001``  |  Duplicated word removed. Should be corrected.                                               |
+------------+----------------------------------------------------------------------------------------------+
|| ``C002``  |  Wrongly compounded words split up. Should be corrected.                                     |
+------------+----------------------------------------------------------------------------------------------+
|| ``C003``  |  Wrongly split compounds united. Should be corrected.                                        |
+------------+----------------------------------------------------------------------------------------------+
|| ``C004``  |  Duplicated word marked as a possible error. Should be pointed out but not deleted.          |
+------------+----------------------------------------------------------------------------------------------+
|| ``C005``  |  Possible split compound, depends on meaning/PoS chosen by parser.                           |
+------------+----------------------------------------------------------------------------------------------+
|| ``C006``  |  A part of a compound word is wrong.                                                         |
+------------+----------------------------------------------------------------------------------------------+
|| ``C007``  |  A multiword compound such as "skóla-og frístundasvið" with merged first parts split up.     |
+------------+----------------------------------------------------------------------------------------------+
|| ``E001``  |  Unable to parse sentence. This means that the sentence does not conform to GreynirCorrect's |
||           |  built-in grammar rules. Either the sentence is grammatically deficient, or it is correct    |
||           |  but the grammar doesn't cover its structure.                                                |
+------------+----------------------------------------------------------------------------------------------+
|| ``E004``  |  The sentence is probably not in Icelandic.                                                  |
+------------+----------------------------------------------------------------------------------------------+
|| ``E005``  |  The sentence is long, 30 words or more, and might be split up.                              |
+------------+----------------------------------------------------------------------------------------------+
|| ``E006``  |  An abbreviation that should be written out in formal text ('t.d.' > 'til dæmis'). Given for |
||           |  abbreviations of adverbs, prepositions, conjunctions and phrases, which have one form when  |
||           |  written out; not for acronyms ('ESB') or abbreviated nouns ('kr.', 'hf.').                  |
+------------+----------------------------------------------------------------------------------------------+
|| ``E007``  |  The sentence contains exclamation marks, inappropriate in formal text.                      |
+------------+----------------------------------------------------------------------------------------------+
|| ``N001``  |  Wrong quotation marks.                                                                      |
+------------+----------------------------------------------------------------------------------------------+
|| ``N002``  |  Three periods should be an ellipsis. A warning is given.                                    |
+------------+----------------------------------------------------------------------------------------------+
|| ``N003``  |  Informal combination of punctuation marks (??!!). A warning is given.                       |
+------------+----------------------------------------------------------------------------------------------+
|| ``P_xxx`` |  Phrase error codes. Description for each type is provided within error annotations.         |
||           |  Among them:                                                                                 |
||           |  ``P_NT_Gagnkvæmt``: the first part of the reciprocal pronoun in the case of the             |
||           |  object, not of the subject ('hjálpuðu hvorum öðrum' > 'hvor öðrum'). A warning.             |
||           |  ``P_NT_GagnkvæmtFs``: a preposition in front of the reciprocal pronoun, not between         |
||           |  its parts ('töluðu við hvorn annan' > 'hvor við annan'). A warning.                         |
||           |  ``P_MISSING_WORD``: a phrase that is usually written with a word which is not there         |
||           |  ('á eigin spýtur' > 'upp á eigin spýtur'). A warning.                                       |
||           |  ``P_MOOD_ACK``, ``P_MOOD_PURP``: the indicative where the subjunctive is usual, after       |
||           |  'þótt', 'þrátt fyrir að' and 'til þess að'. ``P_MOOD_COND``, ``P_MOOD_REL``,                |
||           |  ``P_MOOD_TEMP``: the subjunctive after 'ef', 'sem' and 'þegar'. The latter three are not    |
||           |  given in reported speech, where the subjunctive is right in every subordinate clause.       |
||           |  ``P_NT_ÍTölu``: the verb is not in the number of its subject. ``P_NT_FsMeðFallstjórn``: the |
||           |  wrong case after a preposition. Both are given only where the words can not be read in      |
||           |  another way (the subject is surely singular or plural; the noun phrase is a simple one).    |
||           |  The nominative after 'um' is also found where 'um' can be read as an adverb ('Bókin er um   |
||           |  hestur' > 'hest'), but not with a quantity, where it means 'approximately' ('Þetta er um    |
||           |  helmingur').                                                                                |
||           |  ``P_NT_UmÁnAð``: 'að' is missing after 'um', in front of an infinitive or a clause          |
||           |  ('Ákvörðun um veita leyfi', 'Lögin kveða á um munurinn megi ekki vera meiri' > 'um að').    |
||           |  ``P_NT_ÍTölu`` is also given where two persons joined by 'og' have a verb in the singular   |
||           |  ('Jón og Gunna fór heim' > 'fóru'). For two nouns it is a warning, ``P_NT_ÍTölu/w``, since  |
||           |  the singular is common where the two are thought of as one ('Mikil ró og friður ríkti' >    |
||           |  'ríktu').                                                                                   |
||           |  ``P_PRED_AGREEMENT``: an adjective or a participle with 'vera' or 'verða' is not in the     |
||           |  gender and number of the subject ('Stefnan var tekinn' > 'tekin'). Given only where the     |
||           |  gender and number of the subject are certain.                                               |
||           |  ``P_NT_Sambeyging``: a determiner ('þessi', 'hinn', 'enginn', 'báðir', 'nokkur') is not in  |
||           |  the gender, number and case of the noun that it stands with ('á þessu tímapunkti' >         |
||           |  'þessum'). ``P_NT_Einkunn`` is for a pronoun that differs from its noun in case only.       |
||           |  ``P_DOUBLE_DEFINITE``: a noun with the article right after 'sá' or 'þessi' ('þessi maðurinn'|
||           |  > 'þessi maður').                                                                           |
||           |  ``P_VeraAð``: 'vera að' with a verb of state or opinion ('ég er ekki að skilja þetta' > 'ég |
||           |  skil þetta ekki'). Not given for verbs of activity.                                         |
+------------+----------------------------------------------------------------------------------------------+
|| ``S001``  |  Common errors that cannot be interpreted as other words. Should be corrected.               |
+------------+----------------------------------------------------------------------------------------------+
|| ``S002``  |  Less common errors that cannot be interpreted as other words.                               |
||           |  Corrections should possibly only be suggested.                                              |
+------------+----------------------------------------------------------------------------------------------+
|| ``S003``  |  Erroneously formed words. Should be corrected.                                              |
+------------+----------------------------------------------------------------------------------------------+
|| ``S004``  |  Rare word, a more common one has been substituted.                                          |
+------------+----------------------------------------------------------------------------------------------+
|| ``S005``  |  A word was corrected and then merged with others into one token (a name, an amount), so that|
||           |  the annotation of the word itself was lost. A generic message is given, with the original   |
||           |  text and the corrected one.                                                                 |
+------------+----------------------------------------------------------------------------------------------+
|| ``T001``  |  Taboo word usage warning, with suggested replacement.                                       |
+------------+----------------------------------------------------------------------------------------------+
|| ``U001``  |  Unknown word. Nothing more is known. Cannot be corrected, only pointed out.                 |
+------------+----------------------------------------------------------------------------------------------+
|| ``V001``  |  Single words not conforming to a particular tone of voice, with suggested                   |
||           |  replacements.                                                                               |
+------------+----------------------------------------------------------------------------------------------+
|| ``V002``  |  Phrases or grammatical patterns not conforming to a particular tone of voice, with          |
||           |  suggested replacements.                                                                     |
+------------+----------------------------------------------------------------------------------------------+
|| ``W001``  |  Spelling suggestion. Replacement suggested.                                                 |
+------------+----------------------------------------------------------------------------------------------+
|| ``W002``  |  Spelling suggestion. A list of suggestions is given.                                        |
+------------+----------------------------------------------------------------------------------------------+
|| ``Y001``  |  Style warning for word.                                                                     |
+------------+----------------------------------------------------------------------------------------------+
|| ``Z001``  |  Word should begin with a lowercase letter.                                                  |
+------------+----------------------------------------------------------------------------------------------+
|| ``Z002``  |  Word should begin with an uppercase letter. Not given for a word after a colon, where a     |
||           |  capital is optional, unless direct speech begins there.                                     |
+------------+----------------------------------------------------------------------------------------------+
|| ``Z003``  |  Month name should begin with a lowercase letter.                                            |
+------------+----------------------------------------------------------------------------------------------+
|| ``Z004``  |  Numbers should be written in lowercase ('24 milljónir').                                    |
+------------+----------------------------------------------------------------------------------------------+
|| ``Z005``  |  Amounts should be written in lowercase ('24 milljónir króna').                              |
+------------+----------------------------------------------------------------------------------------------+
|| ``Z006``  | Acronyms should be written in uppercase ('RÚV').                                             |
+------------+----------------------------------------------------------------------------------------------+

