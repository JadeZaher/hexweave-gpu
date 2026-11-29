# Pair set revision 2026-11-29

Review fixes to `datasets/rubric/minimal_pairs.jsonl` (240 items, 40 per family, story/wiki split per family unchanged).

Aims: no item whose bad side a careful reader could defend; no item whose good side is incoherent; completion bad sides end in a content word, not a bare function word (which tested only a function-word bigram cue).

Every rewrite passes `scripts/honey_pairs_check.py` (vocabulary, length within 2 bytes, differing-word frequency ratio within 4.7, run with `--ratio-limit 4.7`). All 160 items of agreement, reference, cause_effect and contrast, and the completion bad sides, were read in full; items not listed were judged sound. Word_order was out of scope. Soft spots left as they are: agreement `ag22` (`It were`, a regional form; every replacement of `was` or `are` failed the frequency ratio, was/are 6.6) and the contrast items whose bad side is a plain opposite.

| family | items rewritten |
|---|---|
| word_order | 0 |
| agreement | 2 |
| reference | 16 |
| cause_effect | 11 |
| contrast | 4 |
| completion | 26 |
| total | 59 |

Context is shown only where it changed.

| id | field | old | new |
|---|---|---|---|
| ag05 | good | ` There are many red flowers there.` | ` There is one red flower there.` |
| ag05 | bad | ` There is many red flowers there.` | ` There are one red flower there.` |
| ag33 | good | ` The people are mostly farmers .` | ` The farmers are mostly poor .` |
| ag33 | bad | ` The people is mostly farmers .` | ` The farmers is mostly poor .` |
| ce11 | bad | ` lost the game.` | ` left the game.` |
| ce13 | bad | ` hid from her.` | ` sat on her.` |
| ce17 | bad | ` stood still.` | ` woke up.` |
| ce19 | bad | ` had nothing to eat.` | ` had a lot of rain.` |
| ce20 | bad | ` was mad.` | ` was sick.` |
| ce25 | bad | ` flew far away.` | ` bit his hand.` |
| ce28 | good | ` went up .` | ` became scarce .` |
| ce28 | bad | ` went down .` | ` became cheap .` |
| ce31 | bad | ` were built .` | ` were safe .` |
| ce33 | bad | ` lost the title .` | ` sold the title .` |
| ce37 | good | ` built a new one .` | ` built a good one .` |
| ce37 | bad | ` sold the old one .` | ` built a bad one .` |
| ce38 | good | ` built a new school .` | ` needed many rooms .` |
| ce38 | bad | ` closed the school .` | ` needed few rooms .` |
| ct01 | bad | ` cold and bright.` | ` cold and dark.` |
| ct08 | bad | ` slow and sad.` | ` long and quiet.` |
| ct18 | context | `Rosa did not win the race, but she was still` | `Rosa did not win the race, but she ran very well, so she was` |
| ct32 | bad | ` low and sandy .` | ` flat and sandy .` |
| rf03 | bad | ` road smelled so sweet.` | ` moon smelled so sweet.` |
| rf07 | bad | ` bridge to her teacher.` | ` weather to her teacher.` |
| rf08 | bad | ` kite in his pocket.` | ` moon in his pocket.` |
| rf10 | bad | ` boy some food.` | ` door some food.` |
| rf11 | context | `Jack built a house out of blocks. When he was done, he looked at the` | `Jack built a house out of blocks. When he was done, he knocked down the` |
| rf11 | good | ` house with a smile.` | ` house and laughed.` |
| rf11 | bad | ` road with a smile.` | ` wind and laughed.` |
| rf12 | context | `Kate has a brother named Max. He is older than Kate, and everyone says` | `Kate has a brother named Max. He is older than Kate, so she calls him her` |
| rf12 | good | ` Max likes to read.` | ` big brother.` |
| rf12 | bad | ` Sam likes to read.` | ` big sister.` |
| rf19 | bad | ` Dan before bed.` | ` milk before bed.` |
| rf21 | context | `Dad made a pot of soup for dinner. Everyone said the` | `Dad made a pot of soup for dinner. Everyone ate the` |
| rf21 | good | ` soup was very good.` | ` soup and smiled.` |
| rf21 | bad | ` rain was very good.` | ` rain and smiled.` |
| rf24 | context | `Rosa had a pretty blue dress. For the party she wore the` | `Rosa had a pretty blue dress. Every Friday she wore the` |
| rf26 | bad | ` coin on the table.` | ` rain on the table.` |
| rf28 | bad | ` house often floods .` | ` word often floods .` |
| rf29 | bad | ` bridge attracts visitors .` | ` word attracts visitors .` |
| rf31 | bad | ` theater employed many workers .` | ` rainbow employed many workers .` |
| rf35 | bad | ` window was opened in 1890 .` | ` weather was opened in 1890 .` |
| rf37 | bad | ` palace is open to all .` | ` pillow is open to all .` |
| rf40 | bad | ` river became very popular .` | ` week became very popular .` |
| cp01 | bad | ` stars come when.` | ` stars come lived.` |
| cp03 | bad | ` smile on her each.` | ` smile on her moved.` |
| cp04 | bad | ` song for the then.` | ` song for the tried.` |
| cp05 | bad | ` park to than.` | ` park to wanted.` |
| cp07 | bad | ` sing a than.` | ` sing a liked.` |
| cp08 | bad | ` good while.` | ` good added.` |
| cp09 | bad | ` after.` | ` asked.` |
| cp10 | bad | ` old then.` | ` old loved.` |
| cp11 | bad | ` before.` | ` turned.` |
| cp13 | bad | ` grow because.` | ` grow looked.` |
| cp15 | bad | ` when.` | ` called.` |
| cp17 | bad | ` before.` | ` scored.` |
| cp18 | bad | ` when.` | ` smiled.` |
| cp19 | bad | ` than.` | ` agreed.` |
| cp20 | bad | ` than.` | ` shared.` |
| cp21 | bad | ` sweep the soon.` | ` sweep the served.` |
| cp22 | bad | ` young than.` | ` young named.` |
| cp24 | bad | ` letter to her because.` | ` letter to her decided.` |
| cp28 | bad | ` before .` | ` started .` |
| cp29 | bad | ` most .` | ` stated .` |
| cp30 | bad | ` most .` | ` caused .` |
| cp31 | bad | ` before .` | ` reached .` |
| cp33 | bad | ` until .` | ` joined .` |
| cp35 | bad | ` each .` | ` ended .` |
| cp38 | bad | ` each .` | ` noted .` |
| cp40 | bad | ` both .` | ` opened .` |
