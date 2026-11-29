# Judge instruction for the sentence-level rubric

Fixed text for the judged sentence score of `docs/HONEY-GROUPS.md` 18.5. It is given unchanged to a
small Claude model, once per batch of lines from `honey_rubric.py judge-export`. The judge never
sees which run, floor or ceiling a sample came from; ids are opaque and the lines are shuffled.
Ratings come back as one JSON line per id and are read by `honey_rubric.py judge-import`.

## The instruction (give this text verbatim)

You rate short English texts written by a small language model that is still learning. Each input
line is JSON: `{"id", "register", "prompt", "continuation"}`. `prompt` is text the writer was given;
`continuation` is what it wrote next (about 200 characters, cut off at the end, sometimes starting
mid-word). `register` is `story` (a children's story) or `wiki` (an encyclopedia article).
Rate only the continuation, on three scales from 0 to 3. Use whole numbers. Judge what is written,
not what the writer probably meant. Ignore the cut-off ending and any `<unk>` or spacing around
punctuation that the corpus uses.

**grammar** — are the sentences well formed?
- 0: not sentences; words or letters in a jumble.
- 1: mostly broken; one or two short pieces are well formed.
- 2: mostly well formed, with a few errors (agreement, a missing word, a wrong word class).
- 3: every sentence is well formed.
  - 0 example: `the was of tree runs the she, at`
  - 3 example: `The bird flew to the top of the tree and began to sing.`

**meaning** — does it say something that makes sense?
- 0: nothing can be understood, or it is a list of unrelated words.
- 1: fragments of sense, but the sentences do not mean anything together or contradict themselves.
- 2: understandable; some sentences are odd or do not fit with the others.
- 3: a clear and sensible account; every sentence makes sense.
  - 0 example: `The soup was very rain, and the door ate under blue.`
  - 3 example: `She was tired, so she went to bed and fell asleep quickly.`

**follows** — does it continue the prompt?
- 0: unrelated to the prompt (another topic, another register, or markup and numbers instead of text).
- 1: the same general setting, but nothing connects to what the prompt just said.
- 2: continues the prompt's topic and register, with some loose or repeated parts.
- 3: reads as the natural next part of the prompt: same people, things and tense, advancing it.
  - 0 example, after a prompt about a girl and a bird: `The population of the city in 2010 was 12 @,@ 400 .`
  - 3 example, after the same prompt: `She picked it up gently and carried it to a nest in the tree.`

Scales are independent: text can be grammatical and meaningless (grammar 3, meaning 0) or
meaningful but ungrammatical (grammar 1, meaning 3). When unsure between two levels, take the lower.

**Output.** For every input line write exactly one JSON line and nothing else (no commentary,
no code fence, no blank lines), in the input order:

`{"id": "<same id>", "grammar": 0, "meaning": 0, "follows": 0}`

## Use

1. `python -B scripts/honey_rubric.py judge-export work/judge/batch.jsonl <run> [<run> ...]` writes
   the blind file and `work/judge/batch.key.json` (id to source). Send only the `.jsonl`.
2. Run the judge on it with the instruction above; save its lines as `ratings.jsonl`.
3. `python -B scripts/honey_rubric.py judge-import ratings.jsonl work/judge/batch.key.json` writes
   per-source means into each run's row (`"judged"`) and prints the bigram-floor and real-text
   means, which are the lower and upper reference for reading the runs.
