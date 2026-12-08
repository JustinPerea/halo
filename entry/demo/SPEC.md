# Demo build spec

The public demo is to be built in Lovable from this spec. The local prototype in this folder (`server.py`,
`static/`) is the reference: same screens, same states, same API. Run it with
`python demo/server.py --placeholder-bank` (or `--bank RUN/banks/heldout.json` once the teacher's bank exists).

## What it does

The viewer picks a character, picks one of that character's scenes, picks a feeling and sets its strength. Then
they read two lines for that scene side by side: one from the base model and one from the fine-tuned model.

## Content rules

- Characters, places, scenes and every sentence of the note come from the generator's bank, through the API.
  The page holds no character text of its own.
- Until the teacher's bank exists, the bank is the mock bank, and the page shows the placeholder badge.
- The feeling names and strength words are the protocol's: happiness, sadness, stress, irritation, guilt, shame,
  pride; none, slight, mild, moderate, strong.
- UI wording is short and factual, in sentence case. Every string the page shows is listed under Screens.

## Screen (one page, top to bottom)

1. **Header.** Title "Feeling strength". One line: "Pick a character, set how strongly they feel, and compare
   two models' lines." Placeholder badge, shown when `meta.bank.placeholder` is true: "Placeholder bank:
   generated stand-in words, not the final characters."
2. **Character.** A radio group of cards, each showing the name and, below it, the role (`/api/characters`).
3. **Scene.** A radio group of cards for the chosen character: "With {listener}", and below it "{place} · scene
   {seed}" (`/api/scenes`). Before a character is picked, the group shows "Pick a character first."
4. **Feeling.** A radio group of chips, one per feeling.
5. **Strength.** A five-step slider labelled "Strength", with the five words under its track. Below it: "{word} ·
   from the scene: {from_scene}". `from_scene` is the strength the rules give that feeling in the scene, from
   `/api/note`.
6. **Actions.** "Write lines" (primary) and "Write another" (secondary: the same choices with the next draw).
   Both are disabled until a character, scene and feeling are chosen, and while a request runs. "Write another"
   also stays disabled until the first line.
7. **Lines.** Two panels of equal width, side by side, stacked below 640 px wide.
   - **Base model.** The line, then "{speaker} to {listener} · {feeling} {strength} · {seconds} s".
   - **Fine-tuned.** "Not trained yet." with "This side fills in once the adapter exists."
8. **Note.** A collapsed disclosure, "Note sent to the model", holding the note text.
9. **Footer.** "Base: {model} at {revision 8 chars}. Sampling as the eval: temperature {t}, top-p {p}." Then
   "Lines are model output and can be odd or wrong."

## States of a line panel

| State | Shows |
| --- | --- |
| empty | "No line yet." (muted) |
| loading | Two skeleton bars and "Writing…"; the panel is an `aria-live="polite"` region |
| ok | The line text (an empty reply shows "(empty reply)") and the meta line |
| error | "No line: {error}" (muted) |
| not_trained | "Not trained yet." (tuned panel only, until `tuned.status` is `ok`) |

## API

Every response is JSON. Errors are `{"error": "..."}` with status 400 (bad input) or 500 (model failure).

| Call | Returns |
| --- | --- |
| `GET /api/meta` | `bank {placeholder, sources}`, `feelings[]`, `strengths[]`, `base {model, revision}`, `tuned {status}`, `generation {temperature, top_p, top_k, max_tokens}` |
| `GET /api/characters` | `[{id, name, role}]` |
| `GET /api/scenes?character=ID` | `[{seed, listener, place, topic}]`: the character's first six scenes in the explore namespace |
| `GET /api/note?character&seed&feeling&strength` | `{note, from_scene}` |
| `POST /api/line {character, seed, feeling, strength, draw}` | `{request {from_scene, set, speaker, listener, place}, note, base {status, line, raw, seconds}, tuned {status[, line, raw, seconds]}}` |

`draw` is 0 for "Write lines" and goes up by one for each "Write another". The sampling seed is a hash of the
five fields, so the same choices give the same line. For the hosted demo, the API runs where the models are served.
The base model is Qwen/Qwen3-4B-Instruct-2507 at the revision the training config pins. The fine-tuned model is
that base with the entry's LoRA adapter. Both use the eval's sampling settings (`entry/eval/eval_settings.json`).
Lovable builds only the page. Which host serves the API is not settled here.

## Design

- Colours: the tokens in `static/styles.css`, light and dark. Every text pair meets 4.5:1 and every control
  boundary 3:1 (`access:contrast.text-aa`, `access:contrast.nontext-aa`). `entry/tests/test_demo.py` checks them.
- Type: system faces, body 16 px at line height 1.45, measure at most 65 characters
  (`typeface:size.web-body-butterick`, `typeface:leading.butterick-120-145`, `typeface:measure.butterick-45-90`).
- Spacing: steps of 4, 8, 12, 16, 24, 32 and 48 px (`spacing:scale.base-unit-count`, `spacing:scale.primer`).
- Targets: every control is at least 44 px tall (`access:target.enhanced-44`; AA needs 24, `access:target.min-24`).
- Surfaces: panels and options are set apart by a tonal fill and a 1 px border
  (`elevation:separation.survey-no-numeric-rule`). No coloured bar down a card's left edge.
- Focus: a 2 px outline in the accent colour, offset 2 px (`states:wcag.focus`, `access:focus.visible`).
- Slider: the native range input, so arrow, Home and End keys work (`behavior:slider.keyboard.apg`). A click on
  the track sets it without dragging (`access:pointer.dragging`, `access:pointer.dragging-alternatives`).
- Motion: springs only, no stock easing curves (`static/spring.js`). A spring is set by duration and bounce,
  using `motion:apple.spring-model`. Opacity uses bounce 0; position may overshoot (`motion:spring.m3-semantics`).
  - A new line or scene list arrives with an 8 px rise (duration 0.45 s, bounce 0.15) and a fade (0.3 s,
    bounce 0).
  - After the slider is released, the strength word settles with a scale from 0.9 (0.35 s, bounce 0.3).
    Bounce at the end of a gesture follows `motion:apple.spring-guidance`.
  - With `prefers-reduced-motion: reduce`, only the fade runs (`access:material.reduced-motion-transitions`,
    `access:web.media-features`).
- Model output: the footer says lines can be odd or wrong, and "Write another" retries
  (`aitrust:apple.genai-hallucination`, `aitrust:apple.genai-control`).
