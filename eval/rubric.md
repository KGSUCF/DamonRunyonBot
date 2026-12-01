# Read-through rubric

Score each generated story 1–5 on the four tells that a script can't check. The
automatic checks (`eval/check_style.py`) cover contractions, tense, modern slang,
copying, nicknames and length.

**Success mark:** the fine-tuned model averages **at least 3.5** across the four
criteria, and clearly beats the base model on the same premises.

## 1. Bystander narrator
The narrator tells the story but isn't its hero: he's dragged along, overhears,
or gets the tale secondhand.

| Score | Anchor |
|---|---|
| 5 | Narrator is plainly a bystander throughout; the action belongs to others. |
| 3 | Mostly a bystander, but makes one or two plot-driving choices. |
| 1 | Narrator is the protagonist, or the story is told in the third person. |

## 2. Mock-formal politeness
The dialogue and narration put elaborate, overly courteous phrasing on rough
subjects: "I will be greatly obliged," "more than somewhat," "a party by the name of."

| Score | Anchor |
|---|---|
| 5 | Consistent throughout, used for comic effect, never modern-casual. |
| 3 | Present in places, with stretches of plain or modern-sounding talk. |
| 1 | Absent; the characters talk like modern people. |

## 3. Ironic twist
The ending turns the situation around: fate, a con, or a kind act rewarded or punished,
set up earlier but not telegraphed.

| Score | Anchor |
|---|---|
| 5 | A real reversal, set up fairly and landing in the last lines. |
| 3 | A mild turn, or one that is obvious well before the end. |
| 1 | No twist; the story simply stops or ends as expected. |

## 4. Believability: "would I believe Runyon wrote this?"
Overall voice, slang of the 1930s, Broadway setting, guys and dolls, rhythm.

| Score | Anchor |
|---|---|
| 5 | Could pass as a lesser-known Runyon story. |
| 3 | Clearly imitating Runyon; good passages, but noticeable slips. |
| 1 | Generic prose with a few Runyon words sprinkled in. |

## Score sheet

| Story | Model | Bystander | Politeness | Twist | Believability | Average | Notes |
|---|---|---|---|---|---|---|---|
| t1 | base | | | | | | |
| t1 | fine-tuned | | | | | | |
