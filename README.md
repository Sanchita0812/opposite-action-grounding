# Detecting Missing Expected Events in Temporal Grounding with Opposite-Action Videos

Research code for refusal in video temporal grounding: when a model is asked to find a moment that is not in the
video, does it say so, and does that decision follow what the model itself sees?

Bibhor Puhan, Sanchita Kiran, Shubhankar Mahanta, and Satwik Sai Prakash Sahoo

## The test

A temporal grounder takes a video and a sentence ("a person opens the door") and returns the start and end of that
moment. Benchmarks usually assume the moment is there. We keep one human-written Charades-STA query fixed and show it
on four real videos:

| Video | What it shows | Right answer |
|---|---|---|
| own | the video the query was written for | a time span |
| random | an unrelated video | decline |
| same object | the same object handled in other ways | decline |
| opposite action | only the opposite action ("closes the door") | decline |

Absence is certified by the Charades labels, and people check a sample of the videos by eye. Because the sentence is
identical across the four videos, nothing in the text can tell a model which one it is looking at. The held-out test
set has 450 queries and 1,551 items; a separate development set of 450 queries fixes every threshold before the test
set is read.

## What we found

- Every grounder we ran declines unrelated videos far more often than opposite-action ones: 26.8 to 43.4 points apart
  on the test set, about one standard deviation once each model's overall willingness to decline is taken out.
- Refusal training does not close that gap. Over the untrained Qwen2.5-VL-7B base, RA-RFT adds 0.7 points of declines
  on opposite-action videos but 14.5 on the LLM-edited queries of its own benchmark (over Time-R1, the checkpoint it was
  trained from, it adds 21.4 on opposite-action videos).
- The model's own yes/no answer on the same frames often says the event is absent while its grounding answer still
  gives a span. Comparing that answer on the video and on the video played backwards, with a threshold fixed on the
  development set, recovers many of these declines on held-out data.

Numbers, intervals and caveats are in the paper.

## Models

Qwen2.5-VL-7B-Instruct, Time-R1-7B, RA-RFT-Qwen2.5-VL-7B, ArrowGEV-7B, Qwen3-VL-8B-Instruct and Perception-LM-8B,
plus RaTSG, a refusal-trained grounder that is not a video language model. Exact revisions are in `REPRODUCE.md`.
TAI (Before It Fades) is run as a baseline, first replicated on TempCompass with its authors' code.

## Code

| Folder | Contents |
|---|---|
| `pilot/` | item builders and label audits, viewing-study sampling and scoring (CPU) |
| `pilot/gpu/` | the runners, the TAI hooks, the decline rule and one analysis per experiment |
| `pilot/posthoc/` | exploratory analyses run after a readout, labelled as post hoc |
| `pilot/figures/`, `pilot/paper/` | the data behind the paper's figures and the numbers its text quotes |
| `pilot/viewing_kit/` | the page people used to watch videos and answer, and its instructions |
| `docs/reproduce/` | the exact commands of every experiment |
| `proposal/` | the research proposal |

To reproduce a result, start with `REPRODUCE.md`: hardware, package versions, the data and models with their
versions and fingerprints, the environment variables the scripts read (`TR_DATA`, `TR_ROOT`, `HF_TOKEN`) and the
order of the steps. Each experiment's commands are in `docs/reproduce/`.

Videos, frames, model weights, model outputs and access tokens never go into the repo. The data come from their
public sources (TimeLens-Bench, Charades, Charades-Ego, RA-RFT's HI-Charades, TempCompass) as `REPRODUCE.md` lists.
