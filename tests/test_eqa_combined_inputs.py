"""Extractive QA trained on combined inputs (train_inputs: combined)."""

from phee.data import load_samples
from phee.eqa.runner import main_training_examples, sub_training_examples

DEV = "data/phee2/processed/dev.jsonl"


def _keys(examples):
    return {(e["sample_id"], e["question"], e["answer_start"], e["answer_text"]) for e in examples}


def _sample():
    return next(s for s in load_samples(DEV) if len(s["events"]) == 1 and s["events"][0]["trigger"]
                and s["events"][0]["args"]["TREATMENT"])


def test_main_questions_combine_gold_and_predicted_triggers():
    sample = _sample()
    event = sample["events"][0]
    gold_trigger = event["trigger"][0]
    other_type = "PTE" if event["event_type"] == "ADE" else "ADE"
    inexact = {"text": sample["context"][gold_trigger["start"]:gold_trigger["end"] + 6].strip(),
               "start": gold_trigger["start"], "end": gold_trigger["end"] + 6, "event_type": event["event_type"]}
    exact = {"text": gold_trigger["text"], "start": gold_trigger["start"], "end": gold_trigger["end"],
             "event_type": event["event_type"]}
    false = {"text": "foo", "start": 0, "end": 3, "event_type": other_type}   # no event of this type
    predicted = [[exact, inexact, false]]

    gold = _keys(main_training_examples([sample], "current"))
    only_predicted = _keys(main_training_examples([sample], "current", predicted))
    combined = _keys(main_training_examples([sample], "current", predicted, include_gold=True))
    assert combined == gold | only_predicted
    # the false trigger asks questions without an answer
    assert any(k[2] is None and "foo" in k[1] for k in combined)
    # predicted only misses nothing here (the exact trigger is predicted) but adds questions
    assert gold <= only_predicted and len(combined) > len(gold)


def test_sub_questions_keep_gold_when_stage_2_missed_the_argument():
    sample = _sample()
    gold = _keys(sub_training_examples([sample], "current"))
    nothing_predicted = _keys(sub_training_examples([sample], "current", [[]]))
    combined = _keys(sub_training_examples([sample], "current", [[]], include_gold=True))
    assert nothing_predicted == set()           # predicted only: the missed argument gives no example
    assert combined == gold                     # combined: the gold questions stay
