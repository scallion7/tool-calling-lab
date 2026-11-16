from copy import deepcopy
from tool_calling_lab.data import generate
from tool_calling_lab.protocol import initial_messages


def test_hidden_state_and_gold_do_not_enter_prompt():
    task = generate()["train"][0]
    altered = deepcopy(task)
    altered["state"] = {"secret": "FAKE_GROUND_TRUTH"}
    altered["goal"] = {"terminal": {"type": "answer", "value": "LEAK"}}
    assert initial_messages(task) == initial_messages(altered)


def test_no_tool_skeletons_are_separate():
    splits = generate()
    groups = {s: {t["group"] for t in rows if t["family"] == "no_tool"} for s,rows in splits.items()}
    assert groups["train"] == {"direct:copy_literal"}
    assert groups["dev"] == {"direct:add_integers"}
    assert groups["test"] == {"direct:compare_integers"}
