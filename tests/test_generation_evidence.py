import copy

import pytest

from tool_calling_lab.replay import validate_raw_actions


def evidence():
    text = '{"type":"answer","value":{}}'
    return {'actions': [text], 'raw_outputs': [text], 'action_turns': [0],
            'token_counts': [{'input_tokens': 15, 'generated_tokens': 2}],
            'generated_token_ids': [[101, 102]]}


def test_generated_ids_are_optional_for_historical_rows():
    row = evidence()
    validate_raw_actions(row, 'legacy')
    del row['generated_token_ids']
    validate_raw_actions(row, 'legacy')


@pytest.mark.parametrize('batches', [[], [[101]], [[101, True]], [[-1, 102]], [[101, 1.0]]])
def test_generated_ids_must_cover_each_generated_token(batches):
    row = copy.deepcopy(evidence())
    row['generated_token_ids'] = batches
    with pytest.raises(ValueError, match='token evidence'):
        validate_raw_actions(row, 'legacy')
