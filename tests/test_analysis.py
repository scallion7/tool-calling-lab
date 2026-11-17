import pytest
from tool_calling_lab.analysis import paired_clusters


def rows(success):
    return [{"task_id":str(i),"group":str(i//2),"success":success} for i in range(8)]


def test_paired_positive_and_tied_intervals():
    positive=paired_clusters([rows(False)]*3,[rows(True)]*3,repeats=100)
    assert positive["mean_difference"]==1
    assert positive["task_cluster_bootstrap_95"]==[1,1]
    assert positive["seed_difference_sd"]==0
    tied=paired_clusters([rows(True)],[rows(True)],repeats=100)
    assert tied["task_cluster_bootstrap_95"]==[0,0]
    assert tied["seed_difference_sd"] is None


def test_pairing_rejects_missing_and_duplicate_tasks():
    with pytest.raises(ValueError,match="coverage"):
        paired_clusters([rows(True)],[rows(True)[:-1]])
    with pytest.raises(ValueError,match="coverage"):
        paired_clusters([rows(True)+[rows(True)[0]]],[rows(True)])
