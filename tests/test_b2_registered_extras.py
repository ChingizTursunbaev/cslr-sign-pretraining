import itertools, os, sys
import pytest
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts"))
import b2_registered_extras as x


def test_perm_matches_independent_enumeration_in_integer_tenths():
    res, recs = x.perm_9v6()
    orig = x.b2.collect_orig(x.RES)
    for ds in x.b2.DS:
        pose = x.b2.merged_pose(orig, x.b2.collect_b2(x.RES, x.B2_DATE, "pD", ds), ds)
        for arm in ("pA", "pB"):
            for split in ("dev", "test"):
                a = [round(10 * v) for v in x.b2.flat(orig[(arm, ds)], split)]
                b = [round(10 * v) for v in x.b2.flat(pose, split)]
                al, tot = a + b, sum(a + b)
                # mean(a) - mean(b) = (9*sa - 6*(tot - sa)) / 54: compare integers, no floats
                stat = lambda sa: abs(9 * sa - 6 * (tot - sa))
                n = sum(stat(sum(c)) >= stat(sum(a)) for c in itertools.combinations(al, 6))
                r = res[x.b2.LABEL[ds]][f"{x.b2.NAMES[arm]} vs Sign-Pose (6 vs 9)"][split]
                assert (r["relabelings at least as extreme"], r["relabelings"]) == (n, 5005)


def test_loss_check_uses_the_same_log_grid_for_the_three_seeds():
    l = x.loss_first_clips()
    assert sorted(l) == [0, 1, 2] and {v["log points"] for v in l.values()} == {78}


def test_record_is_never_overwritten(tmp_path):
    x.write(str(tmp_path), "r", "t", "rule", {}, [])
    with pytest.raises(FileExistsError):
        x.write(str(tmp_path), "r", "t", "rule", {}, [])
