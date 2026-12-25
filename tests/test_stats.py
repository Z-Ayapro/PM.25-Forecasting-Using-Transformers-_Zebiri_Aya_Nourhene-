"""Statistics and official files."""
import numpy as np
from src import stats as S, validate_outputs as V


def test_holm_and_wilcoxon_by_hand():
    assert np.allclose(S.holm([.01, .04, .03]), [.03, .06, .06]); p, r = S.wilcoxon([1, 2, 3, 4, 5]); assert np.isclose(p, .0625) and r > .9


def test_daily_tests_have_the_right_false_alarm_rate():
    x = np.random.default_rng(0).normal(size=(300, 480)); assert .02 < np.mean([S.diebold_mariano(v)[1] < .05 for v in x]) < .1; assert .02 < np.mean([S.block_permutation(v, n=400) < .05 for v in x]) < .1


def test_a_real_difference_is_found():
    x = np.random.default_rng(1).normal(.5, 1, 480); assert S.diebold_mariano(x)[1] < .01 and S.block_permutation(x) < .01


def test_the_nine_files_are_valid(): assert V.check()[0] == []
