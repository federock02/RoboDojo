import pytest

from task.RoboDojo.tasks.recovery_common import RecoveryCommon


@pytest.mark.parametrize("variant", ["disturbed", "sham"])
def test_recovery_requires_ordered_observed_setback_and_regained_progress(variant):
    env = RecoveryCommon()
    env._recovery = {0: dict(variant=variant, trigger=False, setback=False, recovered=False, ticks=0)}
    samples = iter(
        [(False, True, True), (True, False, False), (True, False, True), (False, True, True), (False, False, True)]
    )
    env._sample_case = lambda i: next(samples)
    for tick in range(1, 6):
        env.sample_custom_progress([0])
        eligible = tick >= (2 if variant == "sham" else 5)
        assert env._eligible(0) == eligible
        assert env._recovery[0]["recovered"] == (variant == "disturbed" and tick == 5)
    assert env._recovery[0]["trigger_tick"] == 2
    assert env.custom_episode_score(0, False) == (0.75 if variant == "disturbed" else 0.25)
    assert env.custom_episode_score(0, True) == 1
