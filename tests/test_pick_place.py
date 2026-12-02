import numpy as np

from so101_sim2real.evaluation import EpisodeSpec, make_env, run_episode
from so101_sim2real.randomization import ModelRandomizer, nominal_sample, sample


def test_nominal_pick_place_succeeds():
    robot, kin, rnd = make_env()
    res, _ = run_episode(robot, kin, rnd, EpisodeSpec(seed=0, randomize=False))
    assert res.success and res.lifted and res.dist_to_bowl < 0.03


def test_randomizer_restores_nominal():
    robot, _, rnd = make_env()
    before = robot.model.dof_frictionloss.copy()
    rnd.apply(sample(np.random.default_rng(0)))
    assert not np.allclose(robot.model.dof_frictionloss, before)
    rnd.apply(nominal_sample())
    assert np.allclose(robot.model.dof_frictionloss, before)
    assert isinstance(rnd, ModelRandomizer)
