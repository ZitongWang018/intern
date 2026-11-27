from math import log, sqrt
from random import Random


def epsilon_greedy(means, epsilon, rng):
    if rng.random() < epsilon:
        return rng.randrange(len(means))
    return max(range(len(means)), key=means.__getitem__)


def ucb(means, counts, exploration=2.0):
    for arm, count in enumerate(counts):
        if count == 0:
            return arm
    log_steps = log(sum(counts))
    return max(range(len(means)), key=lambda arm: means[arm] + sqrt(exploration * log_steps / counts[arm]))


def update_mean(means, counts, arm, reward):
    counts[arm] += 1
    means[arm] += (reward - means[arm]) / counts[arm]


if __name__ == "__main__":
    means, counts = [0.0, 0.0], [0, 0]
    for reward in [0.0, 1.0, 1.0]:
        update_mean(means, counts, ucb(means, counts), reward)
    assert means == [0.0, 1.0] and counts == [1, 2]
    assert epsilon_greedy(means, 0.0, Random(0)) == 1
    print("Reward means and counts:", means, counts)
