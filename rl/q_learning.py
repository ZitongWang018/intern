def sarsa_update(q, state, action, reward, next_state, next_action, terminated, alpha=0.1, gamma=0.9):
    target = reward if terminated else reward + gamma * q[next_state][next_action]
    q[state][action] += alpha * (target - q[state][action])


def q_learning_update(q, state, action, reward, next_state, terminated, alpha=0.1, gamma=0.9):
    target = reward if terminated else reward + gamma * max(q[next_state])
    q[state][action] += alpha * (target - q[state][action])


if __name__ == "__main__":
    sarsa = [[0.0, 0.0], [2.0, 6.0]]
    q_learning = [row.copy() for row in sarsa]
    sarsa_update(sarsa, 0, 0, 1.0, 1, 0, False, alpha=1.0, gamma=0.5)
    q_learning_update(q_learning, 0, 0, 1.0, 1, False, alpha=1.0, gamma=0.5)
    assert sarsa[0][0] == 2.0 and q_learning[0][0] == 4.0
    print("SARSA and Q-learning updates:", sarsa[0][0], q_learning[0][0])
