def mc_prediction(episodes, num_states, gamma=0.9):
    """Every-visit Monte Carlo. Each episode contains (state, reward) pairs."""
    values, counts = [0.0] * num_states, [0] * num_states
    for episode in episodes:
        total = 0.0
        for state, reward in reversed(episode):
            total = reward + gamma * total
            counts[state] += 1
            values[state] += (total - values[state]) / counts[state]
    return values


def td0_update(values, state, reward, next_state, terminated, alpha=0.1, gamma=0.9):
    target = reward if terminated else reward + gamma * values[next_state]
    values[state] += alpha * (target - values[state])


if __name__ == "__main__":
    mc = mc_prediction([[(0, 0.0), (1, 2.0)]], 2, gamma=0.5)
    td = [0.0, 0.0]
    td0_update(td, 0, 0.0, 1, False, alpha=1.0, gamma=0.5)
    td0_update(td, 1, 2.0, 0, True, alpha=1.0, gamma=0.5)
    assert mc == [1.0, 2.0] and td == [0.0, 2.0]
    print("MC after one episode and TD(0) after one pass:", mc, td)
