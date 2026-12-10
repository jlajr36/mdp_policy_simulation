import itertools
import random
import matplotlib.pyplot as plt

# ============================================================
#                 MDP SIMULATION TEMPLATE
#              ROBOT TASK COMPLETION PROBLEM
# ============================================================

# ============================================================
#                    STATES & ACTIONS
# ============================================================

# States:
# 0 = Terminal state
# 1 = Active state
# 2 = Active state
# 3 = Active state (initial robot position)
# 4 = Active state
# 5 = Terminal state

K = 6  # Number of states

# Actions (0-indexed for Python lists)
LEFT = 0
RIGHT = 1
STAY = 2

A = 3  # Number of actions

startstate = 3

# ============================================================
#                 TRANSITION MATRICES
# ============================================================

# P_left[s][s'] = probability of next state s' when taking LEFT
# P_right[s][s'] = probability of next state s' when taking RIGHT
# P_stay[s][s'] = probability of next state s' when taking STAY

P_left = [[0.0] * K for _ in range(K)]
P_right = [[0.0] * K for _ in range(K)]
P_stay = [[0.0] * K for _ in range(K)]

# Define transitions for active states 1 through 4
for s in range(1, 5):
    # LEFT action: 80% left, 10% stay, 10% right
    P_left[s][s - 1] = 0.80
    P_left[s][s] = 0.10
    P_left[s][s + 1] = 0.10

    # RIGHT action: 10% left, 10% stay, 80% right
    P_right[s][s - 1] = 0.10
    P_right[s][s] = 0.10
    P_right[s][s + 1] = 0.80

    # STAY action: 100% stay
    P_stay[s][s] = 1.00

# Terminal state 0 (absorbing)
P_left[0][0] = 1.0
P_right[0][0] = 1.0
P_stay[0][0] = 1.0

# Terminal state 5 (absorbing)
P_left[5][5] = 1.0
P_right[5][5] = 1.0
P_stay[5][5] = 1.0

# Group transition matrices by action
P = [P_left, P_right, P_stay]

# Verify that each transition row sums to 1
for a in range(A):
    for row in P[a]:
        assert abs(sum(row) - 1.0) < 1e-10, "Transition probabilities must sum to 1."

# ============================================================
#                    REWARD MATRICES
# ============================================================

# Reward for entering state 1 = +1 (from s != 1)
# Reward for entering state 5 = +5 (from s != 5)
# All other transitions = 0

R_left = [[0.0] * K for _ in range(K)]
R_right = [[0.0] * K for _ in range(K)]
R_stay = [[0.0] * K for _ in range(K)]

for s in range(K):
    for next_s in range(K):
        if next_s == 1 and s != 1:
            reward = 1.0
        elif next_s == 5 and s != 5:
            reward = 5.0
        else:
            reward = 0.0

        R_left[s][next_s] = reward
        R_right[s][next_s] = reward
        R_stay[s][next_s] = reward

R = [R_left, R_right, R_stay]

# ============================================================
#                 SIMULATION SETTINGS
# ============================================================

N = 100      # Maximum number of timesteps
ITER = 1000  # Number of simulation repetitions

# ============================================================
#                 POLICY PROBABILITIES
# ============================================================

# Columns represent: [Left, Right, Stay]
# Rows in each policy represent active states 1, 2, 3, 4 (index 0..3)
policy_options = [
    [0.8, 0.1, 0.1],  # Left-biased
    [0.1, 0.8, 0.1],  # Right-biased
    [0.1, 0.1, 0.8],  # Stay-biased
]

policy_combinations = list(itertools.product(range(3), repeat=4))
NUM_POLICIES = len(policy_combinations)

# policySet[p] is a 4x3 list for active states 1..4
policySet = [
    [list(policy_options[choice]) for choice in combo]
    for combo in policy_combinations
]


def sample_from_probs(probs):
    """Sample a 0-based index given a probability distribution."""
    r = random.random()
    cumulative = 0.0
    for idx, prob in enumerate(probs):
        cumulative += prob
        if r <= cumulative:
            return idx
    return len(probs) - 1


# ============================================================
#                 STORE SIMULATION RESULTS
# ============================================================

final_reward_grid = [0.0] * NUM_POLICIES
reward_all = [[] for _ in range(NUM_POLICIES)]
simulation_results = []

# ============================================================
#                 MAIN SIMULATION LOOPS
# ============================================================

for p in range(NUM_POLICIES):
    policy = policySet[p]
    total_rewards = [0.0] * ITER

    for k in range(ITER):
        state = startstate
        reward_sum = 0.0

        for _ in range(N):
            if state == 0 or state == 5:
                break

            # policy is indexed by (state - 1) since active states are 1..4
            action_probs = policy[state - 1]
            action = sample_from_probs(action_probs)

            transition_probs = P[action][state]
            next_state = sample_from_probs(transition_probs)

            reward_sum += R[action][state][next_state]
            state = next_state

            if state == 0 or state == 5:
                break

        total_rewards[k] = reward_sum

    mean_reward = sum(total_rewards) / ITER
    final_reward_grid[p] = mean_reward
    reward_all[p] = total_rewards

    simulation_results.append({
        "policy": policy,
        "total_rewards": total_rewards,
        "mean_reward": mean_reward,
    })

    print(f"Policy {p + 1} of {NUM_POLICIES}: Mean Reward = {mean_reward:.3f}")

# ============================================================
#                 POLICY COMPARISON
# ============================================================

best_index = max(range(NUM_POLICIES), key=lambda i: final_reward_grid[i])
best_reward = final_reward_grid[best_index]
best_policy = policySet[best_index]

print("\n====================================")
print("BEST TESTED POLICY")
print("====================================")
print(f"Policy number: {best_index + 1}")
print(f"Mean total reward: {best_reward:.3f}")
print("\nProposed policy probabilities:")
for row in best_policy:
    print(row)

for s in range(1, 5):
    row = best_policy[s - 1]
    print(f"\nState {s}:")
    print(f"Left:  {row[LEFT]:.2f}")
    print(f"Right: {row[RIGHT]:.2f}")
    print(f"Stay:  {row[STAY]:.2f}")

# ============================================================
#                 POLICY COMPARISON PLOT
# ============================================================

sorted_rewards = sorted(final_reward_grid, reverse=True)
ranks = list(range(1, len(sorted_rewards) + 1))

plt.figure()
plt.plot(ranks, sorted_rewards, linewidth=1.5)
plt.xlabel("Policy Rank")
plt.ylabel("Mean Total Reward")
plt.title("Robot MDP Policy Comparison")
plt.grid(True)
plt.tight_layout()
plt.show()