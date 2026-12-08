import itertools
import matplotlib.pyplot as plt

# ==========================================
# STEP 1: Environment & Policy Setup
# ==========================================
# 6 states total: 0 and 5 are terminal; 1, 2, 3, 4 are decision states
STATES = [0, 1, 2, 3, 4, 5]
TERMINAL_STATES = {0, 5}
DECISION_STATES = [1, 2, 3, 4]

ACTIONS = ['Left', 'Right', 'Stay']

# Generate all 81 deterministic policies (3^4 = 81) using Cartesian product
all_policies = list(itertools.product(ACTIONS, repeat=4))

# ==========================================
# STEP 2: Transition & Reward Logic
# ==========================================
def get_next_state_and_reward(current_state, action):
    """
    Returns the next state and immediate reward for a given state-action pair.
    """
    if current_state in TERMINAL_STATES:
        return current_state, 0.0

    # Determine movement outcome
    if action == 'Left':
        next_state = current_state - 1
    elif action == 'Right':
        next_state = current_state + 1
    else:  # 'Stay'
        next_state = current_state

    # Reward structure
    if next_state == 5:
        reward = 5.0   # Goal terminal state reward
    elif next_state == 0:
        reward = 1.0   # Lower terminal state reward
    else:
        reward = -0.05 # Small step cost to penalize wandering

    return next_state, reward

# ==========================================
# STEP 3: Trajectory Simulation
# ==========================================
def run_episode(policy, start_state=3, max_steps=50):
    """
    Simulates a robot trajectory following a given policy from start_state.
    """
    current_state = start_state
    total_reward = 0.0
    trajectory = []

    for _ in range(max_steps):
        if current_state in TERMINAL_STATES:
            break

        # Map current state (1..4) to zero-indexed policy tuple (0..3)
        action_idx = current_state - 1
        action = policy[action_idx]

        next_state, reward = get_next_state_and_reward(current_state, action)

        trajectory.append((current_state, action, next_state, reward))
        total_reward += reward
        current_state = next_state

    return total_reward, trajectory

# ==========================================
# STEP 4: Policy Evaluation & Ranking
# ==========================================
evaluated_policies = []

for policy in all_policies:
    state_rewards = []
    
    # Evaluate starting from each internal state (1, 2, 3, 4)
    for start_s in DECISION_STATES:
        reward, _ = run_episode(policy, start_state=start_s)
        state_rewards.append(reward)
    
    avg_reward = sum(state_rewards) / len(state_rewards)
    
    evaluated_policies.append({
        'policy': policy,
        'avg_reward': avg_reward,
        'state_rewards': state_rewards
    })

# Rank policies from highest average reward to lowest
evaluated_policies.sort(key=lambda x: x['avg_reward'], reverse=True)

# Print Summary Results
print(f"Total Policies Evaluated: {len(evaluated_policies)}\n")

print("--- TOP 3 POLICIES ---")
for rank, p in enumerate(evaluated_policies[:3], 1):
    p_str = ", ".join(f"S{i+1}:{act}" for i, act in enumerate(p['policy']))
    print(f"Rank {rank}: [{p_str}] | Avg Reward: {p['avg_reward']:.2f}")

print("\n--- WORST POLICY ---")
worst = evaluated_policies[-1]
w_str = ", ".join(f"S{i+1}:{act}" for i, act in enumerate(worst['policy']))
print(f"Rank 81: [{w_str}] | Avg Reward: {worst['avg_reward']:.2f}")

# ==========================================
# STEP 5: Visualization with Matplotlib
# ==========================================
ranks = list(range(1, len(evaluated_policies) + 1))
rewards = [p['avg_reward'] for p in evaluated_policies]

plt.figure(figsize=(9, 5))
plt.plot(ranks, rewards, color='steelblue', linewidth=1.8, label='Policy Rewards')
plt.plot(1, rewards[0], marker='o', color='crimson', markersize=8, label='Best Policy [R,R,R,R]')

plt.title('Performance Ranking of All 81 MDP Policies', fontsize=12, fontweight='bold')
plt.xlabel('Policy Rank (1 = Best, 81 = Worst)')
plt.ylabel('Average Accumulated Reward')
plt.grid(True, linestyle='--', alpha=0.6)
plt.legend()

plt.tight_layout()
plt.show()