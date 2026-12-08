%% STEP 1: Environment & Policy Setup
% 6 states total: 0 and 5 are terminal; 1, 2, 3, 4 are decision states
decision_states = 1:4;
terminal_states = [0, 5];
actions = {'Left', 'Right', 'Stay'};

% Generate all 81 deterministic policies (3^4 = 81) using Cartesian product
[g1, g2, g3, g4] = ndgrid(1:3, 1:3, 1:3, 1:3);
all_policies = [g1(:), g2(:), g3(:), g4(:)]; % 81 x 4 matrix of action indices

num_policies = size(all_policies, 1);
avg_rewards = zeros(num_policies, 1);

%% STEP 4: Policy Evaluation Loop across all 81 Policies
for p_idx = 1:num_policies
    policy_actions = actions(all_policies(p_idx, :));
    state_rewards = zeros(1, length(decision_states));
    
    % Evaluate starting from each internal state (1, 2, 3, 4)
    for s_idx = 1:length(decision_states)
        start_state = decision_states(s_idx);
        state_rewards(s_idx) = run_episode(policy_actions, start_state, 50);
    end
    
    avg_rewards(p_idx) = mean(state_rewards);
end

%% Rank Policies (Highest to Lowest)
[sorted_rewards, sort_indices] = sort(avg_rewards, 'descend');
sorted_policies = all_policies(sort_indices, :);

% Print Summary Results
fprintf('Total Policies Evaluated: %d\n\n', num_policies);

fprintf('--- TOP 3 POLICIES ---\n');
for rank = 1:3
    p_act = actions(sorted_policies(rank, :));
    fprintf('Rank %d: [S1:%s, S2:%s, S3:%s, S4:%s] | Avg Reward: %.2f\n', ...
        rank, p_act{1}, p_act{2}, p_act{3}, p_act{4}, sorted_rewards(rank));
end

fprintf('\n--- WORST POLICY ---\n');
w_act = actions(sorted_policies(end, :));
fprintf('Rank 81: [S1:%s, S2:%s, S3:%s, S4:%s] | Avg Reward: %.2f\n', ...
    81, w_act{1}, w_act{2}, w_act{3}, w_act{4}, sorted_rewards(end));

%% STEP 5: Visualization with MATLAB Plot
figure('Name', 'MDP Policy Evaluation');
plot(1:num_policies, sorted_rewards, 'b-', 'LineWidth', 1.8);
hold on;
plot(1, sorted_rewards(1), 'ro', 'MarkerSize', 8, 'MarkerFaceColor', 'r');

title('Performance Ranking of All 81 MDP Policies', 'FontSize', 12, 'FontWeight', 'bold');
xlabel('Policy Rank (1 = Best, 81 = Worst)');
ylabel('Average Accumulated Reward');
grid on;
legend({'Policy Rewards', 'Best Policy [R,R,R,R]'}, 'Location', 'northeast');

%% =========================================================================
%% HELPER FUNCTIONS (Place at the end of your .m file)
%% =========================================================================

% STEP 2: Transition & Reward Logic
function [next_state, reward] = get_next_state_and_reward(current_state, action_str)
    if current_state == 0 || current_state == 5
        next_state = current_state;
        reward = 0.0;
        return;
    end

    % Movement rules
    if strcmp(action_str, 'Left')
        next_state = current_state - 1;
    elseif strcmp(action_str, 'Right')
        next_state = current_state + 1;
    else % 'Stay'
        next_state = current_state;
    end

    % Reward rules
    if next_state == 5
        reward = 5.0;   % Goal terminal state reward
    elseif next_state == 1
        reward = 1.0;   % Lower terminal state reward
    else
        reward = -0.05; % Step cost penalty
    end
end

% STEP 3: Trajectory Simulation
function total_reward = run_episode(policy_actions, start_state, max_steps)
    current_state = start_state;
    total_reward = 0.0;

    for step = 1:max_steps
        if current_state == 0 || current_state == 5
            break;
        end

        % Map current state (1..4) to policy action
        action_str = policy_actions{current_state};

        [next_state, reward] = get_next_state_and_reward(current_state, action_str);
        total_reward = total_reward + reward;
        current_state = next_state;
    end
end