
clc; clear; close all;

% ============================================================
%                 MDP SIMULATION TEMPLATE
%              ROBOT TASK COMPLETION PROBLEM
% ============================================================

% ============================================================
%                    STATES & ACTIONS
% ============================================================

% States:
% 0 = Terminal state
% 1 = Active state
% 2 = Active state
% 3 = Active state (initial robot position)
% 4 = Active state
% 5 = Terminal state

K = 6;                       % Number of states

% Actions:
% 1 = Left
% 2 = Right
% 3 = Stay

LEFT  = 1;
RIGHT = 2;
STAY  = 3;

A = 3;                       % Number of actions

startstate = 3;

% ============================================================
%                 TRANSITION MATRICES
% ============================================================

% P_left(s,s') = probability of next state s'
% when taking action LEFT.
%
% P_right(s,s') = probability of next state s'
% when taking action RIGHT.
%
% P_stay(s,s') = probability of next state s'
% when taking action STAY.
%
% Rows = current state
% Columns = next state
%
% MATLAB index = MDP state + 1
%
% LEFT:
% 80% move left
% 10% remain in place
% 10% move right
%
% RIGHT:
% 80% move right
% 10% remain in place
% 10% move left
%
% STAY:
% 100% remain in place
%
% Terminal states 0 and 5 are absorbing.

P_left  = zeros(K,K);
P_right = zeros(K,K);
P_stay  = zeros(K,K);

% Define transitions for active states 1 through 4

for s = 1:4

    i = s + 1;               % MATLAB index

    % LEFT action
    P_left(i,s)   = 0.80;
    P_left(i,i)   = 0.10;
    P_left(i,i+1) = 0.10;

    % RIGHT action
    P_right(i,s)   = 0.10;
    P_right(i,i)   = 0.10;
    P_right(i,i+1) = 0.80;

    % STAY action
    P_stay(i,i) = 1.00;

end

% Terminal state 0
P_left(1,1)  = 1;
P_right(1,1) = 1;
P_stay(1,1)  = 1;

% Terminal state 5
P_left(6,6)  = 1;
P_right(6,6) = 1;
P_stay(6,6)  = 1;

% Group transition matrices by action
P = {P_left, P_right, P_stay};

% Verify that each transition row sums to 1
for a = 1:A
    assert(all(abs(sum(P{a},2)-1) < 1e-10), ...
        'Transition probabilities must sum to 1.');
end

% ============================================================
%                    REWARD MATRICES
% ============================================================

% Reward for entering state 1 = +1
% Reward for entering state 5 = +5
% All other transitions = 0
%
% Rewards are based on the destination state.

R_left  = zeros(K,K);
R_right = zeros(K,K);
R_stay  = zeros(K,K);

for s = 0:5
    for next_s = 0:5

        if next_s == 1 && s ~= 1

            reward = 1;

        elseif next_s == 5 && s ~= 5

            reward = 5;

        else

            reward = 0;

        end

        R_left(s+1,next_s+1)  = reward;
        R_right(s+1,next_s+1) = reward;
        R_stay(s+1,next_s+1)  = reward;

    end
end

% Group reward matrices by action
R = {R_left, R_right, R_stay};

% ============================================================
%                 SIMULATION SETTINGS
% ============================================================

N = 100;                  % Maximum number of timesteps
ITER = 1000;              % Number of simulation repetitions

% ============================================================
%                 POLICY PROBABILITIES
% ============================================================

% Columns represent:
% 1 = Left
% 2 = Right
% 3 = Stay
%
% Each row represents one active state:
% Row 1 = State 1
% Row 2 = State 2
% Row 3 = State 3
% Row 4 = State 4
%
% Candidate action-selection distributions:
%
% Left-biased:  [0.8  0.1  0.1]
% Right-biased: [0.1  0.8  0.1]
% Stay-biased:  [0.1  0.1  0.8]

policy_options = [
    0.8  0.1  0.1;
    0.1  0.8  0.1;
    0.1  0.1  0.8
];

% Test all combinations of the three distributions
% across the four active states.

[c1,c2,c3,c4] = ndgrid(1:3,1:3,1:3,1:3);

policy_combinations = [
    c1(:), c2(:), c3(:), c4(:)
];

NUM_POLICIES = size(policy_combinations,1);

% Store policy probability combinations

policySet = zeros(4,A,NUM_POLICIES);

for p = 1:NUM_POLICIES

    for s = 1:4

        choice = policy_combinations(p,s);

        policySet(s,:,p) = policy_options(choice,:);

    end

end

% ============================================================
%                 STORE SIMULATION RESULTS
% ============================================================

final_reward_grid = zeros(NUM_POLICIES,1);

% Store individual simulation rewards for each policy
reward_all = cell(NUM_POLICIES,1);

% Store simulation instances for later examination
simulation_results = struct();

% ============================================================
%                 MAIN SIMULATION LOOPS
% ============================================================

for p = 1:NUM_POLICIES

    policy = policySet(:,:,p);

    total_rewards = zeros(ITER,1);

    % Repeat simulation for averaging

    for k = 1:ITER

        state = startstate;
        reward_sum = 0;

        % Evolve the MDP

        for t = 1:N

            % Stop if a terminal state is reached

            if state == 0 || state == 5
                break;
            end

            % Select action probability for current state

            action_probs = policy(state,:);

            % Choose action

            action_cdf = cumsum(action_probs);
            action_cdf(end) = 1;

            action = find(rand <= action_cdf,1,'first');

            % Sample next state using transition probabilities

            transition_probs = P{action}(state+1,:);

            transition_cdf = cumsum(transition_probs);
            transition_cdf(end) = 1;

            next_index = find(rand <= transition_cdf,1,'first');

            next_state = next_index - 1;

            % Accumulate reward

            reward_sum = reward_sum + ...
                R{action}(state+1,next_state+1);

            % Update state

            state = next_state;

            % Check terminal state

            if state == 0 || state == 5
                break;
            end

        end

        % Store total reward for this simulation

        total_rewards(k) = reward_sum;

    end

    % Calculate mean total reward

    final_reward_grid(p) = mean(total_rewards);

    % Store individual simulation rewards

    reward_all{p} = total_rewards;

    % Store policy and simulation results

    simulation_results(p).policy = policy;
    simulation_results(p).total_rewards = total_rewards;
    simulation_results(p).mean_reward = final_reward_grid(p);

    % Display results

    fprintf('Policy %d of %d: Mean Reward = %.3f\n', ...
        p, NUM_POLICIES, final_reward_grid(p));

end

% ============================================================
%                 POLICY COMPARISON
% ============================================================

% Identify the highest mean reward among tested policies

[best_reward,best_index] = max(final_reward_grid);

best_policy = policySet(:,:,best_index);

fprintf('\n====================================\n');
fprintf('BEST TESTED POLICY\n');
fprintf('====================================\n');

fprintf('Policy number: %d\n',best_index);

fprintf('Mean total reward: %.3f\n',best_reward);

% Display proposed policy

disp('Proposed policy probabilities:');

disp(best_policy);

% Display action probabilities for each active state

for s = 1:4

    fprintf('\nState %d:\n',s);

    fprintf('Left:  %.2f\n',best_policy(s,LEFT));
    fprintf('Right: %.2f\n',best_policy(s,RIGHT));
    fprintf('Stay:  %.2f\n',best_policy(s,STAY));

end

% ============================================================
%                 POLICY COMPARISON PLOT
% ============================================================

figure;

plot(sort(final_reward_grid,'descend'),'LineWidth',1.5);

xlabel('Policy Rank');
ylabel('Mean Total Reward');

title('Robot MDP Policy Comparison');

grid on;

% ============================================================
%                 END OF SIMULATION
% ============================================================
