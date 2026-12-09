
clc; clear; close all;

% ============================================================
%       ROBOT TASK COMPLETION MDP SIMULATION
% ============================================================

% ============================================================
%                    STATES & ACTIONS
% ============================================================

% States: 0, 1, 2, 3, 4, 5
% States 0 and 5 are terminal states.
% States 1, 2, 3, 4 are decision states.

K = 6;                       % Number of states
states = 0:5;

% Action definitions
LEFT  = 1;
RIGHT = 2;
STAY  = 3;

A = 3;                       % Number of actions

startstate = 3;              % Initial robot position

% ============================================================
%                 TRANSITION MATRICES
% ============================================================

% Rows represent current states.
% Columns represent next states.
%
% MATLAB index = MDP state + 1
%
% Left:
%   80% intended direction
%   10% remain in current state
%   10% opposite direction
%
% Right:
%   80% intended direction
%   10% remain in current state
%   10% opposite direction
%
% Stay:
%   100% remain in current state
%
% Terminal states are absorbing.

P_left  = zeros(K,K);
P_right = zeros(K,K);
P_stay  = zeros(K,K);

% Construct transition probabilities for active states
for s = 1:4

    i = s + 1;       % MATLAB index of current state

    % LEFT action
    P_left(i,s)   = 0.80;   % Move left
    P_left(i,i)   = 0.10;   % Stay
    P_left(i,i+1) = 0.10;   % Move right

    % RIGHT action
    P_right(i,s)   = 0.10;  % Move left
    P_right(i,i)   = 0.10;  % Stay
    P_right(i,i+1) = 0.80;  % Move right

    % STAY action
    P_stay(i,i) = 1.00;

end

% Terminal state 0: absorbing
P_left(1,1)   = 1;
P_right(1,1)  = 1;
P_stay(1,1)   = 1;

% Terminal state 5: absorbing
P_left(6,6)   = 1;
P_right(6,6)  = 1;
P_stay(6,6)   = 1;

% Group transition matrices by action
P = {P_left, P_right, P_stay};

% Verify transition probabilities
for a = 1:A
    assert(all(abs(sum(P{a},2)-1) < 1e-10), ...
        'Invalid transition probability matrix.');
end

% ============================================================
%                    REWARD MATRICES
% ============================================================

% Reward is based on ENTERING the destination state.
%
% Enter state 1: +1
% Enter state 5: +5
% All other transitions: 0
%
% Remaining in a state does not count as entering it again.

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

N = 100;              % Maximum number of transitions
ITER = 1000;          % Number of simulation repetitions

rng(1);               % Reproducible random simulations

% ============================================================
%                  POLICY PROBABILITIES
% ============================================================

% Each row represents a decision state:
% Row 1 = State 1
% Row 2 = State 2
% Row 3 = State 3
% Row 4 = State 4
%
% Columns:
% Column 1 = Left
% Column 2 = Right
% Column 3 = Stay
%
% Each row must sum to 1.

% Candidate policy 1: Right-biased
policySet(:,:,1) = repmat([0.10 0.80 0.10],4,1);

% Candidate policy 2: Left-biased
policySet(:,:,2) = repmat([0.80 0.10 0.10],4,1);

% Candidate policy 3: Stay-biased
policySet(:,:,3) = repmat([0.10 0.10 0.80],4,1);

% Candidate policy 4: Equal action probabilities
policySet(:,:,4) = repmat([1/3 1/3 1/3],4,1);

policyNames = [
    "Right-biased"
    "Left-biased"
    "Stay-biased"
    "Equal-probability"
];

NUM_POLICIES = size(policySet,3);

% Verify policy probabilities
for p = 1:NUM_POLICIES
    assert(all(abs(sum(policySet(:,:,p),2)-1) < 1e-10), ...
        'Invalid policy probability distribution.');
end

% ============================================================
%                 STORAGE FOR RESULTS
% ============================================================

mean_rewards = zeros(NUM_POLICIES,1);

terminal0_rate = zeros(NUM_POLICIES,1);
terminal5_rate = zeros(NUM_POLICIES,1);

mean_steps = zeros(NUM_POLICIES,1);

% Store individual simulation results
results = struct();

% ============================================================
%                  MAIN SIMULATION LOOPS
% ============================================================

for p = 1:NUM_POLICIES

    policy = policySet(:,:,p);

    total_rewards = zeros(ITER,1);
    end_states = zeros(ITER,1);
    steps_taken = zeros(ITER,1);

    % ----- Run repeated simulations -----

    for k = 1:ITER

        state = startstate;
        reward_sum = 0;

        for t = 1:N

            % Stop if a terminal state is reached
            if state == 0 || state == 5
                break;
            end

            % Select action according to current state policy
            action_probs = policy(state,:);

            action_cdf = cumsum(action_probs);
            action_cdf(end) = 1;

            action = find(rand <= action_cdf,1,'first');

            % Sample next state using transition probabilities
            transition_probs = P{action}(state+1,:);

            transition_cdf = cumsum(transition_probs);
            transition_cdf(end) = 1;

            next_index = find(rand <= transition_cdf,1,'first');

            next_state = next_index - 1;

            % Accumulate transition reward
            reward_sum = reward_sum + ...
                R{action}(state+1,next_state+1);

            % Update state
            state = next_state;

            steps_taken(k) = t;

            % Stop when a terminal state is reached
            if state == 0 || state == 5
                break;
            end

        end

        % Store individual simulation results
        total_rewards(k) = reward_sum;
        end_states(k) = state;

    end

    % ========================================================
    %                    STORE STATISTICS
    % ========================================================

    mean_rewards(p) = mean(total_rewards);

    terminal0_rate(p) = mean(end_states == 0);

    terminal5_rate(p) = mean(end_states == 5);

    mean_steps(p) = mean(steps_taken);

    % Save each policy's simulation instance
    results(p).policy_name = policyNames(p);
    results(p).policy = policy;
    results(p).total_rewards = total_rewards;
    results(p).end_states = end_states;
    results(p).steps_taken = steps_taken;
    results(p).mean_reward = mean_rewards(p);

    % Display results
    fprintf('\nPolicy: %s\n',policyNames(p));

    fprintf('Mean total reward: %.3f\n',mean_rewards(p));

    fprintf('Terminal state 0 rate: %.2f%%\n', ...
        100*terminal0_rate(p));

    fprintf('Terminal state 5 rate: %.2f%%\n', ...
        100*terminal5_rate(p));

    fprintf('Mean transitions: %.2f\n',mean_steps(p));

end

% ============================================================
%                    COMPARE POLICIES
% ============================================================

summaryTable = table( ...
    policyNames, ...
    mean_rewards, ...
    terminal0_rate, ...
    terminal5_rate, ...
    mean_steps, ...
    'VariableNames', ...
    {'Policy','MeanReward','Terminal0Rate', ...
     'Terminal5Rate','MeanSteps'});

disp(' ');
disp('========== POLICY COMPARISON ==========');
disp(summaryTable);

% Identify the highest mean reward among tested policies
[best_reward,best_index] = max(mean_rewards);

fprintf('\nBest tested policy: %s\n', ...
    policyNames(best_index));

fprintf('Highest mean reward: %.3f\n',best_reward);

disp('Proposed policy probabilities:');

disp(policySet(:,:,best_index));

% ============================================================
%                       PLOTS
% ============================================================

figure;

bar(mean_rewards);

xticks(1:NUM_POLICIES);
xticklabels(policyNames);

xlabel('Policy');
ylabel('Mean Total Reward');

title('Comparison of Robot MDP Policies');

grid on;

% ============================================================
%                    SAVE RESULTS
% ============================================================

save('robot_MDP_results.mat', ...
    'results', ...
    'summaryTable', ...
    'policySet', ...
    'policyNames', ...
    'P', ...
    'R', ...
    'N', ...
    'ITER');

disp(' ');
disp('Simulation results saved to robot_MDP_results.mat');
