
clc; clear; close all;

% ============================================================
% STATES & ACTIONS
% ============================================================

K = 6;                  % Number of states
states = 0:5;

LEFT  = 1;
RIGHT = 2;
STAY  = 3;

A = 3;                  % Number of actions

startstate = 3;

% ============================================================
% TRANSITION MATRICES
% ============================================================

P_left  = zeros(K,K);
P_right = zeros(K,K);
P_stay  = zeros(K,K);

% States 1 through 4
for s = 1:4

    i = s + 1;

    % Left: 80% left, 10% stay, 10% right
    P_left(i,s)   = 0.80;
    P_left(i,i)   = 0.10;
    P_left(i,i+1) = 0.10;

    % Right: 80% right, 10% stay, 10% left
    P_right(i,s)   = 0.10;
    P_right(i,i)   = 0.10;
    P_right(i,i+1) = 0.80;

    % Stay: 100% remain in current state
    P_stay(i,i) = 1.00;

end

% Terminal states are absorbing
P_left(1,1)  = 1;
P_right(1,1) = 1;
P_stay(1,1)  = 1;

P_left(6,6)  = 1;
P_right(6,6) = 1;
P_stay(6,6)  = 1;

P = {P_left, P_right, P_stay};

% ============================================================
% REWARD MATRICES
% ============================================================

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

R = {R_left, R_right, R_stay};

% ============================================================
% REWARD GOAL / SIMULATION SETTINGS
% ============================================================

N = 100;
ITER = 1000;

% ============================================================
% POLICY PROBABILITIES
% ============================================================

% Columns: Left, Right, Stay
% Rows: States 1, 2, 3, 4

policySet(:,:,1) = repmat([0.10 0.80 0.10],4,1);
policySet(:,:,2) = repmat([0.80 0.10 0.10],4,1);
policySet(:,:,3) = repmat([0.10 0.10 0.80],4,1);
policySet(:,:,4) = repmat([1/3 1/3 1/3],4,1);

policyNames = [
    "Right-biased"
    "Left-biased"
    "Stay-biased"
    "Equal-probability"
];

NUM_POLICIES = size(policySet,3);

% ============================================================
% MAIN SIMULATION LOOPS
% ============================================================

mean_rewards = zeros(NUM_POLICIES,1);

for p = 1:NUM_POLICIES

    policy = policySet(:,:,p);

    total_rewards = zeros(ITER,1);

    for k = 1:ITER

        state = startstate;
        reward_sum = 0;

        for t = 1:N

            % Stop at terminal states
            if state == 0 || state == 5
                break;
            end

            % Select action using policy probabilities
            action_probs = policy(state,:);

            action_cdf = cumsum(action_probs);
            action_cdf(end) = 1;

            action = find(rand <= action_cdf,1,'first');

            % Select next state using transition probabilities
            transition_probs = P{action}(state+1,:);

            transition_cdf = cumsum(transition_probs);
            transition_cdf(end) = 1;

            next_index = find(rand <= transition_cdf,1,'first');

            next_state = next_index - 1;

            % Calculate reward
            reward_sum = reward_sum + ...
                R{action}(state+1,next_state+1);

            state = next_state;

            % Stop at terminal states
            if state == 0 || state == 5
                break;
            end

        end

        total_rewards(k) = reward_sum;

    end

    mean_rewards(p) = mean(total_rewards);

    fprintf('\nPolicy: %s\n',policyNames(p));
    fprintf('Mean total reward: %.3f\n',mean_rewards(p));

end

% ============================================================
% POLICY COMPARISON
% ============================================================

summaryTable = table(policyNames,mean_rewards, ...
    'VariableNames',{'Policy','MeanReward'});

disp(summaryTable);

[best_reward,best_index] = max(mean_rewards);

fprintf('\nBest tested policy: %s\n', ...
    policyNames(best_index));

fprintf('Mean reward: %.3f\n',best_reward);

disp('Proposed policy probabilities:');
disp(policySet(:,:,best_index));

% ============================================================
% PLOTS
% ============================================================

figure;

bar(mean_rewards);

xticks(1:NUM_POLICIES);
xticklabels(policyNames);

xlabel('Policy');
ylabel('Mean Total Reward');

title('Comparison of Robot MDP Policies');

grid on;
