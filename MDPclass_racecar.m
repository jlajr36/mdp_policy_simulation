clc; clear; close all;

% ============================================================
%                 MDP SIMULATION TEMPLATE
    % ENTER PARAMETER VALUES WHERE YOU SEE QUESTION MARKS 
% ============================================================

% ============================================================
%                 STATES & ACTIONS
% ============================================================
%   States: 1 = Cool, 2 = Warm, 3 = Overheated (absorbing or terminal state)
%   Actions: 1 = Slow, 2 = Fast

K = 3;    % number of states

% ============================================================
%         TRANSITION MATRICES
% ============================================================
% P_slow(s, s') = probability of next state s' when taking action=slow
% P_fast(s, s') = probability of next state s' when taking action=fast
%
% *** These MUST be valid probability distributions ***
% Each row must sum to 1.

%Enter the transition probability values - you can use numbers from the
%graphic given in the lecture notes or apply your own

P_slow = [
    ??  ??  ??;
    ??  ??  ??;
    ??  ??  ??;
];

P_fast = [
    ??  ??  ??;
    ??  ??  ??;
    ??  ??  ??;
];

P = {P_slow, P_fast};         

% ============================================================
%                 REWARD MATRICES
% ============================================================

%Here enter rewards when transitioning from one state to another under
%action Slow and action Fast . Rewards can be positive or negative - apply
%needed logic in assigning the values 

R_slow = [
    ??  ??  ??;
    ??  ??  ??;
    ??  ??  ??;
];

R_fast = [
    ??  ??  ??;
    ??  ??  ??;
    ??  ??  ??;
];


R = {R_slow, R_fast};

rewardgoal = ??   % this is a constraint you can select on stopping the race when this reward is reached 

% ============================================================
%                 SIMULATION SETTINGS
% ============================================================

N = ??;                  % Number of timesteps that DTMC evolves for a given parameter set 
ITER = ??;                % Number of iterations that simulation is repeated so that averages can be estimated.
startstate = ??;           % Can be 1 (cool) or 2(warm) 

% p_cool: probability array of selecting slow action when in state 1 (cool)
% p_warm: probability array of selecting slow action when in state 2
% (warm)

% These arrays will capture the sequence of probabilites that driver will
% select the action SLOW when in cool and warm states. 

p_cool_array = [??];    % example: [0.1 0.2 0.3 0.4 0.5 0.6 0.7 0.8]
p_warm_array = [??];


nc = length(p_cool_array);
nw = length(p_warm_array);

% Store mean overheat time
overheat_grid = zeros(nc, nw);

% Store mean final rewards for each combination in p_cool_array and
% p_warm_array
final_reward_grid = zeros(nc, nw);       

% Store all iteration results for histograms
overheat_all = cell(nc, nw);

colors_warm = autumn(nw);
colors_cool = cool(nc);
% ============================================================
%               MAIN SIMULATION LOOPS
% ============================================================

% Iterate over the pair of action selection probabilities 

for ic = 1:nc
    for iw = 1:nw
        
        p_cool = p_cool_array(ic);
        p_warm = p_warm_array(iw);

        overheat_times = NaN(ITER, 1);   % NaN = no overheat
        total_rewards = zeros(ITER,1);   % total reward per iteration

        % ----- ITERATIONS -----: THIS IS number of simulations for
        % averaging
        for k = 1:ITER
            state = startstate;
            absorbing_reached = false;
            reward_sum = 0;

            for t = 2:N                    %this is number of steps to evolve the DTMC

                % Select action probability based on current state
                if state == 1
                    p = p_cool;
                elseif state == 2
                    p = p_warm;
                else
                    p = 0; % absorbing state
                end

                % Choose action
                if rand < p
                    action = 1;  % slow
                else
                    action = 2;  % fast
                end

                % Sample next state
                next_state = randsample(1:K, 1, true, P{action}(state,:));

                % Reward accumulation
                reward_sum = reward_sum + R{action}(state, next_state);

                % Check if overheat occurs
                if next_state == 3 && ~absorbing_reached
                    absorbing_reached = true;
                    overheat_times(k) = t;
                    break;
                end

                if (reward_sum>=rewardgoal) % minimum rewards or completed miles accomplished
                    break;
                end


                state = next_state;
            end
            % Store total reward
            total_rewards(k) = reward_sum;
        end

        % Store statistics
        overheat_grid(ic, iw) = nanmean(overheat_times);  % mean ignoring NaNs
        meanOverheat(ic, iw) = mean(overheat_times);
        final_reward_grid(ic, iw) = mean(total_rewards);
        overheat_all{ic, iw} = overheat_times;

        fprintf("Cool p=%.2f  Warm p=%.2f → Mean Overheat = %.2f, Mean Reward = %.2f\n", ...
            p_cool, p_warm, meanOverheat(ic, iw), final_reward_grid(ic, iw));

    end
end

% ============================================================
%                3D SURFACE PLOT: Overheat Time
% ============================================================

[X, Y] = meshgrid(p_cool_array, p_warm_array);
figure;
contourf(X, Y, overheat_grid');
xlabel("Cool-state slow probability");
ylabel("Warm-state slow probability");
zlabel("Mean Time to Overheat");
title("3D Surface: Mean Overheat Time");
colorbar; shading interp; grid on; view(45,25);

% ============================================================
%                3D SURFACE PLOT: Final Reward
% ============================================================

figure;
contourf(X, Y, final_reward_grid');
xlabel("Cool-state slow probability");
ylabel("Warm-state slow probability");
zlabel("Mean Total Reward");
title("3D Surface: Mean Final Reward");
colorbar; shading interp; grid on; view(45,25);

% ============================================================
%                4D SURFACE PLOT
% ============================================================

figure;
surf(X, Y, overheat_grid', final_reward_grid');
hold on;
h=surf(X, Y, ones(length(overheat_grid))*20);
set(h,'edgecolor','none','facecolor',[.7 .5 .5], 'FaceAlpha', 0.9);
hold on;
g=surf(X, Y, ones(length(overheat_grid))*30);
set(g,'edgecolor','none','facecolor',[.8 .8 .8], 'FaceAlpha', 0.9);
xlabel("Cool-state slow probability");
ylabel("Warm-state slow probability");
zlabel("Mean Time to Overheat");
title("MDP Car Race");
fontsize(20,"points")
cb = colorbar;
cb.Label.String = 'Mean Total Reward';

