
% This code generates a structure of the parameters required for the MDP 
% Change the parameters according to the system you are modeling
% Parameters given are for deterministic movement of robot (left or right)
% in the six state system given as last week's project 

K=6; %Number of states
Na = 2; % Number of actions (1: Left; 2: Right)
gamma = 0.35; % Discount factor

%Transition Probability Matrices for each action
% Action: Move Left 
PL = [0 0 0 0 0 0;
      1 0 0 0 0 0;
      0 1 0 0 0 0;
      0 0 1 0 0 0;
      0 0 0 1 0 0;
      0 0 0 0 0 0;
      ];

%Action: Move Right

PR = [0 0 0 0 0 0;
    0 0 1 0 0 0;
    0 0 0 1 0 0;
    0 0 0 0 1 0;
    0 0 0 0 0 1;
    0 0 0 0 0 0;
      ];

%Reward Matrices for each action
RewL =[0 0 0 0 0 0;
       1 0 0 0 0 0;
       0 0 0 0 0 0;
       0 0 0 0 0 0;
       0 0 0 0 0 0;
       0 0 0 0 0 0;
       ];


RewR =[0 0 0 0 0 0;
         0 0 0 0 0 0;
         0 0 0 0 0 0; 
         0 0 0 0 0 0;
         0 0 0 0 0 5;
         0 0 0 0 0 0;
         ];

TerminalStates = [1 6];

PA = zeros(K,K,Na);
RA = zeros(K,K,Na);

% Initialize the transition probabilities for actions
PA(:, :, 1) = PL; % Transition probabilities for action Left
PA(:, :, 2) = PR; % Transition probabilities for action Right
% Initialize the rewards for transitions and actions 
RA(:,:,1) = RewL;
RA(:,:,2) = RewR;

%create a structure to capture all parameters that are input to Bellman MDP
mdpQinp = struct();

mdpQinp.nStates = K;
mdpQinp.nActions = Na;
mdpQinp.Actions = ["Left";"Right";];
mdpQinp.P = PA;
mdpQinp.Rewards = RA;
mdpQinp.gamma = gamma;
mdpQinp.TerminalStates = TerminalStates;

disp(mdpQinp.gamma);
 
save('mdpQinp.mat','mdpQinp');

