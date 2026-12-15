
%load input parameters and extract for Bellman 

mdpQinp_params = load('mdpQinp.mat');
fNames = fieldnames(mdpQinp_params);
disp(mdpQinp_params.(fNames{1}))

inpparam = mdpQinp_params.mdpQinp;

gamma = inpparam.gamma;
nStates = inpparam.nStates;
nA = inpparam.nActions;
P = inpparam.P;
R = inpparam.Rewards;
Actions = inpparam.Actions;
TerminalStates = inpparam.TerminalStates;
disp(TerminalStates);

%disp(length(Actions))
%disp(Actions(1,1))
%disp(Actions(2,1))
disp(TerminalStates);

states = linspace(1,nStates,nStates);
disp(states);
Qstates = setdiff(states,TerminalStates);

disp(Qstates);

K = nStates;
Niter = 10;       % Number of iterations to run Bellman 
epsilon = 0.01;   % this checks for convergence of Q states 
err = zeros(Niter);
indx = zeros(Niter);

Q = zeros(K,nA);
Q_old= Q;

for iter = 1:Niter
    disp(iter);
    Q_old = Q; % Store the old Q-values
    for s = 1:K
        for a = 1:nA
            argQ = 0.0;
            for sp = 1:K
                argQ = argQ + P(s,sp,a)*(R(s,sp,a)+gamma * max(Q(sp,:)));
            end
            Q(s,a) = argQ;
        end
    end
    disp(Q);
    
    err(iter) = abs(sum((sum(Q - Q_old))));
    indx(iter) = iter; 
  
    if err(iter)< epsilon
        itmax = iter;
        break; % Convergence check
    end
end

fprintf('Final Q:\n');
disp(Q);

fprintf('Final Policy with Gamma = %f : \n',gamma);
Pol = zeros(K);

for s = 1:K
    sv = ismember(s,Qstates);
    if sv
        [maxValue,maxIndx]=max(Q(s,:));
        Pol(s,1) = maxIndx;
        fprintf(" State: %d, Action: %d %s \n",s,Pol(s,1),Actions(Pol(s,1),1));
    end
end



figure;
plot(indx(1:itmax),err(1:itmax),'-*');
xlabel('iteration');
ylabel('Successive change in Q state value');
title('Convergence of Q states')





