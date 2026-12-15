
#include <iostream>
#include <cmath>
#include <iomanip>
using namespace std;

int main()
{
    // ---------------------------------
    // MDP Parameters
    // ---------------------------------

    int K = 6;
    int Na = 2;
    double gamma = 0.35;

    // ---------------------------------
    // Transition Probability Matrices
    // ---------------------------------

    // Move Left
    double PL[6][6] = {
        {0, 0, 0, 0, 0, 0},
        {1, 0, 0, 0, 0, 0},
        {0, 1, 0, 0, 0, 0},
        {0, 0, 1, 0, 0, 0},
        {0, 0, 0, 1, 0, 0},
        {0, 0, 0, 0, 0, 0}
    };

    // Move Right
    double PR[6][6] = {
        {0, 0, 0, 0, 0, 0},
        {0, 0, 1, 0, 0, 0},
        {0, 0, 0, 1, 0, 0},
        {0, 0, 0, 0, 1, 0},
        {0, 0, 0, 0, 0, 1},
        {0, 0, 0, 0, 0, 0}
    };

    // ---------------------------------
    // Reward Matrices
    // ---------------------------------

    // Move Left
    double RewL[6][6] = {
        {0, 0, 0, 0, 0, 0},
        {1, 0, 0, 0, 0, 0},
        {0, 0, 0, 0, 0, 0},
        {0, 0, 0, 0, 0, 0},
        {0, 0, 0, 0, 0, 0},
        {0, 0, 0, 0, 0, 0}
    };

    // Move Right
    double RewR[6][6] = {
        {0, 0, 0, 0, 0, 0},
        {0, 0, 0, 0, 0, 0},
        {0, 0, 0, 0, 0, 0},
        {0, 0, 0, 0, 0, 0},
        {0, 0, 0, 0, 0, 5},
        {0, 0, 0, 0, 0, 0}
    };

    // ---------------------------------
    // Terminal States
    // ---------------------------------

    int TerminalStates[2] = {1, 6};

    // ---------------------------------
    // Create MDP Structure
    // ---------------------------------

    struct MDP
    {
        int nStates;
        int nActions;
        double gamma;

        double P[6][6][2];
        double Rewards[6][6][2];

        int TerminalStates[2];
    };

    MDP mdpQinp;

    mdpQinp.nStates = K;
    mdpQinp.nActions = Na;
    mdpQinp.gamma = gamma;

    mdpQinp.TerminalStates[0] = 1;
    mdpQinp.TerminalStates[1] = 6;

    // Copy Transition and Reward Matrices

    for (int i = 0; i < K; i++)
    {
        for (int j = 0; j < K; j++)
        {
            mdpQinp.P[i][j][0] = PL[i][j];
            mdpQinp.P[i][j][1] = PR[i][j];

            mdpQinp.Rewards[i][j][0] = RewL[i][j];
            mdpQinp.Rewards[i][j][1] = RewR[i][j];
        }
    }

    // ---------------------------------
    // Extract Parameters for Bellman
    // ---------------------------------

    gamma = mdpQinp.gamma;
    int nStates = mdpQinp.nStates;
    int nA = mdpQinp.nActions;

    double P[6][6][2];
    double R[6][6][2];

    for (int s = 0; s < nStates; s++)
    {
        for (int sp = 0; sp < nStates; sp++)
        {
            for (int a = 0; a < nA; a++)
            {
                P[s][sp][a] = mdpQinp.P[s][sp][a];
                R[s][sp][a] = mdpQinp.Rewards[s][sp][a];
            }
        }
    }

    // ---------------------------------
    // Bellman Parameters
    // ---------------------------------

    int Niter = 10;
    double epsilon = 0.01;

    double Q[6][2] = {};
    double Q_old[6][2] = {};

    double err[10] = {};
    int indx[10] = {};

    // ---------------------------------
    // Bellman Iteration
    // ---------------------------------

    int itmax = Niter;

    for (int iter = 0; iter < Niter; iter++)
    {
        cout << "\nIteration: " << iter + 1 << endl;

        // Store old Q values
        for (int s = 0; s < K; s++)
        {
            for (int a = 0; a < Na; a++)
            {
                Q_old[s][a] = Q[s][a];
            }
        }

        // Calculate new Q values
        for (int s = 0; s < K; s++)
        {
            for (int a = 0; a < Na; a++)
            {
                double argQ = 0.0;

                for (int sp = 0; sp < K; sp++)
                {
                    double maxQ = Q[sp][0];

                    for (int ap = 1; ap < Na; ap++)
                    {
                        if (Q[sp][ap] > maxQ)
                        {
                            maxQ = Q[sp][ap];
                        }
                    }

                    argQ += P[s][sp][a] *
                            (R[s][sp][a] + gamma * maxQ);
                }

                Q[s][a] = argQ;
            }
        }

        // Display Q values
        cout << "Q Values:\n";

        for (int s = 0; s < K; s++)
        {
            cout << "State " << s + 1 << ": ";

            for (int a = 0; a < Na; a++)
            {
                cout << Q[s][a] << " ";
            }

            cout << endl;
        }

        // Calculate successive change
        double totalChange = 0.0;

        for (int s = 0; s < K; s++)
        {
            for (int a = 0; a < Na; a++)
            {
                totalChange += Q[s][a] - Q_old[s][a];
            }
        }

        err[iter] = abs(totalChange);
        indx[iter] = iter + 1;

        // Check convergence
        if (err[iter] < epsilon)
        {
            itmax = iter + 1;
            break;
        }
    }

    // ---------------------------------
    // Display Final Q Values
    // ---------------------------------

    cout << "\nFinal Q Values:\n";

    for (int s = 0; s < K; s++)
    {
        cout << "State " << s + 1 << ": ";

        for (int a = 0; a < Na; a++)
        {
            cout << Q[s][a] << " ";
        }

        cout << endl;
    }

    // ---------------------------------
    // Calculate Optimal Policy
    // ---------------------------------

    cout << "\nFinal Policy with Gamma = "
         << gamma << endl;

    cout << "State\tAction\n";

    for (int s = 0; s < K; s++)
    {
        bool terminal = false;

        for (int i = 0; i < 2; i++)
        {
            if (s + 1 == mdpQinp.TerminalStates[i])
            {
                terminal = true;
            }
        }

        if (!terminal)
        {
            int maxIndx = 0;

            if (Q[s][1] > Q[s][0])
            {
                maxIndx = 1;
            }

            if (maxIndx == 0)
                cout << s + 1 << "\tLeft\n";
            else
                cout << s + 1 << "\tRight\n";
        }
    }

    // ---------------------------------
    // Display Convergence Information
    // ---------------------------------

    cout << "\nConvergence Information:\n";

    for (int i = 0; i < itmax; i++)
    {
        cout << "Iteration " << indx[i]
             << "  Error: " << err[i] << endl;
    }

    return 0;
}
