
#include <iostream>
using namespace std;

// Define the MDP structure
struct MDP
{
    int nStates;
    int nActions;
    double gamma;

    double P[6][6][2];
    double Rewards[6][6][2];

    int TerminalStates[2];
};

int main()
{
    // MDP Parameters
    int K = 6;
    int Na = 2;
    double gamma = 0.35;

    // Transition Probability Matrix for Move Left
    double PL[6][6] = {
        {0, 0, 0, 0, 0, 0},
        {1, 0, 0, 0, 0, 0},
        {0, 1, 0, 0, 0, 0},
        {0, 0, 1, 0, 0, 0},
        {0, 0, 0, 1, 0, 0},
        {0, 0, 0, 0, 0, 0}
    };

    // Transition Probability Matrix for Move Right
    double PR[6][6] = {
        {0, 0, 0, 0, 0, 0},
        {0, 0, 1, 0, 0, 0},
        {0, 0, 0, 1, 0, 0},
        {0, 0, 0, 0, 1, 0},
        {0, 0, 0, 0, 0, 1},
        {0, 0, 0, 0, 0, 0}
    };

    // Reward Matrix for Move Left
    double RewL[6][6] = {
        {0, 0, 0, 0, 0, 0},
        {1, 0, 0, 0, 0, 0},
        {0, 0, 0, 0, 0, 0},
        {0, 0, 0, 0, 0, 0},
        {0, 0, 0, 0, 0, 0},
        {0, 0, 0, 0, 0, 0}
    };

    // Reward Matrix for Move Right
    double RewR[6][6] = {
        {0, 0, 0, 0, 0, 0},
        {0, 0, 0, 0, 0, 0},
        {0, 0, 0, 0, 0, 0},
        {0, 0, 0, 0, 0, 0},
        {0, 0, 0, 0, 0, 5},
        {0, 0, 0, 0, 0, 0}
    };

    // Terminal States
    int TerminalStates[2] = {1, 6};

    // Create MDP structure
    MDP mdpQinp;

    mdpQinp.nStates = K;
    mdpQinp.nActions = Na;
    mdpQinp.gamma = gamma;

    mdpQinp.TerminalStates[0] = 1;
    mdpQinp.TerminalStates[1] = 6;

    // Copy Transition Probability Matrices
    for (int i = 0; i < K; i++)
    {
        for (int j = 0; j < K; j++)
        {
            mdpQinp.P[i][j][0] = PL[i][j];
            mdpQinp.P[i][j][1] = PR[i][j];
        }
    }

    // Copy Reward Matrices
    for (int i = 0; i < K; i++)
    {
        for (int j = 0; j < K; j++)
        {
            mdpQinp.Rewards[i][j][0] = RewL[i][j];
            mdpQinp.Rewards[i][j][1] = RewR[i][j];
        }
    }

    // Display MDP Parameters
    cout << "Number of States: " << mdpQinp.nStates << endl;
    cout << "Number of Actions: " << mdpQinp.nActions << endl;
    cout << "Discount Factor: " << mdpQinp.gamma << endl;

    cout << "Terminal States: ";

    for (int i = 0; i < 2; i++)
    {
        cout << mdpQinp.TerminalStates[i] << " ";
    }

    cout << endl;

    return 0;
}
