import random
import pickle
import csv


class QLearn:
    def __init__(self, actions, epsilon, alpha, gamma):
        self.q = {}
        self.epsilon = epsilon  # exploration constant
        self.alpha = alpha      # discount constant
        self.gamma = gamma      # discount factor
        self.actions = actions

    def loadQ(self, filename):
        '''
        Load the Q state-action values from a pickle file.
        '''
        with open(filename + ".pickle", "rb") as f:
            self.q = pickle.load(f)

        print("Loaded file: {}".format(filename+".pickle"))

    def saveQ(self, filename):
        '''
        Save the Q state-action values in a pickle file.
        '''
        with open(filename + ".pickle", "wb") as f:
            pickle.dump(self.q, f)

        with open(filename + ".csv", "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["state", "action", "q_value"])
            for (state, action), q in self.q.items():
                writer.writerow([state, action, q])

        print("Wrote to file: {}".format(filename+".pickle"))

    def getQ(self, state, action):
        '''
        @brief returns the state, action Q value or 0.0 if the value is 
            missing
        '''
        return self.q.get((tuple(state), action), 0.0)

    def chooseAction(self, state, return_q=False):
        '''
        @brief returns a random action epsilon % of the time or the action 
            associated with the largest Q value in (1-epsilon)% of the time
        '''

        if random.random() < self.epsilon:
            action = random.choice(self.actions)
            q_val = self.getQ(state, action)
            return (action, q_val) if return_q else action

        q_values = [self.getQ(state, a) for a in self.actions]
        max_q = max(q_values)

        best_actions = [a for a, q in zip(self.actions, q_values) if q == max_q]
        action = random.choice(best_actions)

        return (action, max_q) if return_q else action

    def learn(self, state1, action1, reward, state2):
        '''
        @brief updates the Q(state,value) dictionary using the bellman update
            equation
        '''
        key = (tuple(state1), action1)
        old_q = self.q.get(key, 0.0)

        max_q_next = max([self.getQ(state2, a) for a in self.actions])

        self.q[key] = old_q + self.alpha * (reward + self.gamma * max_q_next - old_q)
