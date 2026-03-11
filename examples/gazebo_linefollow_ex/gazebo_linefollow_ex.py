#!/usr/bin/env python3
import gym
from gym import wrappers
import gym_gazebo
import time
import numpy
import random
import time
import cv2

import qlearn
import liveplot

from matplotlib import pyplot as plt


def render():
    render_skip = 500  # Skip first X episodes.
    render_interval = 50  # Show render Every Y episodes.
    render_episodes = 2  # Show Z episodes every rendering.

    if (x % render_interval == 0) and (x != 0) and (x > render_skip):
        env.render()
    elif (((x-render_episodes) % render_interval == 0) and (x != 0) and
          (x > render_skip) and (render_episodes < x)):
        env.render(close=True)

def build_dashboard(roi, episode, action, reward, cumulated, epsilon, q_table):
    DASH_W, DASH_H = 900, 600
    dashboard = numpy.zeros((DASH_H, DASH_W, 3), dtype=numpy.uint8)
    dashboard[:] = (30, 30, 30)

    # --- ROI (top, full width) ---
    if roi is not None:
        roi_resized = cv2.resize(roi, (880, 220))
        dashboard[10:230, 10:890] = roi_resized
        cv2.putText(dashboard, "Camera ROI", (10, 250),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (180,180,180), 1)

    # --- Stats ---
    stats = [
        f"Episode:     {episode}",
        f"Action:      {action}",
        f"Step Reward: {reward}",
        f"Cumulated:   {cumulated:.1f}",
        f"Epsilon:     {epsilon:.3f}",
    ]
    for i, text in enumerate(stats):
        cv2.putText(dashboard, text, (10, 275 + i*28),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 180), 1)

    # --- Q-table heatmap ---
    if q_table:
        states = sorted(set(s for (s, a) in q_table.keys()))
        if states:
            data = numpy.array([[q_table.get((s, a), 0.0)
                                  for a in range(5)]
                                 for s in states], dtype=numpy.float32)
            norm = cv2.normalize(data, None, 0, 255, cv2.NORM_MINMAX)
            heatmap = cv2.applyColorMap(norm.astype(numpy.uint8), cv2.COLORMAP_HOT)
            heatmap = cv2.resize(heatmap, (820, 160), interpolation=cv2.INTER_NEAREST)
            dashboard[420:580, 70:890] = heatmap

            # Action column labels
            labels = ['FWD', 'LEFT', 'RIGHT', 'eLEFT', 'eRIGHT']
            for i, label in enumerate(labels):
                x = 70 + int(i * 820/5) + 10
                cv2.putText(dashboard, label, (x, 412),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200,200,200), 1)

            # Highlight current action column
            col_w = 820 // 5
            cv2.rectangle(dashboard,
                          (70 + action * col_w, 420),
                          (70 + (action+1) * col_w, 580),
                          (255, 255, 255), 2)

            # State row labels
            state_labels = {
                (1,0,0,0,0): 'eL',
                (0,1,0,0,0): 'L',
                (0,0,1,0,0): 'C',
                (0,0,0,1,0): 'R',
                (0,0,0,0,1): 'eR'
            }
            row_h = 160 // len(states)
            for i, s in enumerate(states):
                y_pos = 420 + i * row_h + row_h // 2
                label = state_labels.get(s, str(list(s)))
                cv2.putText(dashboard, label, (10, y_pos),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255,255,255), 1)

            cv2.putText(dashboard, "Q-Table Heatmap (states x actions)",
                        (70, 595), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (180,180,180), 1)

    cv2.imshow("Training Dashboard", dashboard)
    cv2.waitKey(1)


if __name__ == '__main__':

    env = gym.make('Gazebo_linefollow-v0')

    outdir = '/tmp/gazebo_gym_experiments'
    env = gym.wrappers.Monitor(env, outdir, force=True)
    plotter = liveplot.LivePlot(outdir)

    last_time_steps = numpy.ndarray(0)

    qlearn = qlearn.QLearn(actions=range(env.action_space.n),
                           alpha=0.2, gamma=0.8, epsilon=0.9)


    # qlearn.loadQ("QValues_A+")

    initial_epsilon = qlearn.epsilon

    epsilon_discount = 0.99#0.9986

    start_time = time.time()
    total_episodes = 10000
    highest_reward = 0

    for x in range(total_episodes):
        done = False

        cumulated_reward = 0  # Should going forward give more reward then L/R?

        if qlearn.epsilon > 0.05:
            qlearn.epsilon *= epsilon_discount

        observation = env.reset()
        state = ','.join(map(str, observation))

        # render() #defined above, not env.render()

        i = -1
        while True:
            i += 1

            # Pick an action based on the current state
            action = qlearn.chooseAction(state)
            # Execute the action and get feedback
            observation, reward, done, info = env.step(action)
            nextState = ','.join(map(str, observation))

            qlearn.learn(state, action, reward, nextState)
            build_dashboard(env.env.last_roi, x, action, reward, cumulated_reward, qlearn.epsilon, qlearn.q)
            cumulated_reward += reward

            env._flush(force=True)

            if not(done):
                state = nextState
            else:
                last_time_steps = numpy.append(last_time_steps, [int(i + 1)])
                break

        print("===== Completed episode {}".format(x))

        if cumulated_reward > highest_reward:
            highest_reward = cumulated_reward
            qlearn.saveQ("QValues_a")

        if (x > 0) and (x % 5 == 0):
            qlearn.saveQ("QValues_hm")
            plotter.plot(env)

        m, s = divmod(int(time.time() - start_time), 60)
        h, m = divmod(m, 60)
        print ("Starting EP: " + str(x+1) +
               " - [alpha: " + str(round(qlearn.alpha, 2)) +
               " - gamma: " + str(round(qlearn.gamma, 2)) +
               " - epsilon: " + str(round(qlearn.epsilon, 2)) +
               "] - Reward: " + str(cumulated_reward) +
               "     Time: %d:%02d:%02d" % (h, m, s))

    # Github table content
    print ("\n|"+str(total_episodes)+"|"+str(qlearn.alpha)+"|" +
           str(qlearn.gamma)+"|"+str(initial_epsilon)+"*" +
           str(epsilon_discount)+"|"+str(highest_reward) + "| PICTURE |")

    l = last_time_steps.tolist()
    l.sort()

    # print("Parameters: a="+str)
    print("Overall score: {:0.2f}".format(last_time_steps.mean()))
    print("Best 100 score: {:0.2f}".
          format(reduce(lambda x, y: x + y, l[-100:]) / len(l[-100:])))

    env.close()


