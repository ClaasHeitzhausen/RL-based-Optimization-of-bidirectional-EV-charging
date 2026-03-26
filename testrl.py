import numpy as np
import random

# Grid world parameters
W, H = 6, 6
start = (0, 0)
goal  = (5, 5)
actions = [(0,1),(1,0),(0,-1),(-1,0)]  # up,right,down,left
n_actions = len(actions)

def state_to_idx(s): return s[1]*W + s[0]
def in_bounds(x,y): return 0 <= x < W and 0 <= y < H

def step(state, action):
    ax, ay = actions[action]
    nx, ny = state[0]+ax, state[1]+ay
    if not in_bounds(nx, ny):
        nx, ny = state  # bump stays in place (or you can penalize)
    next_state = (nx, ny)
    if next_state == goal:
        return next_state, 100.0, True   # big positive when reaching goal
    else:
        return next_state, -1.0, False   # small step penalty => shortest path

# Q-table: shape (n_states, n_actions)
n_states = W * H
Q = np.zeros((n_states, n_actions))

# Hyperparams
alpha = 0.1
gamma = 0.99
epsilon = 0.3
epsilon_decay = 0.9995
min_epsilon = 0.01
n_episodes = 5000
max_steps = 200

for ep in range(n_episodes):
    state = start
    s_idx = state_to_idx(state)
    for t in range(max_steps):
        # epsilon-greedy
        if random.random() < epsilon:
            a = random.randrange(n_actions)
        else:
            a = int(np.argmax(Q[s_idx]))
        next_state, r, done = step(state, a)
        ns_idx = state_to_idx(next_state)

        # Q-learning update
        best_next = np.max(Q[ns_idx])
        td_target = r + gamma * best_next
        td_error  = td_target - Q[s_idx, a]
        Q[s_idx, a] += alpha * td_error

        state, s_idx = next_state, ns_idx
        if done:
            break

    # decay exploration
    epsilon = max(min_epsilon, epsilon * epsilon_decay)

# Derive greedy policy
policy = np.argmax(Q, axis=1)
# Print policy as arrows
arrow = {0:'↑',1:'→',2:'↓',3:'←'}
for y in range(H):
    row = ''
    for x in range(W):
        if (x,y)==goal:
            row += ' G '
        else:
            row += f' {arrow[policy[state_to_idx((x,y))]]} '
    print(row)
