"""
Value Iteration Algorithm for Grid World Environment
=====================================================
Course: Reinforcement Learning
Assignment: Question 1 - Value Iteration for MDP

This script implements the Value Iteration algorithm to find the optimal
policy for a fully observable 5x5 grid world environment.

Environment Specifications:
- Grid Size: 5x5
- Actions: Up, Down, Left, Right
- Reward: +10 for reaching goal state, -1 for every other step
- Discount Factor (gamma): 0.9
- Goal State: Bottom-right corner (4, 4)

Author: Student
Date: January 2025
"""

import numpy as np

# ============================================================================
# ENVIRONMENT CONFIGURATION
# ============================================================================

# Grid dimensions
GRID_ROWS = 5
GRID_COLS = 5

# Define the four possible actions
ACTIONS = ['UP', 'DOWN', 'LEFT', 'RIGHT']
NUM_ACTIONS = len(ACTIONS)

# Action to movement mapping (row_change, col_change)
# UP: decrease row, DOWN: increase row, LEFT: decrease col, RIGHT: increase col
ACTION_EFFECTS = {
    'UP': (-1, 0),
    'DOWN': (1, 0),
    'LEFT': (0, -1),
    'RIGHT': (0, 1)
}

# Goal state position (bottom-right corner)
GOAL_STATE = (4, 4)

# Reward configuration
GOAL_REWARD = 10    # Reward for reaching goal state
STEP_REWARD = -1    # Reward for every other step

# Discount factor (gamma)
GAMMA = 0.9

# Convergence threshold for value iteration
THETA = 1e-6  # Small threshold to determine convergence


# ============================================================================
# HELPER FUNCTIONS
# ============================================================================

def is_valid_state(row, col):
    """
    Check if a given state (row, col) is within the grid boundaries.
    
    Parameters:
        row (int): Row index of the state
        col (int): Column index of the state
    
    Returns:
        bool: True if state is valid (within grid), False otherwise
    """
    return 0 <= row < GRID_ROWS and 0 <= col < GRID_COLS


def get_next_state(state, action):
    """
    Determine the next state given current state and action.
    If the action would move the agent outside the grid, 
    the agent stays in the current state.
    
    Parameters:
        state (tuple): Current state as (row, col)
        action (str): Action to take ('UP', 'DOWN', 'LEFT', 'RIGHT')
    
    Returns:
        tuple: Next state as (row, col)
    """
    row, col = state
    row_change, col_change = ACTION_EFFECTS[action]
    
    # Calculate new position
    new_row = row + row_change
    new_col = col + col_change
    
    # Check if new position is valid; if not, stay in current state
    if is_valid_state(new_row, new_col):
        return (new_row, new_col)
    else:
        return state  # Agent stays in place if hitting a wall


def get_reward(state, next_state):
    """
    Get the reward for transitioning to next_state.
    
    Parameters:
        state (tuple): Current state
        next_state (tuple): Next state after taking action
    
    Returns:
        float: Reward value (+10 for goal, -1 otherwise)
    """
    if next_state == GOAL_STATE:
        return GOAL_REWARD
    else:
        return STEP_REWARD


def is_terminal_state(state):
    """
    Check if a state is terminal (goal state).
    
    Parameters:
        state (tuple): State to check
    
    Returns:
        bool: True if terminal state, False otherwise
    """
    return state == GOAL_STATE


# ============================================================================
# VALUE ITERATION ALGORITHM
# ============================================================================

def value_iteration():
    """
    Perform Value Iteration to find optimal value function and policy.
    
    The algorithm iteratively updates the value of each state using the
    Bellman optimality equation until convergence:
    
    V(s) = max_a [ R(s,a,s') + gamma * V(s') ]
    
    Returns:
        tuple: (V, policy, iterations)
            - V: numpy array of optimal state values
            - policy: numpy array of optimal actions for each state
            - iterations: number of iterations until convergence
    """
    
    # Initialize value function to zeros for all states
    V = np.zeros((GRID_ROWS, GRID_COLS))
    
    # Track number of iterations
    iterations = 0
    
    print("Starting Value Iteration...")
    print("=" * 60)
    
    while True:
        # Delta tracks the maximum change in value function this iteration
        delta = 0
        iterations += 1
        
        # Create a copy to store new values
        V_new = np.copy(V)
        
        # Iterate over all states in the grid
        for row in range(GRID_ROWS):
            for col in range(GRID_COLS):
                state = (row, col)
                
                # Skip terminal state (goal state has value 0)
                if is_terminal_state(state):
                    continue
                
                # Store old value for convergence check
                old_value = V[row, col]
                
                # Calculate Q-value for each action and find maximum
                action_values = []
                
                for action in ACTIONS:
                    # Get next state for this action
                    next_state = get_next_state(state, action)
                    next_row, next_col = next_state
                    
                    # Get reward for this transition
                    reward = get_reward(state, next_state)
                    
                    # Calculate Q-value: Q(s,a) = R + gamma * V(s')
                    # For deterministic environment, transition probability is 1
                    q_value = reward + GAMMA * V[next_row, next_col]
                    action_values.append(q_value)
                
                # Update value with maximum Q-value (Bellman optimality)
                V_new[row, col] = max(action_values)
                
                # Track maximum change for convergence check
                delta = max(delta, abs(old_value - V_new[row, col]))
        
        # Update value function
        V = V_new
        
        # Print progress every 10 iterations
        if iterations % 10 == 0:
            print(f"Iteration {iterations}: max delta = {delta:.8f}")
        
        # Check for convergence
        if delta < THETA:
            print(f"\nConverged after {iterations} iterations!")
            print(f"Final delta: {delta:.10f} < threshold {THETA}")
            break
    
    # Extract optimal policy from converged value function
    policy = extract_policy(V)
    
    return V, policy, iterations


def extract_policy(V):
    """
    Extract the optimal policy from the optimal value function.
    
    For each state, find the action that maximizes:
    R(s,a,s') + gamma * V(s')
    
    Parameters:
        V (numpy.ndarray): Optimal value function
    
    Returns:
        numpy.ndarray: Optimal policy (action index for each state)
    """
    
    # Initialize policy array
    policy = np.empty((GRID_ROWS, GRID_COLS), dtype=object)
    
    for row in range(GRID_ROWS):
        for col in range(GRID_COLS):
            state = (row, col)
            
            # For terminal state, no action needed
            if is_terminal_state(state):
                policy[row, col] = 'GOAL'
                continue
            
            # Find the action with highest Q-value
            best_action = None
            best_value = float('-inf')
            
            for action in ACTIONS:
                next_state = get_next_state(state, action)
                next_row, next_col = next_state
                reward = get_reward(state, next_state)
                
                # Calculate Q-value for this action
                q_value = reward + GAMMA * V[next_row, next_col]
                
                if q_value > best_value:
                    best_value = q_value
                    best_action = action
            
            policy[row, col] = best_action
    
    return policy


# ============================================================================
# VISUALIZATION AND OUTPUT FUNCTIONS
# ============================================================================

def print_value_function(V):
    """
    Print the value function in a formatted grid.
    
    Parameters:
        V (numpy.ndarray): Value function to print
    """
    print("\nOptimal Value Function V(s):")
    print("-" * 50)
    
    for row in range(GRID_ROWS):
        row_str = "| "
        for col in range(GRID_COLS):
            row_str += f"{V[row, col]:8.3f} | "
        print(row_str)
    print("-" * 50)


def print_policy(policy):
    """
    Print the optimal policy in a formatted grid with arrows.
    
    Parameters:
        policy (numpy.ndarray): Policy array with action names
    """
    # Arrow symbols for visualization
    action_symbols = {
        'UP': '↑',
        'DOWN': '↓',
        'LEFT': '←',
        'RIGHT': '→',
        'GOAL': '★'
    }
    
    print("\nOptimal Policy (arrows indicate best action):")
    print("-" * 35)
    
    for row in range(GRID_ROWS):
        row_str = "|  "
        for col in range(GRID_COLS):
            symbol = action_symbols.get(policy[row, col], '?')
            row_str += f"  {symbol}   |  "
        print(row_str)
    print("-" * 35)
    
    print("\nOptimal Policy (action names):")
    print("-" * 60)
    
    for row in range(GRID_ROWS):
        row_str = "| "
        for col in range(GRID_COLS):
            row_str += f"{policy[row, col]:^8} | "
        print(row_str)
    print("-" * 60)


def print_environment_info():
    """
    Print information about the environment configuration.
    """
    print("\n" + "=" * 60)
    print("GRID WORLD ENVIRONMENT - VALUE ITERATION")
    print("=" * 60)
    print(f"Grid Size: {GRID_ROWS} x {GRID_COLS}")
    print(f"Goal State: {GOAL_STATE}")
    print(f"Goal Reward: {GOAL_REWARD}")
    print(f"Step Reward: {STEP_REWARD}")
    print(f"Discount Factor (gamma): {GAMMA}")
    print(f"Convergence Threshold (theta): {THETA}")
    print("Actions: UP, DOWN, LEFT, RIGHT")
    print("=" * 60 + "\n")


# ============================================================================
# MAIN EXECUTION
# ============================================================================

if __name__ == "__main__":
    # Print environment configuration
    print_environment_info()
    
    # Run Value Iteration algorithm
    optimal_values, optimal_policy, num_iterations = value_iteration()
    
    # Print results
    print("\n" + "=" * 60)
    print("RESULTS")
    print("=" * 60)
    
    # Display optimal value function
    print_value_function(optimal_values)
    
    # Display optimal policy
    print_policy(optimal_policy)
    
    # Summary statistics
    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)
    print(f"Total iterations to convergence: {num_iterations}")
    print(f"Value at start state (0,0): {optimal_values[0, 0]:.4f}")
    print(f"Value at goal state (4,4): {optimal_values[4, 4]:.4f}")
    print("=" * 60)