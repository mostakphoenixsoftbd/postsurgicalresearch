Q(s, a) ← Q(s, a) + α [r + γ max Q(s', a') - Q(s, a)]
         ↑          ↑  ↑   ↑      ↑           ↑
    Current Q   Learning Reward Discount Best future Current Q
                  rate          factor   Q-value




# Initialize Q-table with zeros
Q = {}

for episode in range(1000):  # Many learning experiences
    state = initial_state
    
    while not done:
        # 1. Choose action (exploration vs exploitation)
        if random() < epsilon:
            action = random_action()  # Explore
        else:
            action = argmax(Q[state])  # Exploit (best known)
        
        # 2. Take action, observe result
        next_state, reward, done = environment.step(action)
        
        # 3. Update Q-value (THE LEARNING STEP)
        old_q = Q[state, action]
        future_q = max(Q[next_state])  # Best future value
        new_q = old_q + α * (reward + γ * future_q - old_q)
        Q[state, action] = new_q
        
        # 4. Move to next state
        state = next_state