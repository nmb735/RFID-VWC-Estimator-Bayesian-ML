# This file is left empty intentionally to mark the directory as a package (subpackage).
# PACKAGE: backend.distance_estimator

# 1. Data Structure
#   - Combine snapshots (one CSV file) into a single data point. 
#   - Each snapshot contains multiple features (columns) and the target distance (labeled).
#   - Therefore, we create a feature vector per data point by concatenating the features from all snapshots.


# 2. Feature Engineering
#   - Per antenna features:
#       - Mean Signal Strength (RSSI)
#       - Std. Signal Signal Strength (RSSI_std)
#       - Unwrapped Phase (Phase)
#       - Std. Unwrapped Phase (Phase_std)
#       - Sine and Cosine of Phase (Phase_sin, Phase_cos)
#   - Cross-antenna features:
#       - Difference in Mean RSSI between antennas
#       - Difference in Unwrapped Phase between antennas
#       - Average RSSI across antennas
#       - Average Unwrapped Phase across antennas
#   - Frequency Features_
#       - Frequency
#       - Wavelength


# 3. Neural Network Architecture
#   - Must be MCU friendly (small size, low complexity).
#   - Input Layer: Accepts the engineered feature vector (D = 12).
#   - Hidden Layers: Two hidden layers with ReLU activation.
#       - First Hidden Layer: 16 neurons
#       - Second Hidden Layer: 8 neurons
#   - Output Layer: Single neuron for distance estimation (linear activation). Instead of predicting distance directly, predict log-distance to handle wide range of distances better, and acts as a built-in regularization.