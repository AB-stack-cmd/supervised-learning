import matplotlib.pyplot as plt
import numpy as np

# Create a 10x10x3 RGB array
apple_pixels = np.full((10, 10, 3), 255, dtype=np.uint8) # Start with white background

# Define the apple body (Yellow)
apple_pixels[2, 2:8] = [255, 225, 53]
apple_pixels[3:7, 1:9] = [255, 225, 53]
apple_pixels[7, 2:8] = [255, 225, 53]
apple_pixels[8, 3:7] = [255, 225, 53]

# Add the stem (Brown)
apple_pixels[0:2, 4] = [101, 67, 33]

# Add a leaf (Green)
apple_pixels[0, 5:7] = [50, 205, 50]

# Display the apple
plt.imshow(apple_pixels)
plt.axis('off') # Hide axes for a cleaner look
plt.show()
 