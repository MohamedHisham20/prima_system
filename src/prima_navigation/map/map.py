import numpy as np
from PIL import Image

# Map properties based on your dummy_map.yaml
width, height = 100, 100 

# Create a white background (255 = white/free space)
data = np.full((height, width), 255, dtype=np.uint8)

# --- Draw Obstacles (0 = black/occupied) ---

# 1. Add a border/outer walls
data[0:2, :] = 0      # Top wall
data[-2:, :] = 0      # Bottom wall
data[:, 0:2] = 0      # Left wall
data[:, -2:] = 0      # Right wall

# 2. Add a central pillar (simulating a table or column)
data[40:60, 40:60] = 0

# 3. Add a horizontal wall (forcing the planner to go around)
data[70:72, 20:80] = 0

# Save the image back to your maps folder
output_path = "/home/nouran/localplanning_ws/maps/dummy_map2.pgm"
img = Image.fromarray(data)
img.save(output_path)

print(f"New dummy map with obstacles saved to {output_path}")