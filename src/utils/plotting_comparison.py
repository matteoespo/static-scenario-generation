import pandas as pd
import matplotlib.pyplot as plt

# Load csv files
df1 = pd.read_csv('detected_objects_yolo.csv')
df2 = pd.read_csv('detected_objects.csv')

plt.figure(figsize=(10, 8))

# File 1
for _, row in df1.iterrows():
    x1, y1, x2, y2 = row['x1'], row['y1'], row['x2'], row['y2']
    width = x2 - x1
    height = y2 - y1
    plt.gca().add_patch(plt.Rectangle((x1, y1), width, height, edgecolor='blue', facecolor='none', label='YOLO' if _ == 0 else None))

# File 2
for _, row in df2.iterrows():
    x, y = row['x'], row['y']
    dx, dy = row['orientation_x'], row['orientation_y']
    plt.plot(x, y, 'ro', label='Other Detection' if _ == 0 else None)  # center point
    plt.arrow(x, y, dx, dy, color='red', head_width=5, length_includes_head=True)

plt.title('Object Detection Comparison')
plt.xlabel('X')
plt.ylabel('Y')
plt.legend()
plt.grid(True)
plt.axis('equal')
plt.tight_layout()
plt.show()
