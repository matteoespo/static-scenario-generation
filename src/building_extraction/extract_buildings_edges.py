import open3d as o3d
import numpy as np
import matplotlib.pyplot as plt
from shapely.geometry import MultiPoint, Polygon
from shapely.ops import unary_union
from scipy.spatial import Delaunay

def alpha_shape(points, alpha=5.0):
    """
    Compute the alpha shape (concave hull) of a set of 2D points.
    """
    if len(points) < 4:
        return None
    
    tri = Delaunay(points)
    edges = set()

    for simplex in tri.simplices:
        for i in range(3):
            p1, p2 = simplex[i], simplex[(i + 1) % 3]
            edge = tuple(sorted([p1, p2]))

            a, b, c = points[simplex]
            circum_radius = np.linalg.norm(a - b) * np.linalg.norm(b - c) * np.linalg.norm(c - a) / (
                4.0 * np.abs(np.linalg.det(np.array([a - c, b - c])) / 2.0)
            )
            
            if circum_radius < alpha:
                edges.add(edge)

    return edges

# Load the PCD file
pcd = o3d.io.read_point_cloud("highdef_campus.pcd")
points = np.asarray(pcd.points)

z_threshold = 3.5
filtered_points = points[points[:, 2] > z_threshold]

points_2d = filtered_points[:, :2]

# Compute the alpha shape (concave hull)
edges = alpha_shape(points_2d, alpha=5.0)

# Visualization
plt.figure(figsize=(10, 10))
plt.scatter(points_2d[:, 0], points_2d[:, 1], color='gray', alpha=0.5, label="Point Cloud (XY)")

if edges:
    for edge in edges:
        p1, p2 = points_2d[list(edge)]
        plt.plot([p1[0], p2[0]], [p1[1], p2[1]], color='red', linewidth=2)

plt.xlabel('X')
plt.ylabel('Y')
plt.title('Building Edges Extraction Using Alpha Shape')
plt.legend()
plt.grid(True)
plt.axis('equal')

# Save and show plot
plt.savefig("building_alpha_shape.png", dpi=300, bbox_inches='tight')
plt.show()
