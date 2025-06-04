import pcl
import cv2
import numpy as np
import open3d as o3d

def extract_building_edges(point_cloud_path, output_image_path):
    """
    Extracts building edges from a point cloud in the XY plane.
    """

    pcd = o3d.io.read_point_cloud(point_cloud_path)
    points = np.asarray(pcd.points)

    pcd_tree = o3d.geometry.KDTreeFlann(pcd)  # KD-tree for neighbor searches
    points_to_keep = []
    for i in range(len(points)):
        [k, idx] = pcd_tree.search_radius_vector_3d(pcd.points[i], 0.5) # search radius 0.5
        if k > 10: #if more than 10 neighbors
            points_to_keep.append(points[i])
    points = np.array(points_to_keep)

    # remove points below a certain Z-threshold for ground removal
    ground_threshold = np.percentile(points[:, 2], 10)  # 10th percentile as ground
    building_points = points[points[:, 2] > ground_threshold]

    xy_points = building_points[:, :2]

    x_min, y_min = np.min(xy_points, axis=0)
    x_max, y_max = np.max(xy_points, axis=0)
    img_width = int(x_max - x_min) + 10  # Add some padding
    img_height = int(y_max - y_min) + 10
    image = np.zeros((img_height, img_width), dtype=np.uint8)

    for x, y in xy_points:
         img_x = int(x - x_min)
         img_y = int(y - y_min)
         if 0 <= img_x < img_width and 0 <= img_y < img_height: # Check bounds to avoid errors
            image[img_y, img_x] = 255 # Set pixel to white

    # Edge Detection (Canny)
    edges = cv2.Canny(image, 50, 150)

    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    simplified_contours = []
    for contour in contours:
        epsilon = 0.005 * cv2.arcLength(contour, True) #adjust epsilon value
        simplified_contour = cv2.approxPolyDP(contour, epsilon, True)
        simplified_contours.append(simplified_contour)

    contour_image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    cv2.drawContours(contour_image, simplified_contours, -1, (0, 0, 255), 2)  # Draw in red edges

    # saving
    cv2.imwrite(output_image_path, contour_image)

    print(f"Building edges saved to {output_image_path}")


point_cloud_file = "glim_map.ply"
output_image_file = "building_edges2.png"
extract_building_edges(point_cloud_file, output_image_file)