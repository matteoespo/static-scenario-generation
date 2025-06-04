import open3d as o3d
import numpy as np
import matplotlib.pyplot as plt
import alphashape
import csv

def compute_geometric_features(points, radius, min_neighbors=5):
    """
    Computes geometric features (linearity, planarity, sphericity) for each point
    based on its local neighborhood.
    """
    num_points = points.shape[0]
    linearity = np.zeros(num_points)
    planarity = np.zeros(num_points)
    sphericity = np.zeros(num_points)
    is_valid_feature = np.zeros(num_points, dtype=bool)

    if num_points == 0:
        return linearity, planarity, sphericity, is_valid_feature

    pcd_for_tree = o3d.geometry.PointCloud()
    pcd_for_tree.points = o3d.utility.Vector3dVector(points)
    kdtree = o3d.geometry.KDTreeFlann(pcd_for_tree)

    for i in range(num_points):
        [k, idx, _] = kdtree.search_radius_vector_3d(points[i], radius)

        if k >= min_neighbors:
            neighborhood = points[idx, :]
            
            if neighborhood.shape[0] > 1:
                centered_neighborhood = neighborhood - np.mean(neighborhood, axis=0)
                if centered_neighborhood.shape[0] >= 3:
                    cov_matrix = np.cov(centered_neighborhood.T)
                    
                    eigenvalues, _ = np.linalg.eigh(cov_matrix)
                    sorted_eigenvalues = np.sort(eigenvalues)[::-1]
                    
                    lambda1, lambda2, lambda3 = sorted_eigenvalues[0], sorted_eigenvalues[1], sorted_eigenvalues[2]
                    
                    if lambda1 > 1e-6:
                        linearity[i] = (lambda1 - lambda2) / lambda1
                        planarity[i] = (lambda2 - lambda3) / lambda1
                        sphericity[i] = lambda3 / lambda1
                        is_valid_feature[i] = True
                    else:
                        if lambda1 < 1e-9 and lambda2 < 1e-9 and lambda3 < 1e-9:
                            sphericity[i] = 1.0
                            is_valid_feature[i] = True
            
    return linearity, planarity, sphericity, is_valid_feature


def filter_points_by_geometry(
    points_3d, 
    neighborhood_radius=0.5,
    min_valid_neighbors=5,
    L_threshold=0.4,
    P_threshold=0.4,
    S_max_threshold=0.25
    ):
    """
    Filters 3D points based on their local geometric properties (linearity, planarity, sphericity).
    Aims to keep points belonging to linear or planar structures (like buildings)
    and remove points from more scattered/spherical structures (like tree canopies).
    """
    print(f"Starting geometric filtering with radius {neighborhood_radius}...")
    if points_3d.shape[0] == 0:
        print("No points to filter by geometry.")
        return points_3d

    linearity, planarity, sphericity, is_valid_feature = compute_geometric_features(points_3d, neighborhood_radius, min_valid_neighbors)
    
    keep_mask = ( (linearity > L_threshold) | (planarity > P_threshold) ) & \
                  (sphericity < S_max_threshold) & \
                  is_valid_feature


    print(f"Computed geometric features. Initial valid features for {np.sum(is_valid_feature)} points.")
    print(f"Points satisfying linearity > {L_threshold}: {np.sum(linearity[is_valid_feature] > L_threshold)}")
    print(f"Points satisfying planarity > {P_threshold}: {np.sum(planarity[is_valid_feature] > P_threshold)}")
    print(f"Points satisfying sphericity < {S_max_threshold}: {np.sum(sphericity[is_valid_feature] < S_max_threshold)}")
    
    filtered_points = points_3d[keep_mask]
    print(f"Geometric filtering kept {len(filtered_points)} out of {len(points_3d)} points.")
    return filtered_points


def extract_building_edges_from_ply(
    ply_file_path,
    output_image_path="building_edges_xy.png",
    output_csv_path="edge_coordinates_xy.csv",
    alpha_value=None,
    ground_z_threshold=None,
    enable_geometric_filtering=False,
    geom_filter_radius=0.5,
    geom_filter_L_thresh=0.4,
    geom_filter_P_thresh=0.4,
    geom_filter_S_max_thresh=0.25,
    geom_min_neighbors=10
):
    """
    Extracts building edges from a .ply file in the XY plane,
    with optional ground/height filtering and geometric feature filtering.
    """
    print(f"Loading point cloud from: {ply_file_path}")
    try:
        point_cloud = o3d.io.read_point_cloud(ply_file_path)
        if not point_cloud.has_points():
            print("Error: The point cloud is empty or could not be read.")
            return
    except Exception as e:
        print(f"Error loading .ply file: {e}")
        return

    points_3d = np.asarray(point_cloud.points)
    print(f"Successfully loaded {len(points_3d)} points.")

    original_point_count = len(points_3d)
    
    if ground_z_threshold is not None:
        points_3d = points_3d[points_3d[:, 2] > ground_z_threshold]
        print(f"After ground filtering (Z > {ground_z_threshold}), {len(points_3d)} points remaining.")
        if len(points_3d) == 0:
            print("Error: No points remaining after ground filtering.")
            return
            

    if enable_geometric_filtering:
        if len(points_3d) > 0:
            points_3d = filter_points_by_geometry(
                points_3d,
                neighborhood_radius=geom_filter_radius,
                min_valid_neighbors=geom_min_neighbors,
                L_threshold=geom_filter_L_thresh,
                P_threshold=geom_filter_P_thresh,
                S_max_threshold=geom_filter_S_max_thresh
            )
            if len(points_3d) == 0:
                print("Error: No points remaining after geometric filtering.")
                return
        else:
            print("Skipping geometric filtering as no points were left after height/ground filtering.")
    
    if ground_z_threshold is not None or enable_geometric_filtering:
        print(f"Total points filtered out so far: {original_point_count - len(points_3d)}")

    points_2d = points_3d[:, :2]
    print(f"Projected {len(points_2d)} (potentially filtered) points to the XY plane.")

    if len(points_2d) < 3:
        print("Error: Not enough points to compute an alpha shape after all filtering (need at least 3).")
        return

    print("Computing alpha shape to extract boundary edges...")
    try:
        if alpha_value is not None:
            alpha_shape_geom = alphashape.alphashape(points_2d, alpha_value)
        else:
            print("Alpha value not provided, attempting to find optimal alpha (results may vary).")
            alpha_shape_geom = alphashape.alphashape(points_2d)
    except Exception as e:
        print(f"Error computing alpha shape: {e}")
        plt.figure(figsize=(10, 10))
        plt.scatter(points_2d[:, 0], points_2d[:, 1], s=1, c='blue', label='Filtered Projected Points')
        plt.title("Filtered Projected XY Points (Alpha Shape Failed)")
        plt.xlabel("X coordinate")
        plt.ylabel("Y coordinate")
        plt.legend()
        plt.axis('equal')
        plt.grid(True)
        plt.savefig(output_image_path.replace(".png", "_alpha_fail_filtered_points.png"))
        print(f"Saved point visualization to {output_image_path.replace('.png', '_alpha_fail_filtered_points.png')}")
        return

    edge_vertices_list = []
    if alpha_shape_geom is None or alpha_shape_geom.is_empty:
        print("Alpha shape computation resulted in an empty or invalid geometry.")
    elif hasattr(alpha_shape_geom, 'exterior'): 
        x_coords, y_coords = alpha_shape_geom.exterior.xy
        for i in range(len(x_coords) -1):
             edge_vertices_list.append((x_coords[i], y_coords[i]))
        if x_coords[0] != x_coords[-1] or y_coords[0] != y_coords[-1]:
            edge_vertices_list.append((x_coords[-1], y_coords[-1]))
        print(f"Extracted {len(edge_vertices_list)} vertices for the boundary.")
    elif hasattr(alpha_shape_geom, 'geoms'): 
        all_edges_plot = []
        for geom_part in alpha_shape_geom.geoms:
            if hasattr(geom_part, 'exterior'):
                x_coords, y_coords = geom_part.exterior.xy
                current_polygon_vertices = []
                for i in range(len(x_coords) -1):
                    current_polygon_vertices.append((x_coords[i], y_coords[i]))
                if x_coords[0] != x_coords[-1] or y_coords[0] != y_coords[-1]:
                    current_polygon_vertices.append((x_coords[-1], y_coords[-1]))
                edge_vertices_list.append(current_polygon_vertices)
                all_edges_plot.append(np.array(list(zip(x_coords,y_coords))))
        print(f"Extracted boundaries from {len(edge_vertices_list)} polygon(s).")

    print(f"Visualizing and saving image to: {output_image_path}")
    plt.figure(figsize=(12, 12))
    plt.scatter(points_2d[:, 0], points_2d[:, 1], s=1, c='blue', label='Final Filtered Projected Points')

    if not (alpha_shape_geom is None or alpha_shape_geom.is_empty):
        if hasattr(alpha_shape_geom, 'exterior'):
             x_coords, y_coords = alpha_shape_geom.exterior.xy
             plt.plot(x_coords, y_coords, 'r-', linewidth=2, label='Extracted Edges (Alpha Shape)')
        elif hasattr(alpha_shape_geom, 'geoms'):
            for i, geom_part in enumerate(alpha_shape_geom.geoms):
                if hasattr(geom_part, 'exterior'):
                    x_coords, y_coords = geom_part.exterior.xy
                    plt.plot(x_coords, y_coords, 'r-', linewidth=2, label=f'Edges Polygon {i+1}' if i == 0 else None)

    plt.title("Building Footprint Edges in XY Plane (All Filters)")
    plt.xlabel("X coordinate")
    plt.ylabel("Y coordinate")
    plt.legend()
    plt.axis('equal')
    plt.grid(True)
    try:
        plt.savefig(output_image_path)
        print("Image saved successfully.")
    except Exception as e:
        print(f"Error saving image: {e}")
    plt.close()

    if edge_vertices_list:
        print(f"Saving edge coordinates to: {output_csv_path}")
        try:
            with open(output_csv_path, 'w', newline='') as csvfile:
                csv_writer = csv.writer(csvfile)
                csv_writer.writerow(['X', 'Y'])
                if isinstance(edge_vertices_list[0], tuple):
                    for vertex in edge_vertices_list:
                        csv_writer.writerow([vertex[0], vertex[1]])
                else: 
                    for i, polygon_vertices in enumerate(edge_vertices_list):
                        csv_writer.writerow([f'Polygon_{i+1}_Start', ''])
                        for vertex in polygon_vertices:
                            csv_writer.writerow([vertex[0], vertex[1]])
            print("Edge coordinates saved successfully.")
        except Exception as e:
            print(f"Error saving CSV file: {e}")
    else:
        print("No edge vertices were extracted to save to CSV.")


if __name__ == "__main__":

    input_ply = "glim_map.ply"

    ground_thresh = 3.0
    alpha_param = 0.8

    # Geometric filter parameters (to be tuned)  <<<<--------------------------
    neighbor_radius = 0.8
    min_neighbors_for_pca = 6
    
    linearity_T = 0.5
    planarity_T = 0.5
    sphericity_max_T = 0.35

    extract_building_edges_from_ply(
        input_ply,
        output_image_path="building_edges_geom_filtered.png",
        output_csv_path="edge_coordinates_geom_filtered.csv",
        alpha_value=alpha_param,
        ground_z_threshold=ground_thresh,
        enable_geometric_filtering=True,
        geom_filter_radius=neighbor_radius,
        geom_filter_L_thresh=linearity_T,
        geom_filter_P_thresh=planarity_T,
        geom_filter_S_max_thresh=sphericity_max_T,
        geom_min_neighbors=min_neighbors_for_pca
    )
