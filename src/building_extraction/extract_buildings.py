import open3d as o3d
import numpy as np
import matplotlib.pyplot as plt
import alphashape
import csv

def extract_building_edges_from_ply(
    ply_file_path,
    output_image_path="building_edges_xy.png",
    output_csv_path="edge_coordinates_xy.csv",
    alpha_value=None,
    ground_z_threshold=None, # New parameter for ground removal
):
    """
    Extracts building edges from a .ply file in the XY plane,
    with optional ground and height filtering.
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
            print("Error: No points remaining after ground filtering. Adjust threshold or check data.")
            return

    points_2d = points_3d[:, :2]
    print(f"Projected {len(points_2d)} filtered points to the XY plane.")

    if len(points_2d) < 3:
        print("Error: Not enough points to compute an alpha shape after filtering (need at least 3).")
        if len(points_2d) > 0:
            plt.figure(figsize=(10, 10))
            plt.scatter(points_2d[:, 0], points_2d[:, 1], s=1, c='blue', label='Filtered Projected Points')
            plt.title("Filtered Projected XY Points (Not Enough for Alpha Shape)")
            plt.xlabel("X coordinate")
            plt.ylabel("Y coordinate")
            plt.legend()
            plt.axis('equal')
            plt.grid(True)
            plt.savefig(output_image_path.replace(".png", "_filtered_points_only.png"))
            print(f"Saved filtered point visualization to {output_image_path.replace('.png', '_filtered_points_only.png')}")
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
        # (Error handling and plotting points only - same as before)
        plt.figure(figsize=(10, 10))
        plt.scatter(points_2d[:, 0], points_2d[:, 1], s=1, c='blue', label='Filtered Projected Points')
        plt.title("Filtered Projected XY Points (Alpha Shape Failed)")
        # ... (rest of the error plotting logic) ...
        plt.savefig(output_image_path.replace(".png", "_alpha_fail_filtered_points.png"))
        print(f"Saved point visualization to {output_image_path.replace('.png', '_alpha_fail_filtered_points.png')}")
        return

    edge_vertices_list = []
    if alpha_shape_geom is None or alpha_shape_geom.is_empty:
        print("Alpha shape computation resulted in an empty or invalid geometry.")
    elif hasattr(alpha_shape_geom, 'exterior'): # Single polygon
        x_coords, y_coords = alpha_shape_geom.exterior.xy
        for i in range(len(x_coords) -1):
             edge_vertices_list.append((x_coords[i], y_coords[i]))
        if x_coords[0] != x_coords[-1] or y_coords[0] != y_coords[-1]:
            edge_vertices_list.append((x_coords[-1], y_coords[-1]))
        print(f"Extracted {len(edge_vertices_list)} vertices for the boundary.")
    elif hasattr(alpha_shape_geom, 'geoms'): # MultiPolygon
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
    # all_points_2d_original = np.asarray(o3d.io.read_point_cloud(ply_file_path).points)[:, :2]
    # plt.scatter(all_points_2d_original[:, 0], all_points_2d_original[:, 1], s=0.5, c='gray', alpha=0.3, label='All Original Points (Projected)')
    
    plt.scatter(points_2d[:, 0], points_2d[:, 1], s=1, c='blue', label='Filtered Projected Points')

    if not (alpha_shape_geom is None or alpha_shape_geom.is_empty):
        if hasattr(alpha_shape_geom, 'exterior'):
             x_coords, y_coords = alpha_shape_geom.exterior.xy
             plt.plot(x_coords, y_coords, 'r-', linewidth=2, label='Extracted Edges (Alpha Shape)')
        elif hasattr(alpha_shape_geom, 'geoms'):
            for i, geom_part in enumerate(alpha_shape_geom.geoms):
                if hasattr(geom_part, 'exterior'):
                    x_coords, y_coords = geom_part.exterior.xy
                    plt.plot(x_coords, y_coords, 'r-', linewidth=2, label=f'Edges Polygon {i+1}' if i == 0 else None)

    plt.title("Building Footprint Edges in XY Plane (Filtered)")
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
    # thresholds Z values
    ground_thresh = 4.2
    
    alpha_param = 0.5 # tuning nneeded

    extract_building_edges_from_ply(
        input_ply,
        output_image_path="building_edges_filtered.png",
        output_csv_path="edge_coordinates_filtered.csv",
        alpha_value=alpha_param,
        ground_z_threshold=ground_thresh
    )

    print("\n--- Script finished ---")