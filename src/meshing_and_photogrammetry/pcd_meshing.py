import open3d as o3d
import numpy as np
import argparse
import time

def reconstruct_mesh_poisson(pcd, depth=11, width=0, scale=1.1, linear_fit=False, n_threads=-1, density_quantile_cutoff=0.005):
    print(f"\n--- Running Poisson Surface Reconstruction ---")
    print(f"Parameters: depth={depth}, width={width}, scale={scale}, linear_fit={linear_fit}, n_threads={n_threads}, density_crop_quantile={density_quantile_cutoff}")

    if not pcd.has_normals():
        print("ERROR: Poisson reconstruction requires point normals.")
        return None, None

    print("Starting Poisson reconstruction (this can take time for large datasets and high depth)...")
    start_time = time.time()
    try:
        mesh, densities = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(
            pcd,
            depth=depth,
            width=width,
            scale=scale,
            linear_fit=linear_fit,
            n_threads=n_threads
        )
        mesh.vertex_colors = pcd.colors
        end_time = time.time()
        print(f"Poisson reconstruction core algorithm finished in {end_time - start_time:.2f} seconds.")
    except Exception as e:
        print(f"Error during Poisson reconstruction: {e}")
        return None, None

    if not mesh.has_triangles():
        print("Poisson reconstruction resulted in a mesh with no triangles.")
        return None, None

    print(f"Initial mesh has {len(mesh.vertices)} vertices and {len(mesh.triangles)} triangles.")

    # Cropping based on density (VERY important for open LiDAR scans with Poisson)
    if density_quantile_cutoff is not None and density_quantile_cutoff > 0 and densities is not None and len(densities) > 0:
        print(f"Cropping mesh based on densities. Keeping vertices above {density_quantile_cutoff*100:.1f}th percentile of density.")
        try:
            density_threshold = np.quantile(densities, density_quantile_cutoff)
            vertices_to_remove = densities < density_threshold
            mesh.remove_vertices_by_mask(vertices_to_remove)
            print(f"Mesh cropped. Vertices remaining: {len(mesh.vertices)}, Triangles remaining: {len(mesh.triangles)}")
            # Clean up mesh after cropping
            mesh.remove_unreferenced_vertices()
            mesh.remove_degenerate_triangles()
            mesh.remove_duplicated_vertices()
            mesh.remove_duplicated_triangles()
            if not mesh.has_triangles():
                print("Warning: Mesh has no triangles after density cropping and cleaning.")
                return None, None # Return None if cropping removed everything
        except Exception as e:
            print(f"Error during density cropping: {e}")
            # Proceed with uncropped mesh if cropping fails but mesh was initially valid
            if not mesh.has_triangles(): return None, None
    else:
        print("Skipping density-based cropping.")

    return mesh, densities


def point_cloud_to_mesh(input_ply_file, output_mesh_file, visualize=False,
                        normal_est_radius_factor=0.5,
                        normal_est_max_nn=10,
                        orient_normals_method="tangent_plane",
                        up_vector=None,
                        poisson_depth=15,
                        poisson_scale=1.1,
                        poisson_linear_fit=False,
                        poisson_density_crop_quantile=0.005
                        ):

    print(f"Loading point cloud from {input_ply_file}...")
    try:
        pcd = o3d.io.read_point_cloud(input_ply_file)
    except Exception as e:
        print(f"Error: Could not read point cloud file {input_ply_file}.")
        print(e)
        return

    if not pcd.has_points():
        print("Error: The loaded point cloud is empty.")
        return

    print(f"Point cloud loaded. Number of points: {len(pcd.points)}")


    if not pcd.has_normals():
        print("Estimating normals...")
        if not pcd.has_points(): # Check again after potential preprocessing
            print("Error: Point cloud has no points before normal estimation.")
            return
        try:
            distances = pcd.compute_nearest_neighbor_distance()
            avg_dist = np.mean(distances) if len(distances) > 0 else 0.01 # Fallback if no distances
        except RuntimeError as e: # Can happen if pcd is empty or has too few points
            print(f"RuntimeError computing nearest neighbor distance: {e}. Using fallback avg_dist.")
            avg_dist = 0.01 # Fallback

        normal_estimation_radius = avg_dist * normal_est_radius_factor
        print(f"  Average point distance: {avg_dist:.4f}")
        print(f"  Using normal estimation radius: {normal_estimation_radius:.4f} (avg_dist * {normal_est_radius_factor})")
        print(f"  Using max_nn for normal estimation: {normal_est_max_nn}")

        if normal_estimation_radius <= 0: # Safety check
            print(f"Warning: normal_estimation_radius is {normal_estimation_radius}. Clamping to a small positive value (0.01).")
            normal_estimation_radius = 0.01

        pcd.estimate_normals(
            search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=normal_estimation_radius, max_nn=normal_est_max_nn))

        print("Orienting normals consistently...")
        if orient_normals_method == "up_vector" and up_vector is not None and len(up_vector) == 3:
            print(f"  Method: Align with direction ({up_vector})")
            pcd.orient_normals_to_align_with_direction(orientation_reference=np.array(up_vector, dtype=float))
        else:
            if orient_normals_method == "up_vector":
                 print("  Warning: 'up_vector' not provided or invalid. Falling back to 'tangent_plane' method.")
            print("  Method: Consistent tangent plane (k=20)") # k=20 is a common default for orient_normals_consistent_tangent_plane
            pcd.orient_normals_consistent_tangent_plane(k=20)
        print("Normals estimated and oriented.")
    else:
        print("Point cloud already has normals. Ensure they are consistently oriented for best results.")

    # --- 4. Reconstruct Mesh using Poisson ---
    mesh, densities = reconstruct_mesh_poisson(
        pcd,
        depth=poisson_depth,
        scale=poisson_scale,
        linear_fit=poisson_linear_fit,
        density_quantile_cutoff=poisson_density_crop_quantile
    )

    if not mesh or not mesh.has_triangles():
        print("--------------------------------------------------------------------")
        print(f"WARNING: The reconstructed mesh has NO triangles or failed.")
        print("This could be due to several reasons:")
        print("1. Point cloud characteristics (too sparse, too noisy, normals not estimated well).")
        print("2. Poisson parameters (depth too low/high for the data, scale inappropriate).")
        print("3. Issues during normal estimation or preprocessing.")
        print("Consider adjusting parameters like --poisson_depth, --normal_est_radius_factor, --voxel_size, or checking input data.")
        print("--------------------------------------------------------------------")
        if visualize:
            print("Visualizing the point cloud that was used for the failed meshing attempt...")
            pcd_display = o3d.geometry.PointCloud(pcd) # Show the (potentially preprocessed) pcd
            if not pcd_display.has_points():
                print("Cannot visualize: point cloud for display is empty.")
                return
            if not pcd_display.has_normals():
                 pcd_display.paint_uniform_color([0.7, 0.7, 0.7]) # Grey if no normals
            else:
                 # Color based on normals if they exist, just to see them
                 pcd_display.paint_uniform_color([0.5, 0.5, 0.9])
            o3d.visualization.draw_geometries([pcd_display], window_name="Failed Mesh - Input Point Cloud")
        return

    # --- 5. Save the Reconstructed Mesh ---
    print(f"Saving reconstructed mesh to {output_mesh_file}...")
    if o3d.io.write_triangle_mesh(output_mesh_file, mesh, write_triangle_uvs=True): # write_triangle_uvs might not be relevant if no UVs
        print("Mesh saved successfully.")
    else:
        print(f"Error: Could not save mesh to {output_mesh_file}.")
        # Don't return here, still try to visualize if requested

    # --- 6. Visualization ---
    if visualize:
        print("Visualizing original (preprocessed) point cloud and reconstructed mesh...")
        # Create copies for display to avoid modifying original objects if further processing was intended
        pcd_display = o3d.geometry.PointCloud(pcd)
        mesh_display = o3d.geometry.TriangleMesh(mesh) # Use the (potentially cropped) mesh

        if not pcd_display.has_points() and not mesh_display.has_triangles():
            print("Cannot visualize: both point cloud and mesh for display are empty.")
            return
        
        geometries_to_draw = []
        if pcd_display.has_points():
            if not pcd_display.has_normals(): # Should have normals by now, but paint if not
                 pcd_display.paint_uniform_color([0.7, 0.7, 0.7]) # Grey
            geometries_to_draw.append(pcd_display)
        
        if mesh_display.has_triangles():
            mesh_display.paint_uniform_color([0.3, 0.7, 0.3]) # Green
            geometries_to_draw.append(mesh_display)

        if not geometries_to_draw:
            print("Nothing to visualize.")
            return
            
        o3d.visualization.draw_geometries(
            geometries_to_draw,
            window_name=f"Point Cloud and Reconstructed Mesh (Poisson)",
            width=1200, height=900, left=50, top=50,
            mesh_show_back_face=True,
            mesh_show_wireframe=False # Set to True to inspect triangle structure
        )
        print("Visualization window closed.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Reconstruct a mesh from a .ply point cloud file using Poisson Surface Reconstruction, adapted for LiDAR data with defaults set for higher detail.",
        formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("input_ply_file", type=str, help="Path to the input .ply point cloud file.")
    parser.add_argument("output_mesh_file", type=str, help="Path to save the reconstructed .ply mesh file.")

    parser.add_argument("--visualize", action="store_true", help="Visualize inputs and outputs.")

    g_prep = parser.add_argument_group('Preprocessing Parameters')
    g_prep.add_argument("--voxel_size", type=float, default=0.01, help="Voxel size for downsampling (e.g., 0.01 for 1cm). Set to 0 or None for no downsampling. Default: 0.01.")
    g_prep.add_argument("--outlier_nb_neighbors", type=int, default=None, help="Number of neighbors for statistical outlier removal. Default: None (disabled).")
    g_prep.add_argument("--outlier_std_ratio", type=float, default=None, help="Standard deviation ratio for statistical outlier removal. Default: None (disabled).")

    g_norm = parser.add_argument_group('Normal Estimation Parameters')
    g_norm.add_argument("--normal_est_radius_factor", type=float, default=1.5, help="Factor of avg_dist for normal estimation radius (default: 1.5).")
    g_norm.add_argument("--normal_est_max_nn", type=int, default=20, help="Max nearest neighbors for normal estimation (default: 20).")
    g_norm.add_argument("--orient_normals_method", type=str, default="tangent_plane", choices=["tangent_plane", "up_vector"], help="Method for orienting normals (default: tangent_plane).")
    g_norm.add_argument("--up_vector", type=float, nargs=3, default=None, metavar=('X', 'Y', 'Z'), help="Up vector (e.g., 0 0 1) if orient_normals_method is 'up_vector'.")

    g_poisson = parser.add_argument_group('Poisson Reconstruction Parameters')
    g_poisson.add_argument("--poisson_depth", type=int, default=11, help="Depth for Poisson (default: 11). Higher is more detail. 10-12 typical for detailed maps.")
    g_poisson.add_argument("--poisson_scale", type=float, default=1.1, help="Scale for Poisson (default: 1.1).")
    g_poisson.add_argument("--poisson_linear_fit", action="store_true", help="Use linear fit for Poisson (default: False).")
    g_poisson.add_argument("--poisson_density_crop_quantile", type=float, default=0.005,
                           help="Quantile for cropping low-density Poisson mesh parts (0.0-1.0). E.g., 0.005 keeps top 99.5%%. Default: 0.005. Set to 0 to disable.")

    args = parser.parse_args()

    # Handle voxel_size=0 to mean None (no downsampling)
    effective_voxel_size = args.voxel_size
    if args.voxel_size is not None and args.voxel_size <= 0:
        effective_voxel_size = None
        print("Voxel size set to 0 or less, no downsampling will be performed.")


    point_cloud_to_mesh(
        args.input_ply_file, args.output_mesh_file, visualize=args.visualize,
        normal_est_radius_factor=args.normal_est_radius_factor, normal_est_max_nn=args.normal_est_max_nn,
        orient_normals_method=args.orient_normals_method, up_vector=args.up_vector,
        poisson_depth=args.poisson_depth, poisson_scale=args.poisson_scale, poisson_linear_fit=args.poisson_linear_fit,
        poisson_density_crop_quantile=args.poisson_density_crop_quantile
    )