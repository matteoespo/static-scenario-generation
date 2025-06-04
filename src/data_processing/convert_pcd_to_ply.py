import open3d as o3d
import argparse

def convert_pcd_to_ply(input_pcd_file, output_ply_file):
    try:
        print(f"Loading PCD file: {input_pcd_file}")
        pcd = o3d.io.read_point_cloud(input_pcd_file)

        if not pcd.has_points():
            print(f"Error: No points found in {input_pcd_file}")
            return

        print(f"Saving PLY file to: {output_ply_file}")
        o3d.io.write_point_cloud(output_ply_file, pcd, write_ascii=False)
        print("Conversion successful")

    except Exception as e:
        print(f"An error occurred: {e}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Convert PCD files to PLY format.")
    parser.add_argument("input_pcd", help="Path to the input PCD file.")
    parser.add_argument("output_ply", help="Path to save the output PLY file.")

    args = parser.parse_args()

    convert_pcd_to_ply(args.input_pcd, args.output_ply)