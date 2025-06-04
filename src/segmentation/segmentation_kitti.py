import os
import open3d as o3d
import open3d.ml as _ml3d
import open3d.ml.torch as ml3d
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf

def segment_and_visualize_pcd(pcd_path, output_path="segmented_pcd.pcd"):
    """
    Segments a point cloud using RandLANet and visualizes the result.
    """

    cfg_file = "configs/randlanet_semantickitti.yml"  # path model
    cfg = _ml3d.utils.Config.load_from_file(cfg_file)

    model = ml3d.models.RandLANet(**cfg.model)

    pcd = o3d.io.read_point_cloud(pcd_path)
    points = np.asarray(pcd.points)
    
    if pcd.has_normals():
        features = np.asarray(pcd.normals)
    else:
        features = np.zeros((points.shape[0], 3))  # Dummy features instead
    
    data = {
        "point": points,
        "point_features": features,
        "point_colors": np.asarray(pcd.colors) if pcd.has_colors() else None,
        "label": np.zeros(len(points), dtype=np.int32)
    }

    pipeline = ml3d.pipelines.SemanticSegmentation(model, device="cuda", **cfg.pipeline)

    # Download the weights (if they don't exist)
    ckpt_folder = "./logs/"
    os.makedirs(ckpt_folder, exist_ok=True)
    ckpt_path = ckpt_folder + "randlanet_semantickitti_202201071330utc.pth"
    randlanet_url = "https://storage.googleapis.com/open3d-releases/model-zoo/randlanet_semantickitti_202201071330utc.pth"
    if not os.path.exists(ckpt_path):
        cmd = "wget {} -O {}".format(randlanet_url, ckpt_path)
        os.system(cmd)

    pipeline.load_ckpt(ckpt_path=ckpt_path)

    result = pipeline.run_inference(data)
    predicted_labels = result['predict_labels']

    segmented_pcd = o3d.geometry.PointCloud()
    segmented_pcd.points = o3d.utility.Vector3dVector(data['point'])
    
    # If the point cloud has no colors, assign random colors
    if data.get('point_colors') is not None:
        segmented_pcd.colors = o3d.utility.Vector3dVector(data['point_colors'])
    else:
        segmented_pcd.colors = o3d.utility.Vector3dVector(np.random.rand(len(data['point']), 3))

    cmap = plt.get_cmap("tab20")
    for i, label in enumerate(predicted_labels):
        segmented_pcd.colors[i] = cmap(label % 20)[:3] # Color the points based on segmentation labels

    o3d.io.write_point_cloud(output_path.replace('.pcd', '.ply'), segmented_pcd)
    print(f"Segmented point cloud saved to: {output_path}")

    o3d.visualization.draw_geometries([segmented_pcd])


if __name__ == "__main__":
    tf.test.gpu_device_name()
    input_pcd_path = "highdef_campus.pcd"
    output_pcd_path = "segmented_result.pcd"
    segment_and_visualize_pcd(input_pcd_path, output_pcd_path)
