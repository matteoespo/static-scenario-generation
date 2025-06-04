import open3d as o3d
import numpy as np
import matplotlib.pyplot as plt
import torch
from open3d.ml.torch.models import RandLANet
from open3d.ml.datasets import SemanticKITTI

num_classes = 19

pcd = o3d.io.read_point_cloud("highdef_campus.pcd")
voxel_size = 0.01
pcd_down = pcd.voxel_down_sample(voxel_size)
cl, ind = pcd_down.remove_statistical_outlier(nb_neighbors=20, std_ratio=2.0)
pcd_cleaned = pcd_down.select_by_index(ind)
pcd_cleaned.estimate_normals(search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=0.1, max_nn=30))

points = np.asarray(pcd_cleaned.points)
normals = np.asarray(pcd_cleaned.normals)

# model and weights
# device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = RandLANet(input_shape=(3,), num_classes=num_classes)

try:
    checkpoint = torch.load("weights/randlanet_semantickitti.pth", map_location="cpu")
    model.load_state_dict(checkpoint["model_state_dict"], strict=False)
    #model.to(device)
    model.eval()
except FileNotFoundError:
    print("Error: Checkpoint file not found!")
    exit()
except KeyError:
    print("Error: Checkpoint keys are not correct!")
    exit()
except RuntimeError as e:
    print(f"Error loading state_dict: {e}")
    exit()

# Run inference
points_tensor = torch.from_numpy(points).float().to("cpu")
normals_tensor = torch.from_numpy(normals).float().to("cpu")

features = torch.cat([points_tensor, normals_tensor], dim=1)

inputs = {"features": features}

with torch.no_grad():
    predictions = model(inputs)

predictions = predictions.cpu().numpy()

# results
predicted_labels = np.argmax(predictions, axis=-1)
cmap = plt.get_cmap("tab10")
predicted_colors = cmap(predicted_labels / (num_classes - 1))[:, :3]

pcd_cleaned.colors = o3d.utility.Vector3dVector(predicted_colors)
o3d.visualization.draw_geometries([pcd_cleaned])

# Save the segmented point cloud
# o3d.io.write_point_cloud("segmented_cloud.pcd", pcd_cleaned)