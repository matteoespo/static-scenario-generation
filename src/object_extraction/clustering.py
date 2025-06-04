import torch
import open3d as o3d
import numpy as np

# Cylinder3DModel
class Cylinder3D_1_5x(torch.nn.Module):
    def __init__(self):
        super(Cylinder3D_1_5x, self).__init__()
        self.conv1 = torch.nn.Conv1d(3, 64, 1)
        self.conv2 = torch.nn.Conv1d(64, 128, 1)
        self.fc1 = torch.nn.Linear(128, 256)
        self.fc2 = torch.nn.Linear(256, 40)
    
    def forward(self, x):
        x = torch.relu(self.conv1(x))
        x = torch.relu(self.conv2(x))
        x = torch.max(x, 2)[0]  # max pooling
        x = torch.relu(self.fc1(x))
        x = self.fc2(x)
        return x

def load_pretrained_model(model_path):
    """
    Load the pre-trained model weights.
    """
    model = Cylinder3D_1_5x()
    checkpoint = torch.load(model_path)
    model.load_state_dict(checkpoint, strict=False)
    model.eval()  # evaluation mode
    return model

def load_and_downsample_pcd(file_path, voxel_size=0.1):
    """
    Load and downsample the point cloud using Open3D.
    """
    pcd = o3d.io.read_point_cloud(file_path)
    pcd = pcd.voxel_down_sample(voxel_size)
    return pcd

def point_cloud_to_tensor(pcd):
    """
    Convert point cloud (open3d) to tensor for model input.
    """
    points_np = np.asarray(pcd.points)
    points_tensor = torch.tensor(points_np.T, dtype=torch.float32).unsqueeze(0)  # Shape (1, 3, N)
    return points_tensor

def run_inference(model, points_tensor):
    """
    Run inference on the point cloud using the model.
    """
    with torch.no_grad():
        output = model(points_tensor)
        pred_labels = torch.argmax(output, dim=1).squeeze().numpy()
    return pred_labels

def assign_colors_to_points(pcd, labels):
    """
    Assign colors to the point cloud based on the predicted labels.
    """
    class_colors = {
        0: [1, 0, 0],    # Red
        1: [0, 1, 0],    # Green
        2: [0, 0, 1],    # Blue
        # Add more........
    }
    
    point_colors = np.array([class_colors.get(int(label), [0.5, 0.5, 0.5]) for label in labels])
    
    # set colors
    pcd.colors = o3d.utility.Vector3dVector(point_colors)
    return pcd

def visualize_point_cloud(pcd):
    o3d.visualization.draw_geometries([pcd])

if __name__ == "__main__":
    model_path = "weights/cyl_sem_1.5x_72_4.pt"
    pcd_file = "highdef_campus.pcd"

    # steps
    model = load_pretrained_model(model_path)
    pcd = load_and_downsample_pcd(pcd_file, voxel_size=0.1)
    points_tensor = point_cloud_to_tensor(pcd)
    pred_labels = run_inference(model, points_tensor)
    pcd_with_colors = assign_colors_to_points(pcd, pred_labels)
    visualize_point_cloud(pcd_with_colors)
