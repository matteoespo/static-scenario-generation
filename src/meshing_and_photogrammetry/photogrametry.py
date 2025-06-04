import cv2
import os
import open3d as o3d
import numpy as np

def extract_frames_from_video(video_path, output_dir, frame_rate):
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    cap = cv2.VideoCapture(video_path)
    count = 0
    success, image = cap.read()
    while success:
        if count % frame_rate == 0:
            frame_id = count // frame_rate
            cv2.imwrite(os.path.join(output_dir, f"frame_{frame_id:04d}.jpg"), image)
        success, image = cap.read()
        count += 1
    cap.release()


def find_keypoints_and_descriptors(images):
    # Initialize ORB detector
    orb = cv2.ORB_create()

    keypoints_list = []
    descriptors_list = []

    for img in images:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        keypoints, descriptors = orb.detectAndCompute(gray, None)
        keypoints_list.append(keypoints)
        descriptors_list.append(descriptors)

    return keypoints_list, descriptors_list


def match_keypoints(descriptors_list):
    # Create BFMatcher to match keypoints between consecutive frames
    bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)

    matches_list = []
    for i in range(len(descriptors_list) - 1):
        matches = bf.match(descriptors_list[i], descriptors_list[i + 1])
        matches_list.append(matches)

    return matches_list


def reconstruct_3d_points(images, keypoints_list, matches_list):
    # Assume a simple pinhole camera model for reconstruction
    # Camera matrix (intrinsics) [fx, 0, cx; 0, fy, cy; 0, 0, 1]
    K = np.array([[1000, 0, 320],
                  [0, 1000, 240],
                  [0, 0, 1]])  # Example intrinsics, replace with real values

    points_3d = []

    for i in range(len(matches_list)):
        img1 = images[i]
        img2 = images[i + 1]
        keypoints1 = keypoints_list[i]
        keypoints2 = keypoints_list[i + 1]
        matches = matches_list[i]

        # Extract matched keypoints
        pts1 = np.float32([keypoints1[m.queryIdx].pt for m in matches])
        pts2 = np.float32([keypoints2[m.trainIdx].pt for m in matches])

        # Estimate essential matrix using RANSAC
        E, mask = cv2.findEssentialMat(pts1, pts2, K, method=cv2.RANSAC, prob=0.999, threshold=1.0)

        # Recover pose from the essential matrix
        _, R, t, mask = cv2.recoverPose(E, pts1, pts2, K)

        # Triangulate points to get 3D coordinates
        points_4d = cv2.triangulatePoints(np.hstack((np.eye(3), np.zeros((3, 1)))), np.hstack((R, t)), pts1.T, pts2.T)

        # Convert from homogeneous to Euclidean coordinates
        points_3d.append(points_4d[:3] / points_4d[3])

    return points_3d


def create_3d_model_from_images(image_dir, output_model_path):
    # Load images
    images = []
    for file_name in sorted(os.listdir(image_dir)):
        if file_name.endswith(".jpg"):
            img_path = os.path.join(image_dir, file_name)
            images.append(cv2.imread(img_path))

    # Find keypoints and descriptors
    keypoints_list, descriptors_list = find_keypoints_and_descriptors(images)

    # Match keypoints between frames
    matches_list = match_keypoints(descriptors_list)

    # Reconstruct 3D points using Structure from Motion
    points_3d = reconstruct_3d_points(images, keypoints_list, matches_list)

    # Convert 3D points to a point cloud format for Open3D
    pcd = o3d.geometry.PointCloud()
    
    # Iterate over all 3D points and append them to the point cloud
    for points in points_3d:
        # Ensure each point is a numpy array with the correct shape (N, 3)
        points = np.array(points).T  # Transpose to have shape (N, 3)
        pcd.points.extend(o3d.utility.Vector3dVector(points))

    # Save the point cloud to a file
    o3d.io.write_point_cloud(output_model_path, pcd)



def main():
    video_path = 'edgar_garching.mp4'
    output_dir = 'frames/'
    frame_rate = 5

    extract_frames_from_video(video_path, output_dir, frame_rate)
    print(f"Frames extracted to {output_dir}")

    output_model_path = '3d_model.ply'
    create_3d_model_from_images(output_dir, output_model_path)
    print(f"3D model saved to {output_model_path}")


if __name__ == "__main__":
    main()
