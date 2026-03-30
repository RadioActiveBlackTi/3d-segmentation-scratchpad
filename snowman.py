import numpy as np
import torch
from tqdm import tqdm

def make_ellipsoid_snowman(task_type, include_normal=False, n_points=4096, snowman_type=None, noise=0.01, min_center_x=-1, max_center_x=1, min_center_y=-1, max_center_y=1, min_center_z=0, max_center_z=3):
    # Create a snowman
    # Type 1 (arms): two ellipsoids + two cuboid on lower ellipsoid for arms
    # Type 2 (nose): two ellipsoids + one cuboid on upper ellipsoid for nose
    # Type 3 (triple): three ellipsoids

    # Task type: either "object segmentation" or "instance segmentation"

    # Label for object segmentation: 1 for "arms", 2 for "nose", 3 for "triple"
    # Label for instance segmentation: 1 for very lower ellipsoid, 2 for second ellipsoid, 3 for third ellisoid, 4 for arms, 5 for nose

    assert task_type in ['object segmentation', 'instance segmentation'], "Invalid task type. Choose from 'object segmentation' or 'instance segmentation'."

    def ellipsoid(center, axes, n_points, noise=0.01, include_normal=False):
        # Surface Sampling
        phi = np.random.uniform(0, 2 * np.pi, n_points)
        costheta = np.random.uniform(-1, 1, n_points)
        u = np.random.uniform(-noise, noise, n_points)

        theta = np.arccos(costheta)
        r = (1 + u) ** (1/3)

        x = center[0] + axes[0] * r * np.sin(theta) * np.cos(phi)
        y = center[1] + axes[1] * r * np.sin(theta) * np.sin(phi)
        z = center[2] + axes[2] * r * np.cos(theta)

        if include_normal:
            normal_x = np.sin(theta) * np.cos(phi)
            normal_y = np.sin(theta) * np.sin(phi)
            normal_z = np.cos(theta)
            return x, y, z, normal_x, normal_y, normal_z

        return x, y, z

    def cuboid(center, axes, n_points, noise=0.01, include_normal=False):
        ux = np.random.uniform(-axes[0] - noise, axes[0] + noise, n_points)
        uy = np.random.uniform(-axes[1] - noise, axes[1] + noise, n_points)
        uz = np.random.uniform(-axes[2] - noise, axes[2] + noise, n_points)

        x = center[0] + ux
        y = center[1] + uy
        z = center[2] + uz

        if include_normal:
            normal_x = np.where(np.abs(ux) > np.abs(uy), np.sign(ux), 0)
            normal_y = np.where(np.abs(uy) > np.abs(ux), np.sign(uy), 0)
            normal_z = np.where(np.abs(uz) > np.abs(ux), np.sign(uz), 0)
            return x, y, z, normal_x, normal_y, normal_z
        
        return x, y, z

    # Define the centers and axes of the ellipsoids
    if snowman_type is None:
        snowman_type = np.random.choice(['arms', 'nose', 'triple'])
    
    assert snowman_type in ['arms', 'nose', 'triple'], "Invalid snowman type. Choose from 'arms', 'nose', or 'triple'."

    if snowman_type == 'arms':
        ellipse_points = n_points // 3
        arm_point1 = (n_points - 2 * ellipse_points) // 2
        arm_point2 = n_points - 2 * ellipse_points - arm_point1
    elif snowman_type == 'nose':
        ellipse_points = n_points // 3
        nose_points = n_points - 2 * ellipse_points
    elif snowman_type == 'triple':
        ellipse_points = n_points // 3
        third_ellipse_points = n_points - 2 * ellipse_points

    center_x = np.random.uniform(min_center_x, max_center_x)
    center_y = np.random.uniform(min_center_y, max_center_y)
    center_z1 = np.random.uniform(min_center_z, max_center_z)
    center_z2 = np.random.uniform(center_z1 + 0.5, max_center_z + 0.5)

    axes1 = np.random.uniform(0.5, 1.0, size=3)
    axes2 = np.random.uniform(0.3, 0.8, size=3)
    centers = [(center_x, center_y, center_z1), (center_x, center_y, center_z2)]
    axes = [axes1, axes2]

    points = []
    labels = []
    for center, axis in zip(centers, axes):
        pts = ellipsoid(center, axis, ellipse_points, noise=noise, include_normal=include_normal)
        points.append(np.vstack(pts).T)

        if task_type == 'instance segmentation':
            labels.append(np.full(ellipse_points, 1 if center[2] == center_z1 else 2))  # Lower ellipsoid: 1, Upper ellipsoid: 2

    if snowman_type == 'arms':
        xy = np.random.choice([0, 1])
        arm_length = np.random.uniform(0.5, 1.0)
        arm_width = np.random.uniform(0.1, 0.2)
        
        if xy == 0:
            arm_centers = [(center_x - axes1[0] - arm_length / 2, center_y, center_z1), (center_x + axes1[0] + arm_length / 2, center_y, center_z1)]
            arm_axes = (arm_length, arm_width, arm_width)
        else:
            arm_centers = [(center_x, center_y - axes1[1] - arm_length / 2, center_z1), (center_x, center_y + axes1[1] + arm_length / 2, center_z1)]
            arm_axes = (arm_width, arm_length, arm_width)

        pts = cuboid(arm_centers[0], arm_axes, arm_point1, noise=noise, include_normal=include_normal)
        points.append(np.vstack(pts).T)
        if task_type == 'instance segmentation':
            labels.append(np.full(arm_point1, 4))  # Arms: 4

        pts = cuboid(arm_centers[1], arm_axes, arm_point2, noise=noise, include_normal=include_normal)
        points.append(np.vstack(pts).T)
        if task_type == 'instance segmentation':
            labels.append(np.full(arm_point2, 4))  # Arms: 4
        else:
            labels.append(np.full(n_points, 2))  # Arms: 1

    elif snowman_type == 'nose':
        nwes = np.random.choice([0, 1, 2, 3])
        nose_length = np.random.uniform(0.3, 0.5)
        nose_width = np.random.uniform(0.1, 0.2)

        if nwes == 0:
            nose_axes = (nose_length, nose_width, nose_width)
            nose_center = (center_x + axes2[0] + nose_length / 2, center_y, center_z2)
        elif nwes == 1:
            nose_axes = (nose_length, nose_width, nose_width)
            nose_center = (center_x - axes2[0] - nose_length / 2, center_y, center_z2)
        elif nwes == 2:
            nose_axes = (nose_width, nose_length, nose_width)
            nose_center = (center_x, center_y + axes2[1] + nose_length / 2, center_z2)
        else:
            nose_axes = (nose_width, nose_length, nose_width)
            nose_center = (center_x, center_y - axes2[1] - nose_length / 2, center_z2)

        pts = cuboid(nose_center, nose_axes, nose_points, noise=noise, include_normal=include_normal)
        points.append(np.vstack(pts).T)

        if task_type == 'instance segmentation':
            labels.append(np.full(nose_points, 5))  # Nose: 5
        else:
            labels.append(np.full(n_points, 2))  # Nose: 2

    elif snowman_type == 'triple':
        center_z3 = np.random.uniform(center_z2 + 0.5, max_center_z + 1.0)
        axes3 = np.random.uniform(0.2, 0.6, size=3)
        centers.append((center_x, center_y, center_z3))
        axes.append(axes3)
        pts = ellipsoid(centers[-1], axes[-1], third_ellipse_points, noise=noise, include_normal=include_normal)
        points.append(np.vstack(pts).T)
        if task_type == 'instance segmentation':
            labels.append(np.full(third_ellipse_points, 3))  # Third ellipsoid: 3
        else:
            labels.append(np.full(n_points, 3))  # Triple: 3

    snowman_points = np.vstack(points)
    snowman_labels = np.hstack(labels)

    return snowman_points, snowman_labels

def generate_snowmans(task_type, include_normal=False, n_snowmans=1000, snowman_types = None, n_points_per_snowman=2048):
    snowmans = []
    labels = []
    if snowman_types is None:
        snowman_types = ['arms', 'nose', 'triple'] * (n_snowmans // 3) + ['arms', 'nose', 'triple'][:n_snowmans % 3]
        # Uniform distribution of snowman types
    for i in tqdm(range(n_snowmans), desc="Generating Snowmans"):
        snowman, label = make_ellipsoid_snowman(task_type=task_type, include_normal=include_normal, snowman_type=snowman_types[i], n_points=n_points_per_snowman)
        snowmans.append(snowman)
        labels.append(label)
    return np.array(snowmans, dtype=np.float32), np.array(labels)

def normalize_point_cloud_np(pc):
    # pc: (N, 3) or (N, 6) if normals are included
    center = np.mean(pc[:, :3], axis=0, keepdims=True)
    pc_centered = pc[:, :3] - center
    scale = np.max(np.linalg.norm(pc_centered, axis=1))

    scaled_pc = pc_centered / (scale + 1e-8)

    if pc.shape[1] > 3:
        return np.hstack((scaled_pc, pc[:, 3:]))  # Include normals if present
    return scaled_pc

def normalize_batch_point_clouds_np(batch_pc):
    # batch_pc: (B, N, 3) or (B, N, 6) if normals are included
    return np.stack([normalize_point_cloud_np(pc) for pc in batch_pc], axis=0).astype(np.float32)


def create_snowman_dataset(task_type, include_normal=False, n_snowmans=1000, snowman_types=None, n_points_per_snowman=4096):
    snowmans, labels = generate_snowmans(task_type, include_normal=include_normal, n_snowmans=n_snowmans, snowman_types=snowman_types, n_points_per_snowman=n_points_per_snowman)
    snowmans = normalize_batch_point_clouds_np(snowmans)

    snowmans_t = torch.from_numpy(snowmans).float()
    labels_t = torch.from_numpy(labels).long()
    trainset = snowmans_t[:int(0.8 * n_snowmans)], labels_t[:int(0.8 * n_snowmans)]
    testset = snowmans_t[int(0.8 * n_snowmans):], labels_t[int(0.8 * n_snowmans):]
    
    traindataset, testdataset =torch.utils.data.TensorDataset(trainset[0], trainset[1]), torch.utils.data.TensorDataset(testset[0], testset[1])
    return traindataset, testdataset

if __name__ == "__main__":
    task_type = 'instance segmentation'  # or 'object segmentation'
    include_normal = True  # Whether to include normal vectors in the point cloud data
    n_snowmans = 1000
    n_points_per_snowman = 4096

    print(f"Generating {n_snowmans} snowmans for task: {task_type}...")
    traindataset, testdataset = create_snowman_dataset(task_type, include_normal=include_normal, n_snowmans=n_snowmans, n_points_per_snowman=n_points_per_snowman)
    print("Dataset generation complete!")
    print(f"Train set: {len(traindataset)} samples, Test set: {len(testdataset)} samples")

    print("\nExample snowman point cloud shape:", traindataset[0][0].shape, "Label shape:", traindataset[0][1].shape)

    torch.save(traindataset, f'snowman_{task_type.replace(" ", "_")}_train.pt')
    torch.save(testdataset, f'snowman_{task_type.replace(" ", "_")}_test.pt')