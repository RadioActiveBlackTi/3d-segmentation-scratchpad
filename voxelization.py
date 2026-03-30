import torch
import torch.nn as nn
import spconv.pytorch as spconv
import warnings


def load_pt_no_futurewarning(path):
    try:
        # Preferred: safer mode (no arbitrary pickle execution)
        return torch.load(path, weights_only=True)
    except Exception:
        # Backward compatibility for legacy .pt files (e.g., TensorDataset objects)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", FutureWarning)
            return torch.load(path, weights_only=False)

def spconv_collate_fn(batch, spatial_bound=3.0, voxel_size=0.05):
    # (B, N, 6) to SparseConvTensor
    # Uses in collate_fn of DataLoader to convert a batch of point clouds into a SparseConvTensor for spconv.
    
    batch_indices = []
    batch_features = []
    point_to_voxel_maps = [] # List for inverse mapping from points to voxels
    batch_labels = []

    # Grid size calculation
    grid_size = int((spatial_bound * 2) / voxel_size)
    spatial_shape = [grid_size, grid_size, grid_size]

    voxel_idx_offset = 0

    for b_idx, (points, labels) in enumerate(batch):
        coords = points[:, :3]
        features = points # everything is feature!
        
        # 1. Discretize the point cloud into voxels
        shifted_coords = coords + spatial_bound
        discrete_coords = torch.floor(shifted_coords / voxel_size).int()
        
        # 2. Uniquify the voxel coordinates and get the inverse mapping
        # return_inverse=True: returns the indices to reconstruct the original array from the unique array.
        unique_voxels, inverse_map = torch.unique(discrete_coords, dim=0, return_inverse=True)
        V = unique_voxels.shape[0] # num of unique voxels in this batch item
        
        # 3. Feature Pooling in Voxels (Average Pooling)
        voxel_features = torch.zeros((V, 6), dtype=torch.float32, device=points.device)
        voxel_features.scatter_add_(0, inverse_map.unsqueeze(1).expand(-1, 6), features)
        counts = torch.zeros(V, dtype=torch.float32, device=points.device)
        counts.scatter_add_(0, inverse_map, torch.ones_like(inverse_map, dtype=torch.float32))
        voxel_features = voxel_features / counts.unsqueeze(1) # Average Feature

        # 4. [Batch_idx, X, Y, Z] shape; Separate distinct items
        b_indices_tensor = torch.full((V, 1), b_idx, dtype=torch.int32, device=points.device)
        b_voxel_coords = torch.cat([b_indices_tensor, unique_voxels], dim=1)

        batch_indices.append(b_voxel_coords)
        batch_features.append(voxel_features)
        
        # 5. Voxel to Point Mapping (Inverse Map)
        point_to_voxel_maps.append(inverse_map + voxel_idx_offset)
        batch_labels.append(labels)
        voxel_idx_offset += V # Offset for the next batch item to ensure unique voxel indices across the batch

    # Concatenate all batch items
    indices = torch.cat(batch_indices, dim=0)
    features = torch.cat(batch_features, dim=0)
    p2v_map = torch.cat(point_to_voxel_maps, dim=0)
    all_labels = torch.cat(batch_labels, dim=0)

    # finally create the SparseConvTensor
    sparse_tensor = spconv.SparseConvTensor(
        features=features,
        indices=indices,
        spatial_shape=spatial_shape,
        batch_size=len(batch)
    )

    return sparse_tensor, p2v_map, all_labels

if __name__ == "__main__":
    import os
    assert "snowman_instance_segmentation_test.pt" in os.listdir("./"), "No Datafile Found! Please run `snowman.py` first to create the test dataset."
    data = load_pt_no_futurewarning("snowman_instance_segmentation_test.pt")

    testloader = torch.utils.data.DataLoader(data, batch_size=2, collate_fn=spconv_collate_fn)
    for sparse_tensor, p2v_map, labels in testloader:
        print("Sparse Tensor Indices Shape:", sparse_tensor.indices.shape)
        print("Sparse Tensor Features Shape:", sparse_tensor.features.shape)
        print("Point-to-Voxel Map Shape:", p2v_map.shape)
        print("Labels Shape:", labels.shape)
        break
    