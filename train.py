import torch
import torch.nn as nn
import spconv.pytorch as spconv
from tqdm import tqdm


def move_sparse_tensor_to_device(x: spconv.SparseConvTensor, device: torch.device) -> spconv.SparseConvTensor:
    if x.features.device == device:
        return x
    return spconv.SparseConvTensor(
        features=x.features.to(device),
        indices=x.indices.to(device),
        spatial_shape=x.spatial_shape,
        batch_size=x.batch_size,
    )

def train_sparsenet(model, dataloader, optimizer, criterion, device):
    model.train()
    total_loss = 0.0
    accuracy = 0.0
    for voxels, p2vmap, labels in tqdm(dataloader, desc="Training"):
        voxels = move_sparse_tensor_to_device(voxels, device)
        p2vmap = p2vmap.to(device)
        labels = labels.to(device)
        
        optimizer.zero_grad()
        voxel_logits = model(voxels)
        point_logits = voxel_logits[p2vmap] # Map voxel logits back to points using p2vmap

        loss = criterion(point_logits, labels)
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item()

        preds = point_logits.argmax(dim=1)
        accuracy += (preds == labels).float().mean().item()
    
    avg_loss = total_loss / len(dataloader)
    accuracy = accuracy / len(dataloader)
    return avg_loss, accuracy

def evaluate_sparsenet(model, dataloader, criterion, device):
    model.eval()
    total_loss = 0.0
    accuracy = 0.0
    with torch.no_grad():
        for voxels, p2vmap, labels in tqdm(dataloader, desc="Evaluating"):
            voxels = move_sparse_tensor_to_device(voxels, device)
            p2vmap = p2vmap.to(device)
            labels = labels.to(device)

            voxel_logits = model(voxels)
            point_logits = voxel_logits[p2vmap] # Map voxel logits back to points using p2vmap

            loss = criterion(point_logits, labels)
            total_loss += loss.item()
            preds = point_logits.argmax(dim=1)
            accuracy += (preds == labels).float().mean().item()
    
    avg_loss = total_loss / len(dataloader)
    accuracy = accuracy / len(dataloader)
    return avg_loss, accuracy

if __name__ == "__main__":
    from unet3d import UNet3DClassifier
    from voxelization import spconv_collate_fn, load_pt_no_futurewarning

    epochs = 20

    if not torch.cuda.is_available():
        raise RuntimeError("spconv implicit_gemm requires CUDA. Please run training on a CUDA-enabled environment.")

    device = torch.device("cuda")
    model = UNet3DClassifier().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    criterion = nn.CrossEntropyLoss()

    # Assume dataloader is defined
    traindata = load_pt_no_futurewarning("snowman_instance_segmentation_train.pt")
    testdata = load_pt_no_futurewarning("snowman_instance_segmentation_test.pt")
    trainloader = torch.utils.data.DataLoader(traindata, batch_size=4, collate_fn=spconv_collate_fn)
    testloader = torch.utils.data.DataLoader(testdata, batch_size=4, collate_fn=spconv_collate_fn)

    max_test_acc = 0.0
    for epoch in range(epochs):
        train_loss, train_acc = train_sparsenet(model, trainloader, optimizer, criterion, device)
        test_loss, test_acc = evaluate_sparsenet(model, testloader, criterion, device)
        print(f"Epoch {epoch+1}/{epochs} - Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.4f} - Test Loss: {test_loss:.4f}, Test Acc: {test_acc:.4f}")

        if test_acc > max_test_acc:
            max_test_acc = test_acc
            torch.save(model.state_dict(), f"./checkpoints/sparsenet_epoch_{epoch+1}.pth")
    