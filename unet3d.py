import torch
import torch.nn as nn
import torch.nn.functional as F
import spconv.pytorch as spconv

class SparseBasicBlock(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=1, indice_key=None):
        super(SparseBasicBlock, self).__init__()
        self.net = spconv.SparseSequential(
            spconv.SubMConv3d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, bias=False, indice_key=indice_key),
            nn.BatchNorm1d(out_channels),
            nn.ReLU(inplace=True),
            spconv.SubMConv3d(out_channels, out_channels, kernel_size, stride=stride, padding=padding, bias=False, indice_key=indice_key),
            nn.BatchNorm1d(out_channels)
        )

        if in_channels != out_channels:
            proj_key = f"{indice_key}_proj" if indice_key is not None else None
            self.shortcut = spconv.SparseSequential(
                spconv.SubMConv3d(in_channels, out_channels, kernel_size=1, stride=1, padding=0, bias=False, indice_key=proj_key),
                nn.BatchNorm1d(out_channels),
            )
        else:
            self.shortcut = None

    def forward(self, x: spconv.SparseConvTensor):
        identity = self.shortcut(x) if self.shortcut is not None else x
        out = self.net(x)

        out = out.replace_feature(out.features + identity.features)
        out = out.replace_feature(F.relu(out.features))
        return out


class UNet3D(nn.Module):
    def __init__(self, in_channels=6, out_channels=10, base_channels=16):
        super(UNet3D, self).__init__()
        cs = [base_channels, base_channels*2, base_channels*4]

        self.stem = spconv.SparseSequential(
            spconv.SubMConv3d(in_channels, cs[0], kernel_size=3, padding=1, bias=False, indice_key="stem"),
            nn.BatchNorm1d(cs[0]),
            nn.ReLU(inplace=True)
        )

        self.down1 = spconv.SparseSequential(
            spconv.SparseConv3d(cs[0], cs[1], kernel_size=2, stride=2, bias=False, indice_key="down1"),
            nn.BatchNorm1d(cs[1]),
            nn.ReLU(inplace=True)
        )

        self.enc1 = SparseBasicBlock(cs[1], cs[1], indice_key="enc1")

        self.down2 = spconv.SparseSequential(
            spconv.SparseConv3d(cs[1], cs[2], kernel_size=2, stride=2, bias=False, indice_key="down2"),
            nn.BatchNorm1d(cs[2]),
            nn.ReLU(inplace=True)
        ) 

        self.enc2 = SparseBasicBlock(cs[2], cs[2], indice_key="enc2")

        self.up2 = spconv.SparseSequential(
            spconv.SparseInverseConv3d(cs[2], cs[1], kernel_size=2, bias=False, indice_key="down2"),
            nn.BatchNorm1d(cs[1]),
            nn.ReLU(inplace=True)
        )
        self.dec2 = SparseBasicBlock(cs[1] * 2, cs[1], indice_key="dec2") # skip connection

        self.up1 = spconv.SparseSequential(
            spconv.SparseInverseConv3d(cs[1], cs[0], kernel_size=2, bias=False, indice_key="down1"),
            nn.BatchNorm1d(cs[0]),
            nn.ReLU(inplace=True)
        )

        self.dec1 = SparseBasicBlock(cs[0] * 2, cs[0], indice_key="dec1") # skip connection

        self.out = spconv.SubMConv3d(cs[0], out_channels, kernel_size=1, bias=True, indice_key="out")


    def forward(self, x: spconv.SparseConvTensor) -> spconv.SparseConvTensor:
        x0 = self.stem(x)
        x1 = self.down1(x0)
        x1 = self.enc1(x1)
        x2 = self.down2(x1)
        x2 = self.enc2(x2)

        u2 = self.up2(x2)
        u2 = u2.replace_feature(torch.cat([u2.features, x1.features], dim=1)) # skip connection
        d2 = self.dec2(u2)

        u1 = self.up1(d2)
        u1 = u1.replace_feature(torch.cat([u1.features, x0.features], dim=1)) # skip connection
        d1 = self.dec1(u1)

        out = self.out(d1)
        return out


class UNet3DClassifier(nn.Module):
    def __init__(self, in_channels=6, out_channels=32, base_channels=16, num_classes=10):
        super(UNet3DClassifier, self).__init__()
        self.unet = UNet3D(in_channels, out_channels, base_channels)
        self.head = nn.Linear(out_channels, num_classes)

    def forward(self, x: spconv.SparseConvTensor) -> torch.Tensor:
        out = self.unet(x)
        return self.head(F.relu(out.features))


if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = UNet3DClassifier().to(device)
    print(model)

    test_input = spconv.SparseConvTensor(
        features=torch.randn(10, 6).to(device),
        indices=torch.tensor([[0, 10, 10, 10], [0, 10, 10, 11], [0, 20, 25, 30], [0, 20, 25, 31], [1, 15, 15, 15], [1, 15, 15, 16], [1, 25, 30, 35], [1, 25, 30, 36], [1, 30, 35, 40], [1, 30, 35, 41]], dtype=torch.int32).to(device),
        spatial_shape=[100, 100, 100],
        batch_size=2
    ) # 2 batch items, 10 points, 6 features each
    output = model(test_input)
    print("Output shape:", output.shape)