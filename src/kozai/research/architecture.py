"""Frozen V8-R1 definitions from the Phase 1D candidate cell."""

import hashlib
import json


def build_candidate(torch, resnet18):
    nn = torch.nn
    interpolate = nn.functional.interpolate

    class Decoder(nn.Module):
        def __init__(self, in_channels, out_channels):
            super().__init__()
            self.conv = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
                nn.BatchNorm2d(out_channels),
                nn.ReLU(),
                nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
                nn.BatchNorm2d(out_channels),
                nn.ReLU(),
            )

        def forward(self, x, skip):
            x = interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
            return self.conv(torch.cat((x, skip), dim=1))

    class V8Candidate(nn.Module):
        def __init__(self):
            super().__init__()
            encoder = resnet18(weights=None)
            self.stem = nn.Sequential(encoder.conv1, encoder.bn1, encoder.relu)
            self.pool = encoder.maxpool
            self.layer1, self.layer2 = encoder.layer1, encoder.layer2
            self.layer3, self.layer4 = encoder.layer3, encoder.layer4
            self.decode3 = Decoder(768, 256)
            self.decode2 = Decoder(384, 128)
            self.decode1 = Decoder(192, 64)
            self.decode0 = Decoder(128, 32)
            self.head = nn.Conv2d(32, 1, 1)

        def forward(self, x):
            size = x.shape[-2:]
            s0 = self.stem(x)
            s1 = self.layer1(self.pool(s0))
            s2 = self.layer2(s1)
            s3 = self.layer3(s2)
            x = self.decode3(self.layer4(s3), s3)
            x = self.decode2(x, s2)
            x = self.decode1(x, s1)
            x = self.decode0(x, s0)
            return interpolate(self.head(x), size=size, mode="bilinear", align_corners=False)

    return V8Candidate()


def schema(state):
    return {name: [list(tensor.shape), str(tensor.dtype)] for name, tensor in state.items()}


def schema_digest(signature):
    rows = [[name, *signature[name]] for name in sorted(signature)]
    return hashlib.sha256(json.dumps(rows, separators=(",", ":")).encode()).hexdigest()
