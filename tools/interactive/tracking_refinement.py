"""
Shared CNN backbone encoder used by dense pose trackers.
"""

from __future__ import annotations

import os

try:
    import torch
    from torch import nn

    try:
        from torchvision import models as tv_models
    except Exception:  # pragma: no cover
        tv_models = None
except Exception:  # pragma: no cover
    torch = None
    nn = None
    tv_models = None


_NNModuleBase = nn.Module if nn is not None else object


def _resolve_default_refiner_backbone() -> str:
    explicit = os.environ.get("TRACKING_REFINEMENT_BACKBONE", "").strip().lower()
    if explicit:
        return explicit
    mobilenet_variant = os.environ.get("TRACKING_REFINEMENT_MOBILENET_VARIANT", "large").strip().lower()
    return "mobilenet_v3_small" if mobilenet_variant == "small" else "mobilenet_v3_large"


class _CropEncoder(_NNModuleBase):
    # truncate_after: optional layer name to stop early for higher spatial resolution.
    # Supported values for ResNet: "layer1" (stride 4), "layer2" (stride 8),
    #   "layer3" (stride 16), None (full, stride 32).
    # For MobileNet/EfficientNet/RegNet: integer index into features Sequential, or None.
    def __init__(
        self,
        output_dim: int = 64,
        spatial_channels: int = 64,
        backbone_name: str | None = None,
        truncate_after: str | int | None = None,
    ):
        super().__init__()
        self.backbone_name = (
            _resolve_default_refiner_backbone() if backbone_name is None else backbone_name.strip().lower()
        )
        self.features = None
        self.spatial_output_channels = spatial_channels
        backbone_channels = spatial_channels
        self.freeze_backbone = os.environ.get(
            "TRACKING_REFINEMENT_FREEZE_BACKBONE", "0"
        ).strip().lower() not in {"0", "false", "off", "no"}
        self.uses_pretrained_normalization = self.backbone_name not in {"none", "no_backbone", "lightweight"}
        if nn is not None:
            self.register_buffer(
                "input_mean",
                torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32).view(1, 3, 1, 1),
                persistent=False,
            )
            self.register_buffer(
                "input_std",
                torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32).view(1, 3, 1, 1),
                persistent=False,
            )
        _resnet_layer_map = {
            "layer1": 4,
            "layer2": 5,
            "layer3": 6,
            "layer4": 7,
        }
        if self.backbone_name in {"none", "no_backbone", "lightweight"}:
            self.features = nn.Sequential(
                nn.Conv2d(3, 32, kernel_size=3, stride=2, padding=1),
                nn.ReLU(inplace=True),
                nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
                nn.ReLU(inplace=True),
                nn.Conv2d(64, 96, kernel_size=3, stride=2, padding=1),
                nn.ReLU(inplace=True),
                nn.Conv2d(96, spatial_channels, kernel_size=3, stride=2, padding=1),
                nn.ReLU(inplace=True),
            )
            self.freeze_backbone = False
        else:
            if tv_models is None:
                raise RuntimeError(
                    "CNN backbones require `torchvision` to be installed unless backbone='none'."
                )
        if self.backbone_name in {"none", "no_backbone", "lightweight"}:
            pass
        elif self.backbone_name == "mobilenet_v3_large":
            weights = tv_models.MobileNet_V3_Large_Weights.DEFAULT
            backbone = tv_models.mobilenet_v3_large(weights=weights)
            layers = list(backbone.features.children())
            if isinstance(truncate_after, int) and 0 < truncate_after < len(layers):
                layers = layers[: truncate_after + 1]
            self.features = nn.Sequential(*layers)
        elif self.backbone_name == "mobilenet_v3_small":
            weights = tv_models.MobileNet_V3_Small_Weights.DEFAULT
            backbone = tv_models.mobilenet_v3_small(weights=weights)
            layers = list(backbone.features.children())
            if isinstance(truncate_after, int) and 0 < truncate_after < len(layers):
                layers = layers[: truncate_after + 1]
            self.features = nn.Sequential(*layers)
        elif self.backbone_name == "resnet18":
            weights = tv_models.ResNet18_Weights.DEFAULT
            backbone = tv_models.resnet18(weights=weights)
            all_layers = [
                backbone.conv1,
                backbone.bn1,
                backbone.relu,
                backbone.maxpool,
                backbone.layer1,
                backbone.layer2,
                backbone.layer3,
                backbone.layer4,
            ]
            end = (
                _resnet_layer_map.get(truncate_after, len(all_layers))
                if isinstance(truncate_after, str)
                else len(all_layers)
            )
            self.features = nn.Sequential(*all_layers[: end + 1])
        elif self.backbone_name == "resnet50":
            weights = tv_models.ResNet50_Weights.DEFAULT
            backbone = tv_models.resnet50(weights=weights)
            all_layers = [
                backbone.conv1,
                backbone.bn1,
                backbone.relu,
                backbone.maxpool,
                backbone.layer1,
                backbone.layer2,
                backbone.layer3,
                backbone.layer4,
            ]
            end = (
                _resnet_layer_map.get(truncate_after, len(all_layers))
                if isinstance(truncate_after, str)
                else len(all_layers)
            )
            self.features = nn.Sequential(*all_layers[: end + 1])
        elif self.backbone_name == "efficientnet_b0":
            weights = tv_models.EfficientNet_B0_Weights.DEFAULT
            backbone = tv_models.efficientnet_b0(weights=weights)
            layers = list(backbone.features.children())
            if isinstance(truncate_after, int) and 0 < truncate_after < len(layers):
                layers = layers[: truncate_after + 1]
            self.features = nn.Sequential(*layers)
        elif self.backbone_name == "efficientnet_v2_s":
            weights = tv_models.EfficientNet_V2_S_Weights.DEFAULT
            backbone = tv_models.efficientnet_v2_s(weights=weights)
            layers = list(backbone.features.children())
            if isinstance(truncate_after, int) and 0 < truncate_after < len(layers):
                layers = layers[: truncate_after + 1]
            self.features = nn.Sequential(*layers)
        elif self.backbone_name in {"regnet_y_400mf", "regnet_y_800mf"}:
            if self.backbone_name == "regnet_y_400mf":
                weights = tv_models.RegNet_Y_400MF_Weights.DEFAULT
                backbone = tv_models.regnet_y_400mf(weights=weights)
            else:
                weights = tv_models.RegNet_Y_800MF_Weights.DEFAULT
                backbone = tv_models.regnet_y_800mf(weights=weights)
            layers = [backbone.stem, *list(backbone.trunk_output.children())]
            if isinstance(truncate_after, int) and 0 < truncate_after < len(layers):
                layers = layers[: truncate_after + 1]
            self.features = nn.Sequential(*layers)
        elif self.backbone_name == "convnext_tiny":
            weights = tv_models.ConvNeXt_Tiny_Weights.DEFAULT
            backbone = tv_models.convnext_tiny(weights=weights)
            layers = list(backbone.features.children())
            if isinstance(truncate_after, int) and 0 < truncate_after < len(layers):
                layers = layers[: truncate_after + 1]
            self.features = nn.Sequential(*layers)
        elif self.backbone_name == "convnext_small":
            weights = tv_models.ConvNeXt_Small_Weights.DEFAULT
            backbone = tv_models.convnext_small(weights=weights)
            layers = list(backbone.features.children())
            if isinstance(truncate_after, int) and 0 < truncate_after < len(layers):
                layers = layers[: truncate_after + 1]
            self.features = nn.Sequential(*layers)
        else:
            raise ValueError(
                f"Unsupported backbone '{self.backbone_name}'. "
                "Supported backbones: none, mobilenet_v3_small, mobilenet_v3_large, "
                "resnet18, resnet50, efficientnet_b0, efficientnet_v2_s, "
                "regnet_y_400mf, regnet_y_800mf, convnext_tiny, convnext_small."
            )
        if self.freeze_backbone:
            for param in self.features.parameters():
                param.requires_grad = False
            self.features.eval()
        with torch.no_grad():
            dummy = torch.zeros(1, 3, 128, 128)
            feature_map = self.features(dummy)
        self.spatial_output_channels = int(feature_map.shape[1])
        backbone_channels = self.spatial_output_channels

        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.proj = nn.Linear(backbone_channels, output_dim)

    def _normalize_backbone_input(self, x: torch.Tensor) -> torch.Tensor:
        x = x.float()
        if self.uses_pretrained_normalization:
            x = (x - self.input_mean.to(x.device, dtype=x.dtype)) / self.input_std.to(x.device, dtype=x.dtype)
        return x

    def extract_backbone_pyramid(
        self, x: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
        x = self._normalize_backbone_input(x)

        def _forward_impl(inp: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
            if self.backbone_name in {"resnet18", "resnet50"}:
                features: dict[str, torch.Tensor] = {}
                spatial = inp
                for idx, layer in enumerate(self.features):
                    spatial = layer(spatial)
                    if idx == 4:
                        features["layer1"] = spatial
                    elif idx == 5:
                        features["layer2"] = spatial
                    elif idx == 6:
                        features["layer3"] = spatial
                    elif idx == 7:
                        features["layer4"] = spatial
            elif self.backbone_name in {"convnext_tiny", "convnext_small"}:
                # ConvNeXt features Sequential indices (torchvision):
                # 0=stem(/4), 1=stage1(/4), 2=ds(/8), 3=stage2(/8),
                # 4=ds(/16), 5=stage3(/16), 6=ds(/32), 7=stage4(/32).
                # Tap after each stage to expose multi-scale features for an FPN.
                features = {}
                spatial = inp
                stage_taps = {1: "stage1", 3: "stage2", 5: "stage3", 7: "stage4"}
                for idx, layer in enumerate(self.features):
                    spatial = layer(spatial)
                    if idx in stage_taps:
                        features[stage_taps[idx]] = spatial
                if not features:
                    features = {"final": spatial}
            elif self.backbone_name in {
                "mobilenet_v3_large",
                "mobilenet_v3_small",
                "efficientnet_b0",
                "efficientnet_v2_s",
                "regnet_y_400mf",
                "regnet_y_800mf",
            }:
                features = {}
                spatial = inp
                last_hw = tuple(spatial.shape[2:])
                input_hw = tuple(inp.shape[2:])
                for idx, layer in enumerate(self.features):
                    spatial = layer(spatial)
                    hw = tuple(spatial.shape[2:])
                    stride_y = max(1.0, float(input_hw[0]) / max(1, hw[0]))
                    stride_x = max(1.0, float(input_hw[1]) / max(1, hw[1]))
                    if hw != last_hw and min(stride_y, stride_x) >= 4.0:
                        features[f"stage{idx}"] = spatial
                    last_hw = hw
                if not any(value is spatial for value in features.values()):
                    features["final"] = spatial
            else:
                spatial = self.features(inp)
                features = {"final": spatial}
            pooled = self.pool(spatial).flatten(1)
            return pooled, spatial, features

        if self.freeze_backbone:
            with torch.no_grad():
                pooled, spatial, features = _forward_impl(x)
        else:
            pooled, spatial, features = _forward_impl(x)
        return pooled, spatial, features

    def extract_backbone_features(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        pooled, spatial, _ = self.extract_backbone_pyramid(x)
        return pooled, spatial

    def _forward_mobilenet(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        pooled, spatial = self.extract_backbone_features(x)
        return self.proj(pooled), spatial

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self._forward_mobilenet(x)
