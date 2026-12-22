# Third-party notices

The [MIT license](LICENSE) covers the original BehaveAgent code. Third-party
components retain their own licenses.

- The bundled [SAM 2](https://github.com/facebookresearch/sam2) code and
  configurations in `neurosam/sam2/` are derived from Meta's project.
  Copyright (c) Meta Platforms, Inc. and affiliates.
  See the [Apache License 2.0](neurosam/sam2/LICENSE) and the attribution
  comments in those files. This distribution includes a subset of the
  upstream package for local inference. The files correspond to
  [revision 2b90b9f](https://github.com/facebookresearch/sam2/tree/2b90b9f5ceec907a1c18123530e92e794ad901a4).
  BehaveAgent adds a `show_progress` option to `sam2_video_predictor.py`
  so the desktop and terminal can manage progress reporting. It also
  corrects the checkpoint status log format in
  `modeling/backbones/hieradet.py`.
- The connected components implementation in
  `neurosam/sam2/csrc/connected_components.cu` also includes work adapted
  from [Connected_components_PyTorch](https://github.com/zsef123/Connected_components_PyTorch).
  See the [BSD 3-Clause notice](neurosam/sam2/LICENSE_cctorch).
- The video and the animation in `docs/media/` show recordings from two public
  datasets under the
  [Creative Commons Attribution 4.0 license](https://creativecommons.org/licenses/by/4.0/),
  [von Ziegler, Sturman and Bohacek, 2020](https://doi.org/10.5281/zenodo.3608658)
  and [Cho et al., 2024](https://doi.org/10.12751/g-node.2q1eh7). The recordings
  were cropped, brightened, shortened and combined with tracking results.

Model weights and third-party Python packages are obtained separately.
Check the license of each model or package before redistributing it.
