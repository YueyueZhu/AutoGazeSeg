# Third-party sources and notices

This release retains the Apache License 2.0 supplied with the source project from
which AutoGazeSeg was prepared. The license text is reproduced in [LICENSE](LICENSE).
Existing copyright and attribution notices in individual source files remain in
place.

## Segment Anything

The vendored `segment-anything/segment_anything/` package and upstream packaging
and utility files originate from
[Meta's Segment Anything repository](https://github.com/facebookresearch/segment-anything).
The source files carry the notice:

> Copyright (c) Meta Platforms, Inc. and affiliates.
> All rights reserved.

The upstream Apache License 2.0 is reproduced in
[`segment-anything/LICENSE`](segment-anything/LICENSE). The custom
`prompt_sam_gaze_Box_Point_dcm_window.py` script implements this project's
pseudo-mask preparation workflow using SAM; it is not an upstream SAM example.

## Related projects and data preparation

- [GazeMedSeg](https://github.com/med-air/GazeMedSeg) provides the gaze annotations
  and data-preparation instructions used for Kvasir-SEG and NCI-ISBI.
- [FGI](https://github.com/jingkunchen/FGI) provides the referenced ISIC data and
  gaze preparation resources.
- [Qwen3-Embedding](https://github.com/QwenLM/Qwen3-Embedding) provides the text
  encoder used to turn the supplied descriptions into token features.

Dataset downloads and pretrained weights retain their respective upstream terms.
The repository's source-code license does not replace those terms. Refer to the
linked projects and model cards when using their data or weights.
