# Attribution

ReadRec uses the public Transformers Qwen2 implementation as a dependency.
Transformers and Qwen2.5-1.5B are distributed under Apache-2.0.
The model release retains the base-model license.

The experiment design and title-prompt wording build on
Intuition-Guided Latent Reasoning for LLM-Based Recommendation,
by Chang Liu, Yimeng Bai, Xiaoyan Zhao, Yang Zhang, Qifan Wang,
Fuli Feng, and Wenge Rong, KDD 2026.
The upstream repository is https://github.com/Ten-Mao/IntuRec,
at the experiment's recorded revision 4a0cbf3808c00b1df274b82c68270a9815dee8c9.
This release implements its own data loader, readout model, trainer,
and catalog decoder directly against the documented protocol.

The Amazon Review Data 2018 source is distributed by the McAuley Lab.
Please cite Jianmo Ni, Jiacheng Li, and Julian McAuley,
Justifying Recommendations using Distantly-Labeled Reviews and
Fine-Grained Aspects, EMNLP 2019.
Dataset access and any redistribution remain subject to the source's terms.
