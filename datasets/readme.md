# Research 数据协议

默认从 `DEEPFAKE_DATA_ROOT` 读取数据。省略时使用工作树的 `datasets/`。目录内的 `config/dataset_json/` 存放索引，`lmdb/` 存放发布的 LMDB，`rgb/` 存放解包或预处理的图像。索引中保存数据集内的相对路径。索引生成、训练和单独测试共用 `preprocessing/config.yaml` 的 `rearrange.output_file_path.default`。使用其他版本的索引时可统一设置 `DEEPFAKE_INDEX_ROOT`，绝对路径直接使用，相对路径从数据根目录解析。切换 RGB 或 LMDB 时沿用同一目录。旧训练或测试 YAML 中显式指定的 `dataset_json_folder` 兼容两端读取，两者冲突时由 `DEEPFAKE_INDEX_ROOT` 明确选择。

| 数据集 ID | 使用的划分 | 评测单位 |
| --- | --- | --- |
| `FaceForensics++` | c23 `train` 用于参数更新 | 来源视频及四种原始操纵方法，按发布的源视频对分组 |
| `Celeb-DF-v2` | Bench 发布的 `test` | 帧或 clip、视频 |
| `DFDC` | Bench 发布的 DFDC `test` | 帧或 clip、视频 |
| `FFIW10K` | 作者正式 test 清单，以及对应的人脸和视频标注 | 帧或 clip、多人视频 |
| `WildDeepfake` | 作者的 `real_test` 与 `fake_test` | 帧或 clip、人脸序列 |

正式四库基线的每次定期评测使用同一份当前模型权重，分别在 Celeb-DF-v2、DFDC、FFIW10K 和 WildDeepfake 的 test 划分上推理。模型参数只由 FF++ 的 train 划分更新。以四个库当次 `metric_scoring` 的算术平均选择检查点，每库权重均为 1/4。仓库自带的检测器均设为 `auc`，图像方法使用帧级 AUC，视频方法使用 clip 级 AUC。FFIW10K 的视频 AUC 和 WDF 的序列 AUC 各自在所属数据集报告。等权平均和同一评测点选模的依据见 [DeepfakeBench 官方训练器](https://github.com/SCLBD/DeepfakeBench/blob/f188b1c105465e2e5377eb536a95022ae0e4522d/training/trainer/trainer.py#L419-L459)。

启用保存时，当平均 AUC 严格提高，当前权重写入运行目录的 `test/avg/ckpt_best.pth`。同目录的 `metric_dict_best.pickle` 记录平均分、`dataset_dict` 中实际参与选模的各库当次分数及 epoch、iteration、step。平分时保留先到的检查点。单库的历史最佳指标供诊断，正式结果使用平均最佳检查点的逐库分数。传入 `training/train.py --test_dataset DFDC` 会按 DFDC 当次分数选模。指定多个库时仅在本次所选库全部测完后取等权均值，子集结果单列。已有权重可通过 `training/test.py --test_dataset ...` 单独复核某个库。

历史记录中的 FF++ 验证集选模成绩按其原协议单列。正式四库报告说明“四个目标测试集参与检查点选择”，一并记录训练预算、评测频率、索引版本、样本数、采样预算和聚合层级。这个四库组合属于 Research 的跨库协议。CVPR 2026 的 Beyond [CLS] Token 也把这四库列入从 FF++ 训练的十库外测。DeepfakeBench 原论文的表 3 采用了另一组目标域。[DeepfakeBench](https://proceedings.neurips.cc/paper_files/paper/2023/file/0e735e4b4f07de483cbe250130992726-Paper-Datasets_and_Benchmarks.pdf) · [CVPR 2026 跨库协议](https://openaccess.thecvf.com/content/CVPR2026/papers/Wang_Beyond_CLS_Token_Query-Driven_Token-Level_Forgery_Purification_for_Generalizable_Deepfake_CVPR_2026_paper.pdf) · [NeurIPS 实验报告清单](https://neurips.cc/public/guides/PaperChecklist)

## 接入外部测试数据

**WildDeepfake** 使用作者发布的测试人脸序列。把两个测试分区的压缩包解包到 `rgb/WildDeepfake/real_test/`、`rgb/WildDeepfake/fake_test/`，保留分片和序列子目录，避免同名序列覆盖。入口也接受作者文档中的 `real test`、`fake test` 目录名。每个图像目录对应一条序列，按帧号排序。原论文报告 806 条测试序列，使用其他数量时说明覆盖范围。输出 `sequence_auc` 表示序列内预测取均值后的 AUC。[作者发布页与使用协议](https://github.com/xingjunm/wild-deepfake) · [WildDeepfake 论文](https://arxiv.org/abs/2101.01456)

**FFIW10K** 使用经过授权的裁剪人脸，并保留原始视频、同一人脸轨迹和真值的对应关系。作者仓库展示 `train/val`，论文另列 3,500 个 test 视频。正式测试需要能核验的 test 成员清单。将已取得的划分和人脸标注整理为 UTF-8 CSV，表头如下。`split` 必须保留发布方的真实划分，导入器只收录 `test` 行。[作者发布页与申请入口](https://github.com/tfzhou/FFIW) · [FFIW10K 论文](https://openaccess.thecvf.com/content/CVPR2021/papers/Zhou_Face_Forensics_in_the_Wild_CVPR_2021_paper.pdf)

```csv
split,video_id,video_label,track_id,face_label,frame_index,frame_path
```

`frame_path` 从 `rgb/` 起算，例如 `FFIW10K/target/v001/p02/0007.png`。`video_id` 全局唯一，`track_id` 在视频内唯一，`frame_index` 为轨迹内原始帧号。`video_label` 和 `face_label` 均按 0 真、1 假填写。在所有视频上用相同的检测、跟踪和选帧规则确定输入，再用标注赋予真值。一个伪造视频可以同时包含真脸、假脸，轨迹使用经标注且真值一致的脸。视频级 AUC 以真实视频标签计分，并对同视频参与评估的帧或 clip 预测取算术平均。这个聚合口径随结果一并报告。

```sh
python preprocessing/rearrange.py WildDeepfake
python preprocessing/rearrange.py FFIW10K --manifest /path/to/authorized-face-annotations.csv
```

不带数据集名称时，入口沿用 `preprocessing/config.yaml` 的 `rearrange` 默认值。`WDF` 在索引生成、训练和独立测试三个入口都可作为 `WildDeepfake` 的别名。上述命令生成 Bench 格式的 `config/dataset_json/<数据集ID>.json`。新外库默认直接读取 RGB。已有 LMDB 的用户可以在 `training/config/test_config.yaml` 的 `rgb_test_datasets` 中调整后端。官方 Bench 分发索引中的反斜杠路径与新的相对路径均可读取。图像模式沿用上游采样，帧数超过 `frame_num.test` 时取排序后的前 N 帧。比较方法时统一有效预算，并逐库报告各自的指标。

Face X-ray 和 I2G 的近邻辅助数据在需要这两种方法时按来源训练划分单独生成。运行 `python training/dataset/generate_xray_nearest.py` 后，缓存位于数据根的 `auxiliary/FaceForensics++/c23/train/`。
