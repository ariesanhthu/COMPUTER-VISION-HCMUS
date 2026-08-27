# Training Analysis Report - Fashion-MNIST

## 1. Dataset statistics
- Train samples: 60000
- Test samples: 10000
- Image size: 28x28
- Train pixel mean/std: 0.2860 / 0.3530
- Task type: single_label
- Number of classes: 10
- Imbalance ratio (train): 1.0000


## 2. Nhan dinh ban dau (suy ra tu statistic dataset)
- Dataset kha can bang giua cac lop, nen metric Accuracy va F1 du kien gan nhau.
- Do phan tan pixel cao, bai toan co the kho hon va nhay cam voi cau hinh HOG.

## 3. Ket qua benchmark
- Metric chinh de chon cau hinh tot nhat: **Accuracy**
- So cau hinh da train: 5
- Cau hinh tot nhat: **fashion_cfg_2_deeper**
- Test Accuracy: 0.9084
- Test Precision: 0.9087
- Test Recall: 0.9084
- Test F1-score: 0.9084
- Training time: 2205.29 s

## 4. Phan tich train/test
- fashion_cfg_2_deeper: gap Accuracy = 0.0916, gap F1 = 0.0916
- fashion_cfg_4_fine_hog: gap Accuracy = 0.0944, gap F1 = 0.0946
- fashion_cfg_1_baseline: gap Accuracy = 0.0963, gap F1 = 0.0965
- fashion_cfg_5_fast_compact: gap Accuracy = 0.0517, gap F1 = 0.0516
- fashion_cfg_3_less_dropout: gap Accuracy = 0.1293, gap F1 = 0.1290

### Danh gia tong quan
Cau hinh tot nhat la **fashion_cfg_2_deeper** theo Test Accuracy = 0.9084. Neu cau hinh thang nho HOG chi tiet hon hoac mang sau hon, dieu nay phu hop voi ky vong rang dataset can phan biet bien/cau truc tinh te se huong loi tu dac trung gradient chi tiet.

## 5. Ket qua co dung voi nhan dinh ban dau khong?
- **Co, o muc do tong quat**, neu cau hinh tot nhat phu hop voi do kho/imbalance cua dataset.
- Neu gap train-test lon, nhan dinh "dataset kho hon" hoac "mo hinh dang overfit" la phu hop.
- Neu config nhe gan bang config sau hon, dataset co the khong can mo hinh qua phuc tap; gioi han co the nam o dac trung HOG hon la o FFNN.

## 6. De xuat cai tien
- Them validation split hoac cross-validation thay vi chi train/test de chon cau hinh khach quan hon.
- Them early stopping va learning-rate scheduler de giam overfitting va rut ngan thoi gian train.
- Tune he thong HOG co he thong hon (orientations, pixels_per_cell, cells_per_block) bang grid search/bayesian search.
- Voi ChestMNIST, thu threshold tuning theo tung lop thay vi mot nguong chung cho tat ca label.
- Thu BatchNorm, residual MLP, focal loss hoac class-balanced loss cho dataset kho / mat can bang.
- So sanh HOG+FFNN voi CNN nho de kiem tra gioi han bieu dien cua dac trung thu cong.

## 7. File artifact
- Preview sample images: `img/fashion_mnist_samples.png`
- Class distribution: `img/fashion_mnist_class_distribution.png`
- Benchmark comparison: `img/fashion_mnist_benchmark_comparison.png`
- Top-k curves: `img/fashion_mnist_topk_curves.png`
- Bang tong hop metric: `csv/fashion_mnist_benchmark_summary.csv`
