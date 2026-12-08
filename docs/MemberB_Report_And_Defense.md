# Tài Liệu Báo Cáo & Ôn Bảo Vệ — Thành Viên B (`P2: MinMaxScaler` & `M2: k-Nearest Neighbors`)

Tài liệu này tổng hợp đầy đủ cơ sở lý thuyết, số liệu thực nghiệm đã kiểm chứng, nội dung sẵn sàng đưa vào báo cáo đồ án **Nhập môn Học máy (IT3190 — CS, HUST)**, kịch bản thuyết trình 5 slide, ngân hàng 10 câu hỏi bảo vệ và danh sách đồng bộ liên nhóm.

---

## 1. Tóm Tắt Vai Trò & Danh Mục Sản Phẩm Của Thành Viên B

Theo bảng phân công nhóm 5 thành viên trong [JEPX_ML_Forecasting_DayAhead_24h_V9_Comprehensive.ipynb](../JEPX_ML_Forecasting_DayAhead_24h_V9_Comprehensive.ipynb) (Cell 00), **Thành viên B** phụ trách:
- **Tiền xử lý (Scaler)**: `P2: MinMaxScaler`
- **Mô hình (Model)**: `M2: k-Nearest Neighbors (KNN)`
- **Đóng góp kỹ thuật cốt lõi**: Phân tích không gian Euclid của KNN, điều tra nguyên nhân sụp đổ thang đo và tinh chỉnh `k-sweep` trên tập Validation.

### Danh Mục Tệp & Tài Nguyên Đã Hoàn Thiện
- **Notebook phân tích chuyên sâu (22 cells, tự chứa 100%)**: [MemberB_MinMax_KNN_Analysis.ipynb](../MemberB_MinMax_KNN_Analysis.ipynb)
- **Bản vá chọn lọc trên notebook nhóm (Cell 06, Cell 15, Cell 18)**: [JEPX_ML_Forecasting_DayAhead_24h_V9_Comprehensive.ipynb](../JEPX_ML_Forecasting_DayAhead_24h_V9_Comprehensive.ipynb)
- **Bộ kiểm thử tự động & xác minh parity V9**: [verify_member_b.py](../tests/verify_member_b.py)
- **8 Biểu đồ PNG 200 DPI** (sẵn sàng chèn vào Word/LaTeX/Slide):
  1. [fig_B1_minmax_cross_model_and_bounds.png](../outputs/member_b/fig_B1_minmax_cross_model_and_bounds.png) — Tỷ số nén outlier (`CR`) & Nghịch lý `P2_MinMax` trên 5 mô hình.
  2. [fig_B2_euclidean_variance_and_distance.png](../outputs/member_b/fig_B2_euclidean_variance_and_distance.png) — Phân rã phương sai 26D, Toàn cục vs Cục bộ 30-NN & tỷ số lấn át `sin_period / x_j`.
  3. [fig_B3_neighbor_drift_and_ablation.png](../outputs/member_b/fig_B3_neighbor_drift_and_ablation.png) — Kiểm toán láng giềng ngày nắng nóng & Feature Ablation riêng cho KNN.
  4. [fig_B4_knn_algorithm_speed_and_concentration.png](../outputs/member_b/fig_B4_knn_algorithm_speed_and_concentration.png) — Tập trung khoảng cách (Curse of Dimensionality) & Benchmark `brute / kd_tree / ball_tree`.
  5. [fig_B5_scale_collapse_mitigation.png](../outputs/member_b/fig_B5_scale_collapse_mitigation.png) — 9 biến thể đối chứng khắc phục sụp đổ thang đo & đường cong nhân quả `% cont -> Test MAE`.
  6. [fig_B6_ksweep_bias_variance.png](../outputs/member_b/fig_B6_ksweep_bias_variance.png) — Đường cong `k-sweep` Bias–Variance trên Validation (MAE, RMSE, `distance/uniform`, `L2/L1`).
  7. [fig_B7_ksweep_heatmap_and_6fold_cv.png](../outputs/member_b/fig_B7_ksweep_heatmap_and_6fold_cv.png) — Ma trận nhiệt bẫy Concept Drift `Val -> Test` & 6-Fold Rolling-Origin CV qua 4 mùa 2026.
  8. [fig_B8_bess_safety_and_diurnal_bias.png](../outputs/member_b/fig_B8_bess_safety_and_diurnal_bias.png) — Hồ sơ MAE & Bias theo 48 chu kỳ nội ngày (đánh giá rủi ro vận hành BESS).
- **11 Bảng dữ liệu CSV**: [table_B1](../outputs/member_b/table_B1_minmax_feature_bounds.csv) đến [table_B11](../outputs/member_b/table_B11_knn_diebold_mariano.csv).

---

## 2. Nội Dung Sẵn Sàng Đưa Vào Báo Cáo Đồ Án

### 2.1. Phân Tích Tiền Xử Lý `P2: MinMaxScaler` & Nghịch Lý Tương Tác 1×5 Mô Hình

Phép chuẩn hóa `MinMaxScaler` ánh xạ từng đặc trưng liên tục $x_j$ về đoạn $[0, 1]$ chỉ dựa trên hai giá trị biên của tập Train (`75,360` chu kỳ từ `2022-01-09` đến `2026-04-27`, sau lọc `Date >= 2022-01-01`):

```text
x'_{i,j} = (x_{i,j} - min_train_j) / (max_train_j - min_train_j)
```

Kết quả kiểm toán biên và tỷ số nén outlier ($\text{CR}_j = (\max_j - \min_j) / (Q_{99,j} - Q_{01,j})$) từ [table_B1_minmax_feature_bounds.csv](../outputs/member_b/table_B1_minmax_feature_bounds.csv) cho thấy hai đặc trưng quan trọng của dữ liệu JEPX:
- **Nén cực mạnh do đuôi nặng**: `spread_Tokyo_lag48` đạt $\text{CR} = 9.46\times$ (biên `[-19.28, 156.27]`, đẩy phương sai sau MinMax xuống chỉ còn `0.00058`); `spread_Kansai_lag48` đạt $\text{CR} = 5.03\times$; `spread_Kyushu_lag48` đạt $\text{CR} = 4.33\times$; 4 biến giá trễ `lag_48..336` có `max = 100.00 Yen/kWh` so với `Q99 = 45.00` ($\text{CR} = 2.22\times$, `MinMax_Var = 0.00670`).
- **Vượt biên ngoài mẫu (Out-of-Range Rate — OOR)**: Trong 16 biến liên tục, 15 biến nằm gọn trong `[0, 1]` trên Test (`OOR = 0.000%`), duy nhất **`vol_contracted_lag48`** có **`26.204%`** số chu kỳ Test vượt biên trên `1.0` (đạt cực đại `1.630`, so với chỉ `0.59%` trên Val) do phụ tải tăng vọt trong đợt nắng nóng hè 2026.

Khi đặt cùng một bộ tiền xử lý `P2_MinMax` lên toàn bộ 5 họ mô hình ([table_B2_minmax_cross_model.csv](../outputs/member_b/table_B2_minmax_cross_model.csv), Hình [fig_B1](../outputs/member_b/fig_B1_minmax_cross_model_and_bounds.png)):

| Mô hình | `P2_Val_MAE` | `P2_Test_MAE` | `P2_Test_RMSE` | `P2_Bias` | `P2_FSS_Day` | Vai trò của `P2_MinMax` |
|---|---:|---:|---:|---:|---:|---|
| `M1_Ridge` | `2.590` | `2.945` | `4.029` | `+0.447` | `+16.2%` | Bất biến affine (`Delta = 0.000` khi điều chỉnh `alpha = 0.01`) |
| **`M2_KNN`** | **`3.030`** | **`4.659`** | **`5.813`** | **`-3.448`** | **`-32.5%`** | **Sụp đổ nặng nhất toàn ma trận 5×5 (`+1.302` so với Robust)** |
| **`M3_SVR`** | `2.611` | **`2.882`** | **`3.883`** | `-0.388` | `+18.0%` | **Tốt nhất toàn hệ thống về RMSE (`3.883`) và PICP (`90.4%`)** |
| `M4_RF` | `2.514` | `2.909` | `4.129` | `-0.212` | `+17.2%` | Bất biến cây quyết định trước phép co giãn đơn điệu |
| `M5_LGBM` | `2.513` | `2.826` | `3.931` | `-0.073` | `+19.6%` | Bất biến cây, nằm trong nhóm dẫn đầu cả Val lẫn Test |

**Kết luận mục 2.1**: Không tồn tại bộ tiền xử lý tối ưu cho mọi mô hình. `MinMaxScaler` đặc biệt tương thích với `Nyström + LinearSVR` vì miền compact `[0, 1]` khớp với độ rộng nhân RBF ($\gamma = 1/26$) và giúp bài toán tối ưu lồi hội tụ mượt; nhưng lại phá hủy cấu trúc hình học khoảng cách của `KNN` do KNN không có tham số tự học trọng số từng chiều.

---

### 2.2. Hình Học Không Gian Euclid 26D & Cơ Chế Sụp Đổ Thang Đo (`P2_MinMax` vs `P5_Decimal`)

Với hai quan sát độc lập $x, x'$, kỳ vọng bình phương khoảng cách Euclid tách trực tiếp theo tổng phương sai từng nhóm đặc trưng:

```text
E[||x - x'||_2^2] = 2 * (Var_cont16 + Var_cyc6 + Var_bin4)
```

Bảng phân rã từ [table_B3_variance_decomp.csv](../outputs/member_b/table_B3_variance_decomp.csv) (Hình [fig_B2](../outputs/member_b/fig_B2_euclidean_variance_and_distance.png)):

| Scaler | Tổng Phương Sai | `cont_16` (%) | `cyc_6` (%) | `bin_4` (%) | `Local30NN_Cont` (%) | `Local30NN_Bin` (%) | `Var(lag_48)` | Tỷ số `sin_period / lag_48` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `P1_Standard` | `19.544` | `81.9%` | `15.3%` | `2.8%` | `73.9%` | `3.6%` | `1.00000` | `0.5x` |
| **`P2_MinMax`** | **`3.746`** | **`5.4%`** | **`80.0%`** | **`14.6%`** | **`82.3%`** | **`0.2%`** | **`0.00670`** | **`74.6x`** |
| `P3_Robust` | `26.183` | `86.5%` | `11.4%` | `2.1%` | `74.8%` | `3.8%` | `1.28153` | `0.4x` |
| `P4_YeoJohnson` | `19.544` | `81.9%` | `15.3%` | `2.8%` | `76.0%` | `4.1%` | `1.00000` | `0.5x` |
| **`P5_Decimal`** | **`9.382`** | **`62.2%`** | **`31.9%`** | **`5.8%`** | **`76.1%`** | **`3.4%`** | **`0.00670`** | **`74.6x`** |

Hai phát hiện định lượng giải thích trọn vẹn thứ tự sụp đổ trên tập Test:
1. **Cơ chế "lồng lọc lịch cứng" (Hard Calendar Cage) của `P2_MinMax`**: Toàn bộ 16 biến liên tục bị nén xuống chỉ còn **`5.4%`** tổng phương sai toàn cục (`0.202 / 3.746`), trong khi 10 biến `cyc + bin` (đi qua `passthrough`) chiếm **`94.6%`**. Riêng một biến `sin_period` (`Var = 0.50`) lấn át `lag_48` (`0.00670`) gấp **`74.6x`**. Khi đo khoảng cách cục bộ trên 30 láng giềng gần nhất, tỷ trọng của `bin_4` sụt từ `14.6%` toàn cục xuống **`0.2%`** — bằng chứng trực tiếp rằng KNN buộc phải lọc cứng các điểm trùng cờ nhị phân và lịch trước khi xét đến mặt bằng giá.
2. **Vì sao `P2_MinMax` (`MAE = 4.659`) sụp đổ nặng hơn `P5_Decimal` (`MAE = 4.060`)**: Dù `lag_48..336` chịu cùng mức nén (`Var = 0.00670`), nhóm đặc trưng trung bình trượt có `max < 100` (`roll_mean_24h` max `70.58`, `prev_day_mean` max `64.06`, `roll_mean_7d` max `38.16`) chỉ bị `DecimalScaler` chia `10` nên giữ được phương sai `0.304–0.379` (lớn hơn `MinMaxScaler` từ **10× đến 44×**). Tuy nhiên `P5_Decimal` lại vướng lỗi biên ẩn trên `bid_imbalance_lag48` (`max(|x|) = 0.83 <= 1.0 -> k = 0 -> scale_factor = 10^(-1) = 0.1`), vô tình khuếch đại 10× biến này (`Var = 3.818`, chiếm `40.7%` tổng phương sai nhiễu).

---

### 2.3. Kiểm Toán Láng Giềng Hè 2026, Feature Ablation & Tốc Độ Suy Luận 26D

- **Kiểm toán 30 láng giềng thực tế ([table_B4_neighbor_audit.csv](../outputs/member_b/table_B4_neighbor_audit.csv), Hình [fig_B3 Panel A](../outputs/member_b/fig_B3_neighbor_drift_and_ablation.png))**:
  - `P2_MinMax` đạt **`100.0%`** trùng cờ cuối tuần, **`27.1%`** trùng chính xác `PeriodID` (gấp 2.7× so với `P3_Robust 9.9%`), và **`100.0%`** láng giềng bị kéo từ các năm 2022–2025 (vì `sin/cos_month` khóa tháng 7–10 về các mùa hè cũ khi Train dừng ở tháng 4/2026).
  - Hệ quả: độ trôi mặt bằng giá `Signed_Lag48_Drift` đạt **`-3.59 Yen/kWh`** trên toàn Test và **`-5.59 Yen/kWh`** ở vùng Spike (`>= 23 Yen`), kéo theo `Bias = -3.448` (`Spike Bias = -6.518`, `Spike MAE = 7.330`), gấp hơn 9 lần mức Bias của `P4_YeoJohnson` (`-0.362`).
- **Feature Ablation riêng cho KNN ([table_B5_knn_ablation.csv](../outputs/member_b/table_B5_knn_ablation.csv), Hình [fig_B3 Panel B](../outputs/member_b/fig_B3_neighbor_drift_and_ablation.png))**:
  - Ở bước 1 (`Lag 48 Only`), cả 4 scaler cho kết quả giống nhau (`Test MAE = 3.926–3.927`, `Bias = -0.451`).
  - Ngay ở bước 2 (`+8 biến lịch/cờ`), `P3_Robust` và `P4_YeoJohnson` cải thiện sâu xuống `3.363–3.380`, trong khi `P2_MinMax` và `P5_Decimal` lập tức sụp tăng lên `4.030` (`Bias = -2.500`).
  - Ở bước 4 (`+Rolling Stats`, 19 biến), `P4_YeoJohnson` đạt đáy **`3.093`**, `P5_Decimal` hồi phục xuống `3.614` nhờ `roll_mean` chia `10`, còn `P2_MinMax` vẫn bị kẹt ở `4.478` rồi tụt xuống `4.659` ở bước 5 (Full 26). Đáng chú ý, việc thêm nhóm khối lượng/spread ở bước 5 làm cả `P3_Robust` (`3.133 -> 3.357`) và `P4_YeoJohnson` (`3.093 -> 3.401`) hơi xấu đi do hiệu ứng Curse of Dimensionality trong không gian Euclid đẳng hướng.
- **Tập trung khoảng cách & Benchmark thuật toán ([table_B6_knn_algorithm_bench.csv](../outputs/member_b/table_B6_knn_algorithm_bench.csv), Hình [fig_B4](../outputs/member_b/fig_B4_knn_algorithm_speed_and_concentration.png))**:
  - Trên `75,360 × 26D` (sai khác dự báo `Max_Diff = 0.0` giữa 3 thuật toán): `brute` có `Fit = 14.52 ms` và `Inf = 346.02 ms / 1,000 mẫu`; `ball_tree` có `Fit = 434.12 ms`, `Inf = 283.70 ms`; `kd_tree` đạt `Inf = 55.84 ms` nhưng tốn tới `729.53 ms` xây cây (gấp ~50× `brute`). Dù dùng thuật toán nào, độ phức tạp truy vấn $O(N \cdot d)$ khiến KNN chậm hơn hẳn Ridge và LightGBM lúc suy luận.

---

### 2.4. Thí Nghiệm Đối Chứng & Khắc Phục Sụp Đổ Thang Đo Cho `MinMaxScaler`

Thiết kế bộ biến đổi không rò rỉ `QuantileClipMinMaxScaler` (`fit` ngưỡng phân vị `[Q01, Q99]` hoặc `[Q05, Q95]` duy nhất trên Train, `transform` cắt biên rồi chuẩn hóa về `[0, 1]`) và đánh giá 9 biến thể đối chứng tại `k = 30, weights = 'distance'` ([table_B7_mitigation_ablation.csv](../outputs/member_b/table_B7_mitigation_ablation.csv), Hình [fig_B5](../outputs/member_b/fig_B5_scale_collapse_mitigation.png)):

| Biến thể KNN (`k = 30, distance`) | `% Var cont_16` | `Val_MAE` | `Test_MAE` | `Test_RMSE` | `Test_Bias` | `Spike_MAE` | `FSS_Day` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `1. P2_MinMax (V9 Gốc, L2)` | `5.4%` | `3.030` | `4.659` | `5.813` | `-3.448` | `7.330` | `-32.5%` |
| `2. P2_MinMax + Manhattan (L1)` | `5.4%` | `2.925` | `4.092` | `5.212` | `-2.640` | `6.361` | `-16.4%` |
| `3. MinMax_All26 (L2)` | `13.3%` | `2.934` | `4.086` | `5.275` | `-2.291` | `6.212` | `-16.2%` |
| `4. Clip99_MinMax_Cont (L2)` | `14.4%` | `3.005` | `4.030` | `5.215` | `-2.615` | `6.350` | `-14.6%` |
| `5. Clip99_MinMax_All26 (L2)` | `31.2%` | `3.014` | `3.591` | `4.728` | `-1.511` | `5.511` | `-2.1%` |
| `6. Clip95_MinMax_All26 (L2)` | `46.4%` | `2.973` | `3.457` | `4.621` | `-0.605` | `5.000` | `+1.6%` |
| **`7. Balanced_Weight_MinMax (L2)`** | **`69.2%`** | **`2.911`** | **`3.382`** | **`4.508`** | **`-0.856`** | **`5.036`** | **`+3.8%`** |
| `8. Ref: P3_Robust (V9, L2)` | `86.5%` | `2.997` | `3.357` | `4.577` | `-0.734` | `5.074` | `+4.5%` |
| `9. Ref: P4_YeoJohnson (V9, L2)` | `81.9%` | `2.879` | `3.401` | `4.654` | `-0.362` | `4.815` | `+3.3%` |

**Bằng chứng nhân quả thuyết phục**: Khôi phục tỷ trọng phương sai của 16 biến liên tục từ `5.4%` lên `69.2%` (`Balanced_Weight_MinMax`: `Clip[Q01,Q99] + MinMax` cho `cont_16` kết hợp hạ thang `cyc/bin × 0.45`) làm giảm `Test MAE` tới **`-1.277 Yen/kWh`** (`4.659 -> 3.382`), đưa **`Test RMSE = 4.508`** xuống thấp nhất trong tất cả các biến thể KNN và triệt tiêu gần như hoàn toàn thiên lệch âm (`-3.448 -> -0.856`).

---

### 2.5. Tinh Chỉnh `k-Sweep` Trên Validation (336 Cấu Hình) & Độ Bền 6-Fold CV

- **Kết quả quét 336 cấu hình (`14 mốc k × 6 scaler × 2 weights × 2 metric`)** ([table_B8_ksweep_full_grid.csv](../outputs/member_b/table_B8_ksweep_full_grid.csv), Hình [fig_B6](../outputs/member_b/fig_B6_ksweep_bias_variance.png)):
  - Trên `P2_MinMax (Euclidean, distance)`, **`k = 30`** là cực tiểu toàn cục duy nhất trên Validation (`Val_MAE = 3.0296`); cả `k < 20` (nhiễu phương sai cao) lẫn `k > 30` (quá mượt) đều kém hơn.
  - Trên các scaler bảo toàn tốt thang đo (`P1_Standard`, `P3_Robust`, `P4_YeoJohnson`), đường cong Validation tiếp tục hạ nhẹ tới `k = 80..100` (`P4_YeoJohnson` giảm từ `2.879` ở `k=30` xuống `2.770` ở `k=100` với L2).
  - **Phát hiện về độ đo khoảng cách**: **Manhattan (`L1`) nhất quán vượt trội hơn Euclidean (`L2`) trên cả 6/6 bộ tiền xử lý** (ví dụ `P4_YeoJohnson + L1, k=100` đạt `Val MAE = 2.685`, `Test MAE = 3.119`; `P1_Standard + L1, k=100` đạt `Test MAE = 3.128`) do `L1` chống chịu tốt hơn trước hiệu ứng bình phương sai số ở không gian 26 chiều.
- **Bẫy Concept Drift `Val -> Test` & 6-Fold Rolling-Origin CV** ([table_B9_6fold_knn_cv.csv](../outputs/member_b/table_B9_6fold_knn_cv.csv), Hình [fig_B7](../outputs/member_b/fig_B7_ksweep_heatmap_and_6fold_cv.png)):
  - Validation (tháng 5–6/2026) có giá gần trung bình lịch sử nên che giấu lỗi của `P2_MinMax` (`Val = 3.030`, sang Test vọt `+1.63` lên `4.659`).
  - Qua 6 fold liên tiếp (45 ngày/fold, Embargo 7 ngày): ở `F1–F4` (giá TB `11.21–14.79 Yen`), `P2_MinMax` đạt `1.508–3.471`; nhưng ở 2 fold nắng nóng `F5` (`mean = 19.18`) và `F6` (`mean = 19.43`), `P2_MinMax` sụp nặng (`MAE = 4.305 / Bias = -3.712` và `4.948 / -3.430`), trong khi `P3_Robust` (`2.894`, `3.859`), `P4_YeoJohnson` (`2.971`, `3.888`) và `Clip99_MinMax_All26` (`3.147`, `4.058`) giữ ổn định vượt trội.

---

### 2.6. Đánh Giá An Toàn Vận Hành BESS & Kiểm Định Diebold–Mariano

Tổng hợp đa thang đo an toàn BESS ([table_B10_knn_bess_safety.csv](../outputs/member_b/table_B10_knn_bess_safety.csv)) và kiểm định Diebold–Mariano theo ngày (`N = 90, df = 89`, Holm-Bonferroni, [table_B11_knn_diebold_mariano.csv](../outputs/member_b/table_B11_knn_diebold_mariano.csv), Hình [fig_B8](../outputs/member_b/fig_B8_bess_safety_and_diurnal_bias.png)):

- **An toàn vận hành BESS**: `P2_MinMax__M2_KNN` không đạt ngưỡng bao phủ an toàn Conformal 90% (`PICP_90 = 84.1%`), có `Spike_MAE = 7.330` và tụt thiên lệch sâu vào giờ cao điểm tối (`P34–P40`), dễ khiến thuật toán điều độ BESS xả pin sai khung giờ. Ngược lại, `Balanced_Weight_MinMax__M2_KNN` đạt **`RMSE = 4.508`**, **`Max_AE = 20.88`**, **`Q95_AE = 9.35`** (đều thấp nhất nhóm KNN) và khôi phục `PICP_90 = 89.3%`.
- **Ý nghĩa thống kê (Diebold–Mariano theo ngày)**:
  - `P2_MinMax__M2_KNN` kém hơn `Naive_Day` có ý nghĩa thống kê rất cao (`Mean_Diff = +1.1438`, `DM = +4.302`, `P_Holm = 0.00013`).
  - Cả 4 phương án khắc phục/đối chiếu (`Clip99_MinMax_All26`, `Balanced_Weight_MinMax`, `P3_Robust`, `P4_YeoJohnson`) đều cải thiện vượt trội so với `P2_MinMax` ở mức ý nghĩa cực mạnh (`DM = -6.437` đến `-7.295`, `P_Holm < 0.00001`).
  - `Balanced_Weight_MinMax__M2_KNN` và `P4_YeoJohnson__M2_KNN` tương đương về mặt thống kê (`Mean_Diff = -0.0188`, `DM = -0.222`, `P_Holm = 0.86279`).

---

## 3. Ngân Hàng 10 Câu Hỏi Bảo Vệ IT3190 (Kèm Đáp Án Trực Diện)

**Câu 1: Tại sao `MinMaxScaler` lại làm KNN sụp đổ nặng hơn cả `DecimalScaler` (`4.659` vs `4.060`) dù cả hai đều bị ảnh hưởng bởi giá trị cực đại `100 Yen/kWh`?**  
> Trên tập Train (`Date >= 2022-01-01`), đúng là cả hai cùng nén `lag_48..336` về `Var = 0.00670`. Nhưng các đặc trưng mặt bằng giá ngày trước như `roll_mean_24h` (max `70.58`) và `prev_day_mean` (max `64.06`) nhỏ hơn `100` nên `DecimalScaler` chỉ chia cho `10` (giữ `Var = 0.375–0.379`), trong khi `MinMaxScaler` chia đúng biên độ `66.46` và `59.83` (nén `Var` xuống `0.008–0.011`, nhỏ hơn 36–44 lần!). Kết quả là toàn bộ 16 biến liên tục dưới `MinMaxScaler` chỉ còn `5.4%` tổng phương sai Euclid (so với `62.2%` trên Decimal — dù trong Decimal có `40.7%` là nhiễu do lỗi biên `bid_imbalance_lag48`), khiến `MinMax + KNN` hoàn toàn "mù giá".

**Câu 2: Tại sao cùng một `P2_MinMax` nhưng `SVR` đạt RMSE tốt nhất toàn hệ thống (`3.883`), `LightGBM` rất tốt (`2.826`), còn `KNN` lại sụp đổ (`4.659`)?**  
> Ba cơ chế khác nhau: (1) Cây quyết định (`RF`, `LGBM`) bất biến trước phép co giãn đơn điệu tăng; (2) `Ridge` bất biến affine khi điều chỉnh `alpha = 0.01`; (3) `SVR` dùng nhân RBF `Nystroem(gamma = 1/26)` — miền compact `[0, 1]` khớp tốt độ rộng nhân RBF và giúp bộ giải lồi hội tụ mượt; (4) duy nhất `KNN` không học trọng số chiều mà cộng trực tiếp khoảng cách Euclid đẳng hướng, nên hễ nhóm `cont` bị nén về `5.4%` là mô hình mất hoàn toàn tín hiệu giá.

**Câu 3: Tại sao trên Validation `P2_MinMax + KNN` chỉ có `Val_MAE = 3.030` (gần bằng `Standard 2.938`), nhưng sang Test lại nổ tung lên `4.659`?**  
> Do tương tác giữa **Scale Collapse** và **Concept Drift**. Tập Validation (tháng 5–6/2026) có giá trung bình gần mặt bằng lịch sử Train (`14.16 Yen`), nên việc KNN lấy láng giềng theo lịch từ các năm 2022–2025 vô tình vẫn "trúng tầm giá". Sang tập Test nắng nóng (tháng 7–10/2026, giá TB vọt lên `19.31 Yen`, tỷ lệ Spike tăng gấp 2.5×), `P2_MinMax` vẫn khóa cứng `100%` láng giềng về các mùa hè cũ 2022–2025 (`Signed_Lag48_Drift = -3.59`), làm Bias âm bùng nổ lên `-3.448 Yen/kWh`.

**Câu 4: Chuẩn hóa cả `sin/cos` từ `[-1, 1]` về `[0, 1]` có phá vỡ tính tuần hoàn của đường tròn lượng giác không?**  
> Không. Phép biến đổi $u' = 0.5(u + 1)$ là phép tịnh tiến và co giãn đồng nhất (isotropic scaling) cho cả hai trục `sin` và `cos`, nên tập điểm vẫn là một đường tròn hoàn hảo bán kính $R = 0.5$ tâm $(0.5, 0.5)$, bảo toàn 100% thứ tự khoảng cách góc. Lợi ích thực tế là nó giảm phương sai mỗi biến lượng giác đi `4 lần` (từ `0.50` xuống `0.125`), giảm áp lực lấn át lên `cont_cols`.

**Câu 5: Nếu `Balanced_Weight_MinMax` đạt `Test MAE = 3.382, RMSE = 4.508` tốt hơn hẳn `4.659`, tại sao không sửa thẳng `P2_MinMax` trong bảng 5×5 của V9?**  
> Để giữ nguyên tính công bằng và ý nghĩa sư phạm của ma trận chuẩn 5×5: mọi scaler gốc của scikit-learn phải chạy trên cùng quy ước `ColumnTransformer(cont=scaler, cyc=passthrough, bin=passthrough)` và cùng cấu hình đóng băng `k = 30` để so sánh công bằng với 4 thành viên còn lại. Các biến thể khắc phục được tách sang notebook đối chứng [MemberB_MinMax_KNN_Analysis.ipynb](../MemberB_MinMax_KNN_Analysis.ipynb) để chứng minh nguyên nhân gốc mà không làm sai lệch benchmark chung.

**Câu 6: Làm sao đảm bảo `QuantileClipMinMaxScaler` không gây rò rỉ dữ liệu từ tập Test?**  
> Các ngưỡng cắt `q_low_` và `q_high_` (`Q01/Q99`) chỉ được ước lượng bên trong `fit(X_train)`. Khi `transform(X_test)`, mọi giá trị mới chỉ bị cắt vào khung `[q_low_, q_high_]` đã đóng băng từ Train. Điều này đã được kiểm thử tự động trong [verify_member_b.py](../tests/verify_member_b.py) (`test_unit`): bơm ngoại lai `1e6` vào Test không làm thay đổi `q_low_/q_high_` hay kết quả của các dòng khác.

**Câu 7: Tại sao chọn đóng băng `k = 30` và `weights = 'distance'` trong V9? Nếu tăng `k` lên `100` hoặc đổi sang Manhattan `L1` thì sao?**  
> Trong V9 Cell 15, lưới quét nằm trong `[5..60]` và **`k = 30` chính xác là điểm cực tiểu toàn cục trên Validation cho `P2_MinMax` (`3.030`)**, đồng thời tránh nhiễu cục bộ khi `k < 15`. Khi mở rộng lưới lên `k = 100` và thêm độ đo `L1` ở notebook riêng, các scaler tốt (`P4_YeoJohnson`, `P1_Standard`) tiếp tục cải thiện nhẹ về `3.119–3.128` với `L1` (vì `L1` giảm hiệu ứng bình phương ở 26 chiều), nhưng KNN vẫn còn kém xa `Ridge (2.945)` và `LightGBM (2.813)`.

**Câu 8: Tại sao trong Feature Ablation, `P4_YeoJohnson + KNN` đạt tốt nhất ở 19 biến (`3.093`) rồi lại tăng lên `3.401` khi thêm đủ 26 biến?**  
> Đây là biểu hiện kinh điển của **Curse of Dimensionality** trên KNN đẳng hướng: 7 đặc trưng cuối (khối lượng giao dịch và chênh lệch giá vùng Tokyo/Kansai/Kyushu) có phương sai nhiễu cao và không tương quan tuyến tính mạnh bằng giá trễ gần; LightGBM có thể bỏ qua hoặc chia nhánh chọn lọc trên chúng, còn KNN cộng đều bình phương khoảng cách của cả 7 chiều này vào tổng khoảng cách Euclid, làm loãng chất lượng 30 láng giềng gần nhất.

**Câu 9: Tại sao `KNN` có thời gian huấn luyện cực nhanh (`0.03s`) nhưng thời gian suy luận lại chậm nhất trong 5 mô hình (`0.00015s/mẫu`)?**  
> KNN là mô hình học lười (lazy learner): pha `fit` chỉ lưu ma trận Train (`75,360 × 26`) nên mất `~14.5 ms` với `brute`, nhưng pha dự báo phải tính khoảng cách tới toàn bộ `75,360` điểm Train cho từng điểm Test ($O(N \cdot d)$). Ở 26 chiều, `brute` (`346 ms / 1,000 mẫu`) và `ball_tree` (`284 ms / 1,000 mẫu`, tốn `434 ms` xây cây) đều chậm, còn `kd_tree` tuy suy luận nhanh hơn (`56 ms`) nhưng phải trả phí xây cây `730 ms` (chỉ có lợi khi dữ liệu phân cụm mạnh theo các trục rời rạc như cờ lịch).

**Câu 10: Kết luận cuối cùng về vai trò của `KNN` và `MinMaxScaler` trong bài toán vận hành pin BESS (RQ4)?**  
> `MinMaxScaler` là tiền xử lý chủ lực giúp `SVR` đạt `RMSE` an toàn nhất (`3.883`) và `LightGBM` rất ổn định (`2.826`). Riêng `KNN` không nên dùng làm mô hình triển khai chính cho BESS vì hai giới hạn bản chất: (1) không thể ngoại suy vượt đỉnh giá lịch sử trong các đợt nắng nóng cực đoan (gây Bias âm giờ cao điểm tối), và (2) tốc độ suy luận chậm. Tuy nhiên, KNN là "nhiệt kế hình học" cực nhạy để kiểm toán chất lượng không gian đặc trưng và phát hiện ngay các lỗi lệch thang đo trong pipeline tiền xử lý.

---

## 4. Kịch Bản Thuyết Trình 3–5 Phút (Gợi Ý 5 Slide Cho Thành Viên B)

- **Slide 1 — Nghịch lý `P2: MinMaxScaler` trên 5 họ mô hình** (Chèn [fig_B1](../outputs/member_b/fig_B1_minmax_cross_model_and_bounds.png)):
  - Nêu 3 con số đinh: `spread_Tokyo` nén `9.46x`, `vol_contracted` vượt biên `[0, 1]` ở `26.2%` mẫu Test (`max = 1.630`); cùng `P2_MinMax` nhưng `SVR` đạt `RMSE = 3.883` tốt nhất hệ thống, còn `KNN` sụp đổ `MAE = 4.659 (FSS = -32.5%)`.
- **Slide 2 — Mổ xẻ không gian Euclid 26D: Vì sao `MinMax` sụp nặng hơn `Decimal`?** (Chèn [fig_B2](../outputs/member_b/fig_B2_euclidean_variance_and_distance.png)):
  - Trình bày `5.4% cont` vs `94.6% cyc+bin` (`sin_period` lấn át `lag_48` `74.6x`); chỉ ra bằng chứng "lồng lọc lịch cứng" (`Local30NN_Bin = 0.2%`) và giải thích chênh lệch `roll_mean / 10` + lỗi biên `bid_imbalance` của `DecimalScaler`.
- **Slide 3 — Hệ quả thực tế dưới nắng nóng hè 2026 & Feature Ablation** (Chèn [fig_B3](../outputs/member_b/fig_B3_neighbor_drift_and_ablation.png)):
  - `100%` láng giềng MinMax bị kéo từ 2022–2025 (`Signed_Lag48_Drift = -3.59`, `Spike Bias = -6.518`); Feature Ablation chứng minh ngay khi thêm biến lịch ở bước 2, `MinMax` sụp ngay lập tức.
- **Slide 4 — Chứng minh nhân quả bằng thí nghiệm khắc phục không rò rỉ** (Chèn [fig_B5](../outputs/member_b/fig_B5_scale_collapse_mitigation.png)):
  - `Balanced_Weight_MinMax` (`Clip[Q01,Q99]` + cân bằng `cyc/bin`) khôi phục tỷ trọng `cont` lên `69.2%`, kéo `Test MAE` từ `4.659 -> 3.382` (`RMSE = 4.508`, `DM = -6.986`, `P_Holm < 1e-9`), ngang bằng `P4_YeoJohnson`.
- **Slide 5 — Tinh chỉnh `k-sweep`, Bẫy Concept Drift & Kết luận BESS** (Chèn [fig_B6](../outputs/member_b/fig_B6_ksweep_bias_variance.png) hoặc [fig_B8](../outputs/member_b/fig_B8_bess_safety_and_diurnal_bias.png)):
  - Khẳng định `k = 30` là điểm cực tiểu Validation cho `P2_MinMax (3.030)`, cảnh báo bẫy `Val 3.030 -> Test 4.659` qua 6-Fold CV, và chốt khuyến nghị thực tiễn cho vận hành BESS.

---

## 5. Group Sync Checklist (3 Điểm Lệch Liên Nhóm Phát Hiện Trong V9)

Các mục dưới đây nằm ngoài phạm vi Thành viên B nên **chưa bị tự ý sửa** trong [JEPX_ML_Forecasting_DayAhead_24h_V9_Comprehensive.ipynb](../JEPX_ML_Forecasting_DayAhead_24h_V9_Comprehensive.ipynb) nhằm bảo toàn bảng kết quả chung của nhóm. Bạn nên trao đổi nhanh với nhóm trước khi chốt bản nộp cuối:

1. **WARN — Thành viên E (`DecimalScaler`, V9 Cell 04)**:
   - Hiện tại dòng `k = np.where(max_abs > 1.0, np.floor(np.log10(max_abs)) + 1, 0)` và `scale_factor_ = np.power(10.0, k - 1)` khiến mọi cột có `max(|x|) <= 1.0` (cụ thể là `bid_imbalance_lag48` với `max = 0.83`) nhận `k = 0 -> scale_factor = 0.1 > 0`, vô tình **nhân 10×** cột đó (`Var` tăng 100× thành `3.818`, chiếm `40.7%` phương sai Euclid).
   - Nếu nhóm nâng cấp lên V10, chỉ cần sửa 1 dòng:
     ```python
     self.scale_factor_ = np.where(k > 0, np.power(10.0, k - 1), 1.0)
     ```
2. **NOTE — Đồng bộ thứ tự Top 5 LightGBM (V9 Cell 18)**:
   - Phần markdown Top 5 ở Cell 18 vẫn ghi thứ tự cũ (`P4_YeoJohnson + M5_LGBM: 2.827` hạng 1, `P5_Decimal + M5_LGBM: 2.851` hạng 4), trong khi output thực mới nhất của Cell 17 cho thấy `P5_Decimal + M5_LGBM` đạt `2.813` (hạng 1) và `P4_YeoJohnson + M5_LGBM` đạt `2.827` (hạng 2).
3. **NOTE — Lựa chọn đại diện KNN trên biểu đồ `FSS_Blend` (V9 Cell 25 Panel B)**:
   - Cell 17 chọn `key_knn = 'P4_YeoJohnson__M2_KNN'` (`FSS_Blend = -2.9%`) làm đại diện KNN tốt nhất theo Validation, nhưng Cell 25 Panel B vẫn đang hardcode `'P2_MinMax'` cho `M2_KNN` (`FSS_Blend = -41.0%`). Nhóm nên thống nhất xem Cell 25 muốn minh họa đại diện tốt nhất (`key_knn`) hay cố ý minh họa ca sụp đổ `P2_MinMax` và chú thích rõ trên tiêu đề hình.
