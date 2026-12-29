# Tổng hợp đánh giá đường đi của Agent so với Đường tham chiếu đầu vào và Đường A*

- **Checkpoint đánh giá**: `runs/ppo_v2/ppo_best.pt` (`iteration = 2000`)
- **Tập kiểm thử**: 25 seed độc lập chưa từng gặp (`20001..20025`) × 4 chế độ = **100 lượt**, kèm 25 lượt đối chứng `--zero-path` trên chế độ `astar`.
- **Dữ liệu gốc**: [path_comparison.csv](path_comparison.csv) và [path_comparison_nopath.csv](path_comparison_nopath.csv).

## Định nghĩa các chỉ số so sánh

- **`A*` (`opt_len`)**: Độ dài đường ngắn nhất sạch do A* lập kế hoạch (`env.base`, giữ khoảng đệm `0,35 m` quanh tường).
- **`Ref` (`ref_len`)**: Độ dài đường tham chiếu đầu vào mà Agent thực sự quan sát (`env.path`, có thể bị đi vòng hoặc nhiễu).
- **`Travel`**: Tổng quãng đường thực tế Agent đã di chuyển.
- **`SPL`**: $\text{Success} \cdot \frac{\text{opt\_len}}{\max(\text{travel}, \text{opt\_len})}$ (theo bài báo gốc).
- **`travel / Ref`** và **`travel / A*`**: Tỷ số quãng đường thực đi trên lượt về đích (`< 1,0` nghĩa là Agent đi ngắn hơn đường so sánh).
- **`Shortcut Gain`**: $\frac{\text{ref\_len} - \text{travel}}{\text{ref\_len}}$ — tỷ lệ quãng đường tiết kiệm được so với bám theo đường đầu vào.
- **`dev_Ref` / `dev_A*`**: Khoảng cách vuông góc trung bình (và lớn nhất) từ quỹ đạo thực đi của Agent tới `env.path` và `env.base`.

---

## 1. Bảng tổng hợp theo từng chế độ (25 seed/chế độ)

| Thiết lập / Chế độ | SR | SPL | `Travel` TB (tất cả) | `Travel` (lượt thắng) | `Ref` đầu vào (thắng) | `A*` tối ưu (thắng) | `travel / Ref` | `travel / A*` | `Shortcut Gain` | `dev_Ref` (TB / max) | `dev_A*` (TB / max) | Va chạm TB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`astar`** (`env.path = A*`) | **100,0%** (25/25) | **0.993** | 20,91 m | 20,91 m | 21,39 m | 21,39 m | **0.972** | **0.972** | **+2,8%** | 0,22 m / 0,61 m | 0,22 m / 0,61 m | 0,80 |
| **`detour`** (đường vòng GBFS) | **100,0%** (25/25) | **0.984** | 21,27 m | 21,27 m | 23,71 m | 21,39 m | **0.893** | **0.987** | **+10,7%** | 0,25 m / 0,68 m | 0,24 m / 0,68 m | 0,80 |
| **`noisy`** (nhiễu Gaussian) | **96,0%** (24/25) | **0.925** | 25,09 m | 22,96 m | 22,14 m | 21,31 m | 1.093 | 1.130 | −9,3% | 0,33 m / 0,96 m | 0,30 m / 0,88 m | 0,56 |
| **`mixed`** (vòng + nhiễu) | **96,0%** (24/25) | **0.944** | 23,89 m | 21,66 m | 24,59 m | 21,70 m | **0.875** | **0.991** | **+12,5%** | 0,29 m / 0,77 m | 0,24 m / 0,69 m | 0,64 |
| **Tổng 4 chế độ (100 lượt)** | **98,0%** (98/100) | **0.962** | **22,79 m** | — | — | — | **0.958** | **1.019** | **+4,2%** | **0,27 m** / — | **0,25 m** / — | **0,70** |
| Đối chứng **`astar` (`--zero-path`)** | 76,0% (19/25) | 0.544 | 42,52 m | — | 21,39 m | 21,39 m | 1.646 | 1.646 | −64,6% | 0,81 m / 2,49 m | 0,81 m / 2,49 m | 8,60 |

---

## 2. Nhận xét định lượng từ dữ liệu

1. **Khi đường đầu vào là tối ưu (`astar`)**:
   - Agent đạt **100% SR**, bám rất sát tuyến A* với độ lệch trung bình chỉ **`0,22 m`** (`max = 0,61 m` — nhỏ hơn nửa bề rộng hành lang `2 m`).
   - Quãng đường thực đi trung bình **`20,91 m`** so với **`21,39 m`** của A* (`travel / A* = 0.972`), ngắn hơn ~2,8% nhờ cắt góc cua trơn tru thay vì bám cứng khoảng đệm `0,35 m` của PRM.
2. **Khi đường đầu vào dưới tối ưu (`detour` và `mixed`) — Khả năng đi tắt**:
   - Ở chế độ `detour`, đường đầu vào dài hơn A* trung bình `2,32 m` (`23,71 m` so với `21,39 m`), nhưng Agent vẫn đạt **100% SR** với quãng đường thực đi **`21,27 m`** (`travel / A* = 0.987`), **tiết kiệm trung bình 10,7%** so với đường tham chiếu đầu vào.
   - Ở chế độ `mixed` (vừa vòng vừa nhiễu, `Ref = 24,59 m`), trên 24 lượt về đích Agent chỉ đi **`21,66 m`** (`travel / A* = 0.991`), **tiết kiệm trung bình 12,5%** so với đường đầu vào.
3. **Khi đường đầu vào bị nhiễu nặng (`noisy`)**:
   - Agent đạt **96% SR** (`24/25`), độ lệch so với đường A* tăng nhẹ lên `0,30 m` và `travel / A* = 1.130` (do một vài lượt bị nhiễu kéo lượn nhẹ trước khi chỉnh hướng lại).
4. **Giá trị thực tế của thông tin đường tham chiếu (`astar` vs `--zero-path`)**:
   - Bỏ đường đầu vào làm `SR` giảm từ **100% → 76%**, `SPL` tụt từ **0.993 → 0.544**, quãng đường thực đi tăng hơn gấp đôi (**20,91 m → 42,52 m**), độ lệch khỏi A* tăng từ **0,22 m → 0,81 m** và va chạm tăng từ **0,80 → 8,60** bước/lượt.

---

## 3. Các trường hợp tiêu biểu & trường hợp thất bại

### Các lượt đi tắt tốt nhất (`detour` / `mixed`)

| Chế độ | Seed | `Ref` đầu vào | `A*` tối ưu | `Travel` Agent | Tiết kiệm so với `Ref` | `dev_Ref` TB | `dev_A*` TB |
|---|---:|---:|---:|---:|---:|---:|---:|
| `mixed` | 20010 | 23,55 m | 19,27 m | **17,05 m** | **+27,6%** | 0,29 m | 0,20 m |
| `mixed` | 20025 | 23,51 m | 18,30 m | **17,16 m** | **+27,0%** | 0,23 m | 0,15 m |
| `detour` | 20025 | 22,65 m | 18,30 m | **17,26 m** | **+23,8%** | 0,22 m | 0,16 m |
| `mixed` | 20020 | 19,78 m | 16,52 m | **15,69 m** | **+20,7%** | 0,31 m | 0,16 m |
| `detour` | 20010 | 21,69 m | 19,27 m | **17,23 m** | **+20,6%** | 0,26 m | 0,18 m |

### 2 lượt thất bại trong 100 lượt (cùng hết giờ ở `300` bước)

- **`noisy` seed `20005`**: `steps = 300`, `dist` cuối `5,87 m`, `travel = 76,25 m` (so với `Ref = 24,06 m`, `A* = 23,26 m`) — Agent đi lặp vòng trong hành lang cho tới khi timeout.
- **`mixed` seed `20006`**: `steps = 300`, `dist` cuối `7,29 m`, `travel = 77,36 m` (so với `Ref = 14,06 m`, `A* = 13,96 m`), `dev_Ref = 0,96 m`, `dev_A* = 0,97 m` — bị kẹt dao động ở nhánh sai cho tới hết giờ.
