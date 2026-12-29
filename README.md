# PathNav — Path-Conditioned Recurrent RL Navigation

Tái hiện và phát triển chính sách điều hướng cục bộ dựa trên Học tăng cường có điều kiện theo đường đi (*Path-Conditioned RL*), sử dụng MuJoCo 3D + Recurrent PPO.

## Cấu trúc dự án

```text
├── pathnav/
│   ├── assets/scene.xml          # Mô hình robot và phòng MuJoCo
│   ├── env/                      # Môi trường mô phỏng, lập kế hoạch và hàm thưởng
│   │   ├── scene.py              # Sinh mê cung, camera độ sâu, điều khiển & vẽ quỹ đạo
│   │   ├── planner.py            # PRM + A*, đường vòng GBFS, nhiễu waypoint
│   │   ├── reward.py             # RewardConfig & RewardFunction (arc_length / waypoint / legacy)
│   │   └── pathnav_env.py        # PathNavEnv & TrainingEnv (Gymnasium)
│   ├── models/                   # Kiến trúc mạng nơ-ron
│   │   ├── depth_encoder.py      # CNN mã hóa ảnh độ sâu (40x64 -> 128)
│   │   ├── path_encoder.py       # Self-Attention + Cross-Attention cho 15 waypoint (-> 32)
│   │   ├── recurrent_encoder.py  # GRUCell (256) + hợp nhất đặc trưng (-> 288)
│   │   └── actor_critic.py       # Asymmetric Actor-Critic (Tanh Gaussian + Critic đặc quyền)
│   ├── rl/                       # Thuật toán PPO & thu thập dữ liệu song song
│   │   ├── ppo.py                # RecurrentPPO, PPOConfig, RunningReturnNormalizer, GAE
│   │   ├── vec_env.py            # SubprocVecEnv (song song đa tiến trình cho train & eval)
│   │   └── rollout.py            # Bộ chạy đánh giá & hiển thị quỹ đạo dùng chung
│   └── cli/                      # Giao diện dòng lệnh hợp nhất
│       ├── train.py              # Huấn luyện đa môi trường & đánh giá định kỳ 20 seed
│       ├── eval.py               # Đánh giá checkpoint (headless hoặc MuJoCo + OpenCV depth)
│       ├── view.py               # Điều khiển tay & xem bản đồ/đường đi trong MuJoCo
│       ├── random_steps.py       # Kiểm tra môi trường bằng hành động ngẫu nhiên
│       └── analyze.py            # Tóm tắt nhanh log train.csv và eval.csv
├── tests/                        # Toàn bộ unit test
├── paper/                        # Bài báo gốc và bản dịch tiếng Việt
├── runs/                         # Kết quả huấn luyện (checkpoint và CSV log)
├── Plan.md                       # Kế hoạch nghiên cứu chi tiết theo từng bước
└── pyproject.toml
```

## Cài đặt gói cục bộ (editable)

```powershell
.\.venv-pathnav\Scripts\python.exe -m pip install -e . --no-build-isolation --no-deps
```

## Các lệnh sử dụng nhanh

Sau khi cài editable, có thể gọi qua `.\.venv-pathnav\Scripts\python.exe -m pathnav <lệnh>` (hoặc trực tiếp `.\.venv-pathnav\Scripts\pathnav.exe <lệnh>`):

### 1. Chạy unit test
```powershell
.\.venv-pathnav\Scripts\python.exe -m unittest discover -s tests -v
```

### 2. Huấn luyện mô hình
```powershell
.\.venv-pathnav\Scripts\python.exe -m pathnav train runs\ppo_v3 --iterations 2000 --num-envs 8 --eval-interval 250
```
Tạo tệp trống `STOP` trong thư mục run để dừng an toàn có lưu checkpoint. Dùng `--resume runs\ppo_v2\ppo_02000.pt` để huấn luyện tiếp vào thư mục mới.

### 3. Đánh giá & quan sát trực quan checkpoint
```powershell
# Chạy hiển thị MuJoCo + ảnh độ sâu trên cả 4 chế độ
.\.venv-pathnav\Scripts\python.exe -m pathnav eval --checkpoint runs\ppo_v2\ppo_best.pt --modes astar detour noisy mixed --seeds 20001 20002 --depth

# Đánh giá headless trên 25 seed mới (100 lượt) và xuất CSV so sánh đường đi (vs Ref & A*)
.\.venv-pathnav\Scripts\python.exe -m pathnav eval --checkpoint runs\ppo_v2\ppo_best.pt --headless --modes astar detour noisy mixed --seed-range 20001 20025 --log-every 0 --csv-out runs\ppo_v2\path_comparison.csv

# Kiểm tra khi thiếu đầu vào đường đi (ablation)
.\.venv-pathnav\Scripts\python.exe -m pathnav eval --checkpoint runs\ppo_v2\ppo_best.pt --headless --zero-path --seed-range 20001 20010 --log-every 0
```

Xem báo cáo tổng hợp chi tiết đánh giá quỹ đạo của Agent so với đường đầu vào và đường A* tại [runs/ppo_v2/path_comparison.md](runs/ppo_v2/path_comparison.md).

### 4. Tổng hợp log huấn luyện
```powershell
.\.venv-pathnav\Scripts\python.exe -m pathnav analyze runs\ppo_v2
```

### 5. Xem mê cung / điều khiển tay / thử bước ngẫu nhiên
```powershell
.\.venv-pathnav\Scripts\python.exe -m pathnav view --seed 42 --plan mixed --depth
.\.venv-pathnav\Scripts\python.exe -m pathnav random --mode mixed --seed 42 --depth --rewards
```
