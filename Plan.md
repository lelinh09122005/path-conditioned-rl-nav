# Kế hoạch tái hiện Path-conditioned RL

Mỗi bước kiểm tra thư viện trong `.venv-pathnav`, chỉ cài phần còn thiếu cho bước đó, chạy kiểm thử và báo cáo. Chờ người dùng chạy thử và xác nhận trước khi chuyển bước.

| Bước | Công việc | Tiêu chí kiểm tra | Trạng thái |
| --- | --- | --- | --- |
| 1 | Dựng phòng MuJoCo 3D và camera quan sát | Mở được phòng 10 × 10 m, xoay, thu phóng và chuyển góc nhìn | Đã triển khai |
| 2 | Sinh mê cung ngẫu nhiên | Cùng seed cho cùng bản đồ, có đường nối điểm đầu và đích | Đã triển khai |
| 3 | Tạo robot hình trụ | Điều khiển vx, vy, wz và kiểm tra va chạm tường | Đã triển khai |
| 4 | Gắn camera độ sâu lên robot | Ảnh 40 × 64, tầm 10 m, kiểm tra FOV và khoảng cách chuẩn | Đã triển khai |
| 5 | Lập kế hoạch toàn cục bằng PRM và A* | Kiểm tra đường khả thi và lấy mẫu 15 điểm mốc | Đã triển khai |
| 6 | Sinh đường nhiễu và dưới tối ưu | Kiểm tra riêng độ dài, độ lệch và tính khả thi của từng loại đường | Đã triển khai |
| 7 | Tích hợp chính sách RL theo paper | Kiểm tra kích thước đầu vào, 3 đầu ra, 5 Hz và chạy batch nhỏ trước khi đánh giá SR, SPL | 7.8 đã bắt đầu huấn luyện |
| 8 | Chuyển sang Unitree B2W | Kiểm tra bộ điều khiển vận động 50 Hz và khả năng thực thi lệnh điều hướng | Chưa bắt đầu |

## Chạy bước 1 từ thư mục dự án

```powershell
.\.venv-pathnav\Scripts\python.exe .\view_scene.py --empty
```

Kéo chuột trái để xoay, chuột phải để di chuyển góc nhìn, cuộn để thu phóng. Dùng phím `[` và `]` để đổi camera, `Esc` để về camera tự do. Đóng cửa sổ để thoát.

## Chạy bước 2

Chạy lệnh đầu để sinh mê cung mới. Dùng seed in trên terminal thay cho 42 trong lệnh thứ hai để mở lại bản đồ đó.

```powershell
.\.venv-pathnav\Scripts\python.exe .\view_scene.py
.\.venv-pathnav\Scripts\python.exe .\view_scene.py --seed 42
```

Chuyển sang camera `overhead` để kiểm tra lối đi từ điểm xanh lá đến điểm đỏ cam. Phòng 10 × 10 m chia thành 5 × 5 ô. Thuật toán duyệt sâu ngẫu nhiên tạo một đường đơn duy nhất giữa mỗi cặp ô.

## Chạy bước 3 trên Windows

Robot xuất hiện mặc định trong cả hai chế độ. Thử phòng trống trước, sau đó chạy mê cung với seed 42.

```powershell
.\.venv-pathnav\Scripts\python.exe .\view_scene.py --empty
.\.venv-pathnav\Scripts\python.exe .\view_scene.py --seed 42
```

Chọn cửa sổ MuJoCo và giữ phím. Mũi tên lên/xuống để tiến/lùi theo vạch vàng, trái/phải để đi ngang. Page Up/Page Down quay trái/phải. Thả phím để dừng. Home đặt lại robot. Với seed 42, từ vị trí ban đầu đi ngang trái sẽ gặp tường, tiến thẳng sẽ đi vào hành lang.

## Chạy bước 4

```powershell
.\.venv-pathnav\Scripts\python.exe .\view_scene.py --empty --depth
.\.venv-pathnav\Scripts\python.exe .\view_scene.py --seed 42 --depth
```

Camera cao 0,50 m, lệch về trước 0,20 m so với tâm robot. Cửa sổ OpenCV phóng to ảnh 40 × 64, cập nhật khoảng 5 Hz. Vùng gần sáng hơn. Màu đen biểu thị độ sâu từ 10 m hoặc tia không gặp vật. Độ sâu tính theo trục quang học, FOV ngang 105° và dọc 78°.

Trong phòng trống, chỉ số Center ban đầu là 4,80 m. Giữ ↑ để tiến gần tường, kiểm tra số đo giảm dần đến khoảng 0,10 m. Nhấn Home để trở về vị trí ban đầu. Bỏ `--depth` để chạy như bước 3.

## Chạy bước 5

```powershell
.\.venv-pathnav\Scripts\python.exe .\view_scene.py --seed 42 --plan --depth
```

Chọn camera overhead. Đường xanh ngọc nối 15 điểm vàng, gồm cả điểm đầu và đích. Điểm đầu nằm dưới robot. Tuyến cố định trong mỗi lượt và chỉ hiển thị trên viewer. Robot vẫn do người dùng điều khiển. Bỏ `--seed 42` để thử mê cung ngẫu nhiên.

PRM kết hợp mẫu ngẫu nhiên và tâm ô, chừa bán kính robot cộng 5 cm quanh tường. A* tìm đường trên đồ thị rồi rút gọn theo đường ngắm. Khi cần quá 15 điểm, bộ lập kế hoạch thử thêm các cạnh dài và ưu tiên ít đoạn hơn. Tuyến này có thể dài hơn đường ngắn nhất.

## Chạy bước 6

```powershell
.\.venv-pathnav\Scripts\python.exe .\view_scene.py --seed 42 --plan detour
.\.venv-pathnav\Scripts\python.exe .\view_scene.py --seed 42 --plan noisy
.\.venv-pathnav\Scripts\python.exe .\view_scene.py --seed 42 --plan mixed --depth
```

Đường trắng mảnh là tuyến A* gốc. Đường tham chiếu có 15 điểm vàng. Đoạn xanh ngọc đủ khoảng trống, đoạn đỏ vi phạm khoảng đệm an toàn hoặc xuyên tường. Terminal báo chiều dài, độ lệch trung bình giữa các điểm cùng chỉ số so với A* và số đoạn vi phạm.

- `detour` dùng GBFS với trọng số hướng đích `--beta 0.4` trong khoảng 0 đến 1. Sau 10 lần thử chưa tìm được tuyến khả thi dài hơn A*, chương trình thử dịch một điểm sang nút PRM gần đó và ghi rõ `PRM-local-fallback`.
- `noisy` thêm nhiễu Gaussian độc lập lên cả hai trục của từng điểm A*, kể cả hai đầu. Vị trí xuất phát và đích thật không đổi.
- `mixed` thêm cùng mẫu nhiễu lên đường vòng. Dùng `--sigma 0.25` để đặt độ lệch chuẩn theo mét, hoặc 0 để tắt nhiễu.

Các giá trị mặc định beta và sigma do dự án chọn. Việc giữ nguyên đoạn nhiễu không khả thi là có chủ đích. Robot vẫn điều khiển thủ công.

## Kế hoạch chi tiết bước 7

Sau mỗi bước nhỏ, chạy kiểm thử, báo cáo kết quả và chờ người dùng xác nhận trước khi chuyển bước. Kích thước mạng từ bước 7.4 là cấu hình dự kiến của dự án.

| Bước | Công việc | Tiêu chí kiểm thử | Trạng thái |
| --- | --- | --- | --- |
| 7.1 | Xây dựng môi trường Gymnasium | Kiểm tra `reset()`, `step()`, giới hạn hành động, va chạm, đến đích và hết giờ | Đã triển khai |
| 7.2 | Mã hóa quan sát | Kiểm tra hệ tọa độ robot, 15 điểm mốc × 4 đặc trưng và 2.635 giá trị sau khi làm phẳng | Đã triển khai |
| 7.3 | Tích hợp hàm thưởng | Kiểm tra từng thành phần, tổng thưởng, ngưỡng đi tắt, reset và 1.000 bước ngẫu nhiên | Đã triển khai |
| 7.4 | Mã hóa ảnh độ sâu bằng CNN | Kiểm tra đầu vào (B, 1, 40, 64), đầu ra (B, 128) và gradient trên batch nhỏ | Đã triển khai |
| 7.5 | Mã hóa đường đi bằng Self-Attention và Cross-Attention | Kiểm tra đầu vào (B, 15, 4), đầu ra (B, 32), trọng số chú ý và trường hợp thiếu đường đi | Đã triển khai |
| 7.6 | Tích hợp GRU và hợp nhất đặc trưng | Kiểm tra 143 đầu vào GRU, trạng thái ẩn 256 chiều, reset theo lượt và 288 đặc trưng sau khi ghép đường đi | Đã triển khai |
| 7.7 | Xây dựng Actor-Critic bất đối xứng | Kiểm tra 3 lệnh vận tốc, log xác suất, giá trị trạng thái và bảo đảm chỉ Critic nhận thông tin đặc quyền | Đã triển khai |
| 7.8 | Tích hợp Recurrent PPO | Chạy thử cập nhật trên batch nhỏ, kiểm tra thứ tự chuỗi, gradient, bộ nhớ và lưu/khôi phục checkpoint | Đã cập nhật và khôi phục thử trọng số cùng trạng thái Adam |
| 7.9 | Đánh giá và ghi log | Kiểm tra SR, SPL, tỷ lệ va chạm, quỹ đạo và TensorBoard trên cùng bộ seed | Chưa bắt đầu |
| 7.10 | Đối chiếu paper và đánh giá từng thành phần | Đối chiếu CNN, SRU, kỹ thuật chính quy hóa, kích thước bản đồ và mức nhiễu. So sánh các biến thể M0–M5, ghi rõ sai khác còn lại | Chưa bắt đầu |

### Các bước nhỏ của 7.3

| Bước | Nội dung đã triển khai |
| --- | --- |
| 7.3.1 | Thưởng nhiệm vụ và thưởng khi đến đích |
| 7.3.2 | Phạt thay đổi hành động và gia tốc thân robot |
| 7.3.3 | Phạt va chạm một lần mỗi bước RL |
| 7.3.4 | Thưởng tiến gần mốc A* kế tiếp, theo dõi phép chiếu trên đường tham chiếu |
| 7.3.5 | Tích hợp vào Gymnasium và trả chi tiết từng khoản trong `info` |
| 7.3.6 | Kiểm thử từng thành phần và thống kê 1.000 bước ngẫu nhiên trên bốn chế độ đường đi |

## Bước 7.1 — Môi trường Gymnasium

Chạy kiểm thử không mở cửa sổ trong thư mục dự án.

```powershell
.\.venv-pathnav\Scripts\python.exe .\test_pathnav_env.py
```

`PathNavEnv(mode="astar", max_steps=300)` hỗ trợ astar, detour, noisy và mixed. Mỗi bước dài 0,2 giây. Đầu vào hành động là vận tốc thân robot theo m/s và rad/s với giới hạn ±[1, 1, 1.5]. Gymnasium có thể cảnh báo về vận tốc chưa chuẩn hóa và giới hạn quan sát vô hạn.

Lượt kết thúc khi khoảng cách đến đích dưới 0,4 m hoặc hết thời gian (truncated). Sau khi kết thúc cần reset.

## Bước 7.2 — Mã hóa quan sát

`reset()` và `step()` trả về bốn nhóm float32. Dùng `gymnasium.spaces.flatten(env.observation_space, obs)` để ghép theo thứ tự sau.

| Nhóm | Shape | Vị trí trong vector | Biểu diễn |
| --- | --- | --- | --- |
| depth | (1, 40, 64) | [0:2560] | Độ sâu chia 10 m, thuộc [0, 1] |
| goal | (3,) | [2560:2563] | Đích thật tương đối theo mét |
| proprio | (12,) | [2563:2575] | Vận tốc thân, vận tốc góc, trọng lực chiếu và hành động trước |
| path | (15, 4) | [2575:2635] | Hướng đơn vị và log(1 + khoảng cách) chia giá trị lớn nhất của tuyến |

Tổng là 2.635 giá trị theo các thành phần mô tả trong paper, chênh 1 so với con số 2.636 ở mục V-A. Waypoint trùng robot cho vector 0. Cửa sổ độ sâu vẫn hiển thị mét.

```powershell
.\.venv-pathnav\Scripts\python.exe .\test_pathnav_env.py
.\.venv-pathnav\Scripts\python.exe .\random_steps.py --mode mixed --seed 42 --depth
```

## Bước 7.3 — Hàm thưởng

[Báo cáo thử nghiệm 5 cấu hình](runs/reward_summary.md) ghi kết quả các checkpoint. Cấu hình D là mặc định thử nghiệm. Chưa có checkpoint PPO nào đến đích trong các lượt đánh giá này.

Khi huấn luyện mới, `RewardFunction` dùng các mốc A* khả thi trong `env.base` để tính thưởng. Actor vẫn quan sát đường `env.path` của chế độ đã chọn. Mỗi bước tính mức giảm khoảng cách theo mét tới **cùng một mốc** trước và sau chuyển động. Khi robot tới trong bán kính 0,4 m, mốc tiếp theo mới có hiệu lực từ bước sau. Đi lùi bị trừ điểm. Đổi mốc không tự tạo thưởng. Nếu bỏ qua mốc, tín hiệu này vẫn hướng về mốc đã bỏ qua. Đến đích thật ở khoảng cách dưới 0,4 m luôn kết thúc lượt và cộng 10 điểm.

Các hệ số nằm trong `RewardConfig` ở `reward.py`. Thành phần `progress` bằng `progress_weight` nhân mức giảm khoảng cách. Thành phần `angular` bằng `angular_weight` nhân bình phương lệnh quay tính bằng rad/s. Mỗi bước trừ `step_cost`. Vẫn phạt độ lệch hành động so với EMA, gia tốc tuyến tính và từng bước va chạm. Kiểm tra từng khoản đã nhân trọng số trong `info["reward_components"]`.

Thành phần `effort` phạt bình phương lệnh vận tốc XY ngay cả khi tường chặn chuyển động. `info["waypoint"]` là chỉ số mốc đang nhắm tới trên đường sạch. `intermediate_waypoints` đếm số mốc trung gian đã qua. `path_progress`, `delta_progress` và `shortcut_detected` vẫn đo theo phép chiếu gần nhất lên đường quan sát. Các chỉ số này có thể nhảy qua tường và không trực tiếp cộng điểm trong reward mới. `abs_turns` trong eval.csv là tổng độ lớn thay đổi góc thực tế chia cho 2π. `yaw_saturation` là tỷ lệ bước có độ lớn lệnh quay trên 1,49 rad/s.

Checkpoint mới lưu `reward_config`. Inference và `--resume` dùng lại cấu hình đã lưu. Checkpoint cũ thiếu trường này dùng `legacy=True` để tái hiện thưởng theo khoảng cách tuyệt đối và thưởng đi tắt cũ. Khởi chạy trong thư mục mới, bỏ `--resume` để thử reward mới từ đầu. Khi so sánh các cấu hình, dùng tỷ lệ đến đích, khoảng cách cuối, va chạm và số vòng quay. Tổng điểm giữa các thang thưởng khác nhau không đo trực tiếp mức cải thiện của policy.

```powershell
.\.venv-pathnav\Scripts\python.exe -m unittest -v test_reward test_pathnav_env
.\.venv-pathnav\Scripts\python.exe .\random_steps.py --mode mixed --seed 42 --depth --rewards
```

## Bước 7.4 — Mã hóa ảnh độ sâu bằng CNN

`DepthEncoder` trong `depth_encoder.py` nhận tensor float32 (B, 1, 40, 64) đã chuẩn hóa và trả về (B, 128). Với một quan sát, dùng `torch.from_numpy(obs["depth"]).unsqueeze(0)`.

Ba lớp Conv2d có 16, 32 và 64 kênh, kernel lần lượt 5, 3 và 3, stride 2. Flatten và Linear chuyển 2.560 giá trị thành 128 đặc trưng. Sau mỗi lớp Conv2d và Linear dùng ELU. CNN khởi tạo ngẫu nhiên để huấn luyện từ đầu cùng PPO ở bước 7.8.

Kiểm thử với batch 1, 8, 32 và ảnh từ MuJoCo. Một bước SGD trên dữ liệu giả kiểm tra gradient và cập nhật trọng số, không lưu checkpoint.

```powershell
.\.venv-pathnav\Scripts\python.exe -m unittest -v test_depth_encoder
```

## Bước 7.5 — Mã hóa đường đi bằng Attention

`PathEncoder` trong `path_encoder.py` nhận tensor float32 (B, 15, 4) và trả về (B, 32). Với một quan sát, dùng `torch.from_numpy(obs["path"]).unsqueeze(0)`. Mạng học vị trí theo thứ tự waypoint, dùng Self-Attention 4 head, MLP 32 → 64 → 32 và Cross-Attention 4 head với một vector truy vấn học được.

Mặc định cả 15 điểm đều hợp lệ, kể cả điểm trùng robot. Khi thiếu điểm, truyền `padding_mask` kiểu bool (B, 15) cùng thiết bị, với True ở các điểm thiếu. Khi thiếu cả tuyến, vẫn truyền đủ 15 vị trí và đặt cả hàng mask thành True để nhận vector 0.

`encoder(path, padding_mask=mask, return_attention=True)` trả về đặc trưng và hai tensor trọng số lần lượt có kích thước (B, 4, 15, 15) và (B, 4, 1, 15). Trọng số ứng với điểm thiếu bằng 0.

```powershell
.\.venv-pathnav\Scripts\python.exe -m unittest -v test_path_encoder
```

## Bước 7.6 — GRU và hợp nhất đặc trưng

`RecurrentEncoder` trong `recurrent_encoder.py` xử lý từng bước thời gian. GRUCell nhận 128 đặc trưng ảnh, 3 giá trị đích và 12 giá trị trạng thái robot. Mạng ghép trạng thái ẩn (B, 256) với 32 đặc trưng đường đi để trả về (B, 288).

`features, hidden = encoder(obs, hidden, episode_start, padding_mask)` nhận từ điển quan sát dạng tensor có chiều batch. Bắt đầu với `hidden=None`, sau đó truyền lại trạng thái ẩn vừa nhận. Đặt `episode_start` kiểu bool (B,) bằng True cho từng môi trường vừa reset trước khi xử lý quan sát đầu lượt. `padding_mask` tùy chọn như bước 7.5.

```powershell
.\.venv-pathnav\Scripts\python.exe -m unittest -v test_recurrent_encoder
```

## Bước 7.7 — Actor-Critic bất đối xứng

`ActorCritic` trong `actor_critic.py` dùng chung RecurrentEncoder. Dự án chọn Actor 288 → 128 → 3 và Critic 293 → 128 → 1 với ELU. Actor dự đoán trung bình Gaussian, dùng 3 log độ lệch chuẩn học được, sau đó áp dụng tanh và nhân với giới hạn vận tốc [1, 1, 1.5].

Lấy `env.privileged_obs()` cùng thời điểm với quan sát hiện tại, trước khi gọi `step()`. Năm giá trị dành riêng cho Critic gồm tiến độ đường tham chiếu, tỷ lệ thời gian còn lại và ba thành phần lệnh đã làm mượt của hàm thưởng. Đây là lựa chọn của dự án. Khi chỉ chạy Actor, bỏ qua `privileged` và đặt `deterministic=True` để dùng trung bình trước tanh.

`out = model(obs, hidden, episode_start, privileged=privileged)` nhận tensor theo batch như bước 7.6 và thông tin đặc quyền (B, 5). Dùng `out.action` (B, 3) cho môi trường và `out.hidden` (B, 256) cho bước sau. Khi thu thập dữ liệu với `torch.no_grad()`, lưu cả `out.raw_action` trước tanh, `out.log_prob` và `out.value` (hai đại lượng sau có dạng (B,)). Khi cập nhật PPO, truyền lại `raw_action` với đúng ngữ cảnh hồi quy để tính log mật độ đã hiệu chỉnh cho tanh và giới hạn vận tốc, tránh phải đảo tanh tại biên.

```powershell
.\.venv-pathnav\Scripts\python.exe -m unittest -v test_actor_critic
```

## Bước 7.8 — Recurrent PPO

`recurrent_ppo.py` cung cấp `PPOConfig`, `RolloutCollector` và `RecurrentPPO`. Giữ cùng collector qua các rollout để duy trì lịch sử GRU. `data, initial_hidden = collector.collect(trainer.model, trainer.config)` lưu tensor theo thứ tự thời gian và môi trường. GAE dùng giá trị tại quan sát cuối khi hết giờ, bằng 0 khi đến đích và ngắt chuỗi ở cả hai trường hợp.

`trainer.loss(data, initial_hidden, indices)` phát lại các chuỗi theo đúng thứ tự với hành động trước tanh. Chỉ `trainer.update(data, initial_hidden)` thực hiện cập nhật Adam. Phải thu thập rollout mới sau mỗi lần cập nhật. `trainer.save(path)` tạo tệp mới, lưu mạng, Adam, cấu hình và số lần cập nhật. `RecurrentPPO.load(path, model)` khôi phục bộ huấn luyện. Khi nạp lại, tạo collector mới vì checkpoint không chứa trạng thái MuJoCo, GRU theo lượt hay bộ sinh số ngẫu nhiên.

Đề xuất chưa duyệt cho CPU gồm 4 môi trường, mỗi chế độ astar, detour, noisy, mixed một môi trường, seed ban đầu 42–45. Mỗi lượt tối đa 300 bước. Mỗi rollout gồm 32 bước × 4 môi trường, minibatch gồm 2 chuỗi × 32 bước, 4 epoch. Dùng Adam 0.0003, gamma 0.99, lambda GAE 0.95, clip 0.2, hệ số MSE của Critic 0.5, giới hạn chuẩn gradient 0.5, chưa thêm thưởng entropy. Đề xuất học đồng thời toàn mạng từ đầu. Sau khi duyệt, kiểm tra một lần cập nhật nhỏ trước khi quyết định ngân sách huấn luyện.

Kiểm thử dưới đây chỉ tính loss và gradient, kiểm tra trọng số giữ nguyên và lưu/đọc checkpoint tạm trước khi Adam có trạng thái.

```powershell
.\.venv-pathnav\Scripts\python.exe -m unittest -v test_recurrent_ppo
```

### Lần huấn luyện ppo_001

Đã khởi chạy `train_ppo.py runs\ppo_001 --iterations 10000` trên CPU với cấu hình 4 môi trường nêu trên. Tổng mục tiêu 1.280.000 bước. Mỗi môi trường giữ nguyên chế độ đường đi, vị trí đầu và đích. Mê cung thay đổi khi reset. Nếu bộ lập kế hoạch không tìm được đường phù hợp, chương trình báo seed bị bỏ qua và thử lại tối đa 9 lần.

Trong `runs/ppo_001`, `train.csv` ghi mỗi iteration và `eval.csv` ghi đánh giá tất định mỗi 250 iteration trên 3 seed 10001–10003 cho từng chế độ. Lưu checkpoint sau lần cập nhật đầu, mỗi 100 iteration và khi kết thúc. Để dừng có lưu checkpoint, tạo tệp `STOP` trong thư mục lần chạy. Để tiếp tục, dùng `--resume` với đường dẫn checkpoint và chọn thư mục đầu ra mới. Số iteration đích tính cả phần đã chạy.
