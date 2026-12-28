# Đánh giá reward điều hướng trong PathNav

**Chưa có checkpoint PPO nào đến đích trong các lượt đánh giá.** D là cấu hình mặc định để thử nghiệm tiếp. Tại 100 lần cập nhật, D có ít bước va chạm nhất và khoảng cách cuối thấp nhất trong 5 cấu hình trên bộ thường dùng. Trên bộ kiểm tra riêng, số bước va chạm giảm 51,2% so với PPO gốc nhưng số vòng quay thực tế tăng từ 0,84 lên 1,88. Tại mốc 250, D bị bão hòa lệnh quay trong 70,62% số bước trên bộ bổ sung và tiếp xúc tường nhiều hơn PPO gốc trên bộ thường dùng.

[Checkpoint D ở mốc 100](ppo_reward_04/ppo_00100.pt) phù hợp để quan sát lỗi. Chưa có cơ sở kết luận mô hình hội tụ hoặc tăng ngân sách huấn luyện. Tăng mức phạt quay riêng lẻ ở E không giải quyết được hiện tượng đẩy vào tường.

Mục tiêu là thưởng chuyển động có ích và nhận diện hai kiểu thất bại đã quan sát được gồm quay liên tục và đẩy vào tường. Các thí nghiệm dùng cùng kiến trúc Recurrent PPO, seed huấn luyện 42, bốn môi trường astar, detour, noisy, mixed, mỗi lần cập nhật 128 bước. Mỗi cấu hình mới được huấn luyện từ đầu trên CPU. Chỉ dùng một seed huấn luyện, vì vậy các số liệu dưới đây là kết quả sàng lọc.

## Cách chấm điểm

Gọi Δd là khoảng cách trước bước trừ khoảng cách sau bước tới cùng mốc trên tuyến A* sạch. Khi robot vào bán kính 0,4 m thì đổi mốc cho bước kế tiếp. Mốc đã qua không được kích hoạt lại. Robot vẫn quan sát đường do chế độ được chọn cung cấp. Điều kiện đích thật là khoảng cách dưới 0,4 m và không phụ thuộc số mốc đã đi qua.

Reward mỗi bước bằng tổng các khoản sau.

- Thưởng tiến độ theo mét bằng trọng số tiến độ nhân Δd. Đi xa mốc làm giảm điểm. Phép chiếu lên đoạn gần nhất chỉ dùng để theo dõi và làm đầu vào sẵn có của Critic.
- Phạt lệnh quay và tịnh tiến theo bình phương lệnh trong hệ tọa độ robot. Chi phí lệnh vẫn có hiệu lực khi robot bị chặn.
- Trừ 0,005 mỗi bước, cộng 10 khi thành công. Giữ hệ số phạt độ lệch so với trung bình trượt của hành động là −0,01 và gia tốc XY là −0,001.
- Thay thưởng đứng gần mục tiêu và thưởng nhảy tiến độ bằng tín hiệu tiến độ liên tục. Các checkpoint cũ vẫn dùng công thức gốc khi inference hoặc resume.

| Cấu hình | Tiến độ | Va chạm mỗi bước | ω² | vx² + vy² | Cập nhật |
|---|---:|---:|---:|---:|---:|
| [A](ppo_reward_01/eval.csv) | 1 | −1 | −0,01 | 0 | 100 |
| [B](ppo_reward_02/eval.csv) | 1 | −0,3 | −0,03 | 0 | 100 |
| [C](ppo_reward_03/eval.csv) | 2 | −1 | −0,04 | 0 | 250 |
| [D](ppo_reward_04/eval.csv) | 1 | −0,15 | −0,03 | −0,125 | 250 |
| [E](ppo_reward_05/eval.csv) | 1 | −0,15 | −0,10 | −0,125 | 250 |

Thay đổi nhiều hệ số giữa A, B, C và D nên chưa thể tách ảnh hưởng riêng của từng hệ số. D và E chỉ khác hệ số phạt quay. Các tệp train.csv và eval.csv của mỗi lần chạy nằm trong cùng thư mục với checkpoint.

## Đọc kết quả

Mỗi dòng bên dưới là trung bình các episode chạy tất định. Một bước va chạm là một bước 0,2 giây có ít nhất một tiếp xúc. Số vòng là tổng độ lớn thay đổi góc mỗi bước chia cho 2π. Tỷ lệ bão hòa là phần trăm bước có |ω lệnh| > 1,49 rad/s. Tường có thể cản chuyển động dù lệnh quay vẫn lớn. Số mốc là số mốc trung gian đã qua theo thứ tự trên tuyến sạch, tối đa 13. Không dùng tổng reward khác thang điểm để xếp hạng khả năng điều hướng.

## Bộ đánh giá thường dùng

Mỗi dòng gồm 12 lượt trên 3 mê cung, seed 10001–10003. Dữ liệu cũ ở mốc 250 không ghi góc quay.

| Cấu hình | Cập nhật | Đích | Cách đích (m) | Bước va chạm | Vòng |
|---|---:|---:|---:|---:|---:|
| [Gốc](ppo_reward_01/controls.csv) | 100 | 0/12 | 11,36 | 260,00 | 0,72 |
| [A](ppo_reward_01/eval.csv) | 100 | 0/12 | 10,60 | 207,75 | 1,71 |
| [B](ppo_reward_02/eval.csv) | 100 | 0/12 | 9,96 | 280,83 | 0,28 |
| [C](ppo_reward_03/at100.csv) | 100 | 0/12 | 9,59 | 274,00 | 0,17 |
| [D](ppo_reward_04/at100.csv) | 100 | 0/12 | 8,37 | 155,25 | 1,41 |
| [E](ppo_reward_05/at100.csv) | 100 | 0/12 | 9,67 | 278,33 | 0,64 |
| [Gốc](ppo_001/eval.csv) | 250 | 0/12 | 10,84 | 64,42 | — |
| [C](ppo_reward_03/eval.csv) | 250 | 0/12 | 12,00 | 292,00 | 0,34 |
| [D](ppo_reward_04/eval.csv) | 250 | 0/12 | 9,51 | 270,42 | 0,51 |
| [E](ppo_reward_05/eval.csv) | 250 | 0/12 | 9,61 | 286,00 | 0,31 |

## Bộ đánh giá bổ sung

Mỗi dòng gồm 20 lượt trên 5 mê cung, seed 11001–11005. So sánh trực tiếp các checkpoint cùng số lần cập nhật. Đây là bộ dùng khi hiệu chỉnh, chưa phải bộ kiểm định độc lập.

| Cấu hình | Cập nhật | Đích | Cách đích (m) | Bước va chạm | Vòng | Mốc | Bão hòa |
|---|---:|---:|---:|---:|---:|---:|---:|
| [Gốc](ppo_reward_04/check100.csv) | 100 | 0/20 | 11,62 | 240,50 | 0,99 | 0,00 | 0,00% |
| [D](ppo_reward_04/check100.csv) | 100 | 0/20 | 8,44 | 156,30 | 1,12 | 1,40 | 0,00% |
| [E](ppo_reward_05/check100.csv) | 100 | 0/20 | 9,28 | 270,65 | 0,50 | 1,05 | 0,00% |
| [Gốc](ppo_reward_04/controls.csv) | 200 | 0/20 | 10,44 | 22,70 | 11,64 | 0,60 | 0,00% |
| [C](ppo_reward_03/at200.csv) | 200 | 0/20 | 9,06 | 228,95 | 0,30 | 0,80 | 0,00% |
| [D](ppo_reward_04/at200.csv) | 200 | 0/20 | 8,18 | 173,65 | 6,10 | 1,80 | 0,12% |
| [E](ppo_reward_05/at200.csv) | 200 | 0/20 | 9,17 | 262,30 | 0,68 | 0,80 | 0,00% |
| [C](ppo_reward_03/at250.csv) | 250 | 0/20 | 12,01 | 292,00 | 0,34 | 0,00 | 0,00% |
| [D](ppo_reward_04/at250.csv) | 250 | 0/20 | 10,05 | 265,15 | 0,77 | 0,40 | 70,62% |
| [E](ppo_reward_05/at250.csv) | 250 | 0/20 | 9,73 | 287,90 | 0,46 | 0,60 | 0,00% |

## Kiểm tra riêng cấu hình D tại mốc 100

Dùng 5 mê cung khác, seed 12001–12005, mỗi mê cung 4 chế độ. Lần kiểm tra này đối chiếu với PPO gốc sau cùng 12.800 bước huấn luyện.

| Cấu hình | Cập nhật | Đích | Cách đích (m) | Bước va chạm | Vòng | Mốc | Bão hòa |
|---|---:|---:|---:|---:|---:|---:|---:|
| [Gốc](ppo_reward_04/holdout100.csv) | 100 | 0/20 | 11,49 | 254,35 | 0,84 | 0,10 | 0,00% |
| [D](ppo_reward_04/holdout100.csv) | 100 | 0/20 | 8,44 | 124,15 | 1,88 | 2,00 | 0,00% |

## Đối chứng trên cùng quỹ đạo

[Chi tiết 20 lượt mỗi hành vi](ppo_reward_04/controls.csv) dùng seed 11001–11005. Mỗi bước MuJoCo được chấm đồng thời bằng công thức gốc và D. Cột chiết khấu dùng tổng rₜ × 0,99ᵗ từ t = 0 đến khi kết thúc, không cộng giá trị Critic khi timeout.

| Hành vi | Điểm gốc | Điểm D | Điểm D chiết khấu | Đích |
|---|---:|---:|---:|---:|
| Điều khiển theo mốc sạch | 10,60 | 16,68 | 6,99 | 20/20 |
| Đứng yên | 0,40 | −1,50 | −0,48 | 0/20 |
| PPO gốc mốc 3.800, quay 14,31 vòng | −0,09 | −34,26 | −10,81 | 0/20 |

Bộ điều khiển đối chứng biết vị trí thật, hướng thân và đường A* sạch. Nó tiến tới từng mốc với lệnh vận tốc bằng vector tới mốc trong hệ robot chia cho giá trị lớn hơn giữa 0,24 và độ dài vector, không quay, chuyển mốc khi cách dưới 0,09 m. Kết quả của bộ điều khiển xác nhận đường khả thi. PPO không có vị trí tuyệt đối và đường sạch riêng ở mọi chế độ khi ra quyết định.

## Kiểm tra phản ứng sau va chạm

[Phát lại từ lần tiếp xúc đầu tiên](ppo_reward_04/wall.csv) với D ở mốc 100 trên seed 12001–12005. Có 17/20 lượt chạm tường và còn đủ 12 bước để đối chiếu. Mỗi phương án chạy lại từ đầu với cùng seed, kiểm tra cùng bước tiếp xúc và vị trí, rồi thay lệnh trong 12 bước sau đó.

| Hành động trong 12 bước | Điểm D | Điểm D chiết khấu | Bước va chạm |
|---|---:|---:|---:|
| Giữ policy đã học | −1,835 | −1,738 | 11,94 |
| Dừng ngay | −0,219 | −0,215 | 1,00 |
| Đảo hướng lệnh tịnh tiến ở tốc độ 0,5 m/s trong 3 bước rồi dừng | −0,450 | −0,443 | 1,00 |
| Hướng tới mốc A* kế tiếp ở tốc độ tối đa 0,7 m/s, không quay | +0,617 | +0,574 | 1,18 |

Trong 17/17 trường hợp, đi theo mốc nhận nhiều điểm hơn cả đứng yên lẫn tiếp tục dùng policy. Tín hiệu thưởng phân biệt được phản ứng mong muốn tại những trạng thái này. Policy chưa học được phản ứng đó. Bộ điều khiển theo mốc chỉ dùng để đối chiếu, không tham gia lúc train.

## Xem lại một lượt

Chạy từ thư mục dự án. Ví dụ này dùng seed 12001 trong bộ kiểm tra riêng. Lượt đã kiểm tra đi qua 4 mốc trung gian, va chạm 20 bước và hết giờ ở khoảng cách 7,58 m.

```powershell
.\.venv-pathnav\Scripts\python.exe inference_ppo.py --checkpoint runs/ppo_reward_04/ppo_00100.pt --mode astar --seed 12001
```

Lưu ý giới hạn của thiết kế hiện tại. Nếu bỏ qua một mốc A* sạch, tín hiệu tiến độ vẫn hướng robot trở về mốc đó. Khi đường quan sát bị nhiễu hoặc có đường vòng, mốc thưởng có thể khác mốc nhìn thấy. Trước khi train dài, nên kiểm tra độ nhạy của hành động khi thay đổi đường quan sát và ảnh độ sâu tại các trạng thái bị kẹt.
