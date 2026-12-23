# G1 Depth Deploy

**D435 두 대를 쓰는 G1 학습·배포는 [Dual D435 실행 안내](docs/dual-d435.md)를 참고한다.**

Unitree G1용 PHP D435i 정책을 외부 Linux PC의 Docker에서 배포한다. MuJoCo와 실기는 동일한 `g1-depth-deploy:php-d435i` 이미지와 실행 코드, ONNX 모델, ROS 2 수신기, 전처리, 공유 메모리를 사용한다.

```text
Jetson D435i 또는 MuJoCo 카메라 → ROS 2 Image → 동일한 수신기 → depth_img_shm
G1 또는 MuJoCo Unitree SDK 브리지 ↔ DDS rt/lowstate, rt/lowcmd ↔ 동일한 Holosoma 정책
```

Holosoma는 [PHP가 고정한 커밋](https://github.com/amazon-far/holosoma/tree/4a0bf04cde5930af5ed59da797568d32be972525)에서 Python 패키지로 빌드해 이미지에 설치한다. 배포 이미지에는 추론 패키지를, 시뮬레이터 이미지에는 MuJoCo 패키지를 설치한다. 기본 모델은 [PHP 공개 student 릴리스](https://github.com/amazon-far/php_parkour/releases/tag/student-assets-v1)의 `depth_backbone.onnx`와 `student.onnx`다. 빌드할 때 아카이브와 모델 각각의 SHA-256을 검증한다. Holosoma의 라이선스와 고지는 각 이미지의 `/usr/share/doc/holosoma/`에 포함된다.

## 인터넷 없이 다른 PC에서 실행

Linux x86-64 PC에 Docker Engine과 `docker compose`가 있어야 한다. **이 폴더 전체를 복사한다.** `offline/`에는 Docker 이미지와 SHA-256 파일이 있으며, Git 작업 트리에는 포함되지 않는다.

```bash
bash scripts/load_offline.sh
cp -n .env.example .env
```

두 실행 스크립트 모두 로드된 이미지를 사용한다. PC에서 실행할 때 저장소를 가져오거나, 이미지를 빌드하거나, 패키지나 ONNX를 내려받는 단계가 없다.

## MuJoCo sim2sim

```bash
bash scripts/run_sim2sim.sh --start gantry
bash scripts/run_sim2sim.sh --start training --reset-state path/to/reset.json
```

스크립트가 MuJoCo를 격리된 Docker 네트워크 네임스페이스에 띄우고, 배포 컨테이너를 그 네임스페이스에 연결한다. 기본 DDS 인터페이스는 `lo`다. MuJoCo 카메라가 ROS 2 depth를 발행하고, 배포 컨테이너의 수신기가 첫 프레임을 전처리해 `depth_img_shm`에 쓴 뒤 정책이 열린다.

- `--start gantry`는 기본값이다. 아래 뷰어 조작이나 ROS 토픽으로 갠트리를 제어한다.
- `--start training`은 가상 갠트리를 끈다. MuJoCo는 초기 상태를 유지한 채 센서값을 보내고, 정책 터미널에서 `]`를 눌러 첫 정책 명령을 보내면 `t=0`부터 물리를 진행한다. `--reset-state`로 학습에서 사용한 상태를 지정한다. 파일을 생략하면 G1 시뮬레이션 프리셋의 기본 자세를 사용한다.
- X11 세션에서 뷰어를 쓰려면 `DISPLAY`와 `XAUTHORITY`를 설정하고 `bash scripts/run_sim2sim.sh --viewer`로 실행한다.
- 뷰어에서 `8`로 가상 갠트리를 내려 발을 바닥에 댄다. 정책 터미널에서 `]`로 정책을 시작한 뒤 뷰어에서 `9`로 갠트리를 해제한다. 정책 터미널의 `w`로 전진 명령을 줄 수 있고, `i`는 초기 자세로 복귀하는 PHP 기본 조작이다. [PHP sim2sim 조작](https://github.com/amazon-far/php_parkour/blob/main/wbt_training/DEPLOY.md#control-the-robot)
- Headless 모드에서는 아래처럼 시뮬레이터 안에서 갠트리 토픽을 쓸 수 있다. 길이 단위는 미터다. 첫 명령의 길이는 시뮬레이터에서 로봇을 얼마나 내릴지에 맞춘다. 정책 활성화 이후 두 번째 명령으로 해제한다.

```bash
docker compose -p g1-depth-local -f compose.yaml -f compose.sim.yaml --profile sim \
  exec simulator /ros_entrypoint.sh ros2 topic pub --once /gantry/length std_msgs/msg/Float64 '{data: 1.5}'
docker compose -p g1-depth-local -f compose.yaml -f compose.sim.yaml --profile sim \
  exec simulator /ros_entrypoint.sh ros2 topic pub --once /gantry/enabled std_msgs/msg/Bool '{data: false}'
```

Reset JSON의 `root_state_xyzw`는 월드 위치 `xyz` (m), 자세 `xyzw`, 월드 선속도 `xyz` (m/s), 월드 각속도 `xyz` (rad/s) 순서로 저장한다. `joint_names`에 G1 관절 29개의 이름을 한 번씩 넣고, 같은 순서로 `joint_pos` (rad)와 `joint_vel` (rad/s)을 넣는다. 이 파일은 로봇의 물리 상태를 설정한다. 정책 내부의 관측 이력과 명령은 배포 정책이 초기화한다.

## 실기 G1

Jetson의 기존 RealSense ROS 2 드라이버에서 `.env`와 같은 ROS 도메인, 토픽, 해상도, 인코딩으로 depth를 발행한다. 기본값은 `/camera/camera/depth/image_rect_raw`, 도메인 `42`, `16UC1` 프레임 `424×240`이다. Jetson에 `realsense2_camera`가 설치돼 있고 ROS 환경이 활성화돼 있다면 기본 설정은 `bash scripts/run_jetson_camera.sh`로 시작할 수 있다. 드라이버나 장착 상태에 맞춰 카메라 프로파일은 별도로 설정한다. [RealSense ROS 2 설정](https://github.com/realsenseai/realsense-ros#usage)

G1을 SDK 개발 모드로 준비하고, G1의 DDS 네트워크에 연결된 외부 PC의 NIC를 넘긴다. 아래 `enp3s0`은 예시다. [Holosoma 실기 네트워크 설정](https://github.com/amazon-far/holosoma/blob/4a0bf04cde5930af5ed59da797568d32be972525/src/holosoma_inference/docs/workflows/real-robot-locomotion.md#L24-L65)

```bash
bash scripts/run_real.sh enp3s0
```

실기는 host 네트워크를 사용한다. PC에서 실행한 정책은 지정한 NIC의 Unitree DDS로 G1 상태와 명령을 교환한다. 카메라 수신기와 정책은 같은 배포 컨테이너에서 돌아간다. 로컬 sim과 실기 사이에서 바뀌는 컨테이너 설정은 네트워크 연결 방식과 DDS NIC다.

PC의 `run_real.sh` 명령과 NIC까지 고정해 시험할 때는, 실기 G1 대신 격리된 이더넷에 연결한 다른 PC에서 MuJoCo를 띄운다. 두 PC에 같은 카메라 설정의 `.env`를 두고 MuJoCo 쪽에서 아래처럼 실행한다. 이 경우 배포 PC에서는 실기와 같은 `run_real.sh`를 사용한다.

```bash
docker run --rm --pull never --network host --env-file .env \
  -e G1_DDS_INTERFACE=SIM_PC_NIC g1-depth-sim:php-d435i
```

## 입력 규격

- `G1_DEPTH_TOPIC`, `G1_DEPTH_ENCODING`, `G1_DEPTH_WIDTH`, `G1_DEPTH_HEIGHT`는 sim 발행기와 공통 수신기에 함께 적용된다. `16UC1`은 밀리미터, `32FC1`은 미터로 해석한다. 실제 카메라의 해상도나 포맷이 다르면 `.env`를 그 출력에 맞춘다.
- 수신기는 프레임을 PHP의 `106×60` 카메라 격자로 샘플링한 뒤, 원본 D435i 프리셋의 crop, `0.3–3.0 m` clip, antialiased bicubic resize와 정규화를 적용한다. SHM은 `float32 (1, 1, 58, 87)`이다. SHM 갱신률은 기본 10 Hz다. 두 환경에 같은 전처리를 적용하며, 실기 카메라의 실제 시야, 장착 자세, 센서 지연은 장비에서 확인해야 한다. [원본 D435i 프리셋](https://github.com/amazon-far/holosoma/blob/4a0bf04cde5930af5ed59da797568d32be972525/src/holosoma/holosoma/config_values/plugin.py#L166-L182)
- 수신기는 새 프레임마다 Holosoma heartbeat를 갱신한다. 정책이 활성화된 상태에서 프레임이 끊기면 stiff hold로 전환된다. 프레임 생존 시간은 수신기에서 측정하므로 sim과 실기의 ROS 헤더 시계가 달라도 같은 방식으로 동작한다.

## 롤아웃 기록과 재생

```bash
bash scripts/run_sim2sim.sh --record         # 필요하면 --viewer 추가
bash scripts/run_real.sh enp3s0 --record
bash scripts/replay.sh rollouts/RUN_ID
bash scripts/replay.sh --export rollouts/RUN_ID
```

`--record`는 콘솔에 경로를 출력하고 `rollouts/RUN_ID`에 기록한다. 저장 경로는 `G1_ROLLOUTS_DIR`로 지정할 수 있다. `Ctrl+C`로 끝내면 마지막 청크를 저장한다. Viser는 같은 타임라인에서 제어 지연과 주파수, 관절 한계, 카메라 포인트클라우드를 보여준다. `--export`는 재생용 MP4와 원본 ZIP을 만든다. ZIP을 풀면 Viser에서 다시 열 수 있다. [Viser 열기](http://127.0.0.1:8080)

3D 화면 아래 **Joint limits**에는 29개 관절이 펼쳐져 있다. 각 관절의 측정 위치와 SDK 목표각, 측정 속도를 URDF 한계선과 함께 볼 수 있다. 그래프의 세로선은 3D 재생 시점과 함께 움직인다. 그래프나 하단 슬라이더를 클릭하면 해당 기록 프레임으로 이동한다.

| 기록 | 50 Hz 제어 틱마다 남는 값 |
| --- | --- |
| 제어 | 틱 시작부터 SDK에 명령을 넘길 때까지의 시간, low-state 읽기, 관측·추론, action 후처리와 명령 송신 단계 |
| 주파수 | 제어 틱 간격, 연속된 student 실행 간격, 수신기가 공유 메모리에 쓴 depth 간격 |
| Depth | 정책에 전달된 최신 depth, ROS 콜백 수신 후 대기·전처리·SHM 저장·읽기, 정책이 읽은 시점의 프레임 경과 시간 |
| 관절 | 측정 위치·속도, SDK 목표각, motor-order 명령과 gain, 기록에 포함된 G1 URDF 위치·속도 한계 |
| 자세 | IMU quaternion·각속도, 가능한 경우 별도 DDS odometry |

`manifest.json`에는 관절 순서와 한계, 카메라 프리셋, ONNX 이름과 SHA-256, 기록 상태가 있다. `chunk_*.npz`는 제어 틱 순서의 NumPy 배열이다. Student 관측·출력 전체가 필요할 때는 `G1_TRACE_POLICY_TENSORS=1 bash scripts/run_sim2sim.sh --record`로 추가 저장한다. 실기와 `--notion`에서도 같은 환경변수를 사용할 수 있다.

### 촬영 영상의 RGB-D 오버레이

`--record`와 `--notion`은 최대 10 Hz로 카메라 프레임을 별도 프로세스에서 기록한다. `rgbd_*.npz`에는 픽셀별 원본 depth, RGB JPEG와 ROS `CameraInfo` 내참수·왜곡 계수가 담긴다. 같은 헤더 시각·광학 프레임·해상도를 가진 RGB와 depth를 한 프레임으로 묶는다. Viser와 MP4는 depth 픽셀을 3D 점으로 역투영해 같은 픽셀의 촬영 색을 입힌다. 유효한 카메라 depth를 최대 8 m까지 표시하며, RGB가 없는 기록에는 depth 색상을 쓴다.

Upper·Lower 같이 복수 카메라가 기록된 롤아웃에서는 카메라마다 내참수와 장착 자세를 적용해 포인트클라우드를 같은 좌표계에 올린다. Viser와 MP4는 카메라별 RGB 미리보기와 포인트 수를 표시한다.

Viser에서 `Depth source`를 `Policy input`으로 설정하면 선택한 제어 틱에 정책이 받은 depth 텐서를 카메라별 흑백 이미지와 3D 포인트로 볼 수 있다. 이 모드에서 `Play`는 기록된 틱을 순서대로 재생한다. `Camera RGB-D`에서는 촬영 색상을 입힌 포인트클라우드를 볼 수 있다.

- 로컬 MuJoCo는 기록을 켜면 같은 카메라에서 RGB와 depth를 함께 발행한다. 두 PC로 sim2sim을 할 때는 MuJoCo 컨테이너에 `-e G1_TRACE_RGBD=1`도 추가한다.
- 실기는 Jetson에서 `G1_TRACE_RGBD=1 bash scripts/run_jetson_camera.sh`로 시작한다. 이때 기본 `depth/image_rect_raw`는 정책에 들어가고, `aligned_depth_to_color/image_raw`와 `color/image_raw`는 포인트클라우드 기록에 들어간다. 커스텀 토픽은 `G1_RGBD_DEPTH_TOPIC`과 `G1_RGB_TOPIC`으로 지정한다. [RealSense ROS 2 설정](https://github.com/realsenseai/realsense-ros#usage)
- 카메라 위치는 정책의 장착 프리셋과 수신 시점에 가까운 기록 자세를 사용한다. 실기에서 시야 정합이 중요하면 실제 카메라 장착 보정과 odometry를 확인한다. `G1_RGBD_RECORD_HZ`로 영상 기록률을 지정하고, `G1_TRACE_RGBD=0`으로 카메라 프레임 기록을 끈다.

ROS 메시지의 헤더 시각은 따로 기록하며, Viser의 depth 지연은 배포 PC의 단조 시계로 잰 구간을 표시한다. SDK 시간은 배포 PC가 명령을 넘긴 시각이다.

제어 루프는 SDK에 모터 명령을 넘긴 뒤 미리 할당한 공유 메모리 슬롯에 값을 복사한다. 낮은 CPU 우선순위의 별도 프로세스가 기록을 압축하고 디스크에 저장한다. 버퍼가 가득 찼거나 명령을 보낼 때 제어 주기의 95%가 이미 지났으면 해당 틱의 저장을 건너뛴다. 전체 누락은 `dropped_ticks`, 시간 여유가 부족해 건너뛴 틱은 `deadline_dropped_ticks`에 남는다. MP4 렌더링과 Notion 전송은 배포 프로세스 종료 후 실행한다.

`--record`일 때 로컬 MuJoCo는 리플레이 위치를 위해 SDK odometry도 발행한다. 별도의 샘플러에서 읽은 최근 odometry와 읽은 시각(`odom_sample_ns`)을 기록한다. 실기에서 odometry가 없으면 Viser와 MP4의 루트 위치를 고정해 관절과 IMU 자세를 보여준다. 두 PC로 sim2sim을 하면 MuJoCo 컨테이너에 `-e G1_SIM_PUBLISH_ODOM=1`을 추가하고, 배포 PC에서 `G1_TRACE_SOURCE=sim bash scripts/run_real.sh enp3s0 --record`를 실행한다.

### Notion에 원본과 영상 저장

처음 연결할 때는 [Notion 토큰 발급과 페이지 연결 가이드](docs/notion.md)를 따라 설정한다. 토큰을 복사하는 위치, 대상 페이지 접근 권한, PC의 설정을 화면 캡처와 함께 안내한다.

```bash
bash scripts/run_sim2sim.sh --notion
bash scripts/run_real.sh enp3s0 --notion
bash scripts/replay.sh --notion rollouts/RUN_ID  # 이전 기록 업로드 또는 재시도
```

`--notion`은 배포 종료 후 MP4를 렌더링하고 `Experiment logs` 아래 `G1 Rollouts` 데이터베이스에 실행 한 건을 등록한다. 실행 페이지의 표에서 구간별 지연 P50/P95와 실행 주파수, 관절별 측정 위치 범위·최대 속도와 URDF 한계 초과 횟수를 확인할 수 있다. 영상에는 Viser와 같은 카메라 포인트클라우드와 재생 시점의 지표가 표시된다. 원본 ZIP에 카메라 프레임과 50 Hz 제어 기록이 함께 들어가며, 내려받아 Viser에서 탐색할 수 있다.

매니페스트의 실행 환경으로 `Real deploy` 또는 `Sim2Sim (MuJoCo)`를 지정한다. 제목 날짜는 서울 시간 09:00 경계로 정하며, 재시도할 때는 `Run ID`로 기존 행을 찾아 사용한다.

업로드는 인터넷 연결과 Notion 통합 토큰이 있는 PC에서 실행한다. 현장 PC가 오프라인이면 `--record`로 저장하고 나중에 그 폴더에서 `replay.sh --notion`을 실행한다. 큰 파일은 Notion의 multipart 업로드를 사용하며, 워크스페이스의 파일 크기 한도가 적용된다. [Notion 파일 업로드](https://developers.notion.com/guides/data-apis/working-with-files-and-media)

### Notion에서 내려받아 재생

`G1 Rollouts`에서 보고 싶은 행을 열고 개별 롤아웃 페이지 링크를 복사한다. 아래 명령은 API로 `rollout.zip`과 `replay.mp4`를 내려받고, Viser에 필요한 파일을 `rollouts/notion/RUN_ID`에 풀어준다.

```bash
read -r -p 'Notion rollout page URL: ' ROLLOUT_PAGE
bash scripts/replay.sh --download "$ROLLOUT_PAGE"
bash scripts/replay.sh rollouts/notion/RUN_ID
```

마지막 줄은 다운로드가 출력한 재생 명령을 그대로 실행해도 된다. Viser는 [localhost:8080](http://127.0.0.1:8080)에서 연다. 재생 단계는 오프라인에서도 가능하다. MP4는 일반 영상 플레이어에서 열 수 있다. [다운로드 옵션과 오류 해결](docs/notion.md#5-notion에서-내려받아-재생)

## 소스에서 다시 빌드

인터넷이 있는 개발 PC에서 아래를 실행한다. 빌드와 테스트는 Docker 안에서 실행된다.

```bash
docker compose --profile sim build
docker run --rm --network none g1-depth-deploy:php-d435i python -m unittest discover -s tests
bash scripts/pack_offline.sh
```

사용자 모델을 시험할 때는 호환되는 ONNX 두 파일이 들어 있는 디렉터리를 배포 컨테이너의 `/opt/models`에 읽기 전용으로 마운트한다. 비교할 때 두 실행 경로에 같은 모델을 사용한다.
