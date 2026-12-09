# G1 Depth Deploy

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
bash scripts/run_sim2sim.sh
```

스크립트가 MuJoCo를 격리된 Docker 네트워크 네임스페이스에 띄우고, 배포 컨테이너를 그 네임스페이스에 연결한다. 기본 DDS 인터페이스는 `lo`다. MuJoCo 카메라가 ROS 2 depth를 발행하고, 배포 컨테이너의 수신기가 첫 프레임을 전처리해 `depth_img_shm`에 쓴 뒤 정책이 열린다.

- X11 세션에서 뷰어를 쓰려면 `DISPLAY`와 `XAUTHORITY`를 설정하고 `bash scripts/run_sim2sim.sh --viewer`로 실행한다.
- 뷰어에서 `8`로 가상 갠트리를 내려 발을 바닥에 댄다. 정책 터미널에서 `]`로 정책을 시작한 뒤 뷰어에서 `9`로 갠트리를 해제한다. 정책 터미널의 `w`로 전진 명령을 줄 수 있고, `i`는 초기 자세로 복귀하는 PHP 기본 조작이다. [PHP sim2sim 조작](https://github.com/amazon-far/php_parkour/blob/main/wbt_training/DEPLOY.md#control-the-robot)
- Headless 모드에서는 아래처럼 시뮬레이터 안에서 갠트리 토픽을 쓸 수 있다. 길이 단위는 미터다. 첫 명령의 길이는 시뮬레이터에서 로봇을 얼마나 내릴지에 맞춘다. 정책 활성화 이후 두 번째 명령으로 해제한다.

```bash
docker compose -p g1-depth-local -f compose.yaml -f compose.sim.yaml --profile sim \
  exec simulator /ros_entrypoint.sh ros2 topic pub --once /gantry/length std_msgs/msg/Float64 '{data: 1.5}'
docker compose -p g1-depth-local -f compose.yaml -f compose.sim.yaml --profile sim \
  exec simulator /ros_entrypoint.sh ros2 topic pub --once /gantry/enabled std_msgs/msg/Bool '{data: false}'
```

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

## 소스에서 다시 빌드

인터넷이 있는 개발 PC에서 아래를 실행한다. 빌드와 테스트는 Docker 안에서 실행된다.

```bash
docker compose --profile sim build
docker run --rm --network none g1-depth-deploy:php-d435i python -m unittest discover -s tests
bash scripts/pack_offline.sh
```

사용자 모델을 시험할 때는 호환되는 ONNX 두 파일이 들어 있는 디렉터리를 배포 컨테이너의 `/opt/models`에 읽기 전용으로 마운트한다. 비교할 때 두 실행 경로에 같은 모델을 사용한다.
