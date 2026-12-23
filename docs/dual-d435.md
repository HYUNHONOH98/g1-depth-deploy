# G1 Dual D435 학습과 배포

D435 두 대를 G1 Jetson에 USB로 연결한다. Jetson은 정렬된 depth와 CameraInfo를 ROS 2로 전송한다. 외부 x86 Linux PC의 Docker가 이를 받아 Student를 50 Hz로 실행한다. G1 상태와 관절 명령은 외부 PC의 로봇 연결 인터페이스에서 Unitree DDS로 처리한다.

## 공용 카메라와 모델 설정

브래킷 CAD 기준 상단은 세로 +38°, 하단은 가로 −30°다. 두 카메라의 왼쪽 IR 원점과 optical frame 자세는 `deploy/dual_d435.json`에 둔다. 조립 후 별도로 측정한 값이 있다면 새 학습과 배포에 같은 JSON을 사용한다.

- ROS depth와 CameraInfo는 각각 `/g1/upper/depth/`와 `/g1/lower/depth/`로 구분한다. 카메라별 CameraInfo의 투영 행렬을 사용해 본래 학습의 80×60 가상 카메라 격자로 remap한다. 센서 시야 밖과 무효 depth 값은 최대 거리로 채운다. 시작 로그에서 카메라별 가상 시야 커버리지를 볼 수 있다.
- 양쪽 depth를 0.1–2.5 m로 제한하고 58×87로 리사이즈한다. 상단 원본만 반시계 90° 돌린 뒤 두 영상을 각각 87×87로 패딩한다.
- 현재, 0.2, 0.4, 0.6, 0.8초 전 순서로 상단·하단 쌍을 입력한다. 배포에서는 Jetson의 영상 타임스탬프 차이가 16 ms 이내인 프레임을 짝짓고, 각 시점의 가장 최근 쌍을 고른다. 시작 직후에는 가장 오래된 가용 쌍을 사용한다. 학습의 RSI는 이전 reference pose에서 FK로 영상 버퍼를 채운다.
- 공유 CNN이 시점별 2장을 32차원으로 인코딩한다. 다섯 특징을 연결한 160차원과 기존 108차원 입력을 Student에 넣는다. 조작 명령은 정지와 전진 두 값이다.
- ONNX 묶음을 만들 때 학습한 카메라 설정과 PD, 관절 순서, 기본 관절 각도, action scale, 50 Hz 주기를 검증한다. 카메라 설정 파일을 바꾸면 그 설정으로 학습한 체크포인트가 필요하다.

## B200에서 학습 준비

기존 `student_depth_rsi_fk_upright87_5frames_goal_8192_20261215` 실행 폴더 안의 코드를 기준으로 새 실행 폴더를 그 옆에 생성한다. 기존 Teacher 74k, RSI FK, terrain, 보상 및 PPO+DAgger를 재사용한다. 새 브래킷 설정으로 4,096 env에서 처음부터 학습한다.

```bash
python3 training/prepare_dual_run.py "$BASELINE_RECIPE" "$NEW_RECIPE"
cd "$NEW_RECIPE"
./run.sh train NEW_WANDB_RUN_ID 10000
```

기존 레시피와 동일한 위치에 `payload`, Teacher reset bank, B200 런타임이 필요하다. 배포에 사용할 저장본은 Student 실행 디렉터리 아래 `rank0`에 생성된다.

## Jetson에서 두 카메라 시작

Jetson의 ROS 2 및 `realsense2_camera` 환경을 활성화하고, 장착 위치별 실제 시리얼을 순서대로 전달한다. 기본 ROS 도메인은 42이고 기본 depth 요청은 640×480 @ 60 FPS다. 드라이버에 맞춰 `G1_DUAL_DEPTH_PROFILE`을 지정할 수 있다. USB와 Ethernet에서는 양쪽 토픽의 실제 도착률과 시야를 확인한다. [RealSense ROS 2 설정](https://github.com/realsenseai/realsense-ros#camera-name-and-camera-namespace)

```bash
ROS_DOMAIN_ID=42 bash scripts/run_jetson_dual_camera.sh "$UPPER_SERIAL" "$LOWER_SERIAL"
```

## 외부 PC에서 확인하고 배포

기존 Docker 이미지 `g1-depth-deploy:php-d435i`가 설치된 PC에서 빌드한다. 오프라인 PC에서는 기존 저장 이미지로 먼저 설치한 다음 같은 명령을 실행할 수 있다.

```bash
docker compose -f compose.dual.yaml build dual
docker compose -f compose.dual.yaml run --rm dual
```

두 번째 명령은 카메라 영상과 짝의 도착률을 확인한 뒤 종료한다. 관절 명령은 전송하지 않는다. 학습된 체크포인트를 복사한 뒤 아래처럼 ONNX 두 개와 검증용 manifest가 든 폴더를 만든다. `$CHECKPOINT_DIR`는 모델 파일을 복사한 폴더이며 `$MODEL_NAME`은 파일 이름으로 지정한다.

```bash
docker run --rm --network none --user "$(id -u):$(id -g)" \
  --entrypoint /ros_entrypoint.sh -v "$CHECKPOINT_DIR:/models" g1-depth-deploy:dual-d435 \
  python -m deploy.export_dual "/models/$MODEL_NAME" /models/dual_onnx
docker compose -f compose.dual.yaml run --rm \
  -v "$CHECKPOINT_DIR/dual_onnx:/opt/dual-models:ro" dual --models /opt/dual-models
```

위 확인은 실제 두 depth 스트림과 합성 정지 입력으로 ONNX를 실행한다. 실기 제어는 아래 별도 옵션으로 시작하고, IMU 기준 좌표계와 Ethernet 인터페이스를 실제 G1 환경에 맞춰 전달한다. 시작 직후에는 기존 정책의 hold 모드로 대기하며, 운영자가 정책을 활성화한다. 한쪽 스트림이 끊겨 새 쌍을 120 ms 동안 받지 못하면 hold로 전환한다. 스트림이 돌아오면 정책을 다시 활성화해야 한다.

```bash
docker compose -f compose.dual.yaml run --rm \
  -v "$CHECKPOINT_DIR/dual_onnx:/opt/dual-models:ro" dual \
  --models /opt/dual-models --real --interface "$ROBOT_ETHERNET" --imu-frame "$LOWSTATE_IMU_FRAME"
```

## 무선 리모컨 버튼으로 정지·전진 전환

G1을 debug mode의 default pose로 준비한 뒤, `--wireless-buttons`를 추가하면 Unitree 무선 리모컨의 버튼만 사용한다. 조이스틱 축, D-pad, speed mode와 gain 조절 버튼은 무시한다. 이 옵션은 `--real`과 함께 명시해야 하며, 옵션을 생략한 기존 실행은 키보드를 사용한다.

```bash
docker compose -f compose.dual.yaml run --rm \
  -v "$CHECKPOINT_DIR/dual_onnx:/opt/dual-models:ro" dual \
  --models /opt/dual-models --real --interface "$ROBOT_ETHERNET" \
  --imu-frame "$LOWSTATE_IMU_FRAME" --wireless-buttons
```

| 조작 | 동작 |
| --- | --- |
| CLI 시작 후 모든 버튼 해제 | 카메라·모델 검증을 마치고 유한한 G1 상태와 유효한 IMU 자세를 확인하면 정지 명령 0으로 정책 자동 활성화 |
| A 한 번 | 전진 명령 1로 전환 |
| A를 놓았다가 다시 한 번 | 정지 명령 0으로 전환. 정책 추론과 자세 제어는 계속 |
| Y | 정책을 해제하고 startup pose의 stiff hold로 복귀 |
| hold 후 A 한 번 | 카메라 입력과 로봇 상태가 정상이면 정지 명령으로 정책 재개. 전진하려면 A를 놓았다가 다시 누름 |
| L1+R1 동시 누름 | 이동 버튼보다 우선하여 프로그램 종료. 마지막 damping 명령을 시도하고 기록의 마지막 청크를 저장 |
| PC의 Ctrl+C | 같은 종료 정리 경로 수행 |

A는 누르는 순간에만 처리하므로 길게 눌러도 반복 전환되지 않는다. 시작할 때 A가 이미 눌려 있으면 모든 버튼을 놓기 전까지 자동 활성화를 기다린다. 카메라 중단으로 hold에 들어간 뒤 입력이 복구돼도 자동 재개하지 않는다. A로 정지 상태를 다시 활성화한다. SDK가 무선 메시지를 주지 않거나 잘못된 버튼 값을 주면 hold로 전환한다. SDK가 과거 메시지를 계속 반환하는 무선 단절까지 판별하는 기능은 아니다.

정지 명령은 학습된 stand 입력이고 관절을 고정하는 hold와 다르다. 자동 활성화 이후 A를 누르기 전부터 정책의 모터 명령을 보낸다. L1+R1은 소프트웨어 종료이며 물리적 비상 정지를 대체하지 않는다. 종료 후 로봇의 자세 유지나 기본 제어기로의 자동 복귀는 보장하지 않는다. 정상 종료는 전진 중이면 A로 정지 → 필요 시 Y로 hold → 로봇 지지 → Ctrl+C 순서로 진행한다.

한 CLI 실행이 한 실험 기록이다. 아래 로컬 보존 방식은 시작·정지·재개를 같은 세션으로 기록하고 Viser에서 바로 확인할 때 사용한다. `MODEL_DIR`은 검증된 ONNX 묶음의 절대 경로, `LOWSTATE_IMU_FRAME`은 실제 확인한 `torso` 또는 `pelvis`다.

```bash
mkdir -p rollouts/manual
docker compose -f compose.dual.yaml run --rm --no-deps --pull never \
  -e G1_TRACE_DIR=/rollouts -e G1_TRACE_SOURCE=real \
  -v "$PWD/rollouts/manual:/rollouts" \
  -v "${MODEL_DIR:?모델 경로 필요}:/opt/dual-models:ro" \
  dual --models /opt/dual-models --real --interface "$ROBOT_ETHERNET" \
  --imu-frame "${LOWSTATE_IMU_FRAME:?IMU 기준 확인 필요}" --wireless-buttons

# 종료 후 콘솔에 출력된 실제 RUN_ID를 사용한다.
bash scripts/replay.sh rollouts/manual/RUN_ID
bash scripts/replay.sh --export rollouts/manual/RUN_ID
```

Viser는 `http://127.0.0.1:8080`에서 열며, `--export`는 같은 폴더에 `replay.mp4`와 `rollout.zip`을 만든다. 기록의 manifest에는 `control_input=wireless_buttons`가 남는다.

## Notion 자동 업로드와 로컬 정리

[Notion 연결 안내](notion.md)를 참고해 배포 PC의 `.notion.env`에 `G1_NOTION_PAGE_ID`와 `NOTION_TOKEN`을 설정한다. 기존 `Experiment logs → G1 Rollouts`를 사용한다. 백그라운드 동기화는 별도 컨테이너에서 실행되므로 터미널을 닫거나 PC를 재부팅해도 동작한다. 기존 오프라인 이미지 묶음에는 배포 이미지와 MuJoCo 리플레이 이미지가 모두 들어 있다. 호스트에 MuJoCo를 직접 설치할 필요는 없다.

```bash
chmod 600 .notion.env
bash scripts/run_dual_notion.sh "$CHECKPOINT_DIR/dual_onnx" "$ROBOT_ETHERNET" "$LOWSTATE_IMU_FRAME"
# 위 버튼 제어 모드로 자동 업로드하려면:
bash scripts/run_dual_notion.sh "$CHECKPOINT_DIR/dual_onnx" "$ROBOT_ETHERNET" "$LOWSTATE_IMU_FRAME" --wireless-buttons
```

PC별 DNS나 네트워크 override 파일이 필요하면 `G1_NOTION_COMPOSE_OVERRIDE=/absolute/path/to/override.yaml`을 지정한다. 실행과 `--sync-only`/`--sync-once` 모두 이 Compose override를 적용한다.

제어 기록은 50 Hz로 저장하고, 두 카메라의 현재 depth 미리보기는 10 Hz로 저장한다. 세션을 정상 종료하면 동기화 프로그램이 유휴 상태에서 30초마다 대기열을 확인한다. Notion에 먼저 연결한 뒤 ZIP과 MP4를 만들어 업로드한다. 첨부를 다시 읽어 로컬 파일과 SHA-256 및 길이가 모두 맞으면 해당 세션 폴더를 삭제한다. 업로드 중 네트워크가 끊기거나 파일 크기 한도에 걸리면 폴더를 보존하고 재시도한다. 강제 종료로 완료되지 않은 기록은 로컬에 남는다.

관리 대상은 `rollouts/notion-pending`에서 이 모드로 생성한 세션이다. 다른 기존 기록이나 Notion에서 내려받은 기록은 이 대기열에 넣지 않는다. 이 모드의 Docker 출력은 디스크에 저장하지 않는다. Notion 첨부 확인은 다운로드 데이터를 디스크에 복제하지 않고 수행한다.

```bash
bash scripts/run_dual_notion.sh --sync-only   # 로봇 실행 없이 대기열 자동 처리
bash scripts/run_dual_notion.sh --sync-once   # 대기열 점검과 오류 확인
```
