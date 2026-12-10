# Notion 토큰 발급과 롤아웃 저장

Notion의 실험 로그 페이지 안에 있는 `G1 Rollouts` 데이터베이스에 실행마다 한 행을 만든다. 각 행에서 지연·실행 주파수·관절 한계 비교표, 카메라 오버레이 영상 `replay.mp4`, 제어 및 카메라 기록 `rollout.zip`을 확인하고 내려받을 수 있다.

업로드할 때 각 실행 페이지에 `Viser에서 재생` 섹션이 추가된다. 현재 페이지 링크로 내려받는 명령, 해당 롤아웃을 여는 명령, 로컬 Viser 주소가 포함된다.

## 1. 새 연결 만들기

1. [Notion Developer portal](https://app.notion.com/developers/connections)을 열고 실험 로그가 있는 워크스페이스를 선택한다.
2. **Developer connections (개발자 연결)** → **New connection (신규 연결)**을 누른다.
3. 이름에 `G1 Rollout Logger`를 적는다. **Authentication method (인증 방법)**에서 **API token (API 토큰)**을 선택하고 **Create connection (연결 생성하기)**을 누른다.

![연결 폼에서 이름과 워크스페이스를 고르는 위치](notion/new-connection.webp)

위 이미지는 Notion의 이전 화면 예시다. 최신 화면에는 **개발 워크스페이스**와 **인증 방법**이 함께 표시된다. **신규 연결**이 보이지 않으면 워크스페이스 소유자에게 연결 생성을 요청한다. [Notion 내부 연결 만들기](https://developers.notion.com/guides/connections-and-tokens/internal-connections)

## 2. 권한 설정하고 토큰 복사하기

1. 방금 만든 연결을 열고 **Configuration (구성)** 탭에서 **Read content (콘텐츠 읽기)**와 **Insert content (콘텐츠 삽입)**를 켜고 저장한다. 이미 저장된 롤아웃의 다운로드만 필요하면 **Read content**로 충분하다.
2. 같은 탭의 **API token**에서 복사 버튼을 누른다. **Show**가 보이는 화면에서는 값을 표시한 뒤 복사할 수 있다.
3. Notion의 **Settings → Connections**에서 연결 옆 **`…` → Copy API token**으로도 복사할 수 있다.

![연결 메뉴에서 Copy API token을 고르는 화면](notion/copy-token.webp)

토큰은 아래의 터미널 입력에 붙여넣는다. 토큰 값은 소스 코드, Git 커밋, 화면 캡처에 넣지 않는다. [Notion 권한 설정](https://developers.notion.com/reference/capabilities) · [토큰 복사 메뉴 출처](https://www.notion.com/help/add-and-manage-connections-with-the-api#connect-via-api-token)

## 3. 실험 로그 페이지와 데이터베이스 연결하기

1. Notion에서 롤아웃을 모을 일반 페이지를 연다. 예를 들어 `Experiment logs` 페이지를 사용한다.
2. 오른쪽 위 **`…` → Connections → Add connection**을 열고 `G1 Rollout Logger`를 선택한 뒤 확인한다. 개발자 화면에서는 연결의 **Content access → Edit access**로 같은 페이지를 선택할 수 있다.
3. 페이지 상단에서 **Copy link (링크 복사)**를 누른다. 이 상위 페이지 URL은 다음 단계의 업로드 설정에 사용한다.

![Notion 페이지 메뉴에서 연결을 찾는 화면](notion/page-access.webp)

연결에는 이 페이지 아래의 `G1 Rollouts` 데이터베이스와 실행 페이지의 접근 권한도 적용된다. [Notion 페이지 연결](https://www.notion.com/help/add-and-manage-connections-with-the-api#add-connections-to-pages)

새 워크스페이스에서 처음 설정할 때는 실험 로그 페이지 안에 **인라인 데이터베이스** `G1 Rollouts`를 만든다. 데이터베이스 이름과 아래 속성 이름을 그대로 사용한다. 이미 `G1 Rollouts`가 있으면 그 데이터베이스를 사용한다.

| 속성 이름 | 타입 | 값 |
| --- | --- | --- |
| `Rollout` | 제목 | 롤아웃 페이지 제목 |
| `Environment` | 선택 | `Real deploy`, `Sim2Sim (MuJoCo)` |
| `Recorded at` | 날짜 | 기록 시작 시각 |
| `Run ID` | 텍스트 | 저장 폴더의 실행 ID |

`Environment`가 각각 `Real deploy` 또는 `Sim2Sim (MuJoCo)`인 테이블 뷰를 만들면 두 종류의 실행을 따로 볼 수 있다. [Notion 데이터베이스와 뷰](https://www.notion.com/help/category/databases)

## 4. 배포 PC에서 설정하고 업로드하기

저장소 루트의 `.notion.env`에 다음 한 줄을 넣는다. `REPLACE_WITH_COPIED_PAGE_URL`을 3단계에서 복사한 주소 전체로 바꾼다. 이 파일은 `.gitignore`에 등록돼 있다.

```dotenv
G1_NOTION_PAGE_ID=REPLACE_WITH_COPIED_PAGE_URL
```

같은 디렉터리에서 터미널을 열고 아래를 실행한다. 첫 줄의 입력창에 2단계에서 복사한 토큰을 붙여넣고 Enter를 누른다. 붙여넣은 값은 화면에 표시되지 않는다.

```bash
read -r -s -p 'Notion API token: ' NOTION_TOKEN
printf '\n'
export NOTION_TOKEN
```

MuJoCo에서 짧게 확인하려면 첫 번째 명령을 실행하고 정책을 시작한 뒤 `Ctrl+C`로 종료한다. 실기에선 두 번째 명령의 `enp3s0`을 G1과 연결된 NIC 이름으로 바꾼다. 이미 기록해둔 실행은 세 번째 명령으로 올릴 수 있다.

```bash
bash scripts/run_sim2sim.sh --notion
bash scripts/run_real.sh enp3s0 --notion
bash scripts/replay.sh --notion rollouts/RUN_ID
```

업로드가 끝나면 `G1 Rollouts`의 새 실행 페이지 링크가 터미널에 나온다. 환경은 기록에서 읽어 자동으로 지정한다. 오프라인 현장 PC에서는 `--record`로 기록하고, 해당 폴더를 인터넷이 되는 PC로 옮긴 뒤 `replay.sh --notion`을 실행한다.

실행 페이지에서 지연의 중앙값(P50)과 P95, 제어·추론·Depth 주파수, 관절별 측정 범위와 URDF 한계를 함께 볼 수 있다. RGB-D를 기록한 실행은 영상에 원본 카메라 이미지와 같은 색의 3D 포인트클라우드를 함께 표시한다. 카메라 전송 전 시각과 로봇의 물리적 응답 시각은 각각 별도 계측이 필요하다. [RGB-D 카메라 기록 설정](../README.md#촬영-영상의-rgb-d-오버레이)

## 5. Notion에서 내려받아 재생

1. `G1 Rollouts`에서 **보고 싶은 실행 한 개**를 열고, ZIP과 MP4가 함께 붙은 **그 실행 페이지** 링크를 복사한다.
2. 토큰을 설정한 터미널에서 다음 명령을 실행한다. Notion API가 파일마다 새 다운로드 링크를 발급한다. [Notion 파일 객체](https://developers.notion.com/reference/file-object)

```bash
read -r -p 'Notion rollout page URL: ' ROLLOUT_PAGE
bash scripts/replay.sh --download "$ROLLOUT_PAGE"
```

3. 출력된 `bash scripts/replay.sh …` 명령을 실행하고 브라우저에서 [localhost:8080](http://127.0.0.1:8080)을 연다. 같은 폴더의 `replay.mp4`는 일반 플레이어에서 연다.

기본 저장 경로는 `rollouts/notion/RUN_ID`다. 원하는 위치는 `bash scripts/replay.sh --download "$ROLLOUT_PAGE" /path/to/downloads`처럼 마지막 인수에 지정한다. 이미 같은 실행이 있다면 저장된 폴더를 바로 재생하거나 다른 경로를 지정한다.

| 증상 | 확인할 항목 |
| --- | --- |
| `401` | 복사한 API 토큰과 유효기간을 확인하고 현재 터미널에서 토큰을 다시 설정한다. |
| `403` | 연결의 **Read content**와, 업로드할 경우 **Insert content**를 확인한다. |
| `404` | 대상 페이지를 해당 연결에 추가했는지, 설정한 링크가 같은 워크스페이스의 페이지인지 확인한다. |
| `Expected one G1 Rollouts database` | 설정한 실험 로그 페이지 안에 `G1 Rollouts` 데이터베이스가 하나 있는지 확인한다. |
| `Missing rollout.zip` 또는 `Missing replay.mp4` | ZIP과 MP4가 붙은 개별 실행 페이지 링크를 사용한다. |
