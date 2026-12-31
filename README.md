# 식판 영양 분석

> 식판 사진 한 장으로 **음식을 찾고, 영양소를 계산하고, 식단을 기록**하는 AI 웹 서비스

![사진 분석](docs/images/01_analysis.jpg)

---

## 1. 왜 만들었나

식단을 기록하려면 먹은 음식을 하나씩 찾아 입력해야 합니다. 이 과정을 **사진 한 장**으로 줄이고자 했습니다.

AI에게 사진을 통째로 맡기면 간단하지만, 영양소 숫자의 근거를 알 수 없습니다. 그래서 역할을 나눴습니다.

| 역할 | 담당 | 이유 |
|---|---|---|
| 음식 찾기 | **직접 학습한 YOLO** | 데이터를 더할수록 개선할 수 있는 자체 모델 |
| 빠진 음식 보완, 양(g) 추정 | **Claude** | YOLO가 놓치거나 배우지 않은 음식을 보완 |
| 영양소 숫자 | **식약처 DB** | 출처가 분명하고, 같은 음식과 양이면 결과도 같음 |

## 2. 한눈에 보기

| 항목 | 내용 |
|---|---|
| 핵심 기능 | 사진 분석, 식단 챗봇, 식사 캘린더, 1주 · 1달 레포트, 관리자용 라벨링 · 추가학습 · 모델 교체 |
| 탐지 모델 | YOLO11s-seg, 82개 클래스, **마스크 mAP50 0.964** (검증 사진 340장) |
| 영양 DB | 식약처 음식 19,617건을 정리한 **대표 음식 1,236종** |
| 기술 | Python, Flask, FastAPI, Oracle, Claude API, bge-m3 |
| 기간 | 2026.11 ~ 12 (수업 실습 기반) |

## 3. 화면

| 식사 캘린더 | 1주 레포트 |
|---|---|
| ![캘린더](docs/images/02_calendar.jpg) | ![레포트](docs/images/03_report.jpg) |

| 관리자 : 여러 장 분석 | 관리자 : 라벨링 |
|---|---|
| ![식단분석](docs/images/04_admin_analyze.jpg) | ![라벨링](docs/images/05_admin_label.jpg) |

<details>
<summary><b>나머지 화면 보기</b> (추가학습, 휴대폰, 로그인)</summary>

![추가학습](docs/images/06_admin_train.jpg)

| 휴대폰 분석 | 휴대폰 캘린더 |
|---|---|
| ![휴대폰 분석](docs/images/07_mobile_analysis.jpg) | ![휴대폰 캘린더](docs/images/08_mobile_calendar.jpg) |

![로그인](docs/images/09_login.jpg)

</details>

> 화면의 음식 영역은 실제 모델이 찾은 결과이고, 양(g) · AI 답변 · 회원 정보는 화면 설명을 위한 예시 값입니다.

## 4. 동작 구조

```mermaid
flowchart LR
    A[브라우저] -->|사진| B[Flask 7799<br/>로그인 · 화면 · 저장]
    B -->|내부 키| C[FastAPI 9992<br/>AI 분석]
    C --> D[YOLO<br/>음식 탐지]
    D --> E[bge-m3<br/>식약처 DB 후보 검색]
    E --> F[Claude<br/>음식 · 양 보정]
    F --> G[식약처 DB<br/>영양소 계산]
    G -->|JSON| B
    B --> H[(Oracle<br/>식사 기록)]
```

`영양소 = 100g당 값(식약처 DB) × 추정한 양(g) ÷ 100`

- **화면(Flask)과 AI(FastAPI)를 분리**했습니다. 브라우저는 Flask하고만 통신하고, 두 서버는 내부 키로 서로를 확인합니다.
- 챗봇은 Claude가 도구 3개(식사 기록 조회, 음식 영양소 검색, 저장 날짜 변경)를 골라 쓰는 Agent Loop입니다.

## 5. 데이터와 모델

### 데이터 정제
- 원본 라벨 426개를 식약처 음식명으로 통일하고, 사진이 50장 이상인 음식 61개만 단독 클래스로 사용
- 사진이 적은 음식은 버리지 않고 `기타_국 및 탕류`처럼 분류로 묶음 → 단독 61 + 기타 20 + 식판 1 = **82개**
- 원본 768장에서 나온 증강 사진 1,997장을 **원본 단위로** 나눔 (학습 1,657 / 검증 340)

### 학습 결과
YOLO11s-seg, 150 에포크, Colab T4

| 구분 | Precision | Recall | mAP50 | mAP50-95 |
|---|---:|---:|---:|---:|
| 박스 | 0.943 | 0.926 | 0.967 | 0.805 |
| 마스크 | 0.942 | 0.925 | **0.964** | 0.770 |

### 데이터를 더하면 좋아질까
음식 종류를 늘려 다시 학습하고, **같은 검증 사진 340장**으로 기존 모델과 비교했습니다.

| 추가한 데이터 | 클래스 | 마스크 mAP50 (기존 → 새 모델) | mAP50-95 (기존 → 새 모델) |
|---|---:|---:|---:|
| UNIMIB | 88 | 0.967 → 0.964 | 0.774 → 0.777 |
| UNIMIB + AI Hub | 108 | 0.964 → 0.955 | 0.769 → 0.763 |

음식 종류는 늘었지만 기존 음식의 성능은 비슷하거나 떨어졌습니다. 그래서 서비스에는 **기존 82개 모델을 유지**했습니다. (기존 모델의 값이 조금 다른 것은 비교할 때마다 따로 측정했기 때문입니다.)

## 6. 핵심 설계 결정

| 결정 | 이유 |
|---|---|
| **영양소 숫자를 Claude에게 맡기지 않음** | 식약처 DB 값을 우선 사용. DB에 없는 음식만 추정하고 화면에 `AI 추정` 표시 |
| **Claude가 실패해도 결과를 냄** | YOLO 결과와 1회 제공량으로 계산하고 `AI 보정 전`으로 표시 |
| **학습이 끝나도 모델을 자동 교체하지 않음** | 기존 음식과 새 음식의 점수를 비교하고 관리자가 확인한 뒤 교체, 언제든 되돌리기 가능 |
| **기존 클래스 번호를 고정** | 새 음식은 맨 뒤 번호로만 추가해 이전 학습과 라벨이 어긋나지 않게 함 |
| **회원번호는 로그인 정보에서만 가져옴** | Claude가 다른 사람의 식사 기록을 조회할 수 없게 함 |
| **사진을 다시 인코딩해 저장** | 촬영 위치 같은 사진 속 개인정보 제거 |

## 7. 트러블슈팅

**① 검증 점수가 실제보다 높게 나올 수 있는 문제**
- 원인: 같은 원본에서 만든 증강 사진이 학습과 검증에 나뉘어 들어감. 이미 본 사진으로 시험을 보는 셈
- 해결: 파일명에서 원본을 구분해, 같은 원본의 사진은 한쪽에만 들어가게 나눔

**② 박스만 있는 데이터를 마스크로 바꿨지만 사용할 수 없었음**
- 원인: SAM으로 자동 변환했으나 흰 그릇과 흰쌀밥처럼 색이 비슷하면 경계가 부정확
- 해결: 처음부터 음식 모양이 라벨링된 데이터로 교체하고 라벨을 다시 정리

**③ 돈까스를 검색하면 생선까스가 나옴**
- 원인: 처음 쓴 임베딩 모델이 비슷한 음식 이름을 잘 구분하지 못함
- 해결: `bge-m3`로 바꾸고, 유사도 0.72 미만이면 "DB에 없는 음식"으로 처리

## 8. 실행 방법

**준비:** Python 3.12, Oracle DB, [카카오 로그인](https://developers.kakao.com) 앱, Claude API 키

```bash
git clone https://github.com/jmin0727/NEIS_Nutrient.git
cd NEIS_Nutrient
pip install -r requirements.txt
copy .env.example .env      # Mac/Linux: cp .env.example .env
```

터미널 2개에서 하나씩 실행합니다.

```bash
python step12_FastAPI_관리자__.py    # AI 분석 서버   http://localhost:9992/docs
python step13_관리자화면__.py        # 웹 화면        http://localhost:7799
```

> - **학습한 모델은 저장소에 없습니다.** `notebooks/03_YOLO_학습.ipynb`로 학습한 `best.pt`를 `runs/food_426_s/weights/`에 넣어야 실행됩니다.
> - 테이블은 처음 실행할 때 자동으로 만들어집니다.
> - 처음 로그인하면 일반 사용자입니다. 관리자 화면은 `login_user_tbl`의 `role`을 `admin`으로 바꾸면 열립니다.

## 9. 폴더 구조

```
NEIS_Nutrient/
├─ step9_카카오로그인.py            # 로그인, 회원, 권한 확인
├─ step10_FastAPI_영양소분석.py     # 사진 분석 API (YOLO → DB 검색 → Claude)
├─ step11_사용자화면.py             # 챗봇, 캘린더, 레포트
├─ step12_FastAPI_관리자__.py       # step10 + 라벨링, 추가학습, 모델 교체 API
├─ step13_관리자화면__.py           # step11 + 관리자 화면
├─ step14_추가학습_실행__.py        # 추가학습 실행 (step12가 자동 실행)
├─ templates/ · static/             # 화면
├─ notebooks/                       # DB 구축 → 데이터 정제 → 학습 → 비교
├─ datasets/                        # 식약처 DB(가공), 클래스 목록
└─ docs/images/                     # README 화면
```

## 10. 적용 기술

| 구분 | 기술 |
|---|---|
| Backend | Python, Flask, FastAPI, SQLAlchemy |
| AI | YOLO11s-seg, bge-m3 임베딩, Claude API (이미지 입력, Tool Use, 구조화 출력) |
| 영상처리 | OpenCV |
| DB | Oracle, 식약처 영양성분 DB |
| Frontend | HTML/CSS, JavaScript |
| 외부 API | 카카오 로그인, NEIS 급식식단정보 |

## 11. 한계와 다음 단계

- **검증 점수만큼 실제 사진에서 잘 찾지는 못함** : 시연 사진 7장에서 찾은 32건 중 19건은 음식 이름이 아닌 `기타_` 분류 → 자주 나오는 음식부터 사진을 늘려 단독 클래스로 분리
- **양(g)은 사진으로 추정한 값** : 실제 무게와 비교한 적이 없음 → 무게를 잰 식판 사진으로 오차 측정
- **Claude 보정의 효과를 숫자로 확인하지 않음** : 보정 전후 음식명 정확도 비교 필요
- 건강 참고용이며 의학적 진단에 사용할 수 없습니다.

## 데이터 출처

- 영양성분 : [식품의약품안전처 식품영양성분 DB](https://various.foodsafetykorea.go.kr/nutrient/)
- 학습 사진 : [All School (Roboflow Universe)](https://universe.roboflow.com/faestimation/all-school), CC BY 4.0
- 비교 실험 : [UNIMIB2016](https://universe.roboflow.com/unimib2016/unimib2016-rceze), [AI Hub 한국 이미지(음식)](https://aihub.or.kr/aihubdata/data/view.do?dataSetSn=79). 사진은 저장소에 포함하지 않음
- 급식 메뉴 : [나이스 교육정보 개방 포털](https://open.neis.go.kr)
- 글꼴 : [Pretendard](https://github.com/orioncactus/pretendard), OFL 1.1

## 관련 프로젝트

- 프로필 · 전체 프로젝트 : [github.com/jmin0727](https://github.com/jmin0727)
- [용종 검출 AI의 병원 간 격차](https://github.com/jmin0727/polyp-generalization-gap) : 컴퓨터 비전, 성능 분석
- [JobMate](https://github.com/jmin0727/jobmate-agent) : Claude 기반 지원 메일 Agent
