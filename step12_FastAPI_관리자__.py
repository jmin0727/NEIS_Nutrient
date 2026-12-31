#===============================================================
#  step12. 관리자 API (FastAPI, 포트 9992)
#  - step10_FastAPI_영양소분석__.py 를 그대로 가져와서 관리자 기능만 추가 (step10 은 수정하지 않음)
#  - 식단분석 / 추가 데이터 관리 / 라벨링 / 추가학습 / 모델 적용 / NEIS 식단 누계
#
#  실행 : python step12_FastAPI_관리자__.py   (step10 대신 실행)
#  문서 : http://localhost:9992/docs
#
#  [클래스 관리 규칙]  datasets/food_add/data.yaml 이 전체 클래스 목록
#   - 기존 82개 번호(0~81)는 절대 바뀌지 않고, 신규 음식은 맨 뒤 번호로만 추가
#   - 띄어쓰기, 기호만 다른 이름은 같은 음식으로 보고 추가하지 않음
#   - 이름 수정, 합치기 기록은 datasets/food_add/label_fix.json (합친 번호도 비워둘 뿐 다른 음식에 다시 쓰지 않음)
#  [모델 관리 규칙]  runs/add_train/service_model.json 이 현재 서비스 모델
#   - 학습이 끝나도 자동 교체하지 않음. 관리자가 확인하고 적용해야만 교체
#===============================================================
import hashlib, io, json, os, re, secrets, shutil, subprocess, sys, threading, time, unicodedata, zipfile
from collections import Counter
from datetime import datetime
from pathlib import Path, PurePosixPath
from typing import List

import cv2
import numpy as np
import psutil
import requests
import uvicorn
import yaml
from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
from ultralytics import YOLO

import step10_FastAPI_영양소분석 as step10

BASE_DIR     = step10.BASE_DIR
BASE_DATA    = BASE_DIR / "datasets" / "food_426"       # 기존 학습 데이터 (읽기만 함)
ADD_DIR      = BASE_DIR / "datasets" / "food_add"       # 추가 학습 데이터 (images, labels, data.yaml)
PENDING_DIR  = ADD_DIR / "pending"                      # 아직 학습 데이터에 넣지 않은 업로드
RUN_DIR      = BASE_DIR / "runs" / "add_train"          # 추가학습 결과
BASE_WEIGHTS = step10.MODEL_PATH                        # runs/food_426_s/weights/best.pt
TRAIN_FILE   = BASE_DIR / "step14_추가학습_실행__.py"

IMG_EXT    = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
MAX_SIDE   = 1280       # 저장할 사진의 최대 크기
VAL_RATIO  = 0.15       # 추가 사진 중 검증용 비율
FILL_CONF  = 0.5        # 빠진 라벨 자동 보완 확신도
DATA_LOCK  = threading.RLock()     # 데이터, 클래스 목록 수정은 한 번에 하나씩
TRAIN_LOCK = threading.Lock()

app    = step10.app
router = APIRouter(prefix="/admin", dependencies=[Depends(step10.MY_CHECK_KEY)])


#===============================================================
#  공통 함수
#===============================================================
def MY_READ_JSON(path, default=None):
    for _ in range(20):
        try:
            return json.loads(Path(path).read_text(encoding="utf-8"))
        except FileNotFoundError:
            return default
        except (PermissionError, json.JSONDecodeError):
            time.sleep(0.05)
    return default


def MY_WRITE_TEXT(path, text):
    """쓰다가 꺼져도 파일이 깨지지 않게 임시 파일에 쓰고 바꿔치기"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{secrets.token_hex(4)}.tmp")
    tmp.write_text(text, encoding="utf-8")
    for i in range(20):
        try:
            os.replace(tmp, path)
            return
        except PermissionError:
            if i == 19:
                raise
            time.sleep(0.05)


def MY_WRITE_JSON(path, data):
    MY_WRITE_TEXT(path, json.dumps(data, ensure_ascii=False))


def MY_CHECK_ID(value):
    """주소로 받은 폴더/파일 이름 검사 (다른 폴더 접근 방지)"""
    if not re.fullmatch(r"[A-Za-z0-9_]{1,60}", value or ""):
        raise HTTPException(400, "잘못된 요청입니다.")
    return value


def MY_READ_IMG(raw):
    return cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR) if raw else None


#===============================================================
#  클래스 목록 관리 : 번호는 고정, 신규는 맨 뒤에만 추가
#===============================================================
def MY_NAME_KEY(name):
    """같은 음식인지 비교하는 값 : 띄어쓰기, 가운뎃점, 대소문자 차이는 무시"""
    return re.sub(r"[\s·ㆍ・_\-]", "", unicodedata.normalize("NFKC", str(name))).lower()


def MY_CLEAN_NAME(name):
    name = re.sub(r"\s+", " ", unicodedata.normalize("NFC", str(name))).strip()
    if not re.fullmatch(r"[0-9A-Za-z가-힣ㆍ·・()/&,_\- ]{1,30}", name) or not MY_NAME_KEY(name):
        raise HTTPException(400, f"라벨 이름을 확인하세요 : {name[:30]} (한글, 영문, 숫자 30자 이내)")
    return name


def MY_READ_NAMES(path):
    names = yaml.safe_load(Path(path).read_text(encoding="utf-8"))["names"]
    return [names[i] for i in range(len(names))] if isinstance(names, dict) else list(names)


BASE_NAMES = MY_READ_NAMES(BASE_DATA / "data.yaml")


def MY_GET_NAMES():
    path = ADD_DIR / "data.yaml"
    if not path.exists():
        return BASE_NAMES[:]
    names = MY_READ_NAMES(path)
    if names[:len(BASE_NAMES)] != BASE_NAMES:    # 누가 파일을 직접 고쳐서 번호가 밀린 경우
        raise HTTPException(500, "food_add/data.yaml 의 기존 클래스 순서가 바뀌었습니다. 확인이 필요합니다.")
    return names


def MY_SAVE_NAMES(names):
    keys = [MY_NAME_KEY(n) for n in names]
    if names[:len(BASE_NAMES)] != BASE_NAMES or len(set(keys)) != len(keys):
        raise HTTPException(409, "클래스 이름이 겹치거나 기존 번호가 바뀌어 저장하지 않았습니다.")
    MY_WRITE_TEXT(ADD_DIR / "data.yaml", yaml.safe_dump({
        "path": ADD_DIR.as_posix()
        , "train": "images/train"
        , "val": "images/val"
        , "nc": len(names)
        , "names": dict(enumerate(names))
    }, allow_unicode=True, sort_keys=False))


def MY_LABEL_FIX():
    """merged : {오타 번호: 합친 번호} / old_names : {번호: [예전 이름들]}"""
    fix = MY_READ_JSON(ADD_DIR / "label_fix.json") or {"merged": {}, "old_names": {}}
    return {"merged": {int(k): v for k, v in fix["merged"].items()}, "old_names": {int(k): v for k, v in fix["old_names"].items()}}


def MY_MATCH_NAME(name, names):
    """목록에 있는 이름이면 목록의 표기로 (합친 라벨이면 합친 쪽 이름으로), 없으면 None"""
    key = MY_NAME_KEY(name)
    idx = next((i for i, n in enumerate(names) if MY_NAME_KEY(n) == key), None)
    return None if idx is None else names[MY_LABEL_FIX()["merged"].get(idx, idx)]


def MY_SAME_CLASSES(model_names, names):
    """모델의 클래스가 현재 목록의 앞부분과 같은지 (화면에서 이름을 수정한 번호는 예전 이름도 인정)"""
    old_names = MY_LABEL_FIX()["old_names"]
    return len(model_names) <= len(names) and all(m == n or m in old_names.get(i, []) for i, (m, n) in enumerate(zip(model_names, names)))


def MY_SIMILAR(query_list, names):
    """임베딩 유사도로 비슷한 기존 클래스 찾기 (돈까스 ~ 돈가스)"""
    merged = MY_LABEL_FIX()["merged"]
    cand   = [n for i, n in enumerate(names) if not n.startswith("기타_") and n != "tray" and i not in merged]
    if not query_list or not cand:
        return {}
    vectors = step10.EMB_MODEL.encode(cand + list(query_list), normalize_embeddings=True)
    scores  = vectors[len(cand):] @ vectors[:len(cand)].T
    result  = {}
    for q, s in zip(query_list, scores):
        idx = int(s.argmax())
        if s[idx] >= step10.MIN_SCORE:
            result[q] = {"name": cand[idx], "score": round(float(s[idx]), 2)}
    return result


def MY_TRAINED_NC():
    """지금까지 학습한 모델들이 사용한 클래스 수 (이 번호까지는 삭제 금지)"""
    nc = len(BASE_NAMES)
    for path in RUN_DIR.glob("*/job.json"):
        nc = max(nc, len(MY_READ_JSON(path)["names"]))
    return nc


#===============================================================
#  서비스 모델 : step10 의 BEST_MODEL 을 감싸서 확신도 선택 + 교체 가능하게
#===============================================================
class MyServiceModel:
    local = threading.local()    # 요청마다 따로 갖는 값 (다른 사용자의 분석에 영향 없음)

    def __init__(self, model_id, weights):
        self.model_id, self.weights = model_id, Path(weights)
        self.yolo  = YOLO(str(weights))
        self.names = [self.yolo.names[i] for i in range(len(self.yolo.names))]
        self.set_show_names()

    def set_show_names(self):
        """분석 결과에 표시할 이름 : 화면에서 수정하거나 합친 라벨을 재학습 없이 바로 반영"""
        names, merged   = MY_GET_NAMES(), MY_LABEL_FIX()["merged"]
        self.show_names = {i: names[merged.get(i, i)] if i < len(names) else n for i, n in enumerate(self.names)}

    def predict(self, **kwargs):
        if getattr(self.local, "conf", None):
            kwargs["conf"] = self.local.conf
        result = self.yolo.predict(**kwargs)
        result[0].names = self.show_names
        self.local.result = result[0]
        return result


SERVICE_FILE = RUN_DIR / "service_model.json"


def MY_WEIGHTS(model_id):
    return BASE_WEIGHTS if model_id == "base" else RUN_DIR / model_id / "train" / "weights" / "best.pt"


def MY_LOAD_SERVICE_MODEL():
    model_id = (MY_READ_JSON(SERVICE_FILE) or {}).get("model_id", "base")
    if not MY_WEIGHTS(model_id).exists():
        print(f"[주의] 적용했던 모델 파일이 없어 기본 모델로 시작합니다 : {model_id}")
        model_id = "base"
    step10.BEST_MODEL = MyServiceModel(model_id, MY_WEIGHTS(model_id))
    print(f"[서비스 모델] {model_id} (클래스 {len(step10.BEST_MODEL.names)}개)")


SEG_MODEL = YOLO(str(BASE_WEIGHTS))    # 라벨링 좌표 자동 생성용 (항상 food_426_s/best.pt)


#===============================================================
#  마스크 → 폴리곤 좌표 (0~1 비율)
#===============================================================
def MY_RESULT_POLYS(result):
    h, w  = result.orig_shape
    polys = []
    if result.masks is None:
        return polys
    for mask, cls_id, conf in zip(result.masks.data.cpu().numpy(), result.boxes.cls.tolist(), result.boxes.conf.tolist()):
        contours, _ = cv2.findContours((mask > 0.5).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            continue
        cnt = max(contours, key=cv2.contourArea)    # 가장 큰 조각만
        if cv2.contourArea(cnt) < 50:
            continue
        cnt = cv2.approxPolyDP(cnt, 0.004 * cv2.arcLength(cnt, True), True).reshape(-1, 2)    # 손으로 고치기 쉽게 점 줄이기
        if len(cnt) < 3:
            continue
        mh, mw = mask.shape
        polys.append({"name": result.names[int(cls_id)], "conf": round(conf, 2)
                      , "pts": [[round(float(x) / mw, 5), round(float(y) / mh, 5)] for x, y in cnt]})
    return polys


def MY_SEGMENT(img, conf=0.15, model=None):
    with step10.YOLO_LOCK:
        result = (model or SEG_MODEL).predict(source=img, conf=conf, retina_masks=True, agnostic_nms=True, iou=0.5, verbose=False)[0]
    return MY_RESULT_POLYS(result)


def MY_BOX(pts):
    p = np.array(pts)
    return [*p.min(0), *p.max(0)]


def MY_BOX_IOU(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter + 1e-9)


def MY_CENTER_IN(a, b):
    """a 박스의 중심이 b 박스 안에 있는지"""
    return b[0] <= (a[0] + a[2]) / 2 <= b[2] and b[1] <= (a[1] + a[3]) / 2 <= b[3]


#===============================================================
#  [식단분석] 사진 1장 분석 (기존 분석 기능 사용)
#  POST /admin/analyze   file, conf=0.25, use_ai=1
#===============================================================
@router.post("/analyze")
def admin_analyze(file: UploadFile = File(...), conf: float = Form(0.25), use_ai: int = Form(1)):
    if not 0.05 <= conf <= 0.95:
        raise HTTPException(400, "확신도는 0.05 ~ 0.95 사이로 선택하세요.")
    MyServiceModel.local.conf = conf
    try:
        if use_ai:
            result = step10.analyze(file)    # step10 의 분석 기능 그대로
        else:                                # YOLO + 식약처DB 만 사용 (1회 제공량 기준, Claude 요금 없음)
            img = MY_READ_IMG(file.file.read(step10.MAX_IMG_BYTES))
            if img is None:
                raise HTTPException(400, "이미지 파일을 읽을 수 없습니다.")
            detected  = step10.MY_YOLO_PREDICT(img)
            food_list = [step10.MY_CALC_NTR(d["name"], d["db_foods"][0]["serving_g"], d["db_foods"][0], "식약처DB", d["db_foods"][0]["db_food_name"])
                         for d in detected if d["db_foods"]]
            result = {
                "is_food": bool(food_list), "corrected": False, "food_list": food_list
                , "yolo_list": [{"name": d["name"], "conf": d["conf"]} for d in detected]
                , "total": {k: round(sum(f[k] for f in food_list), 1) for k in step10.NTR_COLS}
                , "comment": "AI 보정 없이 1회 제공량 기준으로 계산했습니다."
            }
        yolo_result = MyServiceModel.local.result
        h, w = yolo_result.orig_shape
        # 화면에 표시할 마스크 : 원본 크기에 맞춘 좌표
        polys = []
        for i, cls_id in enumerate(yolo_result.boxes.cls.int().tolist()):
            xy = yolo_result.masks.xyn[i] if yolo_result.masks is not None else []
            if len(xy) >= 3:
                polys.append({"name": yolo_result.names[cls_id], "conf": round(float(yolo_result.boxes.conf[i]), 2)
                              , "pts": [[round(float(x), 4), round(float(y), 4)] for x, y in xy]})
        return {**result, "polys": polys, "width": w, "height": h, "model_id": step10.BEST_MODEL.model_id}
    finally:
        MyServiceModel.local.conf = MyServiceModel.local.result = None


#===============================================================
#  [업로드 작업]  pending/<bid>/
#    batch.json            제목, 후보 음식, data.yaml 의 클래스 이름
#    images/<md5>.jpg      사진
#    raw/<번호>.txt        업로드된 YOLO 라벨 원본
#    ann/<md5>.json        사진별 폴리곤 {orig, polys:[{name, src, pts, hint, check}]}
#===============================================================
def MY_BATCH_DIR(bid):
    path = PENDING_DIR / MY_CHECK_ID(bid)
    if not (path / "batch.json").exists():
        raise HTTPException(404, "업로드 작업을 찾을 수 없습니다.")
    return path


def MY_IS_DONE(ann):
    """학습에 넣을 수 있는 사진 : 음식이 1개 이상, 모든 영역에 라벨이 있고, 확인이 필요한 영역이 없음"""
    polys = ann.get("polys") or []
    return (any(p["name"] and p["name"] != "tray" for p in polys)
            and all(p["name"] and not p.get("check") for p in polys))


def MY_BATCH_INFO(path, detail=False):
    batch = MY_READ_JSON(path / "batch.json")
    names = MY_GET_NAMES()
    items, src_cnt, new_cnt, food_cnt = [], Counter(), Counter(), 0
    for ann_path in sorted((path / "ann").glob("*.json")):
        ann = MY_READ_JSON(ann_path)
        if ann is None:
            continue
        done = MY_IS_DONE(ann)
        items.append({"img": ann_path.stem, "orig": ann["orig"], "done": done, "ready": ann["polys"] is not None
                      , "cnt": len(ann["polys"] or [])})
        for p in ann["polys"] or []:
            if p.get("src"):
                src_cnt[p["src"]] += 1
            if p["name"] and p["name"] != "tray":
                food_cnt += 1
                if done and not MY_MATCH_NAME(p["name"], names):
                    new_cnt[p["name"]] += 1
    info = {
        "bid": path.name, "title": batch["title"], "targets": batch["targets"], "created_at": batch["created_at"]
        , "img_cnt": len(items), "done_cnt": sum(i["done"] for i in items), "label_cnt": food_cnt
        , "wait_cnt": sum(not i["ready"] for i in items)
        , "need_map": bool(src_cnt) and not batch.get("mapped")
    }
    if detail:
        similar = MY_SIMILAR([*new_cnt], names)
        info["items"]     = items
        info["new_names"] = [{"name": n, "cnt": c, "similar": similar.get(n)} for n, c in new_cnt.items()]
        src_similar       = MY_SIMILAR([s for s in src_cnt if not MY_MATCH_NAME(s, names)], names)
        info["src_list"]  = []
        for src, cnt in src_cnt.items():
            info["src_list"].append({
                "src": src, "cnt": cnt, "similar": src_similar.get(src)
                , "name": (batch.get("class_map") or {}).get(src, MY_MATCH_NAME(src, names) or ("" if src.startswith("번호 ") else src))
            })
    return info


class BatchReq(BaseModel):
    title    : str       = Field("", max_length=100)
    targets  : List[str] = Field([], max_length=50)     # 식단에서 고른 메뉴 등 라벨 후보
    autofill : bool      = True                         # 라벨 파일이 있는 사진의 빠진 음식을 현재 모델로 보완


@router.get("/batches")
def batch_list():
    paths = sorted((p.parent for p in PENDING_DIR.glob("*/batch.json")), reverse=True)
    return {"batches": [MY_BATCH_INFO(p) for p in paths]}


@router.post("/batches")
def batch_create(req: BatchReq):
    bid = f"{datetime.now():%Y%m%d_%H%M%S}_{secrets.token_hex(2)}"
    for d in ("images", "raw", "ann"):
        (PENDING_DIR / bid / d).mkdir(parents=True)
    names   = MY_GET_NAMES()
    targets = [MY_MATCH_NAME(t, names) or MY_CLEAN_NAME(t) for t in req.targets if t.strip()]
    MY_WRITE_JSON(PENDING_DIR / bid / "batch.json", {
        "title": req.title.strip() or f"{datetime.now():%m-%d %H:%M} 업로드"
        , "targets": list(dict.fromkeys(targets)), "autofill": req.autofill
        , "created_at": f"{datetime.now():%Y-%m-%d %H:%M}", "src_names": None, "labels": {}, "mapped": False
    })
    return {"bid": bid}


BASE_MD5 = set()

def MY_BASE_MD5():
    """기존 학습/검증 사진의 md5 (같은 사진이 다시 들어오는 것 방지)"""
    if not BASE_MD5:
        BASE_MD5.update(hashlib.md5(p.read_bytes()).hexdigest() for p in (BASE_DATA / "images").glob("*/*.*") if p.suffix.lower() in IMG_EXT)
    return BASE_MD5


def MY_FILE_KEY(path):
    """사진과 라벨 짝 맞추기용 이름 : train/images/a.jpg 와 train/labels/a.txt → train/a"""
    parts = [p for p in PurePosixPath(path.replace("\\", "/")).with_suffix("").parts if p not in ("images", "labels", "/", "..")]
    return "/".join(parts)


#  POST /admin/batches/{bid}/files   files=여러 개(사진, txt, data.yaml, zip), paths=JSON 목록(폴더 포함 경로)
@router.post("/batches/{bid}/files")
def batch_files(bid: str, files: List[UploadFile] = File(...), paths: str = Form("[]")):
    path = MY_BATCH_DIR(bid)
    try:
        path_list = json.loads(paths)
        assert isinstance(path_list, list) and all(isinstance(p, str) for p in path_list)
    except (ValueError, AssertionError):
        raise HTTPException(400, "잘못된 요청입니다.")
    report = Counter()
    errors = []

    def add_file(name, raw):
        ext = PurePosixPath(name).suffix.lower()
        if ext in IMG_EXT:
            md5 = hashlib.md5(raw).hexdigest()
            if (md5 in MY_BASE_MD5() or (path / "images" / f"{md5}.jpg").exists()
                    or any((ADD_DIR / "images" / s / f"{md5}.jpg").exists() for s in ("train", "val"))):
                report["dup"] += 1
                return
            img = MY_READ_IMG(raw)
            if img is None:
                errors.append(f"{name} : 사진을 읽을 수 없음")
                return
            scale = MAX_SIDE / max(img.shape[:2])
            if scale < 1:
                img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
            cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 92])[1].tofile(str(path / "images" / f"{md5}.jpg"))
            MY_WRITE_JSON(path / "ann" / f"{md5}.json", {"orig": PurePosixPath(name).name[:120], "key": MY_FILE_KEY(name), "polys": None})
            report["image"] += 1
        elif ext == ".txt":
            if PurePosixPath(name).name.lower().startswith("readme") or PurePosixPath(name).name == "classes.txt":
                return
            label_id = hashlib.md5(MY_FILE_KEY(name).encode()).hexdigest()
            (path / "raw" / f"{label_id}.txt").write_bytes(raw)
            report["label"] += 1
        elif ext in (".yaml", ".yml"):
            try:
                names = yaml.safe_load(raw.decode("utf-8"))["names"]
                names = {str(k): str(v) for k, v in (names.items() if isinstance(names, dict) else enumerate(names))}
            except Exception:
                errors.append(f"{name} : data.yaml 형식이 아님")
                return
            batch = MY_READ_JSON(path / "batch.json")
            if batch["src_names"] and batch["src_names"] != names:
                errors.append(f"{name} : 클래스 목록이 다른 데이터셋은 따로 올려주세요")
                return
            batch["src_names"] = names
            MY_WRITE_JSON(path / "batch.json", batch)
            report["yaml"] += 1

    with DATA_LOCK:
        for i, f in enumerate(files):
            name = path_list[i] if i < len(path_list) else (f.filename or "")
            if not name.lower().endswith(".zip"):
                raw = f.file.read(30 * 1024 * 1024 + 1)
                if len(raw) > 30 * 1024 * 1024:
                    errors.append(f"{name} : 30MB 보다 큼")
                else:
                    add_file(name, raw)
                continue
            try:
                with zipfile.ZipFile(f.file, metadata_encoding="cp949") as z:
                    infos = [x for x in z.infolist() if not x.is_dir() and "__MACOSX" not in x.filename]
                    if len(infos) > 20000 or sum(x.file_size for x in infos) > 5 * 1024 ** 3:
                        errors.append(f"{name} : zip 이 너무 큼 (압축 푼 크기 5GB, 2만 개까지)")
                        continue
                    for x in infos:
                        if x.file_size <= 30 * 1024 * 1024:
                            add_file(x.filename, z.read(x))
            except (zipfile.BadZipFile, UnicodeDecodeError, RuntimeError, NotImplementedError):
                errors.append(f"{name} : zip 파일을 열 수 없음")
    return {**{k: report[k] for k in ("image", "label", "yaml", "dup")}, "errors": errors[:20]}


def MY_PARSE_LABEL(text):
    """YOLO 라벨 → [(클래스 번호, 폴리곤 또는 None, 박스 또는 None)]"""
    rows = []
    for line in text.splitlines():
        try:
            v = line.split()
            cls_id, xy = str(int(float(v[0]))), [float(x) for x in v[1:]]
        except (ValueError, IndexError):
            continue
        if not all(-0.01 <= x <= 1.01 for x in xy):
            continue
        xy = [min(max(x, 0), 1) for x in xy]
        if len(xy) == 4:
            cx, cy, w, h = xy
            rows.append((cls_id, None, [cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2]))
        elif len(xy) >= 6 and len(xy) % 2 == 0:
            rows.append((cls_id, [xy[i:i + 2] for i in range(0, len(xy), 2)], None))
    return rows


def MY_PREPARE_IMAGE(path, batch, ann_path):
    """사진 1장의 폴리곤 만들기"""
    ann   = MY_READ_JSON(ann_path)
    img   = cv2.imdecode(np.fromfile(str(path / "images" / f"{ann_path.stem}.jpg"), np.uint8), cv2.IMREAD_COLOR)
    label = path / "raw" / f"{hashlib.md5(ann['key'].encode()).hexdigest()}.txt"
    rows  = MY_PARSE_LABEL(label.read_text(encoding="utf-8", errors="replace")) if label.exists() else []

    if not rows:
        # ---------- 라벨 없는 사진 : best.pt 로 좌표만 자동 생성, 라벨은 사용자가 지정 (모델 의견은 hint)
        ann["polys"] = MY_AUTO_POLYS(img)
    else:
        # ---------- 라벨 있는 사진 : 폴리곤은 그대로, 박스는 마스크로 변환
        polys = []
        cands = MY_SEGMENT(img, conf=0.1) if any(r[2] for r in rows) else []
        cands = [c for c in cands if c["name"] != "tray"]
        for cls_id, pts, box in rows:
            src  = (batch["src_names"] or {}).get(cls_id, f"번호 {cls_id}")
            poly = {"name": "", "src": src, "pts": pts}
            if box:
                best = max(cands, key=lambda c: MY_BOX_IOU(MY_BOX(c["pts"]), box), default=None)
                iou  = MY_BOX_IOU(MY_BOX(best["pts"]), box) if best else 0
                if iou >= 0.5 or (iou >= 0.3 and MY_CENTER_IN(MY_BOX(best["pts"]), box)):
                    poly["pts"] = best["pts"]
                else:    # 마스크를 못 찾으면 네모로 두고 사람이 확인
                    x1, y1, x2, y2 = box
                    poly["pts"], poly["check"] = [[x1, y1], [x2, y1], [x2, y2], [x1, y2]], True
            polys.append(poly)
        if batch["autofill"]:    # 라벨이 빠진 음식을 배경으로 배우지 않도록 현재 모델로 보완
            has_tray = any(MY_NAME_KEY(p["src"]) == "tray" for p in polys)
            boxes    = [MY_BOX(p["pts"]) for p in polys if MY_NAME_KEY(p["src"]) != "tray"]
            for c in MY_SEGMENT(img, conf=FILL_CONF, model=step10.BEST_MODEL):
                box = MY_BOX(c["pts"])
                if c["name"] == "tray":
                    if has_tray:
                        continue
                elif any(MY_BOX_IOU(box, b) > 0.3 or MY_CENTER_IN(box, b) or MY_CENTER_IN(b, box) for b in boxes):
                    continue
                polys.append({"name": c["name"], "auto": True, "pts": c["pts"]})
        ann["polys"] = polys
    MY_WRITE_JSON(ann_path, ann)


def MY_AUTO_POLYS(img, conf=0.15):
    polys = []
    for c in MY_SEGMENT(img, conf=conf):
        is_tray = c["name"] == "tray"
        polys.append({"name": "tray" if is_tray else "", "pts": c["pts"]
                      , "hint": None if is_tray else {"name": c["name"], "conf": c["conf"]}})
    return polys


#  업로드가 끝나면 화면에서 wait_cnt 가 0 이 될 때까지 반복 호출 (한 번에 10장씩)
@router.post("/batches/{bid}/prepare")
def batch_prepare(bid: str):
    path = MY_BATCH_DIR(bid)
    with DATA_LOCK:
        batch = MY_READ_JSON(path / "batch.json")
        wait  = [p for p in sorted((path / "ann").glob("*.json")) if MY_READ_JSON(p)["polys"] is None]
        for ann_path in wait[:10]:
            MY_PREPARE_IMAGE(path, batch, ann_path)
    return {"wait_cnt": max(len(wait) - 10, 0)}


@router.get("/batches/{bid}")
def batch_detail(bid: str):
    return MY_BATCH_INFO(MY_BATCH_DIR(bid), detail=True)


@router.delete("/batches/{bid}")
def batch_delete(bid: str):
    with DATA_LOCK:
        shutil.rmtree(MY_BATCH_DIR(bid))
    return {"ok": True}


class MapReq(BaseModel):
    class_map: dict[str, str]     # {업로드한 클래스 이름: 우리 라벨 이름, 빈 값이면 제외}


#  업로드한 데이터셋의 클래스 이름을 우리 라벨 이름으로 연결
@router.post("/batches/{bid}/map")
def batch_map(bid: str, req: MapReq):
    path = MY_BATCH_DIR(bid)
    with DATA_LOCK:
        names     = MY_GET_NAMES()
        class_map = {}
        for src, name in req.class_map.items():
            class_map[src] = (MY_MATCH_NAME(name, names) or MY_CLEAN_NAME(name)) if name.strip() else ""
        for ann_path in (path / "ann").glob("*.json"):
            ann = MY_READ_JSON(ann_path)
            for p in ann["polys"] or []:
                if p.get("src") in class_map:
                    p["name"], p["skip"] = class_map[p["src"]], not class_map[p["src"]]
            if ann["polys"]:
                ann["polys"] = [p for p in ann["polys"] if not p.pop("skip", False)]
                MY_WRITE_JSON(ann_path, ann)
        batch = MY_READ_JSON(path / "batch.json")
        batch.update(class_map=class_map, mapped=True)
        MY_WRITE_JSON(path / "batch.json", batch)
    return MY_BATCH_INFO(path, detail=True)


#===============================================================
#  [라벨링] 사진, 폴리곤 읽기/저장
#===============================================================
@router.get("/batches/{bid}/image/{img}")
def batch_image(bid: str, img: str):
    path = MY_BATCH_DIR(bid) / "images" / f"{MY_CHECK_ID(img)}.jpg"
    if not path.exists():
        raise HTTPException(404, "사진이 없습니다.")
    return FileResponse(path)


def MY_ANN_PATH(bid, img):
    path = MY_BATCH_DIR(bid) / "ann" / f"{MY_CHECK_ID(img)}.json"
    if not path.exists():
        raise HTTPException(404, "사진이 없습니다.")
    return path


@router.get("/batches/{bid}/ann/{img}")
def ann_get(bid: str, img: str):
    ann = MY_READ_JSON(MY_ANN_PATH(bid, img))
    return {"polys": ann["polys"] or [], "orig": ann["orig"]}


class PolyClass(BaseModel):
    name : str = Field("", max_length=60)
    pts  : List[List[float]] = Field(min_length=3, max_length=2000)
    hint : dict | None = None
    check: bool = False     # 박스 라벨을 마스크로 바꾸지 못해 사람이 확인해야 하는 영역


class AnnReq(BaseModel):
    polys: List[PolyClass] = Field(max_length=100)


@router.put("/batches/{bid}/ann/{img}")
def ann_save(bid: str, img: str, req: AnnReq):
    with DATA_LOCK:
        path  = MY_ANN_PATH(bid, img)
        ann   = MY_READ_JSON(path)
        names = MY_GET_NAMES()
        polys = []
        for p in req.polys:
            if any(len(xy) != 2 for xy in p.pts):
                raise HTTPException(400, "좌표가 잘못되었습니다.")
            pts  = [[round(min(max(x, 0), 1), 5), round(min(max(y, 0), 1), 5)] for x, y in p.pts]
            name = (MY_MATCH_NAME(p.name, names) or MY_CLEAN_NAME(p.name)) if p.name.strip() else ""
            polys.append({"name": name, "pts": pts, "hint": p.hint, "check": p.check})
        ann["polys"] = polys
        MY_WRITE_JSON(path, ann)
    return {"done": MY_IS_DONE(ann), "polys": polys}


#  좌표 자동 생성 다시 하기   POST /admin/batches/{bid}/segment/{img}?conf=0.15
@router.post("/batches/{bid}/segment/{img}")
def ann_segment(bid: str, img: str, conf: float = 0.15):
    MY_ANN_PATH(bid, img)
    data = np.fromfile(str(MY_BATCH_DIR(bid) / "images" / f"{img}.jpg"), np.uint8)
    return {"polys": MY_AUTO_POLYS(cv2.imdecode(data, cv2.IMREAD_COLOR), min(max(conf, 0.05), 0.9))}


@router.delete("/batches/{bid}/image/{img}")
def batch_image_delete(bid: str, img: str):
    with DATA_LOCK:
        path = MY_ANN_PATH(bid, img)
        path.unlink()
        (path.parent.parent / "images" / f"{img}.jpg").unlink(missing_ok=True)
    return {"ok": True}


#===============================================================
#  [학습 데이터에 추가]  라벨이 끝난 사진만 food_add/images, labels, data.yaml 로
#  POST /admin/batches/{bid}/commit   {"new_names": [화면에서 확인한 신규 라벨]}
#===============================================================
class CommitReq(BaseModel):
    new_names: List[str] = []


def MY_LABEL_IDS(split):
    return {p.stem: [int(line.split()[0]) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]
            for p in (ADD_DIR / "labels" / split).glob("*.txt")}


@router.post("/batches/{bid}/commit")
def batch_commit(bid: str, req: CommitReq):
    path = MY_BATCH_DIR(bid)
    with DATA_LOCK:
        info = MY_BATCH_INFO(path, detail=True)
        if not info["done_cnt"]:
            raise HTTPException(400, "라벨이 끝난 사진이 없습니다.")
        new_names = [n["name"] for n in info["new_names"]]
        if set(new_names) != set(req.new_names):    # 신규 클래스는 관리자가 확인한 것만 추가
            raise HTTPException(409, "신규 라벨 목록이 바뀌었습니다. 다시 확인해 주세요.")

        # ------------------------ [1] 신규 클래스를 맨 뒤 번호로 추가 ---------------
        names = MY_GET_NAMES()
        for n in new_names:
            if not MY_MATCH_NAME(n, names):
                names.append(n)
        MY_SAVE_NAMES(names)
        id_of = {MY_NAME_KEY(n): i for i, n in enumerate(names)}
        TRAY  = id_of["tray"]

        # ------------------------ [2] train / val 나누기 : 모든 음식이 train 에 먼저 들어가게 ---------------
        done = {}
        for item in info["items"]:
            if item["done"]:
                polys = MY_READ_JSON(path / "ann" / f"{item['img']}.json")["polys"]
                done[item["img"]] = [(id_of[MY_NAME_KEY(MY_MATCH_NAME(p["name"], names))], p["pts"]) for p in polys]
        train_cnt = Counter(c for ids in MY_LABEL_IDS("train").values() for c in set(ids))
        train_cnt.update(c for rows in done.values() for c in {r[0] for r in rows})
        val_set, val_limit = set(), round(len(done) * VAL_RATIO)
        for img in sorted(done):    # 이름이 md5 라서 순서가 무작위
            ids = {r[0] for r in done[img]} - {TRAY}
            if len(val_set) < val_limit and all(train_cnt[c] >= 4 for c in ids):
                val_set.add(img)
                train_cnt.subtract(ids)

        # ------------------------ [3] 사진, 라벨 저장 ---------------
        for s in ("train", "val"):
            (ADD_DIR / "images" / s).mkdir(parents=True, exist_ok=True)
            (ADD_DIR / "labels" / s).mkdir(parents=True, exist_ok=True)
        for img, rows in done.items():
            split = "val" if img in val_set else "train"
            text  = "\n".join(f"{c} " + " ".join(f"{v:.5f}" for xy in pts for v in xy) for c, pts in rows)
            MY_WRITE_TEXT(ADD_DIR / "labels" / split / f"{img}.txt", text)
            shutil.move(str(path / "images" / f"{img}.jpg"), str(ADD_DIR / "images" / split / f"{img}.jpg"))
            (path / "ann" / f"{img}.json").unlink()
        left = info["img_cnt"] - len(done)
        if not left:
            shutil.rmtree(path)
    return {"add_cnt": len(done), "val_cnt": len(val_set), "new_names": new_names, "left_cnt": left}


#===============================================================
#  [클래스 목록]
#===============================================================
@router.get("/classes")
def class_list():
    names      = MY_GET_NAMES()
    train, val = (Counter(c for ids in MY_LABEL_IDS(s).values() for c in ids) for s in ("train", "val"))
    service_nc = len(step10.BEST_MODEL.names)
    merged     = MY_LABEL_FIX()["merged"]
    return {"classes": [{
        "id": i, "name": n, "is_new": i >= len(BASE_NAMES), "in_service": i < service_nc, "can_rename": i >= len(BASE_NAMES)
        , "train": train[i], "val": val[i]
    } for i, n in enumerate(names) if i not in merged]
        , "merged": [{"id": i, "name": names[i], "to_id": t, "to_name": names[t]} for i, t in sorted(merged.items()) if i < len(names)]}


class RenameReq(BaseModel):
    name  : str
    merge : bool = False     # 이미 있는 라벨 이름이면 그 라벨로 합치기 (화면에서 확인한 경우만 true)


#  신규 라벨 이름 수정 (기존 0~81번은 수정 불가)
#   - 없는 이름   : 번호는 그대로 두고 이름만 수정
#   - 이미 있는 이름 : 추가한 라벨을 그 번호로 모두 옮기고, 오타 번호는 더 이상 쓰지 않음
@router.post("/classes/{class_id}/rename")
def class_rename(class_id: int, req: RenameReq):
    with TRAIN_LOCK, DATA_LOCK:
        names = MY_GET_NAMES()
        fix   = MY_LABEL_FIX()
        if not len(BASE_NAMES) <= class_id < len(names) or class_id in fix["merged"]:
            raise HTTPException(400, "신규로 추가한 라벨만 이름을 바꿀 수 있습니다.")
        if MY_RUNNING(MY_JOBS()):
            raise HTTPException(409, "학습 중에는 라벨을 바꿀 수 없습니다. 학습이 끝난 뒤 다시 시도하세요.")
        old_name = names[class_id]
        new_name = MY_CLEAN_NAME(req.name)
        target   = MY_MATCH_NAME(new_name, names)
        to_id    = names.index(target) if target else class_id

        if to_id != class_id:
            # ------------------------ [1] 이미 있는 라벨 : 합치기 ---------------
            if names[to_id] == "tray":
                raise HTTPException(400, "식판(tray) 라벨로는 합칠 수 없습니다.")
            if not req.merge:
                raise HTTPException(409, f"이미 있는 라벨입니다 : {to_id}번 {target}. 합치려면 확인이 필요합니다.")
            new_name = target
            for path in (ADD_DIR / "labels").glob("*/*.txt"):
                rows = [line.split(maxsplit=1) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
                if any(int(r[0]) == class_id for r in rows):
                    MY_WRITE_TEXT(path, "\n".join(f"{to_id if int(r[0]) == class_id else r[0]} {r[1]}" for r in rows))
            fix["merged"] = {k: to_id if v == class_id else v for k, v in fix["merged"].items()}
            fix["merged"][class_id] = to_id
            # 아직 학습에 쓰지 않은 맨 뒤 번호는 목록에서 완전히 제거 (학습에 쓴 번호는 모델과 맞아야 하므로 비워둠)
            while len(names) > MY_TRAINED_NC() and len(names) - 1 in fix["merged"]:
                fix["merged"].pop(len(names) - 1)
                names.pop()
        else:
            # ------------------------ [2] 없는 이름 : 이름만 수정 ---------------
            old_list = fix["old_names"].setdefault(class_id, [])
            if old_name not in old_list:
                old_list.append(old_name)
            names[class_id] = new_name

        MY_WRITE_JSON(ADD_DIR / "label_fix.json", fix)
        MY_SAVE_NAMES(names)

        # ------------------------ [3] 아직 추가하지 않은 업로드의 라벨 이름도 함께 수정 ---------------
        fix_name = lambda n: new_name if n and MY_NAME_KEY(n) == MY_NAME_KEY(old_name) else n
        for path in PENDING_DIR.glob("*/ann/*.json"):
            ann = MY_READ_JSON(path)
            if any(fix_name(p["name"]) != p["name"] for p in ann["polys"] or []):
                for p in ann["polys"]:
                    p["name"] = fix_name(p["name"])
                MY_WRITE_JSON(path, ann)
        for path in PENDING_DIR.glob("*/batch.json"):
            batch = MY_READ_JSON(path)
            batch["targets"] = list(dict.fromkeys(fix_name(n) for n in batch["targets"]))
            if batch.get("class_map"):
                batch["class_map"] = {k: fix_name(v) for k, v in batch["class_map"].items()}
            MY_WRITE_JSON(path, batch)
        step10.BEST_MODEL.set_show_names()
    return {"ok": True, "merged_to": to_id if to_id != class_id else None, "name": new_name}


#===============================================================
#  [추가학습]  runs/add_train/<job_id>/ job.json, status.json
#===============================================================
def MY_IS_ALIVE(job):
    try:
        p = psutil.Process(job["pid"])
        return p.is_running() and abs(p.create_time() - job["pid_time"]) < 2 and p.status() != psutil.STATUS_ZOMBIE
    except (psutil.Error, KeyError):
        return False


def MY_JOB_INFO(path):
    job    = MY_READ_JSON(path / "job.json")
    alive  = MY_IS_ALIVE(job)
    status = MY_READ_JSON(path / "status.json") or {"state": "prepare"}
    if status["state"] in ("prepare", "train", "compare") and not alive:
        status = MY_READ_JSON(path / "status.json") or status    # 방금 끝난 경우 한 번 더 확인
        if status["state"] in ("prepare", "train", "compare"):
            status = {**status, "state": "cancel" if (path / "cancel").exists() else "fail"
                      , "message": "학습을 중지했습니다." if (path / "cancel").exists() else "학습 프로그램이 중간에 종료되었습니다. train.log 를 확인하세요."}
    return {
        "job_id": path.name, "created_at": job["created_at"], "from_model": job["from_model"], "nc": len(job["names"])
        , "param": {k: job.get(k) for k in ("epochs", "freeze", "review_cnt", "val_cnt", "batch", "lr")}
        , "add_cnt": job["add_cnt"], "new_names": job["names"][job["from_nc"]:], **status
    }


def MY_JOBS():
    return [MY_JOB_INFO(p.parent) for p in sorted(RUN_DIR.glob("*/job.json"), reverse=True)]


def MY_RUNNING(jobs):
    return next((j for j in jobs if j["state"] in ("prepare", "train", "compare")), None)


@router.get("/train/summary")
def train_summary():
    names   = MY_GET_NAMES()
    train, val = MY_LABEL_IDS("train"), MY_LABEL_IDS("val")
    tray    = names.index("tray")
    jobs    = MY_JOBS()
    service = MY_READ_JSON(SERVICE_FILE) or {}
    model   = step10.BEST_MODEL
    learned = 0 if model.model_id == "base" else MY_READ_JSON(RUN_DIR / model.model_id / "job.json")["add_cnt"]
    return {
        "service": {"model_id": model.model_id, "nc": len(model.names), "applied_at": service.get("applied_at")
                    , "path": model.weights.relative_to(BASE_DIR).as_posix() if model.weights.is_relative_to(BASE_DIR) else model.weights.name}
        , "img_cnt": len(train) + len(val), "train_cnt": len(train), "val_cnt": len(val)
        , "label_cnt": sum(c != tray for ids in [*train.values(), *val.values()] for c in ids)
        , "base_nc": len(BASE_NAMES), "new_nc": len(names) - len(BASE_NAMES) - len(MY_LABEL_FIX()["merged"])
        , "wait_cnt": max(len(train) + len(val) - learned, 0)     # 서비스 모델이 아직 배우지 않은 사진
        , "base_train_cnt": sum(1 for _ in (BASE_DATA / "images" / "train").glob("*.*"))
        , "base_val_cnt": sum(1 for _ in (BASE_DATA / "images" / "val").glob("*.*"))
        , "jobs": jobs, "running": MY_RUNNING(jobs)
    }


class TrainReq(BaseModel):
    epochs     : int   = Field(10, ge=1, le=200)
    freeze     : int   = Field(10, ge=0, le=22)             # 앞에서부터 고정할 레이어 수 (마지막 23번째는 분류기라 고정 불가)
    review_cnt : int   = Field(200, ge=50, le=100000)       # 기존 학습 사진 중 복습할 사진 수
    val_cnt    : int   = Field(80, ge=20, le=100000)        # 기존 검증 사진 중 비교에 쓸 사진 수
    batch      : int   = Field(8, ge=2, le=32)
    lr         : float = Field(0.0001, ge=0.000001, le=0.01)


@router.post("/train/start")
def train_start(req: TrainReq):
    with TRAIN_LOCK, DATA_LOCK:
        if MY_RUNNING(MY_JOBS()):
            raise HTTPException(409, "이미 학습이 진행 중입니다.")
        names   = MY_GET_NAMES()
        service = step10.BEST_MODEL
        add_cnt = sum(1 for _ in (ADD_DIR / "images").glob("*/*.jpg"))
        if not any((ADD_DIR / "images" / "train").glob("*.jpg")):
            raise HTTPException(400, "추가된 사진이 없습니다. 먼저 사진을 학습 데이터에 추가하세요.")
        if not MY_SAME_CLASSES(service.names, names):
            raise HTTPException(409, "클래스 목록이 현재 모델과 이어지지 않아 학습할 수 없습니다.")

        job_id  = f"add_{datetime.now():%Y%m%d_%H%M%S}"
        job_dir = RUN_DIR / job_id
        job_dir.mkdir(parents=True)
        job = {
            "created_at": f"{datetime.now():%Y-%m-%d %H:%M}"
            , "from_model": service.model_id, "from_nc": len(service.names), "weights": str(service.weights)
            , "names": names, "add_dir": str(ADD_DIR), "base_dir": str(BASE_DATA), "add_cnt": add_cnt
            , "epochs": req.epochs, "review_cnt": req.review_cnt, "val_cnt": req.val_cnt
            , "freeze": req.freeze, "batch": req.batch, "lr": req.lr
            , "old_names": MY_LABEL_FIX()["old_names"]
        }
        MY_WRITE_JSON(job_dir / "job.json", job)
        # 서버와 분리된 프로세스 : 학습 중에도 분석 서비스는 계속 동작, 서버를 재시작해도 학습은 계속됨
        flags = subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
        with open(job_dir / "train.log", "wb") as log:
            proc = subprocess.Popen([sys.executable, str(TRAIN_FILE), str(job_dir)], cwd=job_dir, stdin=subprocess.DEVNULL
                                    , stdout=log, stderr=subprocess.STDOUT, creationflags=flags
                                    , env={**os.environ, "PYTHONIOENCODING": "utf-8"})
        job.update(pid=proc.pid, pid_time=psutil.Process(proc.pid).create_time())
        MY_WRITE_JSON(job_dir / "job.json", job)
    return {"job_id": job_id}


@router.post("/train/{job_id}/cancel")
def train_cancel(job_id: str):
    path = RUN_DIR / MY_CHECK_ID(job_id)
    job  = MY_READ_JSON(path / "job.json")
    if not job or not MY_IS_ALIVE(job):
        raise HTTPException(400, "진행 중인 학습이 아닙니다.")
    (path / "cancel").touch()
    parent = psutil.Process(job["pid"])
    for p in parent.children(recursive=True) + [parent]:
        try:
            p.kill()
        except psutil.Error:
            pass
    return {"ok": True}


#===============================================================
#  [모델 적용]  관리자가 확인한 경우에만 교체
#  POST /admin/models/apply   {"model_id": "add_...", "current_id": "base", "confirm": true}
#===============================================================
class ApplyReq(BaseModel):
    model_id   : str
    current_id : str            # 화면에 보이던 현재 모델 (그 사이 다른 관리자가 바꿨는지 확인)
    confirm    : bool = False


@router.post("/models/apply")
def model_apply(req: ApplyReq):
    if req.confirm is not True:
        raise HTTPException(400, "모델 교체는 확인이 필요합니다.")
    model_id = MY_CHECK_ID(req.model_id)
    with TRAIN_LOCK:
        if req.current_id != step10.BEST_MODEL.model_id:
            raise HTTPException(409, "현재 모델이 이미 바뀌었습니다. 새로고침 후 다시 확인하세요.")
        if model_id != "base":
            if not (RUN_DIR / model_id / "job.json").exists() or MY_JOB_INFO(RUN_DIR / model_id)["state"] != "done":
                raise HTTPException(400, "학습과 비교가 끝난 모델만 적용할 수 있습니다.")
        if not MY_WEIGHTS(model_id).exists():
            raise HTTPException(404, "모델 파일이 없습니다.")
        new_model = MyServiceModel(model_id, MY_WEIGHTS(model_id))
        if not MY_SAME_CLASSES(new_model.names, MY_GET_NAMES()):
            raise HTTPException(409, "모델의 클래스 번호가 현재 목록과 달라 적용할 수 없습니다.")
        new_model.predict(source=np.zeros((640, 640, 3), np.uint8), save=False, verbose=False)    # 실제로 동작하는지 확인
        service = MY_READ_JSON(SERVICE_FILE) or {"history": []}
        now     = f"{datetime.now():%Y-%m-%d %H:%M}"
        service["history"].append({"from": req.current_id, "to": model_id, "at": now})
        MY_WRITE_JSON(SERVICE_FILE, {**service, "model_id": model_id, "applied_at": now})
        with step10.YOLO_LOCK:
            step10.BEST_MODEL = new_model
    return {"ok": True, "model_id": model_id}


#===============================================================
#  [식단메뉴]  NEIS API : 학교 검색, 기간별 메뉴 누계
#===============================================================
def MY_NEIS_API_CALL(service, **params):
    """NEIS 개방 API 호출 → row 리스트. 여러 페이지면 모두 이어 붙임."""
    rows, page = [], 1
    while True:
        q = {"KEY": os.getenv("NEIS_API_KEY"), "Type": "json", "pIndex": page, "pSize": 1000, **params}
        try:
            res = requests.get(f"https://open.neis.go.kr/hub/{service}", params=q, timeout=20)
            res.raise_for_status()
            data = res.json()
        except (requests.RequestException, ValueError) as e:
            print("[NEIS 오류]", type(e).__name__)    # 주소에 인증키가 있으므로 상세 내용은 출력하지 않음
            raise HTTPException(502, "NEIS 서버에 연결하지 못했습니다. 잠시 후 다시 시도하세요.")
        if service not in data:
            result = data.get("RESULT", {})
            if result.get("CODE") == "INFO-200":    # 데이터 없음
                return rows
            raise HTTPException(502, f"NEIS 오류 : {result.get('MESSAGE', '알 수 없음')}")
        body  = data[service][1]["row"]
        rows += body
        if len(rows) >= data[service][0]["head"][0]["list_total_count"] or not body:
            return rows
        page += 1


@router.get("/neis/schools")
def neis_schools(name: str):
    if len(name.strip()) < 2:
        raise HTTPException(400, "학교 이름을 2글자 이상 입력하세요.")
    rows = MY_NEIS_API_CALL("schoolInfo", SCHUL_NM=name.strip())
    return {"schools": [{"office": r["ATPT_OFCDC_SC_CODE"], "code": r["SD_SCHUL_CODE"], "name": r["SCHUL_NM"]
                         , "kind": r["SCHUL_KND_SC_NM"], "addr": r["ORG_RDNMA"]} for r in rows[:50]]}


def MY_CLEAN_DISH(dish):
    """'(석)쇠고기미역국* (5.6.16)' → '쇠고기미역국'"""
    dish = re.sub(r"\([\d.,\s]*\)", "", dish)                 # 알레르기 번호
    dish = re.sub(r"^\s*[\(\[<](조|중|석|완|수제|친환경|유기농)[\)\]>]", "", dish)
    dish = re.sub(r"[\d.]+\s*$", "", dish)                     # 괄호 없는 알레르기 번호
    dish = re.sub(r"[^0-9A-Za-z가-힣ㆍ·()/&,\- ]", " ", dish)
    return re.sub(r"\s+", " ", dish).strip(" -.,/&")[:30]


@router.get("/neis/menus")
def neis_menus(office: str, code: str, start: str, end: str, meal: str = "2"):
    MY_CHECK_ID(office), MY_CHECK_ID(code)
    try:
        d1, d2 = datetime.strptime(start, "%Y-%m-%d"), datetime.strptime(end, "%Y-%m-%d")
    except ValueError:
        raise HTTPException(400, "날짜를 확인하세요.")
    if not 0 <= (d2 - d1).days <= 800 or meal not in ("", "1", "2", "3"):
        raise HTTPException(400, "시작일과 종료일을 확인하세요. (최대 2년)")
    param = {"MMEAL_SC_CODE": meal} if meal else {}
    rows  = MY_NEIS_API_CALL("mealServiceDietInfo", ATPT_OFCDC_SC_CODE=office, SD_SCHUL_CODE=code
                             , MLSV_FROM_YMD=f"{d1:%Y%m%d}", MLSV_TO_YMD=f"{d2:%Y%m%d}", **param)
    cnt, last = Counter(), {}
    for r in rows:
        for dish in {MY_CLEAN_DISH(d) for d in re.split(r"<br\s*/?>", r["DDISH_NM"])} - {""}:
            cnt[dish] += 1
            last[dish] = max(last.get(dish, ""), r["MLSV_YMD"])
    names   = MY_GET_NAMES()
    match   = {d: MY_MATCH_NAME(d, names) for d in cnt}
    similar = MY_SIMILAR([d for d in cnt if not match[d]], names)
    return {"meal_cnt": len(rows), "menus": [{
        "name": d, "cnt": c, "last": f"{last[d][:4]}-{last[d][4:6]}-{last[d][6:]}"
        , "label": match[d], "similar": similar.get(d)
    } for d, c in cnt.most_common()]}


MY_LOAD_SERVICE_MODEL()
app.include_router(router)

if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=9992)
