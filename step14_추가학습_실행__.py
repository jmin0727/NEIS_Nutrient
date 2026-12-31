#===============================================================
#  step14. 추가학습 실행기 (step12 서버가 별도 프로세스로 실행, 직접 실행하지 않음)
#  - 현재 서비스 모델 + (추가 데이터 전체 + 기존 데이터 일부) 로 이어서 학습
#  - 학습이 끝나면 기존 모델과 새 모델을 같은 검증 사진으로 비교만 한다 (모델 교체는 하지 않음)
#  실행 : python step14_추가학습_실행__.py  runs/add_train/<job_id>
#  입력 : job.json      출력 : status.json, train/weights/best.pt
#===============================================================
import json, os, random, sys, time, traceback
from collections import defaultdict
from pathlib import Path

import torch
import yaml

JOB_DIR = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else None
IMG_EXT = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
STATUS  = {}


#===============================================================
#  진행 상태 저장 (서버가 이 파일을 읽어서 화면에 보여줌)
#===============================================================
def MY_STATUS(**kwargs):
    STATUS.update(kwargs, updated_at=time.time())
    tmp = JOB_DIR / "status.tmp"
    tmp.write_text(json.dumps(STATUS, ensure_ascii=False), encoding="utf-8")
    for _ in range(20):    # 서버가 읽는 순간과 겹치면 윈도우에서 잠깐 실패할 수 있음
        try:
            os.replace(tmp, JOB_DIR / "status.json")
            return
        except PermissionError:
            time.sleep(0.05)


def MY_IMAGES(folder):
    folder = Path(folder)
    return sorted(p for p in folder.iterdir() if p.suffix.lower() in IMG_EXT) if folder.exists() else []


def MY_CLASS_IDS(img):
    """사진의 라벨 파일에 있는 클래스 번호들 (images 폴더 → labels 폴더)"""
    label = img.parents[2] / "labels" / img.parent.name / f"{img.stem}.txt"
    if not label.exists():
        return set()
    return {int(line.split()[0]) for line in label.read_text(encoding="utf-8").splitlines() if line.strip()}


#===============================================================
#  복습용 사진 고르기 : 모든 기존 클래스가 최소 MIN_PER_CLASS 장씩 들어가게
#===============================================================
def MY_PICK_REVIEW(img_list, limit, min_per_class=8):
    if limit >= len(img_list):
        return img_list
    img_list = img_list[:]
    random.Random(0).shuffle(img_list)
    ids_of   = {img: MY_CLASS_IDS(img) for img in img_list}
    by_class = defaultdict(list)
    for img in img_list:
        for c in ids_of[img]:
            by_class[c].append(img)

    picked, cnt = {}, defaultdict(int)
    for need in range(1, min_per_class + 1):    # 모든 클래스 1장씩 → 2장씩 ... 순서로 채움 (장수가 적어도 골고루)
        for c in sorted(by_class, key=lambda k: len(by_class[k])):    # 사진이 적은 클래스부터
            if len(picked) >= limit:
                return list(picked)
            img = next((i for i in by_class[c] if i not in picked), None) if cnt[c] < need else None
            if img:
                picked[img] = True
                for k in ids_of[img]:
                    cnt[k] += 1
    for img in img_list:    # 남은 자리는 무작위로 채움
        if len(picked) >= limit:
            break
        picked[img] = True
    return list(picked)


#===============================================================
#  기존 클래스 가중치가 그대로 이어졌는지 검사 (이전 학습이 끊기지 않게)
#===============================================================
def MY_CHECK_INHERIT(trainer, src_model, src_names):
    src_head, new_head = src_model.model[-1], trainer.model.model[-1]
    for s, n in zip(src_head.cv3, new_head.cv3):
        a, b = s[-1].weight.detach().cpu().float(), n[-1].weight.detach().cpu().float()
        if not torch.allclose(a, b[:len(src_names)], atol=1e-3):
            raise RuntimeError("기존 클래스 가중치가 이어지지 않아 학습을 중지했습니다.")
    print(f"[확인] 기존 클래스 {len(src_names)}개 가중치 유지 / 전체 클래스 {len(trainer.data['names'])}개")


#===============================================================
#  모델 평가 : 클래스별 마스크 mAP50-95
#===============================================================
def MY_EVAL(weights, data_yaml, batch, names):
    res = MY_OPEN_MODEL(weights, names).val(data=str(data_yaml), batch=batch, workers=0, plots=False, verbose=False
                                 , project=str(JOB_DIR), name="val", exist_ok=True)
    return {res.names[int(c)]: round(float(res.seg.maps[int(c)]), 4) for c in res.seg.ap_class_index}


def MY_OPEN_MODEL(weights, names):
    """모델 열기 : 화면에서 이름을 수정한 라벨은 현재 이름으로 맞춤 (이름으로 가중치를 이어받기 때문)"""
    from ultralytics import YOLO
    model = YOLO(str(weights))
    model.model.names = {i: names[i] for i in range(len(model.model.names))}
    return model


def MY_MEAN(score_dict, keys):
    return round(sum(score_dict.get(k, 0) for k in keys) / len(keys), 4) if keys else None


def MY_COMPARE(old_weights, new_weights, names, old_names, base_val, add_val, batch):
    result  = {"base_cnt": len(base_val), "add_cnt": len(add_val), "class_list": []}
    classes = {}
    for key, img_list in (("base", base_val), ("add", add_val)):
        if not img_list:
            result[f"{key}_old"] = result[f"{key}_new"] = None
            continue
        txt = JOB_DIR / f"val_{key}.txt"
        txt.write_text("\n".join(p.as_posix() for p in img_list), encoding="utf-8")
        cfg = JOB_DIR / f"val_{key}.yaml"
        MY_YAML(cfg, txt, txt, names)
        old, new = MY_EVAL(old_weights, cfg, batch, names), MY_EVAL(new_weights, cfg, batch, names)
        id_set   = set().union(*(MY_CLASS_IDS(p) for p in img_list))
        keys     = [names[c] for c in sorted(id_set)]
        # 기존 모델이 모르는 클래스는 0점으로 계산
        result[f"{key}_old"], result[f"{key}_new"] = MY_MEAN(old, keys), MY_MEAN(new, keys)
        classes[key] = (old, new, keys)

    if "add" in classes:
        old, new, keys = classes["add"]
        for k in keys:
            result["class_list"].append({"name": k, "is_new": k not in old_names, "old": old.get(k, 0) if k in old_names else None, "new": new.get(k, 0)})

    drop = result["base_new"] - result["base_old"]
    gain = (result["add_new"] - result["add_old"]) if add_val else None
    if drop < -0.02:
        verdict, msg = "bad", "기존 음식 인식이 나빠졌습니다. 적용을 권하지 않습니다."
    elif gain is None:
        verdict, msg = "unknown", "추가 사진 중 검증용이 없어 새 음식 성능을 확인하지 못했습니다. 사진을 더 추가해 주세요."
    elif gain > 0.01:
        verdict, msg = "good", "기존 음식 인식은 거의 유지되고 추가한 음식 인식이 좋아졌습니다."
    elif gain < -0.01:
        verdict, msg = "bad", "추가한 음식 인식이 좋아지지 않았습니다. 적용을 권하지 않습니다."
    else:
        verdict, msg = "same", "기존 모델과 차이가 거의 없습니다."
    result.update(verdict=verdict, message=msg)
    return result


def MY_YAML(path, train, val, names):
    path.write_text(yaml.safe_dump({
        "path": JOB_DIR.as_posix()
        , "train": Path(train).as_posix()
        , "val": Path(val).as_posix()
        , "nc": len(names)
        , "names": dict(enumerate(names))
    }, allow_unicode=True, sort_keys=False), encoding="utf-8")


#===============================================================
#  학습
#===============================================================
def main():
    job = json.loads((JOB_DIR / "job.json").read_text(encoding="utf-8"))
    MY_STATUS(state="prepare", epoch=0, epochs=job["epochs"], score_list=[], started_at=time.time())
    from ultralytics import YOLO
    import ultralytics.data.dataset as yolo_dataset
    yolo_dataset.save_dataset_cache_file = lambda prefix, path, x, version: x.update(version=version)    # 기존 데이터 폴더(food_426)에 캐시 파일을 쓰지 않게

    # ------------------------ [1] 학습 데이터 목록 : 추가 전체 + 기존 일부 ---------------
    names     = job["names"]
    add_dir   = Path(job["add_dir"])
    base_dir  = Path(job["base_dir"])
    add_train = MY_IMAGES(add_dir / "images" / "train")
    add_val   = MY_IMAGES(add_dir / "images" / "val")
    base_val  = MY_PICK_REVIEW(MY_IMAGES(base_dir / "images" / "val"), job["val_cnt"])
    review    = MY_PICK_REVIEW(MY_IMAGES(base_dir / "images" / "train"), job["review_cnt"])

    # 추가 사진이 너무 적으면 묻히지 않게 반복해서 넣음 (최대 5번)
    repeat     = min(5, max(1, round(len(review) * 0.3 / len(add_train))))
    train_list = review + add_train * repeat
    (JOB_DIR / "train.txt").write_text("\n".join(p.as_posix() for p in train_list), encoding="utf-8")
    (JOB_DIR / "val.txt").write_text("\n".join(p.as_posix() for p in base_val + add_val), encoding="utf-8")
    MY_YAML(JOB_DIR / "data.yaml", JOB_DIR / "train.txt", JOB_DIR / "val.txt", names)
    MY_STATUS(review_cnt=len(review), add_train_cnt=len(add_train), add_val_cnt=len(add_val), repeat=repeat)

    # ------------------------ [2] 클래스 번호 검사 : 기존 모델의 번호/이름이 앞부분에 그대로 있어야 함 ---------------
    model     = YOLO(job["weights"])
    old_names = [model.names[i] for i in range(len(model.names))]
    if len(old_names) > len(names) or any(o != n and o not in job["old_names"].get(str(i), []) for i, (o, n) in enumerate(zip(old_names, names))):
        raise RuntimeError("클래스 목록이 기존 모델과 이어지지 않습니다. (번호 또는 이름이 바뀜)")
    old_names = names[:len(old_names)]
    model     = MY_OPEN_MODEL(job["weights"], names)
    src_model = YOLO(job["weights"]).model.float()

    # ------------------------ [3] 이어서 학습 ---------------
    t0 = time.time()

    def on_start(trainer):
        MY_CHECK_INHERIT(trainer, src_model, old_names)
        MY_STATUS(state="train")

    def on_epoch(trainer):
        score = float(trainer.metrics.get("metrics/mAP50-95(M)", 0))
        epoch = trainer.epoch + 1
        if len(STATUS["score_list"]) < epoch <= trainer.epochs:    # 마지막에 최종 검증으로 한 번 더 불리는 것은 제외
            MY_STATUS(epoch=epoch, score_list=STATUS["score_list"] + [round(score, 4)]
                      , left_sec=round((time.time() - t0) / epoch * (trainer.epochs - epoch)))

    model.add_callback("on_pretrain_routine_end", on_start)
    model.add_callback("on_fit_epoch_end", on_epoch)
    model.train(
        data=str(JOB_DIR / "data.yaml")
        , epochs=job["epochs"]
        , batch=job["batch"]
        , imgsz=640
        , workers=0
        , optimizer="AdamW"
        , lr0=job["lr"]         # 이어서 학습이므로 작게 (0.0005, 0.0002 는 기존 음식 점수가 더 많이 떨어졌음)
        , lrf=0.05
        , warmup_epochs=1
        , warmup_bias_lr=0.0    # 기본값 0.1 은 이어서 학습할 때 기존 클래스 점수를 크게 망가뜨림
        , freeze=job["freeze"]  # 특징을 뽑는 앞부분은 고정
        , patience=15
        , close_mosaic=max(1, min(10, job["epochs"] // 3))
        , degrees=10
        , copy_paste=0.3
        , seed=0
        , project=str(JOB_DIR)
        , name="train"
        , exist_ok=True
        , plots=False
    )
    new_weights = JOB_DIR / "train" / "weights" / "best.pt"
    del model, src_model
    torch.cuda.empty_cache()

    # ------------------------ [4] 기존 모델과 비교 ---------------
    MY_STATUS(state="compare", left_sec=None)
    compare = MY_COMPARE(job["weights"], new_weights, names, old_names, base_val, add_val, job["batch"])
    MY_STATUS(state="done", compare=compare, finished_at=time.time())


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        traceback.print_exc()
        msg = "GPU 메모리가 부족합니다. 다른 프로그램을 끄고 다시 시도하세요." if "out of memory" in str(e).lower() else f"{type(e).__name__} : {e}"
        MY_STATUS(state="fail", message=msg[:300], finished_at=time.time())
        sys.exit(1)
