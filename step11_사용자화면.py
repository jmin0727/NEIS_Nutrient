#===============================================================
#  step11. 사용자 화면 (Flask, 포트 7799)
#  - 챗봇(식판 사진 분석) / 월별 캘린더 / 기간별 레포트
#  - step9_카카오로그인__.py 의 로그인 기능을 그대로 가져와서 화면만 추가 (step9 는 수정하지 않음)
#
#  실행 1 : python step10_FastAPI_영양소분석__.py   (분석 서버 9992)
#  실행 2 : python step11_사용자화면__.py           (step9 대신 실행)
#  화면   : http://localhost:7799
#===============================================================
import json, os, re, uuid
from datetime import date, datetime, timedelta
from typing import List

import anthropic
import cv2
import numpy as np
import requests
from dotenv import load_dotenv
from flask import abort, jsonify, render_template, request, send_from_directory
from pydantic import BaseModel, Field
from sqlalchemy import (BigInteger, Column, DateTime, Float, Identity, Index, Integer
                        , String, Table, Text, insert, select)

from step9_카카오로그인 import BASE_DIR, MY_LOGIN_REQUIRED, app, engine, metadata

load_dotenv(BASE_DIR / "api.env")

#===============================================================
#  세팅 정보
#===============================================================
FAST_API_BASE_URL = "http://127.0.0.1:9992"
FAST_API_HEADERS  = {"X-Internal-Key": os.environ["INTERNAL_API_KEY"]}

client = anthropic.Anthropic(timeout=90, max_retries=1)
MODEL      = os.getenv("CLAUDE_MODEL", "claude-opus-5-5")   # 레포트
MODEL_FAST = "claude-haiku-5-5"                             # 챗봇 대화

UPLOAD_DIR = BASE_DIR / "uploads"      # 식판 사진 저장 폴더 (로그인한 본인만 볼 수 있음)
UPLOAD_DIR.mkdir(exist_ok=True)
app.config["MAX_CONTENT_LENGTH"] = 15 * 1024 * 1024

NTR_COLS = ["kcal", "carb", "prot", "fat", "sugar", "sodium", "chol"]

# 식약처 1일 영양성분 기준치 (kcal 은 2,000 기준)
DAILY_STD = {"kcal": 2000, "carb": 324, "prot": 55, "fat": 54, "sugar": 100, "sodium": 2000, "chol": 300}


#===============================================================
#  DB : 식사 기록 테이블 (없으면 자동 생성)
#===============================================================
meal_tbl = Table(
    "meal_log_tbl", metadata
    , Column("meal_id",     Integer, Identity(), primary_key=True)
    , Column("kakao_id",    BigInteger, nullable=False)      # login_user_tbl.kakao_id
    , Column("eaten_at",    DateTime,   nullable=False)      # 사용자가 선택한 날짜 + 사진을 올린 시각
    , Column("img_name",    String(50), nullable=False)      # uploads 폴더의 파일명
    , *[Column(k, Float, nullable=False) for k in NTR_COLS]  # 식사 전체 합계
    , Column("result_json", Text, nullable=False)            # 음식별 상세 결과
    , Index("meal_log_idx", "kakao_id", "eaten_at")
)
metadata.create_all(engine)


def MY_GET_MEALS(kakao_id, start, end):
    """start 이상 end 미만의 식사 기록"""
    with engine.connect() as con:
        rows = con.execute(
            select(meal_tbl)
            .where(meal_tbl.c.kakao_id == kakao_id, meal_tbl.c.eaten_at >= start, meal_tbl.c.eaten_at < end)
            .order_by(meal_tbl.c.eaten_at)
        ).mappings().all()

    meal_list = []
    for row in rows:
        result = json.loads(row["result_json"])
        meal_list.append({
            "meal_id": row["meal_id"]
            , "date": row["eaten_at"].strftime("%Y-%m-%d")
            , "time": row["eaten_at"].strftime("%H:%M")
            , "total": {k: row[k] for k in NTR_COLS}
            , "food_list": result["food_list"]
            , "comment": result["comment"]
            , "corrected": result["corrected"]
        })
    return meal_list


def MY_TODAY():
    return datetime.combine(date.today(), datetime.min.time())


def MY_CHECK_DATE(v_date):
    """식사 날짜 확인 : 값이 없으면 오늘, 형식이 틀리거나 미래면 에러"""
    if not v_date:
        return date.today()
    meal_date = datetime.strptime(v_date, "%Y-%m-%d").date()
    if not date(2000, 1, 1) <= meal_date <= date.today():
        raise ValueError("오늘까지의 날짜만 선택할 수 있습니다.")
    return meal_date


#===============================================================
#  화면 : 챗봇 (첫화면)   http://localhost:7799/user
#         캘린더에서 날짜를 골라 온 경우   http://localhost:7799/user?date=2026-12-25
#===============================================================
@MY_LOGIN_REQUIRED()
def user_chat(user):
    return render_template("user_chat.html", MY_USER=user)

app.view_functions["user_home"] = user_chat    # step9 의 /user 화면을 챗봇으로 교체


#===============================================================
#  화면 : 월별 캘린더   http://localhost:7799/user/calendar
#===============================================================
@app.route("/user/calendar")
@MY_LOGIN_REQUIRED()
def user_calendar(user):
    return render_template("user_calendar.html", MY_USER=user)


#===============================================================
#  [1] 업로드된 식판 사진  --> 1차분석 : FastAPI로 보내서 "YOLO디텍팅, 영양소DB바탕으로 영양소분석"
#                       --> 2차분석 : 멀티모달(Agent 활용해 분석 보정)
#                       --> DB 저장 후 사용자에게 보여주기
#  POST http://localhost:7799/user/analyze   (file=식판사진, date=2026-12-25 또는 생략하면 오늘)
#===============================================================
@app.route("/user/analyze", methods=["POST"])
@MY_LOGIN_REQUIRED()
def user_analyze(user):
    # ------------------------ [0] 저장할 날짜 확인 ---------------
    try:
        meal_date = MY_CHECK_DATE(request.form.get("date"))
    except ValueError:
        return jsonify({"MY_ERROR": "날짜를 확인해 주세요. 오늘까지의 날짜만 선택할 수 있어요."}), 400

    # ------------------------ [1] 사진 축소 (촬영 위치 등 사진 속 개인정보도 함께 제거됨) ---------------
    file = request.files.get("file")
    raw  = file.read() if file else b""
    img  = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR) if raw else None
    if img is None:
        return jsonify({"MY_ERROR": "사진 파일을 읽을 수 없어요. JPG 또는 PNG 사진을 올려주세요."}), 400
    h, w  = img.shape[:2]
    scale = 1568 / max(h, w)
    if scale < 1:
        img = cv2.resize(img, (max(int(w * scale), 1), max(int(h * scale), 1)), interpolation=cv2.INTER_AREA)
    _, buf    = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 90])
    img_bytes = buf.tobytes()

    # ------------------------ [2] FastAPI 로 분석 요청 ---------------
    try:
        res = requests.post(
            f"{FAST_API_BASE_URL}/api/analyze"
            , files={"file": ("tray.jpg", img_bytes, "image/jpeg")}
            , headers=FAST_API_HEADERS
            , timeout=200
        )
    except requests.RequestException as e:
        print("[분석 서버 연결 오류]", type(e).__name__)
        return jsonify({"MY_ERROR": "분석 서버에 연결하지 못했어요. 잠시 후 다시 시도해 주세요."}), 502
    if not res.ok:
        print("[분석 서버 오류]", res.status_code, res.text[:300])
        return jsonify({"MY_ERROR": "지금은 분석할 수 없어요. 잠시 후 다시 시도해 주세요."}), 502

    result = res.json()
    if not result["is_food"]:
        return jsonify({"MY_ERROR": "사진에서 음식을 찾지 못했어요. 식판이 잘 보이게 다시 찍어주세요."}), 422

    # ------------------------ [3] 사진, 분석 결과 DB 저장(meal_log_tbl) ---------------
    img_name = f"{uuid.uuid4().hex}.jpg"
    (UPLOAD_DIR / img_name).write_bytes(img_bytes)
    try:
        with engine.begin() as con:
            con.execute(insert(meal_tbl).values(
                kakao_id=user["kakao_id"]
                , eaten_at=datetime.combine(meal_date, datetime.now().time().replace(microsecond=0))
                , img_name=img_name
                , result_json=json.dumps(result, ensure_ascii=False)
                , **result["total"]
            ))
    except Exception:
        (UPLOAD_DIR / img_name).unlink(missing_ok=True)    # DB 저장 실패 시 사진만 남지 않게
        raise
    result["meal_date"] = f"{meal_date:%Y-%m-%d}"
    return jsonify(result)


#===============================================================
#  [2] 챗봇 대화 (툴 사용 에이전트 루프)
#  POST http://localhost:7799/user/chat   {"MY_MSG_HISTORY": [{"role": "user", "content": "..."}]}
#===============================================================
TOOLS = [
    {
        "name": "MY_CALL_TOOL_GET_MEALS"  # ------ 캘린더(사용자 식단) 분석 툴
        , "description": "사용자가 저장한 식사 기록(음식, 영양소)을 기간으로 조회한다. 오늘, 어제, 이번 주에 먹은 것을 물으면 반드시 사용한다."
        , "input_schema": {
            "type": "object"
            , "properties": {
                "start_date": {"type": "string", "description": "시작일 YYYY-MM-DD"}
                , "end_date": {"type": "string", "description": "종료일 YYYY-MM-DD (이 날짜 포함)"}
            }
            , "required": ["start_date", "end_date"]
        }
    }
    , {
        "name": "MY_CALL_TOOL_FIND_FOOD"  # ------ 1차 영양소 분석(식약처DB 기준) 툴
        , "description": "식약처DB에서 음식의 100g당 영양소와 1회 제공량(g)을 찾는다. 특정 음식의 칼로리나 영양소를 물으면 반드시 사용한다."
        , "input_schema": {
            "type": "object"
            , "properties": {"food_name": {"type": "string", "description": "음식명 예) 김치찌개"}}
            , "required": ["food_name"]
        }
    }
    , {
        "name": "MY_CALL_TOOL_SET_DATE"  # ------ 날짜 지정 후 식판사진 업로드 툴
        , "description": "앞으로 올릴 식판 사진을 저장할 날짜를 바꾼다. 사용자가 어제나 특정 날짜에 먹은 식판 사진을 올리겠다고 하면 반드시 사용한다. 미래 날짜는 안 된다."
        , "input_schema": {
            "type": "object"
            , "properties": {"meal_date": {"type": "string", "description": "식사 날짜 YYYY-MM-DD"}}
            , "required": ["meal_date"]
        }
    }
]


def MY_EXECUTE_TOOL(name, input_dict, kakao_id):    # kakao_id 는 모델이 아니라 로그인 세션 값
    if name == "MY_CALL_TOOL_GET_MEALS":
        start = datetime.strptime(input_dict["start_date"], "%Y-%m-%d")
        end   = datetime.strptime(input_dict["end_date"], "%Y-%m-%d") + timedelta(days=1)
        if (end - start).days > 92:
            raise ValueError("조회 기간은 최대 3개월입니다.")
        meals = MY_GET_MEALS(kakao_id, start, end)
        return [{"date": m["date"], "time": m["time"], "total": m["total"]
                 , "foods": [f"{f['name']} {f['grams']}g" for f in m["food_list"]]} for m in meals]
    if name == "MY_CALL_TOOL_FIND_FOOD":
        res = requests.get(f"{FAST_API_BASE_URL}/api/food", params={"name": input_dict["food_name"]}
                           , headers=FAST_API_HEADERS, timeout=20)
        res.raise_for_status()
        return res.json()
    if name == "MY_CALL_TOOL_SET_DATE":
        return {"meal_date": f"{MY_CHECK_DATE(input_dict['meal_date']):%Y-%m-%d}"}
    raise ValueError(f"없는 툴 : {name}")


def MY_TEXT(res):
    return "".join(c.text for c in res.content if c.type == "text")


def MY_AGENT_LOOP(message_history, kakao_id, max_turns=5):
    system = (
        "너는 카카오톡 챗봇 '영양소분석 도우미'이다. 식사와 영양에 대한 질문에 쉬운 말로 200자 이내로 친절하게 답한다. "
        "채팅창에 그대로 보이므로 마크다운 기호를 쓰지 않는다. 기록이나 수치는 툴 결과만 사용하고 지어내지 않는다. "
        "질병 진단이나 치료는 의사와 상담하라고 안내한다. "
        "사진을 저장할 날짜를 바꿨으면 바꾼 날짜를 알려주고 사진을 올려달라고 한다. "
        f"오늘 날짜는 {date.today():%Y-%m-%d} ({'월화수목금토일'[date.today().weekday()]}요일) 이다."
    )
    v_date = None    # 대화로 바꾼 저장 날짜 (안 바꿨으면 None)
    for turn in range(max_turns):
        res = client.messages.create(
            model=MODEL_FAST
            , max_tokens=4000
            , system=system
            , messages=message_history
            , tools=TOOLS
        )
        #---------- 툴이 필요 없으면 최종 답변
        if res.stop_reason != "tool_use":
            return MY_TEXT(res), v_date

        #---------- 툴 실행 결과를 모두 모아 user 메시지 1개로 보낸다
        message_history.append({"role": "assistant", "content": res.content})
        tool_res_list = []
        for b in res.content:
            if b.type != "tool_use":
                continue
            try:
                result = MY_EXECUTE_TOOL(b.name, b.input, kakao_id)
                if b.name == "MY_CALL_TOOL_SET_DATE":
                    v_date = result["meal_date"]
                out    = json.dumps(result, ensure_ascii=False)
                is_err = False
            except Exception as e:
                print("[툴 오류]", b.name, repr(e))
                out    = f"Error: {type(e).__name__}"
                is_err = True
            tool_res_list.append({"type": "tool_result", "tool_use_id": b.id, "content": out, "is_error": is_err})
        message_history.append({"role": "user", "content": tool_res_list})
    return "", v_date


@app.route("/user/chat", methods=["POST"])
@MY_LOGIN_REQUIRED()
def user_chat_send(user):
    Q_dict = request.get_json(silent=True)
    msg_history = Q_dict.get("MY_MSG_HISTORY") if isinstance(Q_dict, dict) else None
    if not isinstance(msg_history, list) or not msg_history:
        return jsonify({"MY_ERROR": "질문을 입력하세요"}), 400

    # 브라우저가 보낸 값이므로 형식을 확인하고 최근 20개만 사용
    clean_history = []
    for m in msg_history[-20:]:
        if (not isinstance(m, dict) or m.get("role") not in ("user", "assistant")
                or not isinstance(m.get("content"), str) or not m["content"].strip()):
            return jsonify({"MY_ERROR": "잘못된 요청입니다."}), 400
        clean_history.append({"role": m["role"], "content": m["content"][:2000]})
    while clean_history and clean_history[0]["role"] != "user":    # 첫 메시지는 user 여야 함
        clean_history.pop(0)
    if not clean_history or clean_history[-1]["role"] != "user":
        return jsonify({"MY_ERROR": "질문을 입력하세요"}), 400

    try:
        reply, v_date = MY_AGENT_LOOP(clean_history, user["kakao_id"])
    except anthropic.APIError as e:
        print("[챗봇 오류]", type(e).__name__, str(e)[:300])
        return jsonify({"MY_ERROR": "지금은 답변할 수 없어요. 잠시 후 다시 시도해 주세요."}), 502
    return jsonify({"MY_REPLY": reply or "답변을 만들지 못했어요. 다르게 질문해 주세요.", "MY_DATE": v_date})


#===============================================================
#  [3] 캘린더 데이터, 사진
#  GET http://localhost:7799/user/meals?month=2026-12
#  GET http://localhost:7799/user/image/1
#===============================================================
@app.route("/user/meals")
@MY_LOGIN_REQUIRED()
def user_meals(user):
    v_month = request.args.get("month", "")
    if not re.fullmatch(r"20\d\d-(0[1-9]|1[0-2])", v_month):
        return jsonify({"MY_ERROR": "month 형식은 YYYY-MM 입니다."}), 400
    start = datetime.strptime(v_month, "%Y-%m")
    end   = (start + timedelta(days=32)).replace(day=1)    # 다음 달 1일
    return jsonify({"MY_MEALS": MY_GET_MEALS(user["kakao_id"], start, end)})


@app.route("/user/image/<int:meal_id>")
@MY_LOGIN_REQUIRED()
def user_image(user, meal_id):
    with engine.connect() as con:
        img_name = con.execute(
            select(meal_tbl.c.img_name)
            .where(meal_tbl.c.meal_id == meal_id, meal_tbl.c.kakao_id == user["kakao_id"])    # 본인 사진만
        ).scalar()
    if img_name is None:
        abort(404)
    return send_from_directory(UPLOAD_DIR, img_name)


#===============================================================
#  [4] 기간별 영양소 분석 레포트
#  POST http://localhost:7799/user/report   {"days": 7}  또는  {"days": 30}
#===============================================================
class MyReportClass(BaseModel):
    summary     : str       = Field(description="기간 전체 요약. 2~3문장")
    good_list   : List[str] = Field(description="잘하고 있는 점 1~3개")
    bad_list    : List[str] = Field(description="주의할 점 1~3개")
    advice_list : List[str] = Field(description="바로 실천할 수 있는 권고안 3개. 음식 예시 포함")


@app.route("/user/report", methods=["POST"])
@MY_LOGIN_REQUIRED()
def user_report(user):
    Q_dict = request.get_json(silent=True)
    v_days = Q_dict.get("days") if isinstance(Q_dict, dict) else None
    if v_days not in (7, 30):
        return jsonify({"MY_ERROR": "기간은 7일 또는 30일만 가능합니다."}), 400

    # ------------------------ [1] 기간 집계 (숫자 계산은 코드로) ---------------
    start = MY_TODAY() - timedelta(days=v_days - 1)    # 오늘 포함
    meals = MY_GET_MEALS(user["kakao_id"], start, MY_TODAY() + timedelta(days=1))
    if not meals:
        return jsonify({"MY_ERROR": "이 기간에 저장된 식사 기록이 없어요."}), 404

    # 하루 세 끼를 모두 올리지 않을 수 있으므로 "한 끼 평균"을 "1일 기준치의 1/3"과 비교
    avg_list = []
    for k in NTR_COLS:
        avg = sum(m["total"][k] for m in meals) / len(meals)
        std = DAILY_STD[k] / 3
        avg_list.append({"key": k, "avg": round(avg, 1), "std": round(std, 1), "percent": round(avg / std * 100)})

    result = {
        "period": f"{start:%Y-%m-%d} ~ {date.today():%Y-%m-%d}"
        , "meal_cnt": len(meals)
        , "day_cnt": len({m["date"] for m in meals})
        , "avg_list": avg_list
    }

    # ------------------------ [2] claude 요약, 권고안 ---------------
    param = {
        **result
        , "단위": "kcal=kcal, carb/prot/fat/sugar=g, sodium/chol=mg"
        , "meals": [{"date": m["date"], "foods": [f["name"] for f in m["food_list"]]} for m in meals]
    }
    try:
        res = client.messages.parse(
            model=MODEL
            , max_tokens=8000
            , system=(
                "너는 영양사이다. 사용자의 식사 기록을 보고 쉬운 말로 레포트를 쓴다. "
                "avg_list 는 한 끼 평균(avg)과 한 끼 기준(std, 1일 기준치의 1/3)이다. percent 는 기준 대비 비율이다. "
                "주어진 숫자만 사용한다. sugar, sodium, chol 은 기준보다 적은 것이 좋다. "
                "기록하지 않은 끼니가 있을 수 있으므로 하루 섭취량을 단정하지 않고, 기록이 적으면 그 한계를 말한다. "
                "질병을 진단하지 않는다. 항목 이름은 한국어로 쓰고 마크다운 기호는 쓰지 않는다."
            )
            , messages=[{"role": "user", "content": json.dumps(param, ensure_ascii=False)}]
            , output_format=MyReportClass
        )
        if res.stop_reason != "end_turn" or res.parsed_output is None:
            raise RuntimeError(res.stop_reason)
        result["report"] = res.parsed_output.model_dump()
    except Exception as e:    # 실패해도 집계 표는 보여준다
        print("[레포트 오류]", type(e).__name__, str(e)[:300])
        result["report"] = None
    return jsonify(result)


@app.errorhandler(413)
def too_large(e):
    return jsonify({"MY_ERROR": "사진이 너무 커요. 15MB 이하로 올려주세요."}), 413


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=7799, debug=True)
