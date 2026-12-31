#===============================================================
#  step13. 관리자 화면 (Flask, 포트 7799)
#  - 식단분석 / 추가학습 / 식단메뉴추가학습 / 수동라벨링학습 / 사용자 관리
#  - step11_사용자화면__.py (사용자 화면 + 카카오 로그인) 를 그대로 가져와서 관리자 화면만 추가
#
#  실행 1 : python step12_FastAPI_관리자__.py   (step10 대신 실행, 9992)
#  실행 2 : python step13_관리자화면__.py       (step11 대신 실행, 7799)
#  화면   : http://localhost:7799/admin        (role 이 admin 인 회원만)
#===============================================================
import re

import requests
from flask import Response, abort, jsonify, redirect, render_template, request, send_from_directory, url_for
from sqlalchemy import delete, func, select, update

from step9_카카오로그인 import MY_LOGIN_REQUIRED, app, engine, user_tbl
from step11_사용자화면 import (FAST_API_BASE_URL, FAST_API_HEADERS, MY_GET_MEALS, UPLOAD_DIR, meal_tbl
                            , datetime, timedelta)

MAX_UPLOAD = 5 * 1024 ** 3    # 관리자 데이터셋(zip) 업로드 최대 5GB


#===============================================================
#  화면   http://localhost:7799/admin/analyze , train , menu , label , users
#===============================================================
MENUS = [
    ("analyze", "식단분석")
    , ("train", "추가학습")
    , ("menu", "식단메뉴추가학습")
    , ("label", "수동라벨링학습")
    , ("users", "사용자 관리")
]


@MY_LOGIN_REQUIRED("admin")
def admin_index(user):
    return redirect(url_for("admin_page", page="analyze"))

app.view_functions["admin_home"] = admin_index    # step9 의 /admin 화면을 교체


@app.route("/admin/<any(analyze, train, menu, label, users):page>")
@MY_LOGIN_REQUIRED("admin")
def admin_page(user, page):
    return render_template(f"admin_{page}.html", MY_USER=user, MY_MENUS=MENUS, MY_PAGE=page)


#===============================================================
#  관리자 API 전달 : 브라우저 → Flask(관리자 확인) → FastAPI /admin/...
#  내부 키는 여기서 붙이므로 브라우저에 노출되지 않는다
#===============================================================
@app.route("/admin/api/<path:path>", methods=["GET", "POST", "PUT", "DELETE"])
@MY_LOGIN_REQUIRED("admin")
def admin_api(user, path):
    if not re.fullmatch(r"[A-Za-z0-9_]+(/[A-Za-z0-9_]+)*", path):
        abort(404)
    request.max_content_length = MAX_UPLOAD    # 이 주소만 큰 파일 허용
    headers = dict(FAST_API_HEADERS)
    body    = None
    if request.method in ("POST", "PUT") and request.content_type:
        headers["Content-Type"] = request.content_type
        body = iter(lambda: request.stream.read(256 * 1024), b"")    # 메모리에 다 올리지 않고 조금씩 전달
    try:
        res = requests.request(request.method, f"{FAST_API_BASE_URL}/admin/{path}", params=request.args
                               , data=body, headers=headers, timeout=(5, 600))
    except requests.RequestException as e:
        print("[관리자 API 연결 오류]", type(e).__name__)
        return jsonify({"MY_ERROR": "분석 서버에 연결하지 못했습니다. step12_FastAPI_관리자__.py 가 실행 중인지 확인하세요."}), 502
    return Response(res.content, res.status_code, content_type=res.headers.get("Content-Type"))


#===============================================================
#  [사용자 관리]  회원 목록, 권한 변경, 식사 기록 조회/삭제
#===============================================================
@app.route("/admin/users/list")
@MY_LOGIN_REQUIRED("admin")
def admin_user_list(user):
    with engine.connect() as con:
        rows = con.execute(
            select(user_tbl, func.count(meal_tbl.c.meal_id).label("meal_cnt"), func.max(meal_tbl.c.eaten_at).label("last_meal"))
            .select_from(user_tbl.outerjoin(meal_tbl, user_tbl.c.kakao_id == meal_tbl.c.kakao_id))
            .group_by(*user_tbl.c)
            .order_by(user_tbl.c.last_login.desc())
        ).mappings().all()
    MY_DT = lambda v: f"{v:%Y-%m-%d %H:%M}" if v else ""
    return jsonify({"MY_USERS": [{
        "kakao_id": str(r["kakao_id"]), "nickname": r["nickname"], "role": r["role"], "is_me": r["kakao_id"] == user["kakao_id"]
        , "created_at": MY_DT(r["created_at"]), "last_login": MY_DT(r["last_login"])
        , "meal_cnt": r["meal_cnt"], "last_meal": MY_DT(r["last_meal"])
    } for r in rows]})


@app.route("/admin/users/<int:kakao_id>/role", methods=["POST"])
@MY_LOGIN_REQUIRED("admin")
def admin_user_role(user, kakao_id):
    Q_dict = request.get_json(silent=True)
    v_role = Q_dict.get("role") if isinstance(Q_dict, dict) else None
    if v_role not in ("user", "admin"):
        return jsonify({"MY_ERROR": "권한 값이 잘못되었습니다."}), 400
    if kakao_id == user["kakao_id"]:    # 관리자가 한 명도 없게 되는 것 방지
        return jsonify({"MY_ERROR": "본인의 권한은 바꿀 수 없습니다."}), 400
    with engine.begin() as con:
        res = con.execute(update(user_tbl).where(user_tbl.c.kakao_id == kakao_id).values(role=v_role))
    return jsonify({"ok": True}) if res.rowcount else (jsonify({"MY_ERROR": "회원을 찾을 수 없습니다."}), 404)


@app.route("/admin/users/<int:kakao_id>/meals")
@MY_LOGIN_REQUIRED("admin")
def admin_user_meals(user, kakao_id):
    v_month = request.args.get("month", "")
    if not re.fullmatch(r"20\d\d-(0[1-9]|1[0-2])", v_month):
        return jsonify({"MY_ERROR": "month 형식은 YYYY-MM 입니다."}), 400
    start = datetime.strptime(v_month, "%Y-%m")
    return jsonify({"MY_MEALS": MY_GET_MEALS(kakao_id, start, (start + timedelta(days=32)).replace(day=1))})


@app.route("/admin/users/meal/<int:meal_id>", methods=["GET", "DELETE"])
@MY_LOGIN_REQUIRED("admin")
def admin_user_meal(user, meal_id):
    """GET : 식판 사진 / DELETE : 식사 기록 삭제"""
    with engine.begin() as con:
        img_name = con.execute(select(meal_tbl.c.img_name).where(meal_tbl.c.meal_id == meal_id)).scalar()
        if img_name is None:
            abort(404)
        if request.method == "DELETE":
            con.execute(delete(meal_tbl).where(meal_tbl.c.meal_id == meal_id))
    if request.method == "GET":
        return send_from_directory(UPLOAD_DIR, img_name)
    (UPLOAD_DIR / img_name).unlink(missing_ok=True)
    return jsonify({"ok": True})


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=7799, debug=True)
