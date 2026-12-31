#===============================================================
#  step9. 카카오 로그인 (Flask, 포트 7799)
#  - 카카오 로그인 → 회원 DB 저장 → role 에 따라 사용자/관리자 화면 이동
#  실행 : python step9_카카오로그인__.py      화면 : http://localhost:7799
#  설정 : flask.env (카카오 키), .env (DB 접속정보)
#===============================================================
import os, secrets
from datetime import datetime
from functools import wraps
from pathlib import Path
from urllib.parse import urlencode, urlparse

import requests
from dotenv import load_dotenv
from flask import Flask, abort, redirect, render_template, request, session, url_for
from sqlalchemy import (BigInteger, Column, DateTime, MetaData, String, Table
                        , create_engine, insert, select, update)
from sqlalchemy.engine import URL

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")        # DB 접속정보
load_dotenv(BASE_DIR / "flask.env")   # 카카오 키, 세션 키

#===============================================================
#  카카오 세팅 정보
#===============================================================
KAKAO_REST_API_KEY  = os.getenv("KAKAO_REST_API_KEY", "")
KAKAO_CLIENT_SECRET = os.getenv("KAKAO_CLIENT_SECRET", "")
KAKAO_REDIRECT_URI  = os.getenv("KAKAO_REDIRECT_URI", "http://localhost:7799/test_kakao_callback")

KAKAO_AUTH_URL  = "https://kauth.kakao.com/oauth/authorize"
KAKAO_TOKEN_URL = "https://kauth.kakao.com/oauth/token"
KAKAO_USER_URL  = "https://kapi.kakao.com/v2/user/me"

app = Flask(__name__)
app.secret_key = os.environ["FLASK_SECRET_KEY"]   # 없으면 바로 에러 (세션 위조 방지용 필수 값)
app.config["SESSION_COOKIE_NAME"]     = "nutrient_login"   # localhost 의 다른 Flask 와 쿠키가 섞이지 않게
app.config["SESSION_COOKIE_SAMESITE"] = "Lax"


#===============================================================
#  DB : 회원 테이블 (없으면 자동 생성)
#===============================================================
engine = create_engine(
    URL.create(
        "oracle+oracledb"
        , username=os.getenv("DB_USER")
        , password=os.getenv("DB_PASSWORD")
        , host=os.getenv("DB_HOST")
        , port=int(os.getenv("DB_PORT"))
        , query={"service_name": os.getenv("DB_NAME")}
    )
    , pool_pre_ping=True
)

metadata = MetaData()
user_tbl = Table(
    "login_user_tbl", metadata
    , Column("kakao_id",   BigInteger, primary_key=True, autoincrement=False)   # 카카오 회원번호
    , Column("nickname",   String(100))
    , Column("role",       String(10), nullable=False)                          # user / admin
    , Column("created_at", DateTime,   nullable=False)
    , Column("last_login", DateTime,   nullable=False)
)
metadata.create_all(engine)


def MY_GET_USER(kakao_id):
    with engine.connect() as con:
        return con.execute(select(user_tbl).where(user_tbl.c.kakao_id == kakao_id)).mappings().first()


def MY_SAVE_USER(kakao_id, nickname):
    now = datetime.now().replace(microsecond=0)
    with engine.begin() as con:
        # 기존 회원 : 닉네임, 마지막 로그인만 수정 (role 은 건드리지 않음)
        res = con.execute(
            update(user_tbl).where(user_tbl.c.kakao_id == kakao_id)
            .values(nickname=nickname, last_login=now)
        )
        # 신규 회원 : 무조건 일반 사용자(user)로 가입
        if res.rowcount == 0:
            con.execute(insert(user_tbl).values(
                kakao_id=kakao_id, nickname=nickname, role="user", created_at=now, last_login=now
            ))


#===============================================================
#  권한 검사 : 요청마다 DB 의 role 을 다시 확인
#  사용법 : @MY_LOGIN_REQUIRED()  또는  @MY_LOGIN_REQUIRED("admin")
#===============================================================
def MY_LOGIN_REQUIRED(role=None):
    def deco(func):
        @wraps(func)
        def wrapper(*args, **kwargs):
            kakao_id = session.get("kakao_id")
            user = MY_GET_USER(kakao_id) if kakao_id else None
            if user is None:
                session.clear()
                return redirect(url_for("login"))
            if role and user["role"] != role:
                abort(403)
            return func(user, *args, **kwargs)
        return wrapper
    return deco


def MY_LOGIN_ERROR(msg, status=400):
    return render_template("login.html", MY_ERROR=msg), status


#===============================================================
#  첫화면 : role 에 따라 화면 이동
#  http://localhost:7799/
#===============================================================
@app.route("/")
@MY_LOGIN_REQUIRED()
def index(user):
    if user["role"] == "admin":
        return redirect(url_for("admin_home"))
    return redirect(url_for("user_home"))


#===============================================================
#  로그인 화면
#  http://localhost:7799/login
#===============================================================
@app.route("/login")
def login():
    return render_template("login.html")


#===============================================================
#  로그아웃 (우리 서비스만 로그아웃, 카카오 계정은 로그인 유지)
#===============================================================
@app.route("/logout", methods=["POST"])
def logout():
    session.clear()
    return redirect(url_for("login"))


#===============================================================
#  사용자 화면   http://localhost:7799/user
#===============================================================
@app.route("/user")
@MY_LOGIN_REQUIRED()
def user_home(user):
    return render_template("login_user.html", MY_USER=user)


#===============================================================
#  관리자 화면   http://localhost:7799/admin
#===============================================================
@app.route("/admin")
@MY_LOGIN_REQUIRED("admin")
def admin_home(user):
    return render_template("login_admin.html", MY_USER=user)


@app.errorhandler(403)
def forbidden(e):
    return render_template("login_403.html"), 403


#===============================================================
#  [1] 카카오 인증 페이지로 이동(웹화면에서 카카오 로그인 버튼 클릭 시)
#  http://localhost:7799/auth/kakao
#===============================================================
@app.route("/auth/kakao")
def kakao_login():
    if not KAKAO_REST_API_KEY:
        return MY_LOGIN_ERROR("flask.env 에 KAKAO_REST_API_KEY 를 입력하고 서버를 다시 실행하세요.", 500)

    # 127.0.0.1 로 접속하면 콜백(localhost)과 쿠키가 달라지므로 주소를 맞춰준다
    v_redirect = urlparse(KAKAO_REDIRECT_URI)
    if request.host != v_redirect.netloc:
        return redirect(f"{v_redirect.scheme}://{v_redirect.netloc}{url_for('kakao_login')}")

    # state : 내가 보낸 로그인 요청이 맞는지 콜백에서 확인하는 1회용 난수
    session["kakao_state"] = secrets.token_urlsafe(24)
    param = {
        "response_type": "code"
        , "client_id": KAKAO_REST_API_KEY
        , "redirect_uri": KAKAO_REDIRECT_URI
        , "state": session["kakao_state"]
    }
    return redirect(f"{KAKAO_AUTH_URL}?{urlencode(param)}")


#===============================================================
#  [2] 카카오가 돌려준 code 로 로그인 처리
#  http://localhost:7799/test_kakao_callback?code=...&state=...
#===============================================================
@app.route("/test_kakao_callback")
def kakao_callback():
    # ------------------------ [1] state 확인 (한 번 쓰면 삭제) ---------------
    v_state = session.pop("kakao_state", None)
    if not v_state or v_state != request.args.get("state"):
        return MY_LOGIN_ERROR("로그인 요청이 만료되었습니다. 다시 시도해 주세요.")

    v_code = request.args.get("code")
    if not v_code:   # 사용자가 동의 화면에서 취소한 경우 등
        return MY_LOGIN_ERROR("카카오 로그인이 취소되었습니다.")

    try:
        # ------------------------ [2] code → 액세스 토큰 ---------------
        param = {
            "grant_type": "authorization_code"
            , "client_id": KAKAO_REST_API_KEY
            , "redirect_uri": KAKAO_REDIRECT_URI
            , "code": v_code
        }
        if KAKAO_CLIENT_SECRET:
            param["client_secret"] = KAKAO_CLIENT_SECRET
        res = requests.post(KAKAO_TOKEN_URL, data=param, timeout=10)
        if not res.ok:
            print("[카카오 토큰 오류]", res.status_code, res.text)   # 오류코드(KOE...) 확인용
            return MY_LOGIN_ERROR("카카오 인증에 실패했습니다. 다시 시도해 주세요.", 502)
        access_token = res.json()["access_token"]

        # ------------------------ [3] 토큰 → 회원번호, 닉네임 ---------------
        res = requests.get(KAKAO_USER_URL, headers={"Authorization": f"Bearer {access_token}"}, timeout=10)
        if not res.ok:
            print("[카카오 회원조회 오류]", res.status_code, res.text)
            return MY_LOGIN_ERROR("카카오 회원정보를 가져오지 못했습니다.", 502)
        kakao_user = res.json()
    except requests.RequestException as e:
        print("[카카오 연결 오류]", type(e).__name__)
        return MY_LOGIN_ERROR("카카오 서버에 연결하지 못했습니다. 잠시 후 다시 시도해 주세요.", 502)

    # 닉네임은 동의항목을 설정하지 않았거나 동의하지 않으면 없을 수 있음
    profile  = (kakao_user.get("kakao_account") or {}).get("profile") or {}
    nickname = profile.get("nickname") or "사용자"

    # ------------------------ [4] 회원 저장, 로그인 (토큰은 저장하지 않음) ---------------
    MY_SAVE_USER(kakao_user["id"], nickname)
    session.clear()
    session["kakao_id"] = kakao_user["id"]
    return redirect(url_for("index"))






if __name__ == "__main__":
    app.run(host="127.0.0.1", port=7799, debug=True)
