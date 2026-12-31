//===============================================================
//  관리자 화면 공통 함수
//===============================================================
const API = "/admin/api";
const $   = (id) => document.getElementById(id);
const num = (v, d = 1) => Number(v).toLocaleString("ko-KR", {maximumFractionDigits: d});
const NTR = [["칼로리", "kcal", "kcal"], ["탄수화물", "carb", "g"], ["단백질", "prot", "g"], ["지방", "fat", "g"], ["당류", "sugar", "g"], ["나트륨", "sodium", "mg"], ["콜레스테롤", "chol", "mg"]];

// 화면에 넣는 글자는 모두 textContent 로만 넣는다
function el(tag, attr = {}, ...child) {
    const e = tag === "svg" || el.svg.has(tag) ? document.createElementNS("http://www.w3.org/2000/svg", tag) : document.createElement(tag);
    for (const [k, v] of Object.entries(attr)) {
        if (k.startsWith("on")) e[k] = v;
        else if (v === true) e.setAttribute(k, "");
        else if (v !== false && v != null) e.setAttribute(k, v);
    }
    e.append(...child.filter((c) => c != null));
    return e;
}
el.svg = new Set(["polygon", "circle", "rect", "text", "polyline", "image", "g", "line"]);

function MY_TOAST(text, bad = false) {
    $("toast")?.remove();
    const t = el("div", {id: "toast", class: bad ? "bad" : "", role: bad ? "alert" : "status"}, text);
    document.body.append(t);
    setTimeout(() => t.remove(), bad ? 8000 : 4000);
}

async function MY_FETCH(url, method = "GET", body) {
    const option = {method};
    if (body instanceof FormData) option.body = body;
    else if (body !== undefined) { option.body = JSON.stringify(body); option.headers = {"Content-Type": "application/json"}; }
    let res;
    try { res = await fetch(url, option); } catch (e) { throw new Error("서버에 연결하지 못했습니다."); }
    if (res.redirected && new URL(res.url).pathname === "/login") { location.href = "/login"; throw new Error("로그인이 만료되었습니다."); }
    const data = await res.json().catch(() => ({}));
    if (!res.ok) throw new Error(data.MY_ERROR || (typeof data.detail === "string" ? data.detail : "오류가 발생했습니다."));
    return data;
}
// 버튼을 누르는 동안 잠그고 오류는 알림으로
async function MY_RUN(btn, func) {
    if (btn) btn.disabled = true;
    try { return await func(); } catch (e) { MY_TOAST(e.message, true); } finally { if (btn) btn.disabled = false; }
}

// 확인 창 : 확인을 누르면 true
function MY_CONFIRM(title, body, okText = "확인", red = false) {
    return new Promise((resolve) => {
        const d = el("dialog", {"aria-label": title});
        let ok = false;
        d.append(el("h2", {}, title), typeof body === "string" ? el("p", {}, body) : body
            , el("div", {class: "bar"}
                , el("button", {class: "btn line", onclick: () => d.close()}, "취소")
                , el("button", {class: "btn" + (red ? " red" : ""), onclick: () => { ok = true; d.close(); }}, okText)));
        d.onclose = () => { d.remove(); resolve(ok); };
        document.body.append(d);
        d.showModal();
    });
}

function MY_TABLE(head, rows) {      // head : [제목, 숫자여부]
    const thead = el("thead", {}, el("tr", {}, ...head.map(([h, n]) => el("th", {class: n ? "num" : ""}, h))));
    const tbody = el("tbody", {}, ...rows.map((r) => el("tr", {}, ...r.map((c, i) => el("td", {class: head[i][1] ? "num" : ""}, c ?? "")))));
    return el("div", {class: "scroll"}, el("table", {}, thead, tbody));
}

//---------------------------------------------------------------
// 드래그 업로드 (파일 여러 개, 폴더째로 가능) → func([{file, path}])
//---------------------------------------------------------------
async function MY_READ_ENTRY(entry, out) {
    if (entry.isFile) out.push({file: await new Promise((ok, no) => entry.file(ok, no)), path: entry.fullPath.replace(/^\//, "")});
    else {
        const reader = entry.createReader();
        for (;;) {       // 한 번에 100개씩만 읽히므로 끝까지 반복
            const list = await new Promise((ok, no) => reader.readEntries(ok, no));
            if (!list.length) break;
            for (const e of list) await MY_READ_ENTRY(e, out);
        }
    }
}
function MY_DROP(box, accept, folder, func) {
    const pick = (dir) => {
        const input = el("input", {type: "file", multiple: true, accept: dir ? null : accept, webkitdirectory: dir});
        input.onchange = () => func([...input.files].map((f) => ({file: f, path: f.webkitRelativePath || f.name})));
        input.click();
    };
    box.append(el("div", {}, el("button", {type: "button", class: "btn line", onclick: () => pick(false)}, "파일 선택")
        , folder ? el("button", {type: "button", class: "btn line", onclick: () => pick(true)}, "폴더 선택") : null));
    box.ondragover  = (e) => { e.preventDefault(); box.classList.add("over"); };
    box.ondragleave = () => box.classList.remove("over");
    box.ondrop = async (e) => {
        e.preventDefault();
        box.classList.remove("over");
        const entries = [...e.dataTransfer.items].map((i) => i.webkitGetAsEntry()).filter(Boolean);
        const out = entries.length ? [] : [...e.dataTransfer.files].map((f) => ({file: f, path: f.name}));
        try { for (const x of entries) await MY_READ_ENTRY(x, out); } catch (err) { MY_TOAST("파일을 읽지 못했습니다.", true); }
        func(out);
    };
}
// 영역 밖에 떨어뜨렸을 때 브라우저가 파일을 열어버리는 것 방지
addEventListener("dragover", (e) => e.preventDefault());
addEventListener("drop", (e) => e.preventDefault());

const IS_IMG = (p) => /\.(jpe?g|png|webp|bmp)$/i.test(p);

//---------------------------------------------------------------
// 학습용 데이터 업로드 → 작업(batch) 만들기 → 좌표 준비.  끝나면 작업 정보를 돌려줌
//---------------------------------------------------------------
async function MY_UPLOAD_BATCH(list, {title = "", targets = [], autofill = true, onstep = () => {}} = {}) {
    list = list.filter((x) => /\.(jpe?g|png|webp|bmp|txt|ya?ml|zip)$/i.test(x.path));
    if (!list.some((x) => IS_IMG(x.path) || /\.zip$/i.test(x.path))) throw new Error("사진 또는 zip 파일이 없습니다.");
    const {bid} = await MY_FETCH(`${API}/batches`, "POST", {title, targets, autofill});
    const total = {image: 0, label: 0, dup: 0, errors: []};
    try {
        let sent = 0;
        while (sent < list.length) {      // 20개 또는 40MB 씩 나눠서 전송
            const form = new FormData(), paths = [];
            let size = 0;
            while (sent + paths.length < list.length && paths.length < 20 && (size === 0 || size < 40e6)) {
                const x = list[sent + paths.length];
                form.append("files", x.file, x.file.name);
                paths.push(x.path);
                size += x.file.size;
            }
            form.append("paths", JSON.stringify(paths));
            onstep(`업로드 중 ${sent} / ${list.length}`, sent / list.length * 0.5);
            const r = await MY_FETCH(`${API}/batches/${bid}/files`, "POST", form);
            total.image += r.image; total.label += r.label; total.dup += r.dup; total.errors.push(...r.errors);
            sent += paths.length;
        }
        if (!total.image) throw new Error(total.dup ? "이미 등록된 사진입니다. (기존 학습 사진 또는 추가된 사진과 같음)" : (total.errors[0] || "사용할 수 있는 사진이 없습니다."));
        for (let left = total.image; left > 0;) {
            onstep(`음식 영역 찾는 중 ${total.image - left} / ${total.image}`, 0.5 + (total.image - left) / total.image * 0.5);
            left = (await MY_FETCH(`${API}/batches/${bid}/prepare`, "POST")).wait_cnt;
        }
    } catch (e) {
        if (!total.image) await MY_FETCH(`${API}/batches/${bid}`, "DELETE").catch(() => {});
        throw e;
    }
    const info = await MY_FETCH(`${API}/batches/${bid}`);
    return {...info, report: total};
}

// 업로드 상자 : 업로드가 끝나면 라벨 유무에 따라 다음 화면으로 이동
function MY_UPLOAD_BOX(box, getOption = () => ({})) {
    const fill = el("input", {type: "checkbox", checked: true});
    const drop = el("div", {class: "drop"}, "사진, 폴더, 데이터셋 zip 을 여기에 끌어다 놓으세요"
        , el("p", {class: "note"}, "사진만 올리면 → 수동 라벨링 / YOLO 데이터셋(images, labels, data.yaml)을 올리면 → 라벨 이름 연결"));
    const bar = el("i"), text = el("p", {class: "note"}), prog = el("div", {hidden: true}, text, el("div", {class: "progress"}, bar));
    box.append(drop, el("label", {class: "note"}, fill, " 데이터셋에 라벨이 빠진 음식은 현재 모델로 자동 보완 (권장 : 빠진 음식을 배경으로 배우는 것 방지)"), prog);
    let busy = false;
    MY_DROP(drop, "image/jpeg,image/png,image/webp,.bmp,.txt,.yaml,.yml,.zip", true, async (list) => {
        if (busy || !list.length) return;
        busy = true; prog.hidden = false; drop.hidden = true;
        try {
            const option = getOption();
            const r = await MY_UPLOAD_BATCH(list, {...option, autofill: fill.checked, onstep: (t, p) => { text.textContent = t; bar.style.width = p * 100 + "%"; }});
            const memo = [`사진 ${r.report.image}장`, r.report.dup ? `중복 제외 ${r.report.dup}장` : "", r.report.errors.length ? `오류 ${r.report.errors.length}건 (${r.report.errors[0]})` : ""].filter(Boolean).join(", ");
            sessionStorage.setItem("MY_MEMO", `업로드 완료 : ${memo}`);
            location.href = (r.src_list.length ? "/admin/train?batch=" : "/admin/label?batch=") + r.bid;
        } catch (e) { MY_TOAST(e.message, true); }
        busy = false; prog.hidden = true; drop.hidden = false;
    });
}
const memo = sessionStorage.getItem("MY_MEMO");
if (memo) { sessionStorage.removeItem("MY_MEMO"); addEventListener("DOMContentLoaded", () => MY_TOAST(memo)); }
