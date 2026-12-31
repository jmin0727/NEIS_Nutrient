//===============================================================
//  사용자 화면 공통 함수 (챗봇, 캘린더)
//===============================================================
const $   = (id) => document.getElementById(id);
const num = (v, d = 1) => Number(v).toLocaleString("ko-KR", {maximumFractionDigits: d});
const pad = (v) => String(v).padStart(2, "0");
const ymd = (d) => `${d.getFullYear()}-${pad(d.getMonth() + 1)}-${pad(d.getDate())}`;
const NTR = [["칼로리","kcal","kcal"],["탄수화물","carb","g"],["단백질","prot","g"],["지방","fat","g"],["당류","sugar","g"],["나트륨","sodium","mg"],["콜레스테롤","chol","mg"]];
// 식약처 1일 영양성분 기준치 (step11 의 DAILY_STD 와 같은 값). 한 끼 기준 = 1/3
const DAILY_STD = {kcal: 2000, carb: 324, prot: 55, fat: 54, sugar: 100, sodium: 2000, chol: 300};
const MY_PERCENT = (key, v) => Math.round(v / (DAILY_STD[key] / 3) * 100);

// 화면에 넣는 글자는 모두 textContent 로만 넣는다
function el(tag, cls, text) {
    const e = document.createElement(tag);
    if (cls) e.className = cls;
    if (text !== undefined) e.textContent = text;
    return e;
}
const MY_ICON = {
    camera: '<path d="M4 8h3l2-3h6l2 3h3v11H4z"/><circle cx="12" cy="13" r="3.5"/>',
    image: '<rect x="3.500" y="4.500" width="17" height="15" rx="2"/><circle cx="9" cy="10" r="1.500"/><path d="m4 17 5-4 4 3 3-2.500 4.500 3.500"/>'
};
function MY_BTN(icon, text, cls = "btn") {
    const b = el("button", cls); b.type = "button";
    b.innerHTML = `<svg class="i" viewBox="0 0 24 24" aria-hidden="true">${MY_ICON[icon]}</svg>`;    // 고정된 아이콘만 innerHTML
    b.append(text);
    return b;
}
async function MY_FETCH(url, option) {
    const res = await fetch(url, option);
    if (res.redirected) { location.href = "/login"; throw new Error("로그인이 만료되었어요."); }
    const data = await res.json().catch(() => ({}));
    if (!res.ok) throw new Error(data.MY_ERROR || "오류가 발생했어요. 잠시 후 다시 시도해 주세요.");
    return data;
}
const MY_ERR_TEXT = (e) => e instanceof TypeError ? "서버에 연결하지 못했어요." : e.message;

// 영양 식판 : 칸 전체 = 200%, 양옆 눈금 = 한 끼 기준(100%). 적을수록 좋은 당류, 나트륨, 콜레스테롤만 넘으면 빨강
const MY_OVER = (key, p) => p > 100 && ["sugar", "sodium", "chol"].includes(key);
function MY_TRAY(total) {
    const box = el("div"), tray = el("div", "tray");
    for (const [name, key, unit] of ["carb", "prot", "fat", "kcal", "sodium"].map((k) => NTR.find((n) => n[1] === k))) {
        const p = MY_PERCENT(key, total[key]), big = key === "kcal" || key === "sodium";
        const over = MY_OVER(key, p);
        const c = el("div", "cell" + (big ? " big" : "") + (over ? " over" : "")), b = el("b", "", num(total[key], big ? 0 : 1));
        c.style.setProperty("--h", Math.min(p / 2, 100) + "%");
        b.append(el("small", "", unit));
        c.append(el("span", "", name), b, el("em", "", `기준의 ${num(p)}%`));
        tray.append(c);
    }
    const etc = el("div", "etc");
    for (const key of ["sugar", "chol"]) {
        const [name, , unit] = NTR.find((n) => n[1] === key), s = el("span", "", name + " ");
        s.append(el("b", "", `${num(total[key])}${unit}`), ` (${num(MY_PERCENT(key, total[key]))}%)`);
        etc.append(s);
    }
    box.append(tray, etc, el("p", "std", "칸 양옆의 눈금이 한 끼 기준(식약처 1일 기준치 2,000kcal의 1/3)입니다."));
    return box;
}
function MY_FOODS(food_list) {
    const t = el("table", "foods");
    for (const f of food_list) {
        const tr = t.insertRow(), td = tr.insertCell();
        td.append(f.name);
        if (f.source === "AI추정") td.append(el("span", "ai", "AI 추정"));
        if (f.db_food_name && f.db_food_name !== f.name) td.append(el("br"), el("small", "", `식약처DB : ${f.db_food_name}`));
        const g = tr.insertCell(); g.className = "g"; g.textContent = `${num(f.grams)}g`;
        const k = tr.insertCell(); k.textContent = num(f.kcal, 0); k.append(el("small", "", " kcal"));
    }
    return t;
}
