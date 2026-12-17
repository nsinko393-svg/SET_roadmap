"""Збирач стрічки «Новини».

Раз на N годин (GitHub Actions) забирає нові публікації з джерел у sources.yaml,
відкидає дублікати й нецікаве, за наявності ANTHROPIC_API_KEY оцінює релевантність
і пише стислий виклад моделлю Claude, і зберігає все в news.json поруч з index.html.

Запуск:  python news/collect.py --out news.json
Без ключа API працює без моделі (порядок за часом, теми за ключовими словами).
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import datetime as dt
import difflib
import hashlib
import html
import json
import os
import re
import sys
import time
from pathlib import Path
from urllib.parse import urljoin, urlsplit, urlunsplit

import feedparser
import requests
import yaml
from bs4 import BeautifulSoup

try:
    import trafilatura
except ImportError:  # текст статті — лише для викладу; без бібліотеки беремо лід
    trafilatura = None

HERE = Path(__file__).resolve().parent
UA = {"User-Agent": "Mozilla/5.0 (compatible; SET-news-collector/1.0; personal news reader)",
      "Accept-Language": "uk,en;q=0.8"}
TIMEOUT = 25
LEAD_MAX = 600          # символів ліду в news.json
TEXT_FOR_LLM = 2500     # символів тексту статті, які бачить модель
TRIAGE_BATCH = 40
SUMMARY_BATCH = 5
# Ціни, $ за 1 млн токенів: вхід, вихід, читання з кешу, запис у кеш
PRICES = {
    "claude-haiku-5-5": (0.10, 0.50, 0.01, 0.125),
    "claude-sonnet-5-5": (2.00, 10.00, 0.10, 2.50),
}

session = requests.Session()
session.headers.update(UA)


def log(*a):
    print(*a, file=sys.stderr, flush=True)


# ---------------------------------------------------------------- утиліти
def now_utc() -> dt.datetime:
    return dt.datetime.now(dt.timezone.utc)


def iso(t: dt.datetime) -> str:
    return t.astimezone(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def parse_iso(s: str | None) -> dt.datetime | None:
    if not s:
        return None
    try:
        t = dt.datetime.fromisoformat(s.replace("Z", "+00:00"))
        return t if t.tzinfo else t.replace(tzinfo=dt.timezone.utc)
    except ValueError:
        return None


def canon_url(u: str) -> str:
    p = urlsplit(u.strip())
    q = "&".join(x for x in p.query.split("&") if x and not x.lower().startswith(("utm_", "fbclid", "gclid")))
    return urlunsplit((p.scheme.lower() or "https", p.netloc.lower().removeprefix("www."), p.path.rstrip("/") or "/", q, ""))


def item_id(url: str) -> str:
    return hashlib.sha1(canon_url(url).encode()).hexdigest()[:16]


def clean_text(s: str | None, limit: int | None = None) -> str:
    if not s:
        return ""
    t = BeautifulSoup(s, "html.parser").get_text(" ", strip=True) if "<" in s else s
    t = re.sub(r"\s+", " ", html.unescape(t)).strip()
    if limit and len(t) > limit:
        t = t[:limit].rsplit(" ", 1)[0].rstrip(",;:—-") + "…"
    return t


ZW = re.compile("[​‌‍⁠﻿]")
LEADING_JUNK = re.compile(r"^[^\w«\"„(]+", re.UNICODE)   # емодзі, стрілки, маркери на початку


def first_line_title(text: str, limit: int = 120) -> str:
    """Заголовок для Telegram-поста: перший змістовний рядок (короткий — склеюємо з наступним)."""
    lines = [LEADING_JUNK.sub("", ZW.sub("", ln)).strip() for ln in text.splitlines()]
    lines = [ln for ln in lines if len(ln) > 2]
    if not lines:
        return clean_text(text, limit)
    t = lines[0]
    if len(t) < 30 and len(lines) > 1:
        t = t.rstrip(":") + (" " if t.endswith((".", "!", "?", ":")) else ". ") + lines[1]
    m = re.match(r"(.{30,}?[.!?])(\s|$)", t)
    return clean_text(m.group(1) if m else t, limit)


def norm_title(t: str) -> str:
    return re.sub(r"[^\w ]+", " ", t.lower()).strip()


def get(url: str, **kw) -> requests.Response:
    r = session.get(url, timeout=TIMEOUT, **kw)
    r.raise_for_status()
    if "charset" not in r.headers.get("content-type", "").lower():
        r.encoding = "utf-8"   # без charset requests вгадує latin-1 і псує кирилицю
    return r


def page_meta(html_text: str, url: str) -> dict:
    """og:title / og:description / og:image / час публікації зі сторінки статті."""
    soup = BeautifulSoup(html_text, "html.parser")

    def meta(*names):
        for n in names:
            el = soup.find("meta", attrs={"property": n}) or soup.find("meta", attrs={"name": n})
            if el and el.get("content"):
                return el["content"].strip()
        return None

    img = meta("og:image", "twitter:image")
    pub = meta("article:published_time", "og:published_time", "pubdate", "date")
    if not pub:   # JSON-LD (так робить, наприклад, epravda.com.ua)
        m = re.search(r'"datePublished"\s*:\s*"([^"]+)"', html_text)
        pub = m.group(1) if m else None
    if not pub:
        tm = soup.find("time", attrs={"datetime": True})
        pub = tm["datetime"] if tm else None
    title = meta("og:title", "twitter:title") or (soup.title.string.strip() if soup.title and soup.title.string else "")
    m = re.match(r"(.{20,}?)\s*[|–—]\s*[^|–—]{0,40}$", title or "")   # «Заголовок | Назва сайту»
    if m:
        title = m.group(1)
    return {"title": clean_text(title, 200), "lead": clean_text(meta("og:description", "description"), LEAD_MAX),
            "image": urljoin(url, img) if img else None, "published": pub}


def article_text(html_text: str) -> str:
    if trafilatura is None:
        return ""
    try:
        t = trafilatura.extract(html_text, include_comments=False, include_tables=False, favor_precision=True) or ""
    except Exception:  # noqa: BLE001 — витяг тексту не критичний
        return ""
    return re.sub(r"\s+\n", "\n", t).strip()[:TEXT_FOR_LLM]


# ---------------------------------------------------------------- джерела
def fetch_rss(src: dict) -> list[dict]:
    r = get(src["url"])
    feed = feedparser.parse(r.content)
    out = []
    for e in feed.entries:
        link = e.get("link")
        if not link:
            continue
        t = e.get("published_parsed") or e.get("updated_parsed")
        at = dt.datetime(*t[:6], tzinfo=dt.timezone.utc) if t else None
        img = None
        for key in ("media_content", "media_thumbnail"):
            for m in e.get(key, []) or []:
                if m.get("url"):
                    img = m["url"]
                    break
            if img:
                break
        if not img:
            for enc in e.get("enclosures", []) or []:
                if str(enc.get("type", "")).startswith("image") and enc.get("href"):
                    img = enc["href"]
                    break
        summary = e.get("summary") or ""
        if not img and "<img" in summary:
            m = re.search(r'<img[^>]+src="([^"]+)"', summary)
            img = m.group(1) if m else None
        out.append({"url": link, "title": clean_text(e.get("title"), 200), "lead": clean_text(summary, LEAD_MAX),
                    "image": img, "at": at})
    return out


def fetch_wp_json(src: dict) -> list[dict]:
    posts = get(src["url"]).json()
    out = []
    for p in posts:
        img = None
        try:
            img = p["_embedded"]["wp:featuredmedia"][0]["source_url"]
        except (KeyError, IndexError, TypeError):
            pass
        at = parse_iso((p.get("date_gmt") or "") + "Z") if p.get("date_gmt") else parse_iso(p.get("date"))
        out.append({"url": p["link"], "title": clean_text(p.get("title", {}).get("rendered"), 200),
                    "lead": clean_text(p.get("excerpt", {}).get("rendered"), LEAD_MAX), "image": img, "at": at})
    return out


def fetch_html(src: dict, url: str | None = None) -> list[dict]:
    url = url or src["url"]
    r = get(url)
    pat = re.compile(src["link_pattern"])
    links = []
    for a in BeautifulSoup(r.text, "html.parser").find_all("a", href=True):
        u = urljoin(url, a["href"]).split("#")[0]
        if pat.match(u) and u not in links:
            links.append(u)
    # Сторінку статті відкриваємо пізніше й лише для нових посилань (див. enrich)
    return [{"url": u, "title": "", "lead": "", "image": None, "at": None}
            for u in links[: src.get("max_links", 25)]]


def fetch_telegram(src: dict) -> list[dict]:
    h = src["handle"]
    r = get(f"https://t.me/s/{h}")
    soup = BeautifulSoup(r.text, "html.parser")
    out = []
    for m in soup.select(".tgme_widget_message[data-post]"):
        post = m["data-post"]
        tel = m.select_one(".tgme_widget_message_text.js-message_text")   # не цитата відповіді
        if not tel:
            continue  # пост лише з медіа без підпису — пропускаємо
        for br in tel.find_all("br"):
            br.replace_with("\n")
        text = ZW.sub("", html.unescape(tel.get_text())).strip()
        text = re.sub(r"\n{3,}", "\n\n", text)
        if len(text) < 40:
            continue
        tm = m.select_one("time[datetime]")
        img = None
        ph = m.select_one(".tgme_widget_message_photo_wrap, .link_preview_image, .tgme_widget_message_video_thumb")
        if ph and ph.get("style"):
            mm = re.search(r"background-image:url\('([^']+)'\)", ph["style"])
            img = mm.group(1) if mm else None
        out.append({"url": f"https://t.me/{post}", "title": first_line_title(text), "text": text[:3000],
                    "lead": "", "image": img, "at": parse_iso(tm["datetime"]) if tm else None})
    return out


FETCHERS = {"rss": fetch_rss, "wp_json": fetch_wp_json, "html": fetch_html, "telegram": fetch_telegram}


def fetch_source(src: dict) -> list[dict]:
    """Основна стрічка джерела + (за потреби) сторінка-список, якщо RSS коротший за 6 год."""
    got = FETCHERS[src["type"]](src)
    if src.get("list_url"):
        try:
            got += fetch_html(src, src["list_url"])
        except Exception as e:  # noqa: BLE001 — додатковий список не критичний
            log(f"[{src['id']}] список {src['list_url']}: {e}")
    return got


def enrich(item: dict) -> dict:
    """Для нової новини з сайту: картинка, лід, час (якщо їх нема) і текст для викладу."""
    try:
        r = get(item["url"])
    except Exception as e:  # noqa: BLE001
        item["_err"] = str(e)[:120]
        return item
    meta = page_meta(r.text, item["url"])
    item["title"] = item["title"] or meta["title"]
    item["lead"] = item["lead"] or meta["lead"]
    item["image"] = item["image"] or meta["image"]
    item["at"] = item["at"] or parse_iso(meta["published"])
    item["_text"] = article_text(r.text)
    return item


# ---------------------------------------------------------------- правила без моделі
def topic_by_keywords(text: str, topics: dict) -> str:
    t = text.lower()
    best, score = "Інше", 0
    for name, kws in topics.items():
        s = sum(1 for k in kws if k.lower() in t)
        if s > score:
            best, score = name, s
    return best


def excluded(title: str, words: list[str]) -> bool:
    t = title.lower()
    return any(w.lower() in t for w in words)


# ---------------------------------------------------------------- модель
def build_system_prompt(cfg: dict) -> str:
    topics = ", ".join(cfg["topics"].keys())
    interests = "\n".join(f"- {x}" for x in cfg["interests"])
    # Промпт не має змінюватися між викликами (без дат і лічильників), інакше кеш не спрацює.
    return f"""Ти — редактор персональної стрічки новин для одного читача з України.
Читач працює в освіті (університет, курси) і стежить за економікою та державою. Йому важливі факти, цифри й аналітика, а не скандали, кримінал, світська хроніка чи емоційні заголовки.

Інтереси читача:
{interests}

Доступні теми (обирай рівно одну, дослівно): {topics}, Інше.

Як оцінювати релевантність (score, ціле від 0 до 100):
- 85–100: прямо в інтересах читача і має наслідки або нові дані: рішення НБУ, бюджет, податкова реформа, великі дослідження аналітичних центрів, зміни в освіті, суттєві новини IT-ринку чи AI.
- 60–84: стосується інтересів, але менш важливе або вужче: огляд галузі, думка експерта з аргументами, корисний пояснювальний текст.
- 30–59: побічно стосується (загальна політика, міжнародні події без економічного виміру, локальні новини).
- 0–29: не стосується інтересів (кримінал, ДТП, спорт, розваги, погода, некрологи, реклама, розіграші, привітання).
Аналітичні центри й професійні Telegram-канали часто публікують розбори — оцінюй за змістом, а не за джерелом. Пост-анонс без змісту (наприклад, «дивіться ефір», «реєструйтесь») — не вище 40.

Поле why: чому це цікаво читачеві, 2–6 слів українською, без крапки (наприклад: «облікова ставка і кредити», «оцінювання в університетах»). Якщо score < 30 — порожній рядок.
Поле imp: true лише для справді важливих подій дня, які варто побачити першими (не більше однієї з десяти новин).

Відповідай лише JSON за схемою. Для кожного переданого id — рівно один запис, id копіюй без змін."""


TRIAGE_SCHEMA = {
    "type": "object",
    "properties": {"items": {"type": "array", "items": {
        "type": "object",
        "properties": {"id": {"type": "string"}, "score": {"type": "integer"}, "topic": {"type": "string"},
                       "why": {"type": "string"}, "imp": {"type": "boolean"}},
        "required": ["id", "score", "topic", "why", "imp"], "additionalProperties": False}}},
    "required": ["items"], "additionalProperties": False,
}
SUMMARY_SCHEMA = {
    "type": "object",
    "properties": {"items": {"type": "array", "items": {
        "type": "object",
        "properties": {"id": {"type": "string"}, "tldr": {"type": "array", "items": {"type": "string"}},
                       "summary": {"type": "string"}},
        "required": ["id", "tldr", "summary"], "additionalProperties": False}}},
    "required": ["items"], "additionalProperties": False,
}
SUMMARY_TASK = ("Для кожного матеріалу нижче напиши українською:\n"
                "- tldr: 2–3 короткі пункти (до 12 слів кожен) з головними фактами й цифрами;\n"
                "- summary: 1–2 речення суті без повторення заголовка.\n"
                "Пиши лише те, що є в тексті. Нічого не додавай від себе.\n\n")


class LLM:
    def __init__(self, cfg: dict, month_spent: float):
        import anthropic  # імпорт тут, щоб збирач працював і без бібліотеки

        self.anthropic = anthropic
        self.client = anthropic.Anthropic(max_retries=3, timeout=120.0)
        self.model = cfg["llm"]["model"]
        self.system = [{"type": "text", "text": build_system_prompt(cfg), "cache_control": {"type": "ephemeral"}}]
        self.usage = {"input": 0, "output": 0, "cache_read": 0, "cache_write": 0, "calls": 0, "errors": 0}
        self.budget = float(cfg["llm"].get("monthly_budget_usd") or 0)
        self.month_spent = month_spent

    def cost(self) -> float:
        p = PRICES.get(self.model, PRICES["claude-haiku-5-5"])
        u = self.usage
        return (u["input"] * p[0] + u["output"] * p[1] + u["cache_read"] * p[2] + u["cache_write"] * p[3]) / 1e6

    def over_budget(self) -> bool:
        return bool(self.budget) and self.month_spent + self.cost() >= self.budget

    def call(self, user_text: str, schema: dict, max_tokens: int) -> list[dict]:
        if self.over_budget():
            raise RuntimeError("місячний бюджет вичерпано")
        try:
            resp = self.client.messages.create(
                model=self.model,
                max_tokens=max_tokens,
                system=self.system,
                thinking={"type": "disabled"},
                output_config={"effort": "low", "format": {"type": "json_schema", "schema": schema}},
                messages=[{"role": "user", "content": user_text}],
            )
        except self.anthropic.APIError as e:
            self.usage["errors"] += 1
            log("  модель: помилка", type(e).__name__, str(e)[:200])
            return []
        u = resp.usage
        self.usage["calls"] += 1
        self.usage["input"] += u.input_tokens or 0
        self.usage["output"] += u.output_tokens or 0
        self.usage["cache_read"] += getattr(u, "cache_read_input_tokens", 0) or 0
        self.usage["cache_write"] += getattr(u, "cache_creation_input_tokens", 0) or 0
        if resp.stop_reason != "end_turn":
            log("  модель: stop_reason", resp.stop_reason)
            if resp.stop_reason != "max_tokens":
                return []
        text = next((b.text for b in resp.content if b.type == "text"), "")
        try:
            return json.loads(text)["items"]
        except (ValueError, KeyError):
            self.usage["errors"] += 1
            log("  модель: невалідний JSON (ймовірно, обрізано max_tokens)")
            return []

    def triage(self, items: list[dict], cfg: dict, src_names: dict) -> None:
        topics = set(cfg["topics"].keys()) | {"Інше"}
        for i in range(0, len(items), TRIAGE_BATCH):
            chunk = items[i:i + TRIAGE_BATCH]
            lines = []
            for it in chunk:
                body = it.get("lead") or it.get("text") or ""
                lines.append(f"{it['id']} | {src_names[it['s']]} | {it['title']} | {clean_text(body, 400)}")
            res = self.call("Оціни ці публікації (id | джерело | заголовок | початок тексту):\n\n" + "\n".join(lines),
                            TRIAGE_SCHEMA, max_tokens=60 * len(chunk) + 200)
            by_id = {r["id"]: r for r in res}
            for it in chunk:
                r = by_id.get(it["id"])
                if not r:
                    continue
                it["score"] = max(0, min(100, int(r["score"])))
                it["topic"] = r["topic"] if r["topic"] in topics else it["topic"]
                it["why"] = r["why"].strip()
                it["imp"] = bool(r["imp"])

    def summarize(self, items: list[dict], src_names: dict) -> None:
        for i in range(0, len(items), SUMMARY_BATCH):
            chunk = items[i:i + SUMMARY_BATCH]
            parts = []
            for it in chunk:
                text = it.get("_text") or it.get("text") or it.get("lead") or ""
                parts.append(f"### {it['id']}\nДжерело: {src_names[it['s']]}\nЗаголовок: {it['title']}\n"
                             f"Текст: {clean_text(text, TEXT_FOR_LLM)}")
            res = self.call(SUMMARY_TASK + "\n\n".join(parts), SUMMARY_SCHEMA, max_tokens=350 * len(chunk) + 200)
            by_id = {r["id"]: r for r in res}
            for it in chunk:
                r = by_id.get(it["id"])
                if r:
                    it["tldr"] = [x.strip() for x in r["tldr"] if x.strip()][:3]
                    if r["summary"].strip():
                        it["body"] = [r["summary"].strip()]


# ---------------------------------------------------------------- основне
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(HERE / "sources.yaml"))
    ap.add_argument("--out", default="news.json")
    ap.add_argument("--no-llm", action="store_true", help="не викликати модель навіть за наявності ключа")
    args = ap.parse_args()
    t0 = time.time()

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    sources = cfg["sources"]
    src_names = {s["id"]: s["name"] for s in sources}
    out_path = Path(args.out)
    prev = {}
    if out_path.exists():
        try:
            prev = json.loads(out_path.read_text(encoding="utf-8"))
        except ValueError:
            log("попередній news.json пошкоджений — починаю з нуля")
    known = {it["id"]: it for it in prev.get("items", [])}
    prev_status = prev.get("sources", {})
    now = now_utc()
    keep_from = now - dt.timedelta(days=cfg.get("keep_days", 5))

    # 1. забрати списки з джерел (паралельно)
    status, fresh = {}, []
    with cf.ThreadPoolExecutor(8) as ex:
        futs = {ex.submit(fetch_source, s): s for s in sources}
        for f in cf.as_completed(futs):
            s = futs[f]
            st = {"ok": True, "err": None, "fetched": 0, "new": 0,
                  "last_ok": (prev_status.get(s["id"]) or {}).get("last_ok")}
            try:
                got = f.result()
                if not got:
                    raise ValueError("стрічка порожня або не розпізнана")
                st["fetched"] = len(got)
                st["last_ok"] = iso(now)
                for g in got:
                    g["s"] = s["id"]
                    g["id"] = item_id(g["url"])
                    if g["id"] not in known:
                        fresh.append(g)
            except Exception as e:  # noqa: BLE001 — одне джерело не має валити весь прогін
                st.update(ok=False, err=f"{type(e).__name__}: {str(e)[:150]}")
                log(f"[{s['id']}] помилка: {st['err']}")
            status[s["id"]] = st

    # 2. добрати сторінки для нових публікацій із сайтів (картинка, лід, текст для викладу)
    seen_ids, uniq = set(), []
    for g in fresh:
        if g["id"] not in seen_ids:
            seen_ids.add(g["id"])
            uniq.append(g)
    site_new = [g for g in uniq if not g["url"].startswith("https://t.me/")]
    with cf.ThreadPoolExecutor(8) as ex:
        list(ex.map(enrich, site_new))

    # 3. правила: стара дата, порожнє, стоп-слова, дублікати між сайтами
    new_items = []
    recent_titles = [(norm_title(it["title"]), it) for it in known.values()
                     if not it["url"].startswith("https://t.me/") and parse_iso(it.get("at_iso")) and
                     parse_iso(it["at_iso"]) > now - dt.timedelta(hours=48)]
    src_by_id = {s["id"]: s for s in sources}
    for g in uniq:
        is_tg = g["url"].startswith("https://t.me/")
        if not g.get("at") and not is_tg and not g.get("_err"):
            log(f"[{g['s']}] без дати публікації, ставлю час прогону: {g['url']}")
        at = g.get("at") or now
        if at < keep_from or not g.get("title") or (not is_tg and len(g["title"]) < 15):
            continue
        if excluded(g["title"], cfg.get("exclude_keywords", [])):
            continue
        pat = src_by_id[g["s"]].get("exclude_pattern")
        if pat and re.search(pat, g["title"]):
            continue
        it = {"id": g["id"], "s": g["s"], "url": g["url"], "title": g["title"], "lead": g.get("lead") or "",
              "image": g.get("image"), "at_iso": iso(at), "score": None, "why": "", "imp": False, "also": []}
        if g.get("text"):
            it["text"] = g["text"]
        it["topic"] = topic_by_keywords(f"{it['title']} {it['lead']} {it.get('text', '')[:400]}", cfg["topics"])
        if g.get("_text"):
            it["_text"] = g["_text"]
        if not it["url"].startswith("https://t.me/"):
            nt = norm_title(it["title"])
            dup = next((o for t, o in recent_titles if o["s"] != it["s"] and
                        difflib.SequenceMatcher(None, t, nt).ratio() >= 0.82), None)
            if dup:
                if not any(a["s"] == it["s"] for a in dup["also"]):
                    dup["also"].append({"s": it["s"], "url": it["url"]})
                continue
            recent_titles.append((nt, it))
        new_items.append(it)
        status[it["s"]]["new"] += 1

    # 4. модель (якщо є ключ і бюджет)
    month = now.strftime("%Y-%m")
    month_costs = dict(prev.get("stats", {}).get("cost_by_month", {}))
    llm_stats = None
    use_llm = bool(os.environ.get("ANTHROPIC_API_KEY")) and not args.no_llm
    if use_llm:
        llm = LLM(cfg, month_spent=float(month_costs.get(month, 0)))
        # нові + ті, що з'явилися за останню добу й ще не оцінені (наприклад, до появи ключа)
        pending = new_items + [it for it in known.values() if it.get("score") is None and
                               parse_iso(it.get("at_iso")) and parse_iso(it["at_iso"]) > now - dt.timedelta(hours=24)]
        pending = sorted(pending, key=lambda x: x["at_iso"], reverse=True)[: cfg["llm"].get("max_items_per_run", 400)]
        try:
            log(f"модель: оцінюю {len(pending)}")
            llm.triage(pending, cfg, src_names)
            weights = {s["id"]: float(s.get("weight", 1.0)) for s in sources}
            for it in pending:
                if it.get("score") is not None:
                    it["score"] = int(min(100, round(it["score"] * weights.get(it["s"], 1.0))))
            thr = cfg["llm"].get("summary_threshold", 60)
            to_sum = [it for it in pending if (it.get("score") or 0) >= thr and not it.get("tldr") and
                      (it.get("_text") or len(it.get("text", "")) > 500 or len(it.get("lead", "")) > 200)]
            log(f"модель: виклад для {len(to_sum)}")
            llm.summarize(to_sum, src_names)
        except RuntimeError as e:
            log("модель зупинена:", e)
        month_costs[month] = round(float(month_costs.get(month, 0)) + llm.cost(), 4)
        llm_stats = {**llm.usage, "cost_usd": round(llm.cost(), 4), "model": llm.model}

    # 5. зібрати стрічку
    items = [it for it in known.values() if parse_iso(it.get("at_iso")) and parse_iso(it["at_iso"]) >= keep_from]
    items += new_items
    for it in items:
        it.pop("_text", None)
    items.sort(key=lambda x: x["at_iso"], reverse=True)
    items = items[: cfg.get("max_items", 700)]

    win = now - dt.timedelta(hours=cfg.get("every_hours", 6))
    recent = [it for it in items if parse_iso(it["at_iso"]) >= win]
    scored = [it for it in recent if it.get("score") is not None]
    brief, used_src = [], set()
    for it in sorted(scored, key=lambda x: x["score"], reverse=True):  # топ-3 з різних джерел
        if it["s"] not in used_src and it["score"] >= 50:
            brief.append(it["id"])
            used_src.add(it["s"])
        if len(brief) == 3:
            break

    src_out = {}
    for s in sources:
        st = status.get(s["id"], {})
        src_out[s["id"]] = {
            "name": s["name"], "short": s.get("short", s["name"][:3]), "type": {"rss": "RSS", "wp_json": "Сайт", "html": "Сайт",
                                                                              "telegram": "Telegram"}[s["type"]],
            "handle": ("@" + s["handle"]) if s.get("handle") else None,
            "url": s.get("home") or (f"https://t.me/{s['handle']}" if s.get("handle") else s["url"]),
            "c": s.get("color", "#555555"), "ok": st.get("ok", False), "err": st.get("err"),
            "last_ok": st.get("last_ok"), "fetched": st.get("fetched", 0), "new": st.get("new", 0),
        }

    out = {
        "version": 1,
        "generated_at": iso(now),
        "every_hours": cfg.get("every_hours", 6),
        "interests": [re.split(r"[:—]", x)[0].strip() for x in cfg["interests"]],
        "topics": list(cfg["topics"].keys()),
        "sources": src_out,
        "brief": brief,
        "stats": {
            "fetched": sum(st.get("fetched", 0) for st in status.values()),
            "new": len(new_items),
            "llm": llm_stats,
            "cost_by_month": month_costs,
            "duration_s": round(time.time() - t0, 1),
        },
        "items": items,
    }
    tmp = out_path.with_suffix(".tmp")
    tmp.write_text(json.dumps(out, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    tmp.replace(out_path)
    log(f"готово: {len(new_items)} нових, у стрічці {len(items)}, {out['stats']['duration_s']} с"
        + (f", модель ${llm_stats['cost_usd']}" if llm_stats else ", без моделі"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
