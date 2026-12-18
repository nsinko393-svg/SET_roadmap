"""Збирач стрічки «Новини» (версія 2).

Двічі на день (GitHub Actions, 09:00 і 19:00 за Києвом) забирає нові матеріали з джерел у sources.yaml,
ділить їх на «публікації» (колонки, статті, інтерв'ю, аналітика, великі Telegram-пости) і «новини»,
відсіює нецікаве за темами з sources.yaml і, якщо є ANTHROPIC_API_KEY, оцінює релевантність моделлю Claude.
Результат — news.json, який читає сторінка «Новини».

Запуск:  python news/collect.py --out news.json   (без ключа API працює без моделі)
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
from bs4 import BeautifulSoup, NavigableString

try:
    import trafilatura
except ImportError:  # без бібліотеки не визначимо довжину статті — тоді тип береться з налаштувань джерела
    trafilatura = None

HERE = Path(__file__).resolve().parent
UA = {"User-Agent": "Mozilla/5.0 (compatible; SET-news-collector/1.0; personal news reader)",
      "Accept-Language": "uk,en;q=0.8"}
TIMEOUT = 25
LEAD_MAX = 300          # символів ліду: на сторінці не показується, лише для пошуку й моделі
SNIPPET_MAX = 600       # символів тексту Telegram-поста для пошуку й моделі
TRIAGE_BATCH = 40
PRICES = {  # $ за 1 млн токенів: вхід, вихід, читання з кешу, запис у кеш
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
        t = dt.datetime.fromisoformat(s.strip().replace("Z", "+00:00"))
        return t if t.tzinfo else t.replace(tzinfo=dt.timezone.utc)
    except ValueError:
        return None


def fix_url(u: str) -> str:
    return ("https:" + u) if u.startswith("//") else u


def canon_url(u: str) -> str:
    p = urlsplit(fix_url(u.strip()))
    q = "&".join(x for x in p.query.split("&") if x and not x.lower().startswith(("utm_", "fbclid", "gclid")))
    return urlunsplit(("https", p.netloc.lower().removeprefix("www."), p.path.rstrip("/") or "/", q, ""))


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


ZW = re.compile("[\u200b\u200c\u200d\u2060\ufeff]")
LEADING_JUNK = re.compile(r"^[^\w«\"„(]+", re.UNICODE)   # емодзі, стрілки, маркери на початку


def first_line_title(text: str, limit: int = 140) -> str:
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
    r = session.get(fix_url(url), timeout=TIMEOUT, **kw)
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


def text_length(html_text: str) -> int | None:
    if trafilatura is None:
        return None
    try:
        return len(trafilatura.extract(html_text, include_comments=False, include_tables=False) or "")
    except Exception:  # noqa: BLE001
        return None


# ---------------------------------------------------------------- читання джерел
def fetch_rss(feed: dict) -> list[dict]:
    parsed = feedparser.parse(get(feed["url"]).content)
    out = []
    for e in parsed.entries:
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
        out.append({"url": fix_url(link), "title": clean_text(e.get("title"), 200), "lead": clean_text(summary, LEAD_MAX),
                    "image": fix_url(img) if img else None, "at": at})
    return out


def fetch_wp_json(feed: dict) -> list[dict]:
    out = []
    for p in get(feed["url"]).json():
        img = None
        try:
            img = p["_embedded"]["wp:featuredmedia"][0]["source_url"]
        except (KeyError, IndexError, TypeError):
            pass
        at = parse_iso((p.get("date_gmt") or "") + "Z") if p.get("date_gmt") else parse_iso(p.get("date"))
        out.append({"url": p["link"], "title": clean_text(p.get("title", {}).get("rendered"), 200),
                    "lead": clean_text(p.get("excerpt", {}).get("rendered"), LEAD_MAX), "image": img, "at": at})
    return out


def fetch_html(feed: dict) -> list[dict]:
    """Сторінка-список без RSS: беремо посилання на статті; самі статті відкриваємо пізніше (enrich)."""
    r = get(feed["url"])
    pat = re.compile(feed["link_pattern"])
    links = []
    for a in BeautifulSoup(r.text, "html.parser").find_all("a", href=True):
        u = urljoin(r.url, a["href"]).split("#")[0].split("?")[0]   # без ?src=main тощо — інакше дублікати
        if pat.search(u) and u not in links:
            links.append(u)
    return [{"url": u, "title": "", "lead": "", "image": None, "at": None} for u in links[: feed.get("max_links", 25)]]


# ---------------- Telegram: повні пости (текст з посиланнями, фото, відео, прев'ю посилання)
INLINE = {"b": "b", "strong": "b", "i": "i", "em": "i", "u": "u", "s": "s", "del": "s",
          "code": "code", "pre": "pre", "blockquote": "blockquote"}
BG_URL = re.compile(r"background-image:\s*url\(['\"]?([^'\")]+)")


def tg_html(el) -> str:
    """Безпечний HTML тексту поста: лише посилання, переноси й просте форматування."""
    out = []
    for node in el.children:
        if isinstance(node, NavigableString):
            out.append(html.escape(ZW.sub("", str(node)), quote=False))
        elif node.name == "br":
            out.append("<br>")
        elif node.name == "i" and "emoji" in (node.get("class") or []):
            out.append(html.escape(node.get_text(), quote=False))
        elif node.name == "a":
            href, inner = node.get("href", ""), tg_html(node)
            if href.startswith(("https://", "http://")):
                out.append(f'<a href="{html.escape(href)}">{inner}</a>')
            else:
                out.append(inner)
        elif node.name in INLINE:
            t = INLINE[node.name]
            out.append(f"<{t}>{tg_html(node)}</{t}>")
        else:
            out.append(tg_html(node))   # tg-emoji, tg-spoiler, span тощо — лише вміст
    return "".join(out)


def bg(el) -> str | None:
    m = BG_URL.search(el.get("style", "")) if el else None
    return fix_url(m.group(1)) if m else None


def parse_tg_message(m) -> dict | None:
    post = m["data-post"]
    tel = m.select_one(".tgme_widget_message_text.js-message_text")   # не цитата відповіді
    text, body = "", ""
    if tel:
        body = tg_html(tel).strip()
        for br in tel.find_all("br"):
            br.replace_with("\n")
        text = re.sub(r"\n{3,}", "\n\n", ZW.sub("", html.unescape(tel.get_text()))).strip()
    photos = [u for u in (bg(p) for p in m.select(".tgme_widget_message_photo_wrap")) if u]
    videos = []
    for v in m.select(".tgme_widget_message_video_player"):
        tag = v.select_one("video[src]")
        videos.append({"src": fix_url(tag["src"]) if tag else None,
                       "poster": bg(v.select_one(".tgme_widget_message_video_thumb"))})
    preview = None
    lp = m.select_one("a.tgme_widget_message_link_preview")
    if lp:
        def t(sel):
            e = lp.select_one(sel)
            return clean_text(e.get_text(" ")) if e else ""
        preview = {"url": lp.get("href"), "site": t(".link_preview_site_name"), "title": t(".link_preview_title"),
                   "desc": clean_text(t(".link_preview_description"), 300),
                   "image": bg(lp.select_one(".link_preview_image, .link_preview_right_image"))}
    if not text and not photos and not videos:
        return None
    tm = m.select_one(".tgme_widget_message_date time[datetime]") or m.select_one("time[datetime]")
    return {"post": post, "url": f"https://t.me/{post}", "at": parse_iso(tm["datetime"]) if tm else None,
            "text": text, "html": body, "photos": photos, "videos": videos, "preview": preview}


def fetch_telegram(feed: dict, since: dt.datetime | None = None, pages: int = 3) -> list[dict]:
    """Останні пости публічного каналу (t.me/s/канал). Гортаємо назад, поки не дійдемо до since."""
    h, msgs, before = feed["handle"], [], None
    for _ in range(pages):
        r = get(f"https://t.me/s/{h}" + (f"?before={before}" if before else ""))
        soup = BeautifulSoup(r.text, "html.parser")
        page = [x for x in (parse_tg_message(m) for m in soup.select(".tgme_widget_message[data-post]")) if x]
        if not page:
            break
        msgs = page + msgs
        oldest = min((x["at"] for x in page if x["at"]), default=None)
        before = min(int(x["post"].rsplit("/", 1)[1]) for x in page)
        if not since or not oldest or oldest < since:
            break
    # кілька повідомлень поспіль (до 3 хв між ними) — один пост
    msgs.sort(key=lambda x: int(x["post"].rsplit("/", 1)[1]))
    groups = []
    for x in msgs:
        g = groups[-1] if groups else None
        if g and x["at"] and g[-1]["at"] and (x["at"] - g[-1]["at"]).total_seconds() <= 180:
            g.append(x)
        else:
            groups.append([x])
    out = []
    for g in groups:
        text = "\n\n".join(x["text"] for x in g if x["text"]).strip()
        if len(text) < 40 and not any(x["photos"] or x["videos"] for x in g):
            continue
        first = g[0]
        tg = {"html": "<br><br>".join(x["html"] for x in g if x["html"]),
              "photos": [p for x in g for p in x["photos"]], "videos": [v for x in g for v in x["videos"]],
              "preview": next((x["preview"] for x in g if x["preview"]), None), "parts": len(g)}
        img = (tg["photos"] or [None])[0] or next((v["poster"] for v in tg["videos"] if v["poster"]), None) \
            or (tg["preview"] or {}).get("image")
        out.append({"url": first["url"], "title": first_line_title(text) if text else "Пост без тексту",
                    "text": text, "lead": "", "image": img, "at": first["at"], "tg": tg})
    return out


FETCHERS = {"rss": fetch_rss, "wp_json": fetch_wp_json, "html": fetch_html, "telegram": fetch_telegram}


def feeds_of(src: dict) -> list[dict]:
    if src.get("feeds"):
        return src["feeds"]
    return [{k: src[k] for k in ("type", "url", "handle", "link_pattern", "max_links", "kind") if k in src}]


def fetch_source(src: dict, since: dt.datetime | None) -> tuple[list[dict], str | None]:
    """Усі стрічки джерела. Якщо сайт не віддав нічого, а є fallback_telegram — беремо канал.
    Повертає (матеріали, примітка для журналу)."""
    got, errs = [], []
    for feed in feeds_of(src):
        try:
            items = fetch_telegram(feed, since) if feed["type"] == "telegram" else FETCHERS[feed["type"]](feed)
            for it in items:
                it["_feed_kind"] = feed.get("kind")
            got += items
        except Exception as e:  # noqa: BLE001 — одна стрічка не має валити джерело
            errs.append(f"{feed.get('url') or feed.get('handle')}: {type(e).__name__}: {str(e)[:120]}")
    note = "; ".join(errs) or None
    if not got and src.get("fallback_telegram"):
        got = fetch_telegram({"handle": src["fallback_telegram"]}, since)
        note = f"сайт недоступний ({note}), узято з Telegram @{src['fallback_telegram']}"
    if note:
        log(f"[{src['id']}] {note}")
    if not got:
        raise RuntimeError(note or "стрічка порожня або не розпізнана")
    return got, note


def enrich(item: dict, need_length: bool) -> dict:
    """Нова стаття з сайту: картинка, лід, час, заголовок (якщо їх нема) і довжина тексту для типу."""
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
    if need_length:
        item["_len"] = text_length(r.text)
    return item


# ---------------------------------------------------------------- теми й правила
APOS = re.compile("[’ʼ`´]")


class Topics:
    """words — початки слів без урахування регістру; abbr — цілі слова з урахуванням регістру (НБУ, ЄС, ШІ)."""

    def __init__(self, cfg: dict):
        self.rx = {}
        for name, spec in cfg.items():
            rxs = []
            if spec.get("words"):
                rxs.append(re.compile(r"(?<![\w'])(?:" + "|".join(
                    re.escape(APOS.sub("'", w.lower())) for w in spec["words"]) + ")", re.I))
            if spec.get("abbr"):
                rxs.append(re.compile(r"(?<![\w])(?:" + "|".join(re.escape(a) for a in spec["abbr"]) + r")(?![\w])"))
            self.rx[name] = rxs

    def hits(self, text: str) -> dict[str, int]:
        t = APOS.sub("'", text)
        res = {}
        for name, rxs in self.rx.items():
            n = sum(len(r.findall(t)) for r in rxs)
            if n:
                res[name] = n
        return res


def make_excluder(words: list[str]):
    if not words:
        return lambda _t: False
    rx = re.compile(r"(?<![\w'])(?:" + "|".join(re.escape(w.lower()) for w in words) + ")", re.I)
    return lambda t: bool(rx.search(APOS.sub("'", t)))


def tg_kind(text: str, parts: int, rule: dict) -> str:
    paras = [p for p in re.split(r"\n\s*\n", text) if len(p.strip()) > 20]
    if len(paras) <= 1:   # абзаци через один перенос
        paras = [p for p in text.split("\n") if len(p.strip()) > 60]
    n = len(text)
    return "pub" if (n >= rule.get("min_chars", 1400)
                     or len(paras) >= rule.get("min_paragraphs", 4) and n >= rule.get("min_chars_with_paragraphs", 900)
                     or parts >= 2 and n >= rule.get("min_chars_with_paragraphs", 900)) else "news"


def decide_kind(g: dict, src: dict, cfg: dict) -> str:
    for rule in src.get("kind_rules", []):
        if re.search(rule["pattern"], g["url"]):
            return rule["kind"]
    if g.get("tg"):
        return tg_kind(g.get("text", ""), g["tg"]["parts"], cfg.get("telegram_publication", {}))
    fk = g.get("_feed_kind") or src.get("kind") or "news"
    if fk == "auto":
        return "pub" if (g.get("_len") or 0) >= src.get("kind_by_length", 6000) else "news"
    return fk


# ---------------------------------------------------------------- модель
def build_system_prompt(cfg: dict) -> str:
    topics = ", ".join(cfg["topics"].keys())
    interests = "\n".join(f"- {x}" for x in cfg["interests"])
    # Промпт не має змінюватися між викликами (без дат і лічильників), інакше кеш не спрацює.
    return f"""Ти — редактор персональної стрічки для одного читача з України. Читач працює в освіті й стежить за економікою, державою, законодавством і технологіями. Йому потрібно точково, але змістовно: факти, цифри, рішення, аналітика й розбори. Не потрібні кримінал, ДТП, наслідки обстрілів без економічного чи державного виміру, спорт, шоу-бізнес, погода, реклама, розіграші.

Інтереси читача:
{interests}

Доступні теми (обирай рівно одну, дослівно): {topics}, Інше.

Кожен рядок — матеріал: id | джерело | тип (публікація — колонка, стаття, інтерв'ю, аналітика; новина — коротке повідомлення) | заголовок | початок тексту.

Оцінка score, ціле 0–100, — наскільки читачеві варто це прочитати:
- 85–100: прямо в інтересах і має наслідки чи нові дані: рішення НБУ чи уряду, бюджет, податки, закони для бізнесу, міжнародні зобов'язання України (ЄС, МВФ, НАТО, США), велике дослідження, суттєве в освіті, ШІ чи IT.
- 60–84: стосується інтересів, але вужче: огляд галузі, колонка експерта з аргументами, корисний пояснювальний текст, цікаво-пізнавальний розбір.
- 30–59: побічно (загальна політика без рішень, локальне, світові події без зв'язку з Україною чи економікою).
- 0–29: поза інтересами або порожнє (анонс ефіру, реклама, привітання, емоційний пост без фактів).
Оцінюй за змістом, а не за джерелом. Розгорнуті публікації за інтересами оцінюй вище за короткі новини на ту саму тему.

Поле why: чому це варто прочитати, 2–6 слів українською, без крапки. Якщо score < 30 — порожній рядок.
Поле imp: true лише для справді важливих подій дня (не більше одного з десяти матеріалів).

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
        if resp.stop_reason not in ("end_turn", "max_tokens"):
            log("  модель: stop_reason", resp.stop_reason)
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
            lines = [f"{it['id']} | {src_names[it['s']]} | {'публікація' if it['kind'] == 'pub' else 'новина'} | "
                     f"{it['title']} | {clean_text(it.get('lead') or it.get('text') or '', 400)}" for it in chunk]
            res = self.call("Оціни ці матеріали:\n\n" + "\n".join(lines), TRIAGE_SCHEMA, max_tokens=60 * len(chunk) + 200)
            by_id = {r["id"]: r for r in res}
            for it in chunk:
                r = by_id.get(it["id"])
                if not r:
                    continue
                it["score"] = max(0, min(100, int(r["score"])))
                it["topic"] = r["topic"] if r["topic"] in topics else it["topic"]
                it["why"] = r["why"].strip()
                it["imp"] = bool(r["imp"])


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
    src_by_id = {s["id"]: s for s in sources}
    src_names = {s["id"]: s["name"] for s in sources}
    topics = Topics(cfg["topics"])
    is_excluded = make_excluder(cfg.get("exclude_words", []))
    out_path = Path(args.out)
    prev = {}
    if out_path.exists():
        try:
            prev = json.loads(out_path.read_text(encoding="utf-8"))
        except ValueError:
            log("попередній news.json пошкоджений — починаю з нуля")
    if prev.get("version") != 2:
        prev = {"stats": prev.get("stats", {})}   # старий формат — збираємо наново, бюджет місяця зберігаємо
    known = {it["id"]: it for it in prev.get("items", [])}
    dropped = dict(prev.get("dropped", {}))   # відсіяні раніше — щоб не перевіряти (й не оцінювати моделлю) знову
    prev_status = prev.get("sources", {})
    now = now_utc()
    keep = cfg.get("keep_days", {"pub": 7, "news": 3})
    keep_from = {k: now - dt.timedelta(days=v) for k, v in keep.items()}
    oldest_keep = min(keep_from.values())
    since = parse_iso(prev.get("generated_at"))
    since = (since - dt.timedelta(hours=1)) if since else now - dt.timedelta(days=1)

    # 1. забрати списки з джерел (паралельно)
    status, fresh = {}, []
    with cf.ThreadPoolExecutor(8) as ex:
        futs = {ex.submit(fetch_source, s, since): s for s in sources}
        for f in cf.as_completed(futs):
            s = futs[f]
            st = {"ok": True, "err": None, "fetched": 0, "new": 0, "dropped": 0,
                  "last_ok": (prev_status.get(s["id"]) or {}).get("last_ok")}
            try:
                got, st["err"] = f.result()
                st["fetched"] = len(got)
                st["last_ok"] = iso(now)
                for g in got:
                    g["s"] = s["id"]
                    g["id"] = item_id(g["url"])
                    if g["id"] not in known and g["id"] not in dropped:
                        fresh.append(g)
            except Exception as e:  # noqa: BLE001 — одне джерело не має валити весь прогін
                st.update(ok=False, err=f"{type(e).__name__}: {str(e)[:150]}")
                log(f"[{s['id']}] помилка: {st['err']}")
            status[s["id"]] = st

    # 2. для нових статей із сайтів добрати сторінку, якщо бракує картинки, дати чи заголовка, або тип — за довжиною
    seen_ids, uniq = set(), []
    for g in fresh:
        if g["id"] not in seen_ids:
            seen_ids.add(g["id"])
            uniq.append(g)

    def needs_page(g):
        if g.get("tg"):
            return False
        auto = (g.get("_feed_kind") or src_by_id[g["s"]].get("kind")) == "auto"
        return auto or not g.get("image") or not g.get("at") or not g.get("title")

    todo = [g for g in uniq if needs_page(g) and (not g.get("at") or g["at"] >= oldest_keep)]
    with cf.ThreadPoolExecutor(8) as ex:
        list(ex.map(lambda g: enrich(g, (g.get("_feed_kind") or src_by_id[g["s"]].get("kind")) == "auto"), todo))

    # 3. тип, теми, відсів, дублікати
    new_items = []
    recent_titles = [(norm_title(it["title"]), it) for it in known.values()
                     if parse_iso(it["at_iso"]) > now - dt.timedelta(hours=48)]
    for g in uniq:
        src = src_by_id[g["s"]]
        is_tg = bool(g.get("tg"))
        at = g.get("at") or now
        kind = decide_kind(g, src, cfg)
        if at < keep_from.get(kind, oldest_keep) or not g.get("title") or (not is_tg and len(g["title"]) < 15):
            continue
        pat = src.get("exclude_pattern")
        probe = f"{g['title']} {g.get('lead', '')} {g.get('text', '')[:SNIPPET_MAX]}"
        hits = topics.hits(probe)
        reason = None
        if pat and re.search(pat, g["title"]):
            reason = "правило джерела"
        elif src.get("filter", "topics") == "topics" and is_excluded(g["title"]):
            reason = "стоп-слово"
        elif src.get("filter", "topics") == "topics" and not hits:
            reason = "не за темами"
        if reason:
            dropped[g["id"]] = iso(at)
            status[g["s"]]["dropped"] += 1
            continue
        topic = max(hits, key=hits.get) if hits else "Інше"
        # оцінка без моделі: скільки тем зачеплено + пріоритет джерела; модель згодом перепише score
        rs = min(100, 40 + 8 * min(len(hits), 3) + 4 * min(sum(hits.values()), 5)
                 + (15 if src.get("priority") else 0) + (10 if kind == "pub" else 0))
        rs = int(min(100, rs * float(src.get("weight", 1.0))))
        it = {"id": g["id"], "s": g["s"], "kind": kind, "url": g["url"], "title": g["title"],
              "lead": g.get("lead") or "", "image": g.get("image"), "at_iso": iso(at), "topic": topic,
              "rs": rs, "score": None, "why": "", "imp": False, "also": []}
        if is_tg:
            it["text"] = clean_text(g["text"], SNIPPET_MAX)
            it["tg"] = g["tg"]
        nt = norm_title(it["title"])
        dup = next((o for t, o in recent_titles if o["s"] != it["s"] and
                    difflib.SequenceMatcher(None, t, nt).ratio() >= 0.82), None)
        if dup:   # те саме в іншому джерелі — лише посилання «також у»
            if not any(a["s"] == it["s"] for a in dup["also"]):
                dup["also"].append({"s": it["s"], "url": it["url"]})
            continue
        recent_titles.append((nt, it))
        new_items.append(it)
        status[it["s"]]["new"] += 1

    # 4. модель (якщо є ключ і бюджет): оцінка; у відфільтрованих джерелах слабке відсіюється
    month = now.strftime("%Y-%m")
    month_costs = dict(prev.get("stats", {}).get("cost_by_month", {}))
    llm_stats = None
    if os.environ.get("ANTHROPIC_API_KEY") and not args.no_llm:
        llm = LLM(cfg, month_spent=float(month_costs.get(month, 0)))
        pending = sorted(new_items, key=lambda x: x["at_iso"], reverse=True)[: cfg["llm"].get("max_items_per_run", 300)]
        try:
            log(f"модель: оцінюю {len(pending)}")
            llm.triage(pending, cfg, src_names)
            floor = cfg["llm"].get("min_score", 40)
            for it in pending:
                src = src_by_id[it["s"]]
                if it["score"] is None:
                    continue
                it["score"] = int(min(100, round(it["score"] * float(src.get("weight", 1.0)))))
                if src.get("filter", "topics") == "topics" and it["score"] < floor:
                    it["_drop"] = True
        except RuntimeError as e:
            log("модель зупинена:", e)
        for it in [x for x in new_items if x.get("_drop")]:
            dropped[it["id"]] = it["at_iso"]
            status[it["s"]]["dropped"] += 1
            status[it["s"]]["new"] -= 1
        new_items = [x for x in new_items if not x.get("_drop")]
        month_costs[month] = round(float(month_costs.get(month, 0)) + llm.cost(), 4)
        llm_stats = {**llm.usage, "cost_usd": round(llm.cost(), 4), "model": llm.model}

    # 5. зібрати стрічку
    items = [it for it in known.values() if parse_iso(it["at_iso"]) >= keep_from.get(it["kind"], oldest_keep)]
    items += new_items
    items.sort(key=lambda x: x["at_iso"], reverse=True)
    items = items[: cfg.get("max_items", 800)]
    dropped = {k: v for k, v in dropped.items() if parse_iso(v) and parse_iso(v) >= oldest_keep}

    TYPE = {"rss": "RSS", "wp_json": "Сайт", "html": "Сайт", "telegram": "Telegram"}
    src_out = {}
    for s in sources:
        st = status.get(s["id"], {})
        ftype = feeds_of(s)[0]["type"]
        handle = s.get("handle") or next((f.get("handle") for f in feeds_of(s) if f.get("handle")), None)
        src_out[s["id"]] = {
            "name": s["name"], "short": s.get("short", s["name"][:3]), "type": TYPE[ftype],
            "handle": ("@" + handle) if handle else None, "priority": bool(s.get("priority")),
            "url": s.get("home") or (f"https://t.me/{handle}" if handle else feeds_of(s)[0].get("url")),
            "c": s.get("color", "#555555"), "ok": st.get("ok", False), "err": st.get("err"),
            "last_ok": st.get("last_ok"), "fetched": st.get("fetched", 0), "new": st.get("new", 0),
            "dropped": st.get("dropped", 0),
        }

    out = {
        "version": 2,
        "generated_at": iso(now),
        "schedule_kyiv": cfg.get("schedule_kyiv", ["09:00", "19:00"]),
        "limits": cfg.get("page_limits", {"publications": 12, "feed": 20}),
        "topics": list(cfg["topics"].keys()),
        "sources": src_out,
        "stats": {
            "fetched": sum(st.get("fetched", 0) for st in status.values()),
            "new": len(new_items),
            "dropped": sum(st.get("dropped", 0) for st in status.values()),
            "llm": llm_stats,
            "cost_by_month": month_costs,
            "duration_s": round(time.time() - t0, 1),
        },
        "items": items,
        "dropped": dropped,
    }
    tmp = out_path.with_suffix(".tmp")
    tmp.write_text(json.dumps(out, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    tmp.replace(out_path)
    kinds = {k: sum(1 for i in items if i["kind"] == k) for k in ("pub", "news")}
    log(f"готово: {len(new_items)} нових, відсіяно {out['stats']['dropped']}, у стрічці {len(items)} "
        f"(публікацій {kinds['pub']}, новин {kinds['news']}), {out['stats']['duration_s']} с"
        + (f", модель ${llm_stats['cost_usd']}" if llm_stats else ", без моделі"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
