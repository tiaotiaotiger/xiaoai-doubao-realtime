"""高德地图路线规划：识别问路语句并生成可播报的路线文本。"""
import dataclasses
import math
import re
import time

import requests

BASE = "https://restapi.amap.com"


@dataclasses.dataclass
class NavIntent:
    dest: str
    origin: str = ""
    mode: str = "auto"  # auto / transit / driving / walking / bicycling


@dataclasses.dataclass
class Place:
    name: str
    location: str
    citycode: str
    cityname: str = ""


MODE_WORDS = [
    ("driving", r"开车|驾车|自驾|打车|打的|出租车|滴滴"),
    ("walking", r"步行|走路|走过去"),
    ("bicycling", r"骑车|骑行|骑自行车|骑电动车|骑电瓶车"),
    ("transit", r"坐地铁|乘地铁|地铁|坐公交|乘公交|公交车|公交|公共交通"),
]
MODE_RE = "|".join(p for _, p in MODE_WORDS)

BAD_DEST = re.compile(
    r"^(哪|哪里|哪儿|那|那里|这|这里|哪儿玩|玩|吃饭|睡觉|上班|上学|医院看看|买菜|逛街|旅游|旅行|出差|健身|跑步|"
    r"超市|医院|银行|厕所|洗手间|卫生间|公园|商场|饭店|餐厅|药店|学校|公司|外面|楼下|门口|附近)$"
)


def _clean_place(s: str) -> str:
    s = re.sub(r"^(一下|一趟|趟|了)", "", s or "")
    s = re.sub(r"(那边|那里|那儿|这边|去玩|玩|看看|逛逛|吧|呢|啊|呀|吗|的|去|走)+$", "", s)
    return s.strip()


def parse_nav_intent(text: str, last: NavIntent | None = None) -> NavIntent | None:
    s = re.sub(r"[。！？!?，,、\s]+", "", text or "")
    s = re.sub(r"^(请问|帮我查一下|帮我查查|帮我看看|帮我|麻烦|我想知道|告诉我|那|那么|嗯|我想问一下|问一下)+", "", s)
    if not s or len(s) > 52:
        return None

    mode = "auto"
    for m, p in MODE_WORDS:
        if re.search(rf"(?:{p})(?!站)", s):
            mode = m
            break

    # 追问：开车呢 / 从南京南站出发 / 这家公司怎么去 / 我说的是某某
    if last:
        if re.fullmatch(rf"(如果|要是)?({MODE_RE})(去|过去|的话)?(呢|要多久|多久|怎么走|怎么样|需要多久)?", s):
            return NavIntent(last.dest, last.origin, mode)
        m = re.fullmatch(r"(我)?(从|在)(.{2,15}?)(出发|走|过去|出来|去)(呢|的话)?", s)
        if m:
            return NavIntent(last.dest, _clean_place(m.group(3)), last.mode)
        if re.fullmatch(r"(要|需要)?(多久|多长时间|多远|多少钱)(呢)?", s):
            return NavIntent(last.dest, last.origin, last.mode)
        if re.search(r"(这家?公司|这个地方|这个地址|那儿|那里|它)(在哪|在哪里|怎么去|怎么走|路线)?", s) or re.search(
            r"(现在)?(这个地址|这个地方).*(怎么去|怎么走|怎么坐)", s
        ):
            return NavIntent(last.dest, last.origin, mode if mode != "auto" else last.mode)
        m = re.match(r"^(我说的是|我是说|是去|不是去|改去)(.+)$", s)
        if m:
            dest2 = _clean_place(m.group(2))
            if 2 <= len(dest2) <= 28:
                return NavIntent(dest2, last.origin, last.mode)

    body = re.sub(rf"(如果|要是)?({MODE_RE})(?!站)", "", s)
    body = re.sub(r"^(我们想|我们要|我想|我要|我们|我|想|要)", "", body)

    origin = ""
    m = re.match(r"^从(.{2,15}?)(出发)?(怎么|如何|怎样|到|去|至|前往)", body)
    if m:
        origin = _clean_place(m.group(1))
        body = body[m.end(1) + len(m.group(2) or ""):]
        if origin in ("家", "家里", "我家", "这里", "这儿"):
            origin = ""

    dest = ""
    patterns = [
        r"^(?:怎么|如何|怎样|咋)(?:去|到|前往|走到)(.+)$",
        r"^(?:导航|带我去|带我到|规划路线|规划一下路线|查路线|路线规划)(?:到|去|至)?(.+)$",
        r"^(?:去|到|前往|至)(.+?)(?:怎么|如何|怎样|咋)(?:走|去|坐车|乘车|过去|前往|坐|换乘|转车).*$",
        r"^(?:去|到|前往|至)(.+?)(?:坐|乘|搭)(?:什么|几路|哪路|哪趟|哪个|几号线|哪条).*$",
        r"^(?:去|到|前往|至)(.+?)(?:要|需要|大概|大约|得)?(?:多久|多长时间|几个小时|多少分钟|多远|多少公里|多少钱|几公里|几站).*$",
        r"^(?:去|到|前往|至)(.+?)的?(?:路线|导航|交通|出行方式).*$",
        r"^(.+?)(?:怎么|如何|怎样|咋)(?:走|去|过去|前往)(?:呢|啊)?$",
        r"^(.+?)(?:离这|离这里|离我家|离我|距离这里|距离我家)(?:有)?多远.*$",
    ]
    for p in patterns:
        m = re.match(p, body)
        if m:
            dest = m.group(1)
            break
    if not dest and mode != "auto":
        m = re.match(r"^(?:去|到|前往|至)(.+)$", body)
        if m:
            dest = m.group(1)
    if not dest and origin and re.search(r"(路线|导航|多久|多远|怎么|坐车)", s):
        m = re.match(r"^(?:去|到|至|前往)(.+)$", body)
        if m:
            dest = m.group(1)

    dest = _clean_place(dest)
    if len(dest) < 2 or len(dest) > 28 or BAD_DEST.match(dest) or re.match(r"^(这|那|它|他|她|你)", dest):
        return None
    if re.search(r"(怎么|什么|为什么|可以|能不能|好吃|好玩|天气|电影|音乐|歌|今天|明天|昨天|早上|晚上|现在|时候)", dest):
        return None
    return NavIntent(dest, origin, mode)


def _num(v) -> float:
    try:
        return float(v)
    except (TypeError, ValueError):
        return 0.0


def fmt_dist(m: float) -> str:
    if m < 1000:
        return f"{max(10, int(round(m / 10.0) * 10))}米"
    return f"{m / 1000:.1f}公里".replace(".0公里", "公里")


def fmt_time(sec: float) -> str:
    mins = max(1, int(round(sec / 60.0)))
    if mins < 60:
        return f"{mins}分钟"
    h, r = divmod(mins, 60)
    return f"{h}小时{r}分钟" if r else f"{h}小时"


def _stop(name: str) -> str:
    name = name.replace("·", "")
    return name if name.endswith("站") else f"{name}站"


def _line(name: str) -> str:
    return re.sub(r"[（(].*?[)）]", "", name).strip()


def _haversine(a: str, b: str) -> float:
    x1, y1 = map(float, a.split(","))
    x2, y2 = map(float, b.split(","))
    dx = math.radians(x2 - x1) * math.cos(math.radians((y1 + y2) / 2))
    dy = math.radians(y2 - y1)
    return 6371000 * math.hypot(dx, dy)


class AmapNav:
    def __init__(self, cfg: dict):
        self.key = cfg.get("key", "")
        self.city = cfg.get("city", "南京")
        self.citycode = cfg.get("citycode", "025")
        self.home = Place("家", cfg.get("home_location", ""), self.citycode, self.city)
        self.session = requests.Session()
        self._places: dict[str, Place] = {}

    @property
    def enabled(self) -> bool:
        return bool(self.key and self.home.location)

    def _get(self, path: str, **params) -> dict:
        params["key"] = self.key
        for attempt in range(3):
            data = self.session.get(BASE + path, params=params, timeout=5).json()
            if data.get("status") == "1":
                return data
            info = data.get("info", "")
            if "QPS" in info and attempt < 2:
                time.sleep(0.4)
                continue
            raise RuntimeError(f"高德接口错误: {info}")
        return {}

    def find_place(self, name: str) -> Place | None:
        if name in ("家", "家里", "我家", "回家"):
            return self.home
        if name in self._places:
            return self._places[name]
        pois = self._get("/v5/place/text", keywords=name, region=self.citycode, page_size=5).get("pois") or []
        if not pois:
            pois = self._get("/v5/place/text", keywords=name, page_size=5).get("pois") or []
        pois = [p for p in pois if isinstance(p.get("location"), str) and "," in p["location"]]
        if not pois:
            return None
        p = pois[0]
        place = Place(p["name"], p["location"], p.get("citycode") or self.citycode, p.get("cityname") or "")
        self._places[name] = place
        return place

    def _path(self, kind: str, o: Place, d: Place) -> tuple[dict, dict]:
        data = self._get(f"/v5/direction/{kind}", origin=o.location, destination=d.location, show_fields="cost")
        route = data.get("route") or {}
        paths = route.get("paths") or []
        if not paths:
            raise RuntimeError("没有找到路线")
        return route, paths[0]

    def driving(self, o: Place, d: Place, taxi: bool = False) -> str:
        route, p = self._path("driving", o, d)
        cost = p.get("cost") or {}
        roads: dict[str, float] = {}
        for st in p.get("steps") or []:
            rn = st.get("road_name")
            if rn:
                roads[rn] = roads.get(rn, 0) + _num(st.get("step_distance"))
        top = set(sorted(roads, key=roads.get, reverse=True)[:3])
        via = [r for r in roads if r in top]
        text = f"{'打车' if taxi else '开车'}全程约{fmt_dist(_num(p.get('distance')))}，大约{fmt_time(_num(cost.get('duration')))}"
        if via:
            text += f"，主要经过{'、'.join(via)}"
        tolls = _num(cost.get("tolls"))
        if tolls:
            text += f"，过路费约{tolls:g}元"
        fare = _num(route.get("taxi_cost"))
        if taxi and fare:
            text += f"，打车费约{fare:g}元"
        return text + "。"

    def simple(self, kind: str, o: Place, d: Place) -> str:
        _, p = self._path(kind, o, d)
        dur = _num((p.get("cost") or {}).get("duration") or p.get("duration"))
        label = "步行" if kind == "walking" else "骑行"
        return f"{label}全程约{fmt_dist(_num(p.get('distance')))}，大约{fmt_time(dur)}。"

    def transit(self, o: Place, d: Place) -> str:
        data = self._get("/v5/direction/transit/integrated", origin=o.location, destination=d.location,
                         city1=o.citycode, city2=d.citycode, show_fields="cost", AlternativeRoute=5)
        transits = (data.get("route") or {}).get("transits") or []
        if not transits:
            return ""
        pure = [t for t in transits if not any(s.get("taxi") for s in t.get("segments") or [])]
        t = (pure or transits)[0]
        steps = []
        walk = 0.0
        rides = 0
        for seg in t.get("segments") or []:
            w = seg.get("walking")
            if isinstance(w, dict):
                walk += _num(w.get("distance"))
            bus = seg.get("bus")
            if isinstance(bus, dict) and bus.get("buslines"):
                b = bus["buslines"][0]
                dep, arr = b["departure_stop"], b["arrival_stop"]
                line = _line(b.get("name", ""))
                n = int(_num(b.get("via_num"))) + 1
                if walk >= 50 and (rides == 0 or walk >= 150):
                    steps.append(f"步行{fmt_dist(walk)}到{_stop(dep['name'])}")
                walk = 0.0
                verb = "乘坐" if rides == 0 else "换乘"
                part = f"{verb}{line}，坐{n}站到{_stop(arr['name'])}"
                ex = (arr.get("exit") or {}).get("name") if isinstance(arr.get("exit"), dict) else ""
                if ex and ex not in ("出入口", "出口"):
                    part += f"，从{ex}出站"
                steps.append(part)
                rides += 1
            rail = seg.get("railway")
            if isinstance(rail, dict) and rail.get("name"):
                dep, arr = rail["departure_stop"], rail["arrival_stop"]
                if walk >= 50 and rides == 0:
                    steps.append(f"步行{fmt_dist(walk)}到{_stop(dep['name'])}")
                walk = 0.0
                tm = str(dep.get("time") or "")
                at = ""
                if len(tm) == 4 and tm.isdigit():
                    at = f"{int(tm[:2])}点{int(tm[2:])}分的" if int(tm[2:]) else f"{int(tm[:2])}点的"
                steps.append(f"乘坐{at}{rail.get('trip') or _line(rail['name'])}次列车到{_stop(arr['name'])}")
                rides += 1
            taxi = seg.get("taxi")
            if isinstance(taxi, dict) and taxi.get("distance"):
                walk = 0.0
                steps.append(f"打车{fmt_dist(_num(taxi.get('distance')))}")
                rides += 1
        if not rides:
            return ""
        if walk >= 50:
            steps.append(f"再步行{fmt_dist(walk)}到达")
        cost = t.get("cost") or {}
        text = "，".join(steps) + f"。全程大约{fmt_time(_num(cost.get('duration')))}"
        fee = _num(cost.get("transit_fee"))
        if fee:
            text += f"，票价约{fee:g}元"
        return text + "。"

    @staticmethod
    def _txt(v) -> str:
        if v is None or isinstance(v, (list, dict)):
            return ""
        return str(v).strip()

    _WEATHER_ALIAS = {"桂枝": "贵池", "贵职": "贵池", "贵池": "贵池"}
    _WEATHER_SKIP = ("今天", "明天", "后天", "现在", "早上", "晚上", "外面", "本地", "咱们", "我们", "一下", "什么", "这个")

    def _weather_cities(self, query: str, default_city: str) -> list[str]:
        s = re.sub(r"[。！？!?，,、\s]+", "", query or "")
        named = ""
        km = re.search(r"(天气|气温|多少度|几度|下雨)", s)
        if km:
            tail = re.sub(r"的$", "", s[: km.start()])
            tail = re.sub(r"(今天|明天|后天|现在|早上|晚上|今儿|明儿)$", "", tail)
            tail = re.sub(r"的$", "", tail)
            for n in (3, 4, 2):
                if len(tail) < n:
                    continue
                cand = tail[-n:]
                if cand in self._WEATHER_SKIP:
                    continue
                if cand.endswith(("市", "区", "县", "旗")) and n >= 3:
                    named = self._WEATHER_ALIAS.get(cand, cand)
                    break
                if n == 2:
                    named = self._WEATHER_ALIAS.get(cand, cand)
                    break
        raw = named or default_city or self.city
        out = []
        for c in (raw, raw[:-1] if raw.endswith(("市", "区", "县", "旗")) else ""):
            if c and c not in out:
                out.append(c)
        return out

    def _weather_live(self, city: str) -> str:
        data = self._get("/v3/weather/weatherInfo", city=city, extensions="base")
        lives = data.get("lives") or []
        if not lives:
            return ""
        w = lives[0]
        place = self._txt(w.get("city")) or city
        weather = self._txt(w.get("weather"))
        temp = self._txt(w.get("temperature"))
        wind = self._txt(w.get("winddirection"))
        power = self._txt(w.get("windpower"))
        text = f"{place}现在{weather}，{temp}度"
        if wind:
            text += f"，{wind}风{power}级" if power else f"，{wind}风"
        return text + "。"

    def _weather_cast(self, city: str, day_idx: int) -> str:
        data = self._get("/v3/weather/weatherInfo", city=city, extensions="all")
        forecasts = data.get("forecasts") or []
        if not forecasts:
            return ""
        f0 = forecasts[0]
        casts = f0.get("casts") or []
        if day_idx >= len(casts):
            return ""
        c = casts[day_idx]
        place = self._txt(f0.get("city")) or city
        label = ("今天", "明天", "后天")[day_idx]
        dw, nw = self._txt(c.get("dayweather")), self._txt(c.get("nightweather"))
        dt, nt = self._txt(c.get("daytemp")), self._txt(c.get("nighttemp"))
        wtxt = dw if dw == nw or not nw else f"{dw}转{nw}"
        if nt and dt:
            return f"{place}{label}{wtxt}，{nt}到{dt}度。"
        return f"{place}{label}{wtxt}。"

    def weather_report(self, query: str, default_city: str = "") -> str:
        if not self.key:
            return ""
        s = re.sub(r"[。！？!?，,、\s]+", "", query or "")
        day_idx = None
        if "后天" in s:
            day_idx = 2
        elif "明天" in s:
            day_idx = 1
        elif "今天" in s and re.search(r"(今天.*(天气|气温|下雨)|天气预报)", s):
            day_idx = 0
        last_err = None
        for city in self._weather_cities(query, default_city):
            try:
                text = self._weather_cast(city, day_idx) if day_idx is not None else self._weather_live(city)
            except Exception as e:
                last_err = e
                text = ""
            if text:
                return text
        if last_err:
            raise last_err
        return ""

    def plan(self, intent: NavIntent, raw_text: str = "") -> str:
        o = self.find_place(intent.origin) if intent.origin else self.home
        d = self.find_place(intent.dest)
        if not o or not d:
            return ""
        head = f"从{o.name}到{d.name}，"
        taxi = bool(re.search(r"打车|打的|出租车|滴滴", raw_text))
        if intent.mode == "driving":
            return head + self.driving(o, d, taxi)
        if intent.mode in ("walking", "bicycling"):
            return head + self.simple(intent.mode, o, d)
        if _haversine(o.location, d.location) < 800:
            return head + self.simple("walking", o, d)
        t = self.transit(o, d)
        if not t:
            return head + self.driving(o, d)
        if intent.mode == "transit":
            return head + t
        try:
            route, p = self._path("driving", o, d)
            dur = _num((p.get("cost") or {}).get("duration"))
            extra = f"如果开车，大约{fmt_time(dur)}。"
        except Exception:
            extra = ""
        return head + t + extra
