"""Chinese count instructions for ordinary offline IEC-104 captures."""
import json
import re
import unicodedata
from dataclasses import dataclass

PROMPT = """将用户生成普通IEC-104离线抓包的要求转换为一行JSON。sessions为连接数，默认1。packets为用户说的包数。scope为total（全文件）或each（每条连接）。只有精确的PCAP包数可用。不明确、有冲突或有其他业务要求时输出null。
例：两条连接共四十一包 => {"sessions":2,"packets":41,"scope":"total"}
例：做三条会话，各十七个数据包 => {"sessions":3,"packets":17,"scope":"each"}
例：抓包中要有二十个包 => {"sessions":1,"packets":20,"scope":"total"}
例：只生成十二个I帧 => null
例：分两条连接，32个包 => null
用户："""


@dataclass(frozen=True)
class PacketRequest:
    sessions: int
    packets: int
    scope: str

    def budgets(self):
        if type(self.sessions) is not int or type(self.packets) is not int:
            raise ValueError("连接数和包数必须是正整数")
        if self.sessions < 1 or self.packets < 1 or self.scope not in ("each", "total"):
            raise ValueError("无效的连接数、包数或计数范围")
        count, extra = self.packets, 0
        if self.scope == "total":
            count, extra = divmod(self.packets, self.sessions)
        # Three handshake records, STARTDT ACT/CON, three close records.
        if count < 8:
            raise ValueError("当前完整会话至少需要8个包（握手3、启动2、关闭3）")
        return [count + (i < extra) for i in range(self.sessions)]


def understand(text, backend):
    raw = backend.generate(PROMPT + text + "\nJSON：").strip()
    try:
        obj = json.loads(raw)
        if not isinstance(obj, dict) or set(obj) != {"sessions", "packets", "scope"}:
            raise ValueError
        request = PacketRequest(**obj)
    except (ValueError, TypeError) as exc:
        raise ValueError(f"需要明确的普通IEC-104离线生成指令、连接数与精确包数。模型返回 {raw!r}") from exc
    request.budgets()
    return request


# Ground numbers and quantifiers before using a model prediction as a file size.
# Free-form phrasing is interpreted by the prefix. Directly stated constraints win.
NUM = r"[0-9]+|[零〇一二两三四五六七八九十百千万]+"
SESSION = re.compile(rf"({NUM})\s*(?:条|个|组|路)?\s*(?:TCP\s*)?(?:连接|会话)")
PACKET = re.compile(rf"({NUM})\s*(?:个|条|份)?\s*(?:数据包|报文|包)")
POSTFIX = re.compile(rf"(?:包数|包的数量|报文总数|数据包数量)\s*(?:正好|恰好|刚好|总共)?\s*(?:为|是|等于|定为)?\s*({NUM})")
DIGITS = dict(zip("零一二三四五六七八九", range(10)), 两=2, 〇=0)


UNSUPPORTED = re.compile(
    r"至少|至多|大约|大概|左右|不少于|超过|不到|多于|十来|几十|若干|"
    r"[0-9零一二三四五六七八九十百]\s*[到至~～]\s*[0-9零一二三四五六七八九十百]|"
    r"[0-9]\s*[-.]\s*[0-9]|负|[-－]\s*\d|[零一二三四五六七八九]点[零一二三四五六七八九]|"
    r"不含|不计|排除|不包括|不算|不生成|不要生成|不需要生成|"
    r"[ISU]\s*帧|ASDU|APDU|HTTP|Modbus|UDP|攻击|重放|篡改|载荷|每秒|持续",
    re.I,
)


def _number(token):
    if token.isdecimal():
        return int(token)
    if all(c in DIGITS for c in token):
        return int("".join(str(DIGITS[c]) for c in token))
    total = section = 0
    digit = None
    for c in token:
        if c in DIGITS:
            digit = DIGITS[c]
        elif c == "万":
            total += (section + (digit or 0)) * 10000
            section, digit = 0, None
        else:
            section += (1 if digit is None else digit) * {"十":10, "百":100, "千":1000}[c]
            digit = None
    return total + section + (digit or 0)


def checked_request(text, backend):
    original = text
    text = unicodedata.normalize("NFKC", text)
    text = re.sub(r"IEC[ -]?104|一〇四协议", "", text, flags=re.I)
    if UNSUPPORTED.search(text):
        raise ValueError("请指定普通 IEC-104 PCAP 的精确总包数或每条连接包数")
    # A model may hallucinate a number, even for grammatical Chinese.
    sessions = {_number(m[1]) for m in SESSION.finditer(text)}
    counts = {_number(m[1]) for pattern in (PACKET, POSTFIX) for m in pattern.finditer(text)}
    if len(sessions) > 1 or len(counts) > 1:
        raise ValueError("指令中有多个连接数或包数，请使用一个明确的计数要求")
    if not counts:
        raise ValueError("请明确写出需要多少个包")
    num_sessions = next(iter(sessions), 1)
    count = counts.pop()
    each = re.search(r"每(?:一)?(?:条|个|组)|各(?:自)?|分别|单条|另一条也一样", text)
    scope_text = re.sub(rf"(?:一共|总共|合计|共计|共)\s*(?:{NUM})\s*(?:条|个)?\s*(?:连接|会话)", "", text)
    total = re.search(r"合(?:计|起来|在一起)|加(?:起来|在一起)|总(?:共|计|数|包数)|一共|共计|共|全文件|总量|合并", scope_text)
    if num_sessions == 1:
        scope = "total"
    elif each and total:
        raise ValueError("请明确按每条连接或整个文件计数")
    elif each:
        scope = "each"
    elif total:
        scope = "total"
    else:
        raise ValueError("多条连接请说明包数是每条还是合计")
    request = PacketRequest(num_sessions, count, scope)
    request.budgets()
    # Keep unknown intents out of the generator. Store both predictions in the report.
    try:
        predicted = understand(original, backend)
    except ValueError:
        # Some positive file-output requests get "null". Retry the same intent
        # without presentation details, only for a single plain packet request.
        plain = re.fullmatch(
            rf"(?:请|麻烦)?(?:给我)?(?:生成|做|制作)\s*({NUM})\s*(?:个)?\s*(?:数据包|包)"
            r"(?:[,， ]*(?:并)?(?:保存|存|写)(?:在|为|成|入)?(?:一[个份])?[Pp][Cc][Aa][Pp](?:文件)?(?:中|里)?)?[。.!！]?",
            text.strip())
        if plain is None:
            raise
        predicted = understand(f"生成{count}个包", backend)
    return request, predicted
