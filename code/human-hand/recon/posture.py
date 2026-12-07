"""Hand posture a take was recorded with.  Some sessions deliberately record wrong postures; those takes are not
expert demonstrations.  Source: meta.json intended_posture.name when the take has one (20261202 on), else the take name.

posture(take_id, take_dir=None) -> (label, kind): kind is "正确", "错误" (a named wrong posture) or "未标注".
"""
import json, os, re

WRONG = ["大拇指躺平", "小拇指躺平", "小拇指侧躺", "掌关节塌陷", "手腕过高", "手腕过低", "折指", "混合"]
TOKEN = re.compile("|".join(["正确"] + WRONG))


def _meta_name(take_dir):
    try:
        return (json.load(open(os.path.join(take_dir, "meta.json"), encoding="utf-8")).get("intended_posture") or {}).get("name") or ""
    except (OSError, ValueError, AttributeError):
        return ""


def _classify(text):
    found = TOKEN.findall(text)
    if not found:
        return None
    return "+".join(dict.fromkeys(found)), ("正确" if set(found) == {"正确"} else "错误")


def posture(take_id, take_dir=None):
    name = _meta_name(take_dir) if take_dir else ""
    return _classify(name) or _classify(take_id) or ("未标注", "未标注")
