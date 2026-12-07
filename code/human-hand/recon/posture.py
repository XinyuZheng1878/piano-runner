"""Hand posture a take was recorded with, from its name.  Some sessions (20261105, 1109, 1111) deliberately record wrong
postures; those takes are not expert demonstrations.

posture(take_id) -> (label, kind): kind is "正确" (correct), "错误" (a named wrong posture) or "未标注" (name says nothing).
"""
import re

WRONG = ["大拇指躺平", "小拇指躺平", "小拇指侧躺", "掌关节塌陷", "手腕过高", "手腕过低", "折指", "混合"]
TOKEN = re.compile("|".join(["正确"] + WRONG))


def posture(take_id):
    found = TOKEN.findall(take_id)
    if not found:
        return "未标注", "未标注"
    label = "+".join(dict.fromkeys(found))
    return label, ("正确" if found == ["正确"] * len(found) else "错误")
