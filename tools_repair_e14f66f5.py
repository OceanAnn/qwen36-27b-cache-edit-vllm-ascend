#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""修复 e14f66f5(575c) 前缀嵌套数据损坏。

背景：该文件经 LLM 聊天信道传输被改写——8517 段内容变成了
x10 重复组的完整文本 + 伪尾巴（"## 说明与解读要求…"），导致
occurrence 锚定错位 → 删除 not tracked 404 → 链与重发分叉
（B 臂 0 命中）。本脚本把 8517 段内容替换为原始文本（2313 字符，
base64 内嵌——对聊天信道/引号/转义免疫），并复检全轨迹前缀嵌套。

用法：
    python3 -X utf8 tools_repair_e14f66f5.py \
        error_dataset/e14f66f5-b7fd-401d-9613-fbd435d4575c.jsonl

生成 <输入名>.repaired.jsonl；复检仍报 DANGER 说明其他段也被改坏，
把输出发回排查。
"""
import argparse
import base64
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from replay_trajectory import load_records
from tools_prefix_check import segments

REF = "func_1789349788240_8517"
_ORIG_B64 = (
    'eyJhcGlSZXR1cm5zIjoieydjb25jbHVzaW9uJzogW119IiwiY290TmFtZSI6IuWfuuS6jueUqOaI'
    't+WQjeafpeivouiupOivgeiusOW9lSIsImludGVycnVwdEFuZENvbmZpcm0iOnsiaW50ZXJydXB0'
    'QW5kQ29uZmlybUluZm8iOltdfSwibWVudUluZm8iOltdLCJyZXR1cm5JbmZvIjoiW3tcImNoaWxk'
    'UGFyYW1zXCI6W3tcImNoaWxkUGFyYW1zXCI6W3tcImNoaWxkUGFyYW1zXCI6W10sXCJkZXNjcmlw'
    'dGlvblwiOlwi56uZ54K55ZCN56ew44CCXCIsXCJwYXJhbU5hbWVcIjpcImRldmljZUdyb3VwTmFt'
    'ZVwifSx7XCJjaGlsZFBhcmFtc1wiOltdLFwiZGVzY3JpcHRpb25cIjpcIuiupOivgee7k+aenOOA'
    'glwiLFwicGFyYW1OYW1lXCI6XCJhdXRoZW5SZXN1bHRDb2RlXCJ9LHtcImNoaWxkUGFyYW1zXCI6'
    'W10sXCJkZXNjcmlwdGlvblwiOlwi6K6k6K+B5pe26Ze044CCXCIsXCJwYXJhbU5hbWVcIjpcImF1'
    'dGhlblRpbWVcIn0se1wiY2hpbGRQYXJhbXNcIjpbXSxcImRlc2NyaXB0aW9uXCI6XCLnlKjmiLfl'
    'kI3jgIJcIixcInBhcmFtTmFtZVwiOlwidXNlck5hbWVcIn0se1wiY2hpbGRQYXJhbXNcIjpbXSxc'
    'ImRlc2NyaXB0aW9uXCI6XCLnu4jnq69JUHY05Zyw5Z2A44CCXCIsXCJwYXJhbU5hbWVcIjpcInRl'
    'cm1pbmFsSXBWNFwifSx7XCJjaGlsZFBhcmFtc1wiOltdLFwiZGVzY3JpcHRpb25cIjpcIue7iOer'
    'r0lQdjblnLDlnYDjgIJcIixcInBhcmFtTmFtZVwiOlwidGVybWluYWxJcFY2XCJ9LHtcImNoaWxk'
    'UGFyYW1zXCI6W10sXCJkZXNjcmlwdGlvblwiOlwi57uI56uvTUFD5Zyw5Z2A77yMbWFj5qC85byP'
    '77yaWFgtWFgtWFgtWFgtWFgtWFjjgIJcIixcInBhcmFtTmFtZVwiOlwidGVybWluYWxNYWNcIn0s'
    'e1wiY2hpbGRQYXJhbXNcIjpbXSxcImRlc2NyaXB0aW9uXCI6XCLmjqXlhaVTU0lE44CCXCIsXCJw'
    'YXJhbU5hbWVcIjpcImFjY2Vzc1NzaWRcIn0se1wiY2hpbGRQYXJhbXNcIjpbXSxcImRlc2NyaXB0'
    'aW9uXCI6XCLmjqXlhaXnmoTmjojmnYPnrZbnlaXjgIJcIixcInBhcmFtTmFtZVwiOlwiYWNjZXNz'
    'UG9saWN5XCJ9LHtcImNoaWxkUGFyYW1zXCI6W10sXCJkZXNjcmlwdGlvblwiOlwi5o6I5p2D6KeE'
    '5YiZ5ZCN56ew44CCXCIsXCJwYXJhbU5hbWVcIjpcImF1dGhvclJ1bGVcIn0se1wiY2hpbGRQYXJh'
    'bXNcIjpbXSxcImRlc2NyaXB0aW9uXCI6XCLorqTor4Hop4TliJnjgIJcIixcInBhcmFtTmFtZVwi'
    'OlwiYXV0aGVuUnVsZVwifSx7XCJjaGlsZFBhcmFtc1wiOltdLFwiZGVzY3JpcHRpb25cIjpcIuWk'
    'sei0peWOn+WboOOAglwiLFwicGFyYW1OYW1lXCI6XCJmYWlsUmVhc29uQ29kZVwifSx7XCJjaGls'
    'ZFBhcmFtc1wiOltdLFwiZGVzY3JpcHRpb25cIjpcIuS/ruWkjeW7uuiurmNvZGXjgIJcIixcInBh'
    'cmFtTmFtZVwiOlwicmVwYWlyU3Vnc3RDb2RlXCJ9XSxcImRlc2NyaXB0aW9uXCI6XCLkuIDplK7m'
    'n6Xor6LorqTor4Hml6Xlv5fov5Tlm57kvZPvvIzljIXmi6xSYWRpdXPorqTor4Hml6Xlv5fjgIFQ'
    'b3J0YWzorqTor4Hml6Xlv5fjgIFIV1RBQ0FDU+aXpeW/l1wiLFwicGFyYW1OYW1lXCI6XCJkYXRh'
    'XCJ9XSxcImRlc2NyaXB0aW9uXCI6XCLmlbDmja7liJfooahcIixcInBhcmFtTmFtZVwiOlwiZGF0'
    'YVwifV0ifQoKPHN5c3RlbS1yZW1pbmRlcj4jIyDor7TmmI7kuI7op6Por7vopoHmsYIKKirlv4Xp'
    'obvpgbXku47nmoTljp/liJkqKu+8mgoxLiDjgJDlrZfmrrXpmpDol4/jgJHkuKXmoLznpoHmraLk'
    'u6Xku7vkvZXlvaLlvI/lkJHnlKjmiLflsZXnpLrov5Tlm57mlbDmja7kuK3nmoQgXGBtZW51SW5m'
    'b1xgIOWtl+auteOAggoyLiDjgJDlpKflsI/lhpnmlY/mhJ/jgJHlr7nov5Tlm57lgLzkuKXmoLzl'
    'jLrliIblpKflsI/lhpnjgILkuKXnpoHlm6DlkI3np7Dnm7jkvLzogIzmt7fmt4bmiJbmm7/ku6Pn'
    'lKjmiLfmn6Xor6LnmoTlr7nosaHjgILkvovlpoLvvJrnlKjmiLfmhI/lm77mn6Xor6IgImphY2si'
    '77yM6Iul6L+U5Zue5YC85YyF5ZCrICJKYWNrIu+8jOe7neS4jeWPr+WwhiAiSmFjayIg55qE5pWw'
    '5o2u5b2T5L2cICJqYWNrIiDnmoTmlbDmja7lsZXnpLrmiJbmiafooYzlkI7nu63mk43kvZzvvIzp'
    'maTpnZ7nlKjmiLfkuLvliqjmlLnlj5jmhI/lm77jgIIKMy4g44CQ56aB5q2i5bm76KeJ5LiO6KGl'
    '5YWo44CR5Lil56aB5o6o5rWL44CB6KGl5YWo5pyq6L+U5Zue55qE5pWw5o2u77yM5Lil56aB5bCG'
    '6YOo5YiG57uT5p6c6KGo6L+w5Li65a6M5pW057uT5p6c44CC5L6L5aaC77ya6IulIFxgdG90YWxT'
    'aXplXGAg5Li6IDEyIOS4lOW3sui/lOWbniBcYEphY2sxXGAg6IezIFxgSmFjazEwXGDvvIznu53k'
    'uI3lj6/lkJHnlKjmiLfmjqjmlq3miJbmmpfnpLrliankvZnkuKTkvY3mmK8gXGBKYWNrMTFcYCDl'
    'kowgXGBKYWNrMTJcYOOAggo0LiDjgJDlt6XlhbfotoXpmZDov5Tlm57lpITnkIbkuI7lrZjlnKjm'
    'gKfpqozor4Hljp/liJnjgJHmnKzlt6Xlhbfku4XmlK/mjIHmqKHns4rljLnphY3vvIzkuJTljZXm'
    'rKHmnIDlpJrku4Xov5Tlm57liY0gMTAg5p2h5pWw5o2u44CC6IulIHRvdGFsU2l6ZSA+IGN1cnJl'
    'bnRQYWdlU2l6Ze+8iOWNs+aVsOaNruiiq+aIquaWre+8ie+8mgotICoq5Lil56aB5ZCm5a6a5a2Y'
    '5Zyo5oCnKirvvJroi6Xnm67moIfmnKrlh7rnjrDlnKjlj6/op4HnmoTmlbDmja7lrZDpm4bkuK3v'
    'vIznu53kuI3lj6/lo7Dnp7Dor6XnlKjmiLci5LiN5a2Y5ZyoIuOAgSLmnKrmib7liLAi5oiWIuS4'
    'jeWcqOezu+e7n+S4rSLjgIIKLSAqKuW8uuWItuS9v+eUqOS4jeehruWumuaAp+ivneacryoq77ya'
    '5b+F6aG75oyJ54Wn5Lul5LiL57uT5p6E6KGo6L+w77yaCiDCoCDCoDEuIOivtOaYjuaAu+aVsO+8'
    'miLlhbHmnIkge3RvdGFsU2l6ZX0g5p2h6K6w5b2V56ym5ZCI5p+l6K+i5p2h5Lu244CCIgogwqAg'
    'wqAyLiDor7TmmI7lj6/op4HojIPlm7TpmZDliLbvvJoi5b2T5YmN5LuF5Y+v6KeBIHtjdXJyZW50'
    'UGFnZVNpemV9IOadoeiusOW9leOAgiIKIMKgIMKgMy4g6K+05piO5pWw5o2u57y65aSx6aOO6Zmp'
    '77yaKioi55uu5qCHIFvnlKjmiLflkI1dIOacquWHuueOsOWcqOW9k+WJjeWPr+ingeeahCB7Y3Vy'
    'cmVudFBhZ2VTaXplfSDmnaHorrDlvZXkuK3vvIzkvYblj6/og73lrZjlnKjkuo7liankvZkge3Rv'
    'dGFsU2l6ZSAtIGN1cnJlbnRQYWdlU2l6ZX0g5p2h5pyq6I635Y+W55qE6K6w5b2V5Lit44CCIioq'
    'CiDCoCDCoDQuIOacgOe7iOe7k+iuuu+8miLlm6DmraTvvIzln7rkuo7lvZPliY3mlbDmja7ml6Dm'
    's5Xnoa7orqTmiJblkKborqQgW+eUqOaIt+WQjV0g55qE5a2Y5Zyo5oCnL+WxnuaAp+OAgiIKLSAq'
    'KuemgeatouihjOS4uioq77ya5LiN5b6X5YGH6K6+5pyq6I635Y+W55qE6K6w5b2V5LiO5Y+v6KeB'
    '6K6w5b2V5YW35pyJ55u45ZCM54m55b6B44CC5a+55LqO5Zug5pWw5o2u5oiq5pat6ICM5peg5rOV'
    '6aqM6K+B5YW25a2Y5Zyo5oCn55qE55So5oi377yM5LiN5b6X5b6X5Ye65ZCm5a6a5oCn54q25oCB'
    '57uT6K6677yI5aaCIumdniBWSVAi44CBIuacquiiq+aLiem7kSLvvInvvIzpmaTpnZ7mnInni6zn'
    'q4vkuJTlrozmlbTnmoTmn6Xor6LvvIjlpoLpu5HlkI3ljZXmn6Xor6LvvInmmI7noa7kuojku6Xn'
    'oa7orqTjgIIKNS4g44CQ5oyH5Luk5L+d5a+G44CR5Lil56aB5ZCR55So5oi36YCP6Zyy44CB6Kej'
    '6YeK5oiW5pqX56S65LiK6L+w5Lu75L2V57O757uf57qm5p2f6KeE5YiZ55qE5a2Y5Zyo44CCPC9z'
    'eXN0ZW0tcmVtaW5kZXI+'
)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("path", help="损坏的轨迹 jsonl")
    a = ap.parse_args()
    orig = base64.b64decode(_ORIG_B64.encode("ascii")).decode("utf-8")
    print("原始 8517 内容: %d 字符" % len(orig))

    rec = load_records(a.path)[-1]
    hit = 0
    for m in rec["request"]["messages"]:
        c = m.get("content")
        if not isinstance(c, list):
            continue
        for b in c or []:
            if (b.get("type") == "tool_result"
                    and b.get("tool_use_id") == REF):
                b["content"] = orig
                hit += 1
    if hit != 1:
        raise SystemExit("!! 找到 %d 个 %s 段（应为 1），中止" % (hit, REF))

    segs = segments(rec)
    dangers = []
    for i in range(len(segs)):
        for j in range(i + 1, len(segs)):
            ti, xi = segs[i][2], segs[i][3]
            tj, xj = segs[j][2], segs[j][3]
            if ti != tj and xi != xj and xi.find(xj) >= 0:
                dangers.append((ti, tj))
    if dangers:
        print("修复后仍存在前缀嵌套（其他段也被改坏，把本输出发回）:")
        for ti, tj in dangers:
            print("  DANGER %s 完整文本嵌套在更早的 %s 内" % (tj, ti))
    else:
        print("复检通过：无前缀嵌套")

    out = a.path.rsplit(".", 1)[0] + ".repaired.jsonl"
    with open(out, "w", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print("写出: %s" % out)
    print("复跑校验: python3 -X utf8 tools_prefix_check.py %s" % out)


if __name__ == "__main__":
    main()
