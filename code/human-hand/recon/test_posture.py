from posture import posture


def test_wrong_postures():
    assert posture("20261105/哈农_No.4_大拇指躺平_BPM_90") == ("大拇指躺平", "错误")
    assert posture("20261111/哈农_No.3_小拇指侧躺_BPM_70_TAKE_02") == ("小拇指侧躺", "错误")
    assert posture("20261105/哈农_No.2_混合_BPM_60") == ("混合", "错误")
    assert posture("20261109/摇篮曲_折指_BPM_90") == ("折指", "错误")


def test_correct_and_unlabelled():
    assert posture("20261111/哈农_No.2_正确_BPM_80") == ("正确", "正确")
    assert posture("20261109/摇篮曲_BPM_85") == ("未标注", "未标注")
    assert posture("20261024/PLAYER_01/车尔尼_599_No.65_TIME_48S_BPM_70") == ("未标注", "未标注")
