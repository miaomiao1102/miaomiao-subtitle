import re

from .adapters import Segment


def _ts(seconds: float, sep: str) -> str:
    ms = int(round(seconds * 1000))
    h, ms = divmod(ms, 3600000)
    m, ms = divmod(ms, 60000)
    s, ms = divmod(ms, 1000)
    return f"{h:02d}:{m:02d}:{s:02d}{sep}{ms:03d}"


def _lines(seg: Segment, lang: str, multi_speaker: bool = False) -> list[str]:
    # 多人对话时 SRT/VTT 带说话人标记方便校对；烧进视频的 ASS 不带。
    prefix = (f"说话人{seg.speaker}：" if multi_speaker
              and getattr(seg, "speaker", None) is not None else "")
    if lang == "ko":
        return [prefix + seg.ko]
    if lang == "zh":
        return [prefix + seg.zh]
    return [prefix + seg.zh, seg.ko]  # bilingual: Chinese first, Korean below


def _multi_speaker(segs: list[Segment]) -> bool:
    return len({s.speaker for s in segs
                if getattr(s, "speaker", None) is not None}) > 1


def to_srt(segs: list[Segment], lang: str = "bilingual") -> str:
    segs = [s for s in segs if getattr(s, "kind", "caption") != "annotation"]
    multi = _multi_speaker(segs)
    blocks = []
    for i, seg in enumerate(segs, 1):
        blocks.append(
            f"{i}\n{_ts(seg.start, ',')} --> {_ts(seg.end, ',')}\n"
            + "\n".join(_lines(seg, lang, multi))
        )
    return "\n\n".join(blocks) + "\n"


def to_vtt(segs: list[Segment], lang: str = "bilingual") -> str:
    blocks = ["WEBVTT"]
    caption_segs = [s for s in segs
                    if getattr(s, "kind", "caption") != "annotation"]
    multi = _multi_speaker(caption_segs)
    for seg in caption_segs:
        blocks.append(
            f"{_ts(seg.start, '.')} --> {_ts(seg.end, '.')}\n"
            + "\n".join(_lines(seg, lang, multi))
        )
    return "\n\n".join(blocks) + "\n"


def _ass_ts(seconds: float) -> str:
    cs = int(round(max(0.0, seconds) * 100))
    h, cs = divmod(cs, 360000)
    m, cs = divmod(cs, 6000)
    s, cs = divmod(cs, 100)
    return f"{h}:{m:02d}:{s:02d}.{cs:02d}"


def _ass_escape(text: str) -> str:
    return (text.replace("\\", "\\\\").replace("{", "(").replace("}", ")")
            .replace("\r", " ").replace("\n", " ").strip())


FONT_SIZES = {"small": 81, "medium": 100, "large": 127}  # % of base
BASE_FONT_RATIO = 0.052  # of frame height at 100%
FONTS = {"sans": "Noto Sans CJK SC", "serif": "Noto Serif CJK SC"}
# libass treats ASS Fontsize as the font line height (ascent+descent
# = 1.448em for Noto CJK), so glyphs render at Fontsize/1.448.
# Scale up so burned glyph size equals the web preview font-size.
ASS_FONT_SCALE = 1.448
# ASS colours are &HAABBGGRR (alpha 00=opaque, FF=transparent).
# BorderStyle=3: opaque box, box colour = OutlineColour, padding = Outline.
STYLES = {
    "white_box":  dict(primary="&H00000000", outline_col="&H00FFFFFF",
                       back_col="&H00FFFFFF", border_style=3, shadow=0),
    "black_box":  dict(primary="&H00FFFFFF", outline_col="&H66000000",
                       back_col="&H66000000", border_style=3, shadow=0),
    "pink_box":   dict(primary="&H005B18C2", outline_col="&H00E8D6FF",
                       back_col="&H00E8D6FF", border_style=3, shadow=0),
    "cyan_glass": dict(primary="&H00FFFFFF", outline_col="&H55A87F0E",
                       back_col="&H55A87F0E", border_style=3, shadow=0),
    "outline":    dict(primary="&H00FFFFFF", outline_col="&H00000000",
                       back_col="&H64000000", border_style=1, shadow=1),
    "yellow_text": dict(primary="&H0000E6FF", outline_col="&H00000000",
                        back_col="&H64000000", border_style=1, shadow=1),
    # 2027-01-02 新预设（干净字幕组风）
    "thin_outline": dict(primary="&H00FFFFFF", outline_col="&H00000000",
                         back_col="&H64000000", border_style=1, shadow=1),
    "soft_shadow": dict(primary="&H00FFFFFF", outline_col="&H00000000",
                        back_col="&H64000000", border_style=1, shadow=2),
    "black_bar": dict(primary="&H00FFFFFF", outline_col="&H73000000",
                      back_col="&H73000000", border_style=3, shadow=0),
    "pink_white": dict(primary="&H00C49EFF", outline_col="&H00000000",
                       back_col="&H64000000", border_style=1, shadow=1),
    "yellow_black": dict(primary="&H005EE4FF", outline_col="&H00000000",
                         back_col="&H64000000", border_style=1, shadow=1),
    "plain_white": dict(primary="&H00FFFFFF", outline_col="&H00000000",
                        back_col="&H64000000", border_style=1, shadow=0),
}
WEIGHTS = {"normal": 0, "bold": -1, "extrabold": -1}

# Each preset expressed as custom parameters; a request `custom` object is
# merged over the chosen preset and overrides it field by field.
PRESET_CUSTOM = {
    "white_box":  dict(box="box", box_color="#ffffff", box_opacity=100,
                       box_radius=8, font_color="#000000", outline="off",
                       outline_color="#000000", outline_width=2, shadow="off"),
    "black_box":  dict(box="box", box_color="#000000", box_opacity=60,
                       box_radius=8, font_color="#ffffff", outline="off",
                       outline_color="#000000", outline_width=2, shadow="off"),
    "pink_box":   dict(box="box", box_color="#ffd6e8", box_opacity=100,
                       box_radius=8, font_color="#c2185b", outline="off",
                       outline_color="#c2185b", outline_width=2, shadow="off"),
    "cyan_glass": dict(box="box", box_color="#0e7fa8", box_opacity=67,
                       box_radius=8, font_color="#ffffff", outline="off",
                       outline_color="#06384d", outline_width=2, shadow="off"),
    "outline":    dict(box="none", box_color="#000000", box_opacity=60,
                       box_radius=8, font_color="#ffffff", outline="on",
                       outline_color="#000000", outline_width=3, shadow="on"),
    "yellow_text": dict(box="none", box_color="#000000", box_opacity=60,
                        box_radius=8, font_color="#ffe600", outline="on",
                        outline_color="#000000", outline_width=3, shadow="on"),
    "thin_outline": dict(box="none", box_color="#000000", box_opacity=55,
                         box_radius=8, font_color="#ffffff", outline="on",
                         outline_color="#000000", outline_width=1.5,
                         shadow="on", shadow_strength=2, line_spacing=1.3),
    "soft_shadow": dict(box="none", box_color="#000000", box_opacity=55,
                        box_radius=8, font_color="#ffffff", outline="off",
                        outline_color="#000000", outline_width=0,
                        shadow="on", shadow_strength=5, line_spacing=1.3),
    "black_bar": dict(box="box", box_color="#000000", box_opacity=55,
                      box_radius=8, font_color="#ffffff", outline="off",
                      outline_color="#000000", outline_width=0,
                      shadow="off", shadow_strength=0, line_spacing=1.3),
    "pink_white": dict(box="none", box_color="#000000", box_opacity=55,
                       box_radius=8, font_color="#ff9ec4", outline="on",
                       outline_color="#000000", outline_width=1.5,
                       shadow="on", shadow_strength=2, line_spacing=1.3),
    "yellow_black": dict(box="none", box_color="#000000", box_opacity=55,
                         box_radius=8, font_color="#ffe45e", outline="on",
                         outline_color="#000000", outline_width=1.5,
                         shadow="on", shadow_strength=2, line_spacing=1.3),
    "plain_white": dict(box="none", box_color="#000000", box_opacity=55,
                        box_radius=8, font_color="#ffffff", outline="off",
                        outline_color="#000000", outline_width=0,
                        shadow="off", shadow_strength=0, line_spacing=1.3),
}
CUSTOM_FIELDS = {"box", "box_color", "box_opacity", "box_radius",
                 "font_color", "font_size", "weight", "font",
                 "outline", "outline_color", "outline_width", "shadow",
                 "shadow_strength", "line_spacing", "font_weight"}
_HEX_RE = re.compile(r"^#?[0-9a-fA-F]{6}$")


def _ass_color(hex_color: str, opacity: float = 100) -> str:
    """#RRGGBB + opacity% -> ASS &HAABBGGRR (alpha 00=opaque)."""
    h = hex_color.lstrip("#")
    r, g, b = h[0:2], h[2:4], h[4:6]
    alpha = round((100 - opacity) / 100 * 255)
    return f"&H{alpha:02X}{b}{g}{r}".upper()


def validate_custom(custom) -> dict:
    """Validate/normalize a custom style dict; raise ValueError if bad."""
    if custom is None:
        return {}
    if not isinstance(custom, dict):
        raise ValueError("custom must be an object")
    unknown = set(custom) - CUSTOM_FIELDS
    if unknown:
        raise ValueError(f"unknown custom fields: {sorted(unknown)}")
    out = {}
    for field, allowed in (("box", {"none", "box"}),
                           ("outline", {"on", "off"}),
                           ("shadow", {"on", "off"}),
                           ("font", set(FONTS)),
                           ("weight", set(WEIGHTS))):
        if field in custom:
            if custom[field] not in allowed:
                raise ValueError(f"invalid custom.{field}: {custom[field]}")
            out[field] = custom[field]
    for field in ("box_color", "font_color", "outline_color"):
        if field in custom:
            v = str(custom[field])
            if not _HEX_RE.match(v):
                raise ValueError(f"invalid custom.{field}: {v} (want #RRGGBB)")
            out[field] = "#" + v.lstrip("#").lower()
    for field, lo, hi in (("box_opacity", 0, 100), ("box_radius", 0, 40),
                          ("outline_width", 0, 6), ("font_size", 30, 200),
                          ("shadow_strength", 0, 10),
                          ("line_spacing", 0.8, 2.0), ("font_weight", 100, 900)):
        if field in custom:
            try:
                v = float(custom[field])
            except (TypeError, ValueError):
                raise ValueError(f"invalid custom.{field}: {custom[field]}")
            if not lo <= v <= hi:
                raise ValueError(
                    f"invalid custom.{field}: {v} ({lo}-{hi})")
            out[field] = v
    return out


def _font_pct(font_size) -> float:
    if isinstance(font_size, (int, float)):
        return min(200.0, max(30.0, float(font_size)))
    if str(font_size).strip().isdigit():
        return min(200.0, max(30.0, float(font_size)))
    return float(FONT_SIZES.get(font_size, 100))


def to_ass(segs: list[Segment], lang: str = "bilingual",
           font_size="medium", position: str = "bottom",
           width: int = 1280, height: int = 720,
           style: str = "outline", font: str = "sans",
           weight: str = "bold", font_weight: float | None = None,
           onscreen: list | None = None,
           custom: dict | None = None,
           pos_x: float | None = None, pos_y: float | None = None,
           font_ratio: float | None = None) -> str:
    """ASS burn-in, 6 style presets plus free-form custom overrides.
    font_size: small|medium|large or percent 60-200. font: sans|serif.
    weight: normal|bold|extrabold (extrabold = bold + slight horizontal
    stretch/extra outline, installed Noto CJK only ships Regular/Bold).
    custom (merged over the preset): box none|box, box_color/box_opacity/
    box_radius, font_color, font_size, weight, font, outline on|off +
    outline_color/outline_width 0-6, shadow on|off. Note: ASS opaque-box
    (BorderStyle=3) has no true rounded corners and its Outline field is
    the box padding, so box_radius only widens padding here (the web
    preview renders true CSS radius) and text outline does not draw
    separately while a box is on.
    lang: zh burns the Chinese line, ko the Korean line, bilingual burns
    both (Chinese main, Korean below at 0.75x size) so the export-mode
    live preview matches the burned result exactly.
    pos_x/pos_y: subtitle-block centre as percent (0-100) of frame
    width/height, matching the web preview drag position; rendered as
    ASS an5 pos(round(pos_x/100*width), round(pos_y/100*height)).
    Without them, legacy bottom/top margin placement is used.
    font_ratio: main font size as a fraction of frame height
    (web preview: font_px = stage_height * font_ratio, with
    font_ratio = 0.052 * font_size_percent/100); overrides font_size."""
    cust = validate_custom(custom)
    if cust:
        merged = dict(PRESET_CUSTOM.get(style, PRESET_CUSTOM["outline"]))
        merged.update(cust)
        font = merged.pop("font", font)
        weight = merged.pop("weight", weight)
        if "font_weight" in merged:
            font_weight = merged.pop("font_weight")
        if "font_size" in merged:
            font_size = merged.pop("font_size")
        pct = _font_pct(font_size)
        zh_px = max(10, round(height * (font_ratio if font_ratio else BASE_FONT_RATIO * pct / 100)))
        _fw = float(font_weight) if font_weight else {"normal": 400, "bold": 700, "extrabold": 900}.get(weight, 700)
        _faux = 0  # real Black weight now, no faux thickening
        primary = _ass_color(merged["font_color"])
        _ss = float(merged.get("shadow_strength", 3))
        shadow_px = (max(1, round(zh_px * 0.02 * _ss))
                     if merged["shadow"] == "on" and _ss > 0 else 0)
        if merged["box"] == "box":
            border_style = 3
            box_col = _ass_color(merged["box_color"], merged["box_opacity"])
            outline_col = back_col = box_col
            outline = max(4, round(zh_px * 0.18 + merged["box_radius"] * 0.6))
        else:
            border_style = 1
            outline_col = _ass_color(merged["outline_color"])
            back_col = "&H64000000"
            if merged["outline"] == "on" and merged["outline_width"] > 0:
                outline = max(1, round(merged["outline_width"]
                                       * height / 720 * 1.5)) + _faux
            elif _faux > 0:
                outline, outline_col = _faux, primary
            else:
                outline = 0
        st = dict(primary=primary, outline_col=outline_col,
                  back_col=back_col, border_style=border_style,
                  shadow=shadow_px)
    else:
        pct = _font_pct(font_size)
        zh_px = max(10, round(height * (font_ratio if font_ratio else BASE_FONT_RATIO * pct / 100)))
        _fw = float(font_weight) if font_weight else {"normal": 400, "bold": 700, "extrabold": 900}.get(weight, 700)
        _faux = 0  # real Black weight now, no faux thickening
        st = STYLES.get(style, STYLES["outline"])
        if st["border_style"] == 3:
            outline = max(6, round(zh_px * 0.28))
        elif style in ("soft_shadow", "plain_white"):
            outline = _faux
            if _faux > 0:
                st = dict(st, outline_col=st["primary"])
        elif style in ("thin_outline", "pink_white", "yellow_black"):
            outline = max(1, round(1.5 * height / 720 * 1.5)) + _faux
        else:
            outline = max(2, round(zh_px * (0.13 if style == "yellow_text" else 0.09))) + _faux
    align = 8 if position == "top" else 2
    if position == "bottom" and lang in ("bilingual", "zh"):
        # Chinese goes under the original on-screen Korean, hugging the
        # bottom edge so it does not cover that Korean line.
        margin_v = max(10, round(height * 0.025))
    else:
        margin_v = max(16, round(height * 0.045))
    margin_lr = max(20, round(width * 0.04))
    # Multi-weight Noto CJK (fonts-noto-cjk-extra): pick the named
    # weight family so the slider is continuous, not Regular/Bold steps.
    _fw = float(font_weight) if font_weight else {"normal": 400, "bold": 700, "extrabold": 900}.get(weight, 700)
    _suffix = ("Thin" if _fw < 200 else "Light" if _fw < 300 else
               "DemiLight" if _fw < 400 else "" if _fw < 500 else
               "Medium" if _fw < 600 else "Bold" if _fw < 800 else "Black")
    if font == "serif" and _suffix in ("Thin", "DemiLight"):
        _suffix = "Light" if _fw < 300 else "Regular"
        if _suffix == "Regular":
            _suffix = ""
    bold = 0
    scale_x = 100
    font_name = FONTS.get(font, FONTS["sans"]) + ((" " + _suffix) if _suffix else "")
    header = f"""[Script Info]
Title: Export subtitles
ScriptType: v4.00+
PlayResX: {width}
PlayResY: {height}
WrapStyle: 0
ScaledBorderAndShadow: yes

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Onscreen,{font_name},{max(12, round(height * 0.034))},&H00FFFFFF,&H000000FF,&H80000000,&H80000000,-1,0,0,0,100,100,0,0,3,{max(4, round(height * 0.012))},0,8,{margin_lr},{margin_lr},{margin_v},1
Style: Default,{font_name},{round(zh_px * ASS_FONT_SCALE)},{st['primary']},&H000000FF,{st['outline_col']},{st['back_col']},{bold},0,0,0,{scale_x},100,0,0,{st['border_style']},{outline},{st['shadow']},{align},{margin_lr},{margin_lr},{margin_v},1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
    ko_px = max(8, round(zh_px * 0.75))
    ko_fs = round(ko_px * ASS_FONT_SCALE)
    pos_tag = ""
    # libass centres the 1.448em line box, so the glyph visual centre
    # lands ~0.085em below \pos (measured 720p: +3-4px at 100% size).
    # Shift up so burn-in matches the CSS preview centre (<=1px).
    pos_dy = round(zh_px * 0.085)
    if pos_x is not None and pos_y is not None:
        px = round(min(100.0, max(0.0, float(pos_x))) / 100 * width)
        py = round(min(100.0, max(0.0, float(pos_y))) / 100 * height) - pos_dy
        pos_tag = f"{{\\an5\\pos({px},{py})}}"
    line_spacing = float((cust or {}).get("line_spacing", 1.3)) \
        if cust else 1.3
    events = []
    for seg in segs:
        if getattr(seg, "kind", "caption") == "annotation":
            # 中文自动标在原韩文标注底下 (bbox ratios -> ASS pos).
            zh = _ass_escape(seg.zh)
            bbox = seg.bbox or {}
            if not zh or lang == "ko" or not bbox:
                continue
            cx = round((float(bbox.get("x", 0))
                        + float(bbox.get("w", 0)) / 2) * width)
            below = round((float(bbox.get("y", 0))
                           + float(bbox.get("h", 0))) * height) + 4
            below = min(below, height - 8)
            events.append(
                f"Dialogue: 1,{_ass_ts(seg.start)},{_ass_ts(seg.end)},"
                f"Onscreen,,0,0,0,,{{\\an8\\pos({cx},{below})}}{zh}")
            continue
        if lang == "ko":
            text = _ass_escape(seg.ko)
        elif lang == "zh":
            text = _ass_escape(seg.zh)
        else:  # bilingual: Chinese main + Korean below at 0.75x
            zh_t, ko_t = _ass_escape(seg.zh), _ass_escape(seg.ko)
            text = zh_t + (f"\\N{{\\fs{ko_fs}}}{ko_t}" if ko_t else "")
        if not text.strip("\\N{}fs0123456789 "):
            continue
        if pos_tag and lang == "bilingual" and _ass_escape(seg.ko) and st["border_style"] != 3:
            # Line spacing: two events, centres offset by line heights.
            cy = round(min(100.0, max(0.0, float(pos_y))) / 100 * height) - pos_dy
            cx = round(min(100.0, max(0.0, float(pos_x))) / 100 * width)
            gap = (line_spacing - 1.0) * zh_px
            zh_y = round(cy - (ko_px + gap) / 2)
            ko_y = round(cy + (zh_px + gap) / 2)
            events.append(
                f"Dialogue: 0,{_ass_ts(seg.start)},{_ass_ts(seg.end)},"
                f"Default,,0,0,0,,{{\\an5\\pos({cx},{zh_y})}}"
                f"{_ass_escape(seg.zh)}")
            events.append(
                f"Dialogue: 0,{_ass_ts(seg.start)},{_ass_ts(seg.end)},"
                f"Default,,0,0,0,,{{\\an5\\pos({cx},{ko_y})}}"
                f"{{\\fs{ko_fs}}}{_ass_escape(seg.ko)}")
            continue
        events.append(
            f"Dialogue: 0,{_ass_ts(seg.start)},{_ass_ts(seg.end)},"
            f"Default,,0,0,0,,{pos_tag}{text}")
    for it in onscreen or []:
        zh = _ass_escape(str(it.get("zh", "")))
        if not zh:
            continue
        cx = round((float(it.get("x", 0)) + float(it.get("w", 0)) / 2) * width)
        below = round((float(it.get("y", 0)) + float(it.get("h", 0))) * height) + 4
        below = min(below, height - 8)
        events.append(
            f"Dialogue: 1,{_ass_ts(float(it.get('start', 0)))},"
            f"{_ass_ts(float(it.get('end', 0)))},Onscreen,,0,0,0,,"
            f"{{\\an8\\pos({cx},{below})}}{zh}")
    return header + "\n".join(events) + "\n"
