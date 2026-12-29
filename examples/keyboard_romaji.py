"""A local reading hint. Composition and kanji selection belong to Windows IME."""

VOWELS = "aiueo"
KANA = {
    consonant + vowel: kana
    for consonant, row in (
        ("", "あいうえお"), ("k", "かきくけこ"), ("s", "さしすせそ"),
        ("t", "たちつてと"), ("n", "なにぬねの"), ("h", "はひふへほ"),
        ("m", "まみむめも"), ("r", "らりるれろ"), ("g", "がぎぐげご"),
        ("z", "ざじずぜぞ"), ("d", "だぢづでど"), ("b", "ばびぶべぼ"),
        ("p", "ぱぴぷぺぽ"), ("x", "ぁぃぅぇぉ"), ("l", "ぁぃぅぇぉ"),
    )
    for vowel, kana in zip(VOWELS, row)
}
KANA.update(ya="や", yu="ゆ", yo="よ", wa="わ", wo="を", wi="うぃ", we="うぇ",
            shi="し", chi="ち", tsu="つ", fu="ふ", ji="じ", nn="ん",
            xtu="っ", ltu="っ", xtsu="っ", ltsu="っ")
for prefix, base in (("ky", "き"), ("gy", "ぎ"), ("sy", "し"), ("sh", "し"),
                     ("zy", "じ"), ("j", "じ"), ("jy", "じ"), ("ty", "ち"),
                     ("ch", "ち"), ("dy", "ぢ"), ("ny", "に"), ("hy", "ひ"),
                     ("by", "び"), ("py", "ぴ"), ("my", "み"), ("ry", "り"),
                     ("ly", ""), ("xy", "")):
    for vowel, small in zip("auo", "ゃゅょ"):
        KANA[prefix + vowel] = base + small


def reading(text):
    """Show common romaji, leaving incomplete consonants visible."""
    result = []
    while text:
        if text.startswith("n") and len(text) > 1 and (
                text[1] not in "aiueoyn" or
                (text.startswith("nn") and len(text) > 2 and text[2] in "aiueoy")):
            result.append("ん")
            text = text[1:]
        elif len(text) > 1 and text[0] == text[1] and text[0] not in "aiueon":
            result.append("っ")
            text = text[1:]
        else:
            for length in range(min(4, len(text)), 0, -1):
                kana = KANA.get(text[:length])
                if kana:
                    result.append(kana)
                    text = text[length:]
                    break
            else:
                result.append(text[0])
                text = text[1:]
    return "".join(result)
