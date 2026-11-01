"""Turn Malayalam script into Manglish (Malayalam written in English letters).

    python manglish.py "സൂര്യൻ ഉദിക്കുന്നു"     # -> sooryan udikkunnu

Manglish has no fixed spelling, so this follows the common casual style
("ente", "undu", "njangal") rather than a formal scheme like ISO 15919.
"""
import re
import sys

from data import normalize

VIRAMA = "\u0d4d"

VOWELS = {
    "അ": "a", "ആ": "aa", "ഇ": "i", "ഈ": "ee", "ഉ": "u", "ഊ": "oo", "ഋ": "ru",
    "എ": "e", "ഏ": "e", "ഐ": "ai", "ഒ": "o", "ഓ": "o", "ഔ": "au",
}
VOWEL_SIGNS = {
    "ാ": "aa", "ി": "i", "ീ": "ee", "ു": "u", "ൂ": "oo", "ൃ": "ru",
    "െ": "e", "േ": "e", "ൈ": "ai", "ൊ": "o", "ോ": "o", "ൌ": "au", "ൗ": "au",
}
CONSONANTS = {
    "ക": "k", "ഖ": "kh", "ഗ": "g", "ഘ": "gh", "ങ": "ng",
    "ച": "ch", "ഛ": "chh", "ജ": "j", "ഝ": "jh", "ഞ": "nj",
    "ട": "t", "ഠ": "th", "ഡ": "d", "ഢ": "dh", "ണ": "n",
    "ത": "th", "ഥ": "th", "ദ": "d", "ധ": "dh", "ന": "n",
    "പ": "p", "ഫ": "ph", "ബ": "b", "ഭ": "bh", "മ": "m",
    "യ": "y", "ര": "r", "ല": "l", "വ": "v", "ശ": "sh",
    "ഷ": "sh", "സ": "s", "ഹ": "h", "ള": "l", "ഴ": "zh", "റ": "r",
}
# Consonant clusters that casual Manglish spells differently from letter-by-letter
CLUSTERS = {
    "ങ്ങ": "ng", "ങ്ക": "nk", "ഞ്ഞ": "nj", "ഞ്ച": "nch", "ണ്ട": "nd", "ന്റ": "nt",
    "ന്ത": "nth", "ന്ദ": "nd", "മ്പ": "mb", "റ്റ": "tt", "ച്ച": "ch", "ച്ഛ": "ch",
    "ക്ഷ": "ksh", "ജ്ഞ": "jn", "ത്ത": "tth", "ത്ഥ": "th", "ട്ട": "tt", "സ്റ്റ": "st",
}
SIGNS = {
    "ം": "m", "ഃ": "h",
    # Chillu letters: consonants that end a syllable with no vowel
    "ൺ": "n", "ൻ": "n", "ർ": "r", "ൽ": "l", "ൾ": "l", "ൿ": "k",
    "൦": "0", "൧": "1", "൨": "2", "൩": "3", "൪": "4",
    "൫": "5", "൬": "6", "൭": "7", "൮": "8", "൯": "9",
}

# Native Malayalam words rarely end in these, so a word that does is nearly
# always English or a name and gets no final "u": ബസ് -> bas, സുരേഷ് -> suresh,
# പ്രസിഡന്റ് -> prasidant. (മുളക് -> mulak is one of the few misses.)
NO_FINAL_U = {"സ", "ഷ", "ഡ", "ഗ", "ജ", "ബ", "ഫ", "ക", "ങ", "ന്റ", "സ്റ്റ"}

# Longest match first: a cluster, else a single consonant
CONSONANT_RE = re.compile("|".join(sorted(list(CLUSTERS) + list(CONSONANTS), key=len, reverse=True)))


def to_manglish(text):
    # normalize first so old-style chillus (ള + virama + ZWJ) become single letters
    # and zero-width joiners go. ന്റ is sometimes written with the chillu (ൻ്റ);
    # use one spelling.
    text = normalize(text).replace("ൻ്റ", "ന്റ")
    out, i = [], 0
    while i < len(text):
        m = CONSONANT_RE.match(text, i)
        if not m:
            ch = text[i]
            if ch == "ം" and text[i + 1: i + 2] in ("ക", "ഖ", "ഗ", "ഘ"):
                out.append("n")  # ഇംഗ്ലീഷ് -> ingleesh
            elif ch != VIRAMA:  # a virama after a vowel is silent: അതു് -> athu
                out.append(VOWELS.get(ch) or SIGNS.get(ch) or ch)
            i += 1
            continue

        cons = m.group()
        prev = text[i - 1] if i > 0 else ""
        doubled = prev == VIRAMA and text[i - 2: i - 1] == cons
        if cons in ("ട", "ഠ") and (prev in VOWELS or prev in VOWEL_SIGNS or prev in CONSONANTS):
            out.append("d")  # after a vowel ട sounds like d: നിങ്ങളുടെ -> ningalude, but ഇഷ്ടം -> ishtam
        elif cons == "വ" and prev == VIRAMA and not doubled:
            out.append("w")  # സ്വന്തം -> swantham, but ഉവ്വ് -> uvvu
        else:
            out.append(CLUSTERS.get(cons) or CONSONANTS[cons])
        i = m.end()
        nxt = text[i] if i < len(text) else ""
        if nxt in VOWEL_SIGNS:
            out.append(VOWEL_SIGNS[nxt])
            i += 1
        elif nxt == VIRAMA:
            i += 1
            after = text[i] if i < len(text) else ""
            # A virama before another consonant joins them with no vowel.
            # At the end of a word it is pronounced as a short "u" (എന്ത് -> enthu),
            # except after NO_FINAL_U, unless doubled (മനസ്സ് -> manassu).
            if not CONSONANT_RE.match(text, i) and not ("ഀ" <= after <= "ൿ"):
                if cons not in NO_FINAL_U or doubled:
                    out.append("u")
        else:
            out.append("a")  # every consonant carries an "a" unless told otherwise
    return "".join(out)


if __name__ == "__main__":
    lines = sys.argv[1:] or sys.stdin.read().splitlines()
    for line in lines:
        print(to_manglish(line))
