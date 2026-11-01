import pytest

from manglish import to_manglish


@pytest.mark.parametrize("malayalam, manglish", [
    ("സൂര്യൻ ഉദിക്കുന്നു", "sooryan udikkunnu"),
    ("എന്റെ പേര് ജാക്ക് എന്നാണ്.", "ente peru jaakku ennaanu."),
    ("ഞങ്ങൾ കൊച്ചിയിൽ ഉണ്ട്", "njangal kochiyil undu"),
    ("അമ്പലം", "ambalam"),
    ("ഇംഗ്ലീഷ്", "ingleesh"),
    ("മലയാളം", "malayaalam"),
    # old-style chillu written with ZWJ
    ("\u0d05\u0d35\u0d33\u0d4d\u200d", "aval"),
    ("Tom 2024 ൽ", "Tom 2024 l"),
    ("നിങ്ങളുടെ പേര് എന്താണ്?", "ningalude peru enthaanu?"),
    ("റെയിൽവേ സ്റ്റേഷൻ എവിടെയാണ്?", "reyilve steshan evideyaanu?"),
    ("ടീച്ചർ", "teechar"),
    # ട is d only after a vowel, not after another consonant
    ("ഇഷ്ടം", "ishtam"),
    ("ഡോക്ടർ", "doktar"),
    ("കടൽ", "kadal"),
    # ന്റ written with the chillu, and the old ു് spelling of a final u
    ("എൻ്റെ", "ente"),
    ("അതു്", "athu"),
    ("പഠിക്കുക", "padikkuka"),
    ("സ്വന്തം", "swantham"),
    ("ലക്ഷദ്വീപ്", "lakshadweepu"),
    ("ഉവ്വ്", "uvvu"),
    ("അച്ഛൻ", "achan"),
    ("വിദ്യാർത്ഥി", "vidyaarthi"),
    ("സംഘം", "sangham"),
    # endings that native words rarely have mark English words and names: no u
    ("ബസ് സ്റ്റാൻഡിൽ", "bas staandil"),
    ("പോലീസ്", "polees"),
    ("സുരേഷ്", "suresh"),
    ("കോവിഡ്", "kovid"),
    ("ഷോപ്പിംഗ്", "shopping"),
    ("പ്രസിഡന്റ്", "prasidant"),
    ("പോസ്റ്റ്", "post"),
    # ...unless doubled, and other endings keep it
    ("മനസ്സ്", "manassu"),
    ("പിന്നീട്", "pinneedu"),
    # a zero-width non-joiner between letters is ignored
    ("\u0d13\u0d38\u0d4d\u200c\u0d1f\u0d4d\u0d30\u0d47\u0d32\u0d3f\u0d2f", "ostreliya"),
])
def test_to_manglish(malayalam, manglish):
    assert to_manglish(malayalam) == manglish
