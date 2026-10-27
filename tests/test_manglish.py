import pytest

from manglish import to_manglish


@pytest.mark.parametrize("malayalam, manglish", [
    ("സൂര്യൻ ഉദിക്കുന്നു", "sooryan udikkunnu"),
    ("എന്റെ പേര് ജാക്ക് എന്നാണ്.", "ente peru jaakku ennaanu."),
    ("ഞങ്ങൾ കൊച്ചിയിൽ ഉണ്ട്", "njangal kochiyil undu"),
    ("അമ്പലം", "ambalam"),
    ("ഇംഗ്ലീഷ്", "ingleeshu"),
    ("മലയാളം", "malayaalam"),
    # old-style chillu written with ZWJ
    ("\u0d05\u0d35\u0d33\u0d4d\u200d", "aval"),
    ("Tom 2024 ൽ", "Tom 2024 l"),
])
def test_to_manglish(malayalam, manglish):
    assert to_manglish(malayalam) == manglish
