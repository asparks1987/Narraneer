# Kokoro's languages as `(label, lang_code)`, in the order the GUI lists them.
LANGUAGES = [
    ("American English", "a"),
    ("British English", "b"),
    ("Spanish", "e"),
    ("French", "f"),
    ("Italian", "i"),
    ("Portuguese", "p"),
    ("Japanese", "j"),
    ("Chinese", "z"),
]

# The voices built into the model, per lang_code.
VOICE_DB = {
    "a": ["af_heart", "af_alloy", "af_aoede", "af_bella", "af_jessica", "af_kore", "af_nicole", "af_nova", "af_river", "af_sarah", "af_sky", "am_adam", "am_echo", "am_eric", "am_fenrir", "am_liam", "am_michael", "am_onyx", "am_puck", "am_santa"],
    "b": ["bf_alice", "bf_emma", "bf_isabella", "bf_lily", "bm_daniel", "bm_fable", "bm_george", "bm_lewis"],
    "e": ["ef_dora", "em_alex", "em_santa"],
    "f": ["ff_siwis"],
    "i": ["if_sara", "im_nicola"],
    "p": ["pf_dora", "pm_alex"],
    "j": ["jf_alpha", "jf_gongitsune", "jf_nezumi", "jf_tebukuro"],
    "z": ["zf_xiaobei", "zf_xiaoni", "zf_xiaoxiao", "zm_yunjian"],
}
