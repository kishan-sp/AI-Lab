"""
Dataset generator for Joint Intent + Device BIO Classifier.
Produces a rich trilingual corpus (Hindi, Hinglish, English) with exact token-level BIO tags.
"""

import json
import random
import os

devices = [
    # English
    {"tokens": ["fan"], "canonical": "FAN", "lang": "en"},
    {"tokens": ["ceiling", "fan"], "canonical": "FAN", "lang": "en"},
    {"tokens": ["light"], "canonical": "LIGHT", "lang": "en"},
    {"tokens": ["smart", "bulb"], "canonical": "LIGHT", "lang": "en"},
    {"tokens": ["ac"], "canonical": "AC", "lang": "en"},
    {"tokens": ["air", "conditioner"], "canonical": "AC", "lang": "en"},
    {"tokens": ["tv"], "canonical": "TV", "lang": "en"},
    {"tokens": ["television"], "canonical": "TV", "lang": "en"},
    {"tokens": ["geyser"], "canonical": "GEYSER", "lang": "en"},
    {"tokens": ["water", "heater"], "canonical": "GEYSER", "lang": "en"},
    {"tokens": ["cooler"], "canonical": "COOLER", "lang": "en"},
    {"tokens": ["air", "cooler"], "canonical": "COOLER", "lang": "en"},
    {"tokens": ["bulb"], "canonical": "LIGHT", "lang": "en"},

    # Hinglish (Latin script)
    {"tokens": ["fan"], "canonical": "FAN", "lang": "hi_en"},
    {"tokens": ["pankha"], "canonical": "FAN", "lang": "hi_en"},
    {"tokens": ["light"], "canonical": "LIGHT", "lang": "hi_en"},
    {"tokens": ["batti"], "canonical": "LIGHT", "lang": "hi_en"},
    {"tokens": ["bulb"], "canonical": "LIGHT", "lang": "hi_en"},
    {"tokens": ["ac"], "canonical": "AC", "lang": "hi_en"},
    {"tokens": ["tv"], "canonical": "TV", "lang": "hi_en"},
    {"tokens": ["geyser"], "canonical": "GEYSER", "lang": "hi_en"},
    {"tokens": ["cooler"], "canonical": "COOLER", "lang": "hi_en"},

    # Hindi (Devanagari script)
    {"tokens": ["पंखा"], "canonical": "FAN", "lang": "hi"},
    {"tokens": ["बत्ती"], "canonical": "LIGHT", "lang": "hi"},
    {"tokens": ["लाइट"], "canonical": "LIGHT", "lang": "hi"},
    {"tokens": ["बल्ब"], "canonical": "LIGHT", "lang": "hi"},
    {"tokens": ["स्मार्ट", "बल्ब"], "canonical": "LIGHT", "lang": "hi"},
    {"tokens": ["एसी"], "canonical": "AC", "lang": "hi"},
    {"tokens": ["टीवी"], "canonical": "TV", "lang": "hi"},
    {"tokens": ["गीजर"], "canonical": "GEYSER", "lang": "hi"},
    {"tokens": ["पानी", "का", "हीटर"], "canonical": "GEYSER", "lang": "hi"},
    {"tokens": ["कूलर"], "canonical": "COOLER", "lang": "hi"},
]

# Action templates: (prefix_tokens, suffix_tokens)
on_templates = {
    "en": [
        (["turn", "on"], []),
        (["please", "turn", "on"], []),
        (["switch", "on"], []),
        (["can", "you", "turn", "on"], []),
        (["start", "the"], []),
        ([], ["on", "please"]),
        (["turn", "on", "the"], []),
        (["switch", "on", "the"], []),
    ],
    "hi_en": [
        ([], ["chalu", "karo"]),
        ([], ["chalu", "kar", "do"]),
        ([], ["on", "karo"]),
        ([], ["on", "kar", "do"]),
        ([], ["chala", "do"]),
        ([], ["khol", "do"]),
        (["please"], ["on", "karo"]),
        (["jaldi", "se"], ["chalu", "karo"]),
    ],
    "hi": [
        ([], ["चालू", "करो"]),
        ([], ["चालू", "कर", "दो"]),
        ([], ["ऑन", "करो"]),
        ([], ["ऑन", "कर", "दो"]),
        ([], ["चला", "दो"]),
        ([], ["खोल", "दो"]),
        (["कृपया"], ["चालू", "करें"]),
        (["जल्दी", "से"], ["चालू", "करो"]),
    ]
}

off_templates = {
    "en": [
        (["turn", "off"], []),
        (["please", "turn", "off"], []),
        (["switch", "off"], []),
        (["can", "you", "turn", "off"], []),
        (["shut", "down", "the"], []),
        ([], ["off", "please"]),
        (["turn", "off", "the"], []),
        (["switch", "off", "the"], []),
    ],
    "hi_en": [
        ([], ["band", "karo"]),
        ([], ["band", "kar", "do"]),
        ([], ["off", "karo"]),
        ([], ["off", "kar", "do"]),
        ([], ["bujha", "do"]),
        (["please"], ["off", "karo"]),
        (["jaldi", "se"], ["band", "karo"]),
    ],
    "hi": [
        ([], ["बंद", "करो"]),
        ([], ["बंद", "कर", "दो"]),
        ([], ["ऑफ", "करो"]),
        ([], ["ऑफ", "कर", "दो"]),
        ([], ["बुझा", "दो"]),
        (["कृपया"], ["बंद", "करें"]),
        (["जल्दी", "से"], ["बंद", "करो"]),
    ]
}

unknown_utterances = [
    # English
    ["what", "is", "the", "weather", "today"],
    ["play", "some", "music"],
    ["set", "an", "alarm", "for", "seven", "am"],
    ["who", "is", "the", "president"],
    ["how", "are", "you", "doing"],
    ["open", "google", "maps"],
    ["tell", "me", "a", "joke"],
    # Hinglish
    ["aaj", "ka", "weather", "kaisa", "hai"],
    ["gana", "chalao"],
    ["kya", "haal", "hai"],
    ["alarm", "laga", "do"],
    ["mujhe", "neend", "aa", "rahi", "hai"],
    # Hindi
    ["आज", "का", "मौसम", "कैसा", "है"],
    ["गाना", "बजाओ"],
    ["क्या", "हाल", "चाल", "है"],
    ["अलार्म", "लगा", "दो"],
    ["कोई", "मजाकिया", "चुटकुला", "सुनाओ"],
]

def make_sample(prefix, dev_tokens, suffix, intent, canonical):
    tokens = prefix + dev_tokens + suffix
    slots = ["O"] * len(prefix)
    slots.append("B-DEVICE")
    for _ in range(len(dev_tokens) - 1):
        slots.append("I-DEVICE")
    slots.extend(["O"] * len(suffix))

    return {
        "text": " ".join(tokens),
        "tokens": tokens,
        "intent": intent,
        "slots": slots,
        "device": canonical
    }

def generate_dataset(total_samples=1500):
    dataset = []

    # 1. Generate Intent samples (TURN_ON and TURN_OFF)
    for _ in range(total_samples):
        dev = random.choice(devices)
        lang = dev["lang"]
        intent = random.choice(["TURN_ON", "TURN_OFF"])
        templates = on_templates[lang] if intent == "TURN_ON" else off_templates[lang]
        prefix, suffix = random.choice(templates)

        sample = make_sample(prefix, dev["tokens"], suffix, intent, dev["canonical"])
        dataset.append(sample)

    # 2. Add UNKNOWN samples
    for _ in range(int(total_samples * 0.15)):
        unk_tokens = random.choice(unknown_utterances)
        dataset.append({
            "text": " ".join(unk_tokens),
            "tokens": unk_tokens,
            "intent": "UNKNOWN",
            "slots": ["O"] * len(unk_tokens),
            "device": "NONE"
        })

    random.shuffle(dataset)
    return dataset

if __name__ == "__main__":
    data = generate_dataset(1800)
    out_dir = os.path.dirname(os.path.abspath(__file__))
    out_path = os.path.join(out_dir, "dataset.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    print(f"Generated {len(data)} samples saved to {out_path}")

