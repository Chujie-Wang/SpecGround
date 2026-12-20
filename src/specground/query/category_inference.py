from __future__ import annotations

import re


COCO_CATEGORY_SYNONYMS: dict[str, list[str]] = {
    "person": [
        "person",
        "man",
        "woman",
        "boy",
        "girl",
        "guy",
        "lady",
        "gentleman",
        "player",
        "hitter",
        "kid",
        "child",
        "baby",
        "driver",
        "rider",
        "skier",
        "surfer",
        "skateboarder",
        "batter",
        "pitcher",
        "catcher",
        "umpire",
        "bride",
        "groom",
        "dude",
        "chef",
        "bikini",
        "butt",
        "throat",
        "chin",
        "trucker hat",
        "trucker",
        "jersey",
        "uniform",
        "jacket",
        "sock",
        "socks",
        "shoe",
        "shoes",
        "helmet",
        "body",
        "torso",
        "head",
        "heads",
        "face",
        "hand",
        "hands",
        "arm",
        "arms",
        "leg",
        "legs",
        "foot",
        "feet",
        "hair",
        "shirt",
        "pants",
        "shorts",
        "glasses",
        "mustache",
    ],
    "bicycle": ["bicycle", "bike", "cycle"],
    "car": ["car", "vehicle", "auto", "automobile", "taxi", "sedan", "corvette"],
    "motorcycle": [
        "motorcycle",
        "motorbike",
        "motor bike",
        "bike",
        "motor",
        "motocicle",
        "motorcylce",
        "mtorcycle",
        "bikr",
        "headlight",
        "mirror",
    ],
    "airplane": ["airplane", "plane", "aircraft", "jet"],
    "bus": ["bus"],
    "train": ["train"],
    "truck": ["truck", "van", "firetruck", "fedex"],
    "boat": ["boat", "ship"],
    "traffic light": ["traffic light", "stoplight", "stop light", "street light"],
    "fire hydrant": ["hydrant"],
    "stop sign": ["stop sign"],
    "parking meter": ["parking meter", "meter"],
    "bench": ["bench", "bleacher"],
    "bird": ["bird", "duck"],
    "cat": ["cat", "kitten"],
    "dog": ["dog", "puppy"],
    "horse": ["horse"],
    "sheep": ["sheep", "lamb"],
    "cow": ["cow"],
    "elephant": ["elephant", "elephent", "elephnt", "eleohgabt", "eleohgant", "eleph", "phant", "rhino"],
    "bear": ["bear"],
    "zebra": ["zebra", "zbra", "zeb"],
    "giraffe": ["giraffe", "giraffee", "girrafe", "giraff", "girraff"],
    "backpack": ["backpack", "pack"],
    "umbrella": ["umbrella", "umbarella", "umbarella", "unmbrella", "fan"],
    "handbag": ["handbag", "bag", "purse", "wallet", "pocketbook"],
    "tie": ["tie", "fabric"],
    "suitcase": ["suitcase", "luggage"],
    "frisbee": ["frisbee"],
    "skis": ["skis", "ski"],
    "snowboard": ["snowboard"],
    "sports ball": ["ball"],
    "kite": ["kite"],
    "baseball bat": ["baseball bat", "bat"],
    "baseball glove": ["baseball glove", "glove"],
    "skateboard": ["skateboard"],
    "surfboard": ["surfboard", "board"],
    "tennis racket": ["tennis racket", "racket", "racquet"],
    "bottle": ["bottle", "beer", "smirnoff", "smiroff"],
    "wine glass": ["wine glass", "wine glasses", "glass", "glasses"],
    "cup": ["cup", "mug", "coffee"],
    "fork": ["fork"],
    "knife": ["knife", "butterknife", "blade"],
    "spoon": ["spoon"],
    "bowl": [
        "bowl",
        "dish",
        "pot",
        "container",
        "tray",
        "platter",
        "tongs",
        "plate of rice",
        "rice",
        "sushi",
        "peas",
        "watermelon",
        "strawberry",
        "strawberries",
        "veggies",
        "vegetables",
        "red sauce",
        "sauce",
        "suace",
        "raisin bread",
        "carrot sticks",
    ],
    "banana": ["banana", "bananas", "bannana", "banan", "bananbas", "bananans"],
    "apple": ["apple", "apples"],
    "sandwich": ["sandwich", "sandwhich", "sand", "lettuce", "egg"],
    "orange": ["orange", "oranges", "grapefruit", "wedge"],
    "broccoli": ["broccoli", "brocolli", "brocoli", "broc", "brok", "brakley", "little green trees"],
    "carrot": ["carrot"],
    "hot dog": ["hot dog", "hotdog", "ketchup"],
    "pizza": ["pizza", "pittza", "slice", "pie"],
    "donut": ["donut", "donuts", "doughnut", "bun", "powdered sugar", "cookie", "choc", "chocolate", "topping"],
    "cake": ["cake", "muffin", "brownie", "dessert"],
    "chair": ["chair", "chairs", "seat", "chairback"],
    "couch": ["couch", "sofa", "two seater", "seat cushion", "cushion"],
    "potted plant": ["potted plant", "plant", "planter", "flower pot", "flowers", "flower", "flwoer"],
    "bed": ["bed", "sheets", "pillow", "pilow"],
    "dining table": [
        "dining table",
        "table cloth",
        "tablecloth",
        "table",
        "big plate",
        "plate",
        "soup",
        "cloth",
        "exposed wood",
        "food",
    ],
    "toilet": ["toilet"],
    "tv": ["tv", "television", "monitor", "screen"],
    "laptop": ["laptop", "computer"],
    "mouse": ["mouse"],
    "remote": ["remote"],
    "keyboard": ["keyboard"],
    "cell phone": ["cell phone", "phone"],
    "microwave": ["microwave"],
    "oven": ["oven", "stove"],
    "toaster": ["toaster"],
    "sink": ["sink"],
    "refrigerator": ["refrigerator", "fridge", "fridges"],
    "book": ["book", "magazine", "comic"],
    "clock": ["clock"],
    "vase": ["vase", "flower holder", "red globe"],
    "scissors": ["scissors", "scissor"],
    "teddy bear": ["teddy bear", "teddy", "stuffed animal"],
    "hair drier": ["hair drier", "dryer"],
    "toothbrush": ["toothbrush"],
}


def _synonym_pairs() -> list[tuple[str, str]]:
    pairs: list[tuple[str, str, int]] = []
    seen: set[tuple[str, str]] = set()
    order = 0
    for category, synonyms in COCO_CATEGORY_SYNONYMS.items():
        for synonym in [category, *synonyms]:
            key = (synonym, category)
            if key in seen:
                continue
            seen.add(key)
            pairs.append((synonym, category, order))
            order += 1
    ordered = sorted(pairs, key=lambda item: (-len(item[0]), item[2]))
    return [(synonym, category) for synonym, category, _order in ordered]


SYNONYM_PAIRS = _synonym_pairs()


def normalize_query_text(query: str) -> str:
    return " " + re.sub(r"[^a-z0-9]+", " ", query.lower()).strip() + " "


def infer_coco_category(query: str) -> str | None:
    categories = infer_coco_categories(query, max_categories=1)
    return categories[0] if categories else None


def infer_coco_categories(query: str, *, max_categories: int | None = None) -> list[str]:
    normalized = normalize_query_text(query)
    categories: list[str] = []
    for synonym, category in SYNONYM_PAIRS:
        if f" {synonym} " in normalized and category not in categories:
            categories.append(category)
            if max_categories is not None and len(categories) >= max_categories:
                break
    return categories
