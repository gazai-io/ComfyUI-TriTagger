"""Canonical tags and appearance rules from the TAGS intersection reference."""

import re

FIELDS = ("gender", "hair", "eyes", "skin", "face_body", "outfit", "accessories", "footwear")
COUNTS = ("1girl", "1boy", "1woman", "1man", "1other")

BACKGROUND = {
    "background", "simple_background", "white_background", "grey_background",
    "gray_background", "blue_background", "black_background", "red_background",
    "yellow_background", "green_background", "pink_background", "purple_background",
    "orange_background", "gradient_background", "transparent_background",
    "scenery", "outdoors", "indoors", "outside", "inside", "forest", "woods",
    "tree", "trees", "grass", "sky", "cloud", "clouds", "night", "day",
    "sunlight", "shade", "shadow", "window", "door", "wall", "floor", "ceiling",
    "table", "desk", "chair", "sofa", "bed", "room", "bedroom", "bathroom",
    "kitchen", "office", "school", "classroom", "cafe", "restaurant", "bar",
    "shop", "store", "street", "city", "building", "architecture", "house",
    "hanging_light", "lamp", "lantern", "light", "lighting", "spotlight",
    "stage", "curtain", "water", "ocean", "beach", "mountain", "flower",
    "flowers", "petal", "petals", "leaf", "leaves", "plant", "blurry_background",
    "depth_of_field", "bokeh", "cinema", "scenic",
}
POSE_ACTION = {
    "looking_at_viewer", "looking_away", "looking_back", "looking_to_the_side",
    "looking_up", "looking_down", "head_tilt", "head_back", "facing_viewer",
    "from_behind", "from_side", "from_above", "from_below", "side_view",
    "back_view", "profile", "contrapposto", "standing", "sitting", "kneeling",
    "lying", "walking", "running", "jumping", "dancing", "posing", "leaning",
    "arm_up", "arm_down", "arms_up", "arms_down", "arms_at_sides", "hand_up",
    "hand_on_hip", "hands_on_hips", "hand_on_own_chest", "own_hands_together",
    "crossed_arms", "outstretched_arm", "reaching", "waving", "peace_sign",
    "v", "holding", "holding_weapon", "holding_sword", "holding_staff",
    "holding_bag", "holding_cup", "holding_flower", "drawn_weapon",
    "weapon_on_back", "sheathed", "unsheathed", "fighting_stance",
    "legs_apart", "legs_together", "crossed_legs", "knee_up", "foot_out",
    "tiptoes", "close-up", "portrait", "upper_body", "cowboy_shot", "full_body",
    "wide_shot", "solo_focus", "centered", "symmetrical", "foreshortening",
    "cropped", "out_of_frame", "parted_lips", "open_mouth", "closed_mouth",
    "smile", "smiling", "grin", "frown", "angry", "sad", "happy", "blush",
    "expressionless", "neutral_expression", "wink", "winking", "one_eye_closed",
    "tongue_out", "speaking",
}
QUALITY = {
    "masterpiece", "best_quality", "high_quality", "highres", "absurdres",
    "newest", "recent", "year", "score_9", "score_8_up", "score_8", "score_7_up",
    "score_7", "score_6_up", "score_5", "score_4", "score_3", "score_2", "score_1",
    "amazing", "beautiful", "detailed", "intricate", "official_art",
    "ai-generated", "ai_generated", "watermark", "signature", "text", "title",
    "logo", "commission", "artist_name", "username", "patreon", "commentary",
    "translation", "english_text", "chinese_text", "japanese_text",
}

PROP_TAGS = {"weapon", "sword", "katana", "sheath", "scabbard", "staff", "lance", "spear", "bow", "arrow", "shield", "gun", "pistol", "rifle", "dagger", "axe"}

ALIASES = {
    "braid": "braided hair", "braids": "braided hair", "bangs swept to one side": "side swept bangs",
    "swept bangs": "side swept bangs", "swept fringe": "side swept bangs", "fringe": "bangs",
    "silver hair": "white hair", "tanned skin": "tan skin", "pale skin": "light skin",
    "fair skin": "light skin", "light complexion": "light skin", "slim body": "slender body",
    "golden eyes": "yellow eyes", "gold eyes": "yellow eyes", "golden sandals": "gold sandals",
    "blond hair": "blonde hair", "grey eyes": "gray eyes", "underlayer": "inner hair",
    "colored inner hair": "inner hair", "blazer": "jacket", "navy blazer": "navy jacket",
    "black blazer": "black jacket", "black pumps": "black high heels",
    "black knee high socks": "black knee high socks", "knee socks": "knee high socks",
    "knee high": "knee high socks", "ankle straps": "ankle strap", "bow tie": "bowtie",
    "red bow tie": "red bowtie", "neck bow": "bowtie", "red neck bow": "red bowtie",
    "shirt with collar": "collared shirt", "pointed footwear": "pointed toes",
    "pointed toe shoes": "pointed toes", "short bob": "bob cut", "silver white hair": "white hair",
    "short eyebrows": "short eyebrows",
}
COLORS = (
    "black", "white", "brown", "dark brown", "light brown", "gray", "silver", "gold", "amber",
    "yellow", "green", "blue", "navy", "red", "pink", "purple", "orange", "blonde", "aqua",
    "beige", "cream", "maroon", "burgundy", "teal",
)
COLOR = "|".join(sorted(COLORS, key=len, reverse=True))
GARMENTS = (
    "shirt", "blouse", "top", "tank top", "t shirt", "jacket", "blazer", "vest", "coat", "suit",
    "skirt", "pants", "trousers", "shorts", "jeans", "dress", "swimsuit", "sweater",
    "cardigan", "hoodie", "uniform", "kimono", "bodysuit", "leotard", "cape", "cloak",
    "corset", "apron", "gloves", "glove", "necktie", "tie", "bowtie", "neck ribbon", "collar",
    "bra", "panties", "underwear", "bikini", "sleeves", "trim", "buttons", "cuffs",
)
ACCESSORIES = (
    "earrings", "earring", "necklace", "choker", "jewelry", "jewellery", "bracelet", "bangle",
    "wristband", "scrunchie", "bag", "handbag", "backpack", "purse", "charm", "charms",
    "brooch", "glasses", "eyepatch", "watch", "ring", "rings", "hat", "headband", "ribbon",
)
FOOTWEAR = (
    "loafers", "sandals", "shoes", "footwear", "boots", "sneakers", "pumps", "high heels",
    "heels", "mary janes", "socks", "legwear", "hosiery", "pantyhose", "stockings",
    "thighhighs", "knee high socks", "loose socks",
)
FEATURES = (
    "cute face", "small mouth", "small nose", "petite", "slender body", "slender legs", "slim waist",
    "large breasts", "small breasts", "medium breasts", "flat chest", "wide hips", "narrow waist",
    "toned body", "muscular", "freckles", "mole", "beauty mark", "tattoo", "scar",
    "fang", "fangs", "pointy ears", "cat ears", "animal ears", "tail", "sharp teeth",
    "thick eyebrows", "thin eyebrows", "short eyebrows", "long eyelashes", "eyelashes",
)
HAIR = {
    "bangs", "sidelocks", "ahoge", "bob cut", "ponytail", "twintails", "pigtails", "twin braids",
    "braided hair", "short hair", "medium hair", "long hair", "very long hair", "hime cut",
    "hair highlights", "hair gradient", "inner hair", "colored tips", "multicolored hair", "two tone hair",
    "hair over one eye", "hair between eyes", "asymmetrical bangs", "side swept bangs",
    "hair bow", "hair ribbon", "hair ornament", "hairclip", "hair flower", "hair scrunchie",
}
EXCLUDED = {
    "solo", "male focus", "female focus", "character sheet", "turnaround", "multiple views",
    "reference sheet", "split screen", "grid", "collage", "text", "english text", "signature",
    "no humans", "chibi", "multiple girls", "multiple boys", "multiple characters",
    "front view", "back view", "side view", "winking", "expressionless", "closed eyes",
    "bare legs", "toes", "feet", "foot focus", "bare shoulders", "cleavage", "navel",
}


def canonical(tag):
    value = re.sub(r"[\s_-]+", " ", tag.lower().strip())
    value = re.sub(r"\bgrey\b", "gray", value)
    return ALIASES.get(value, value)


def has_end(tag, nouns):
    return any(tag == noun or tag.endswith(" " + noun) for noun in nouns)


IGNORED = BACKGROUND | POSE_ACTION | QUALITY | PROP_TAGS


def _ignored(tag):
    value = tag.replace(" ", "_")
    return (
        value in IGNORED
        or value.endswith(("_background", "_focus"))
        or value.startswith("score_")
    )


def classify(raw):
    tag = canonical(raw)
    if tag in COUNTS:
        return "gender", tag
    if tag in EXCLUDED or re.fullmatch(r"(?:\d+|multiple)\s*(?:girls?|boys?|women|men|characters)", tag):
        return None, tag
    if _ignored(tag):
        return None, tag
    if tag in HAIR or re.fullmatch(rf"(?:{COLOR}) hair", tag) or re.search(
        r"\b(?:bangs|sidelocks|haircut|hair tips|inner hair|hair ribbon|hairclip|hair ornament|hair bun)$", tag
    ) or re.fullmatch(r"(?:curly|wavy|straight|messy|spiked|shiny|flipped|drill|fluffy) hair", tag):
        return "hair", tag
    if tag == "heterochromia" or re.fullmatch(rf"(?:(?:{COLOR})|small|large|round|narrow|almond) eyes", tag):
        return "eyes", tag
    if re.fullmatch(r"(?:light|tan|dark|very dark|brown|olive|pink|blue|green) skin", tag):
        return "skin", tag
    if tag in FEATURES:
        return "face_body", tag
    if tag in {"barefoot", "pointed toes", "ankle strap"} or has_end(tag, FOOTWEAR):
        return "footwear", tag
    if has_end(tag, GARMENTS) or tag == "skirt slit":
        return "outfit", tag
    if has_end(tag, ACCESSORIES):
        return "accessories", tag
    return None, tag
