"""
chunk_and_embed.py  —  Judaism / Tanakh + Pirkei Avot (English)

English text is chunked with topic preambles + synonym expansions for
semantic retrieval, then embedded into a single SQLite DB and FAISS index.
"""

from __future__ import annotations

import json
import sqlite3
import numpy as np
import faiss
from pathlib import Path
from sentence_transformers import SentenceTransformer
from tqdm import tqdm

# ─────────────────────────────────────────────────────────────────
# Paths
# ─────────────────────────────────────────────────────────────────

BASE_DIR        = Path(__file__).parent
DATA_DIR        = BASE_DIR / "data"

CORPUS_PATH     = DATA_DIR / "torah_raw.json"
CHUNKS_PATH     = DATA_DIR / "chunks.json"
CHUNKS_DB_PATH  = DATA_DIR / "chunks-en.db"
EMBEDDINGS_PATH = DATA_DIR / "embeddings.npy"
FAISS_PATH      = DATA_DIR / "faiss_index-en.bin"

# ─────────────────────────────────────────────────────────────────
# Settings
# ─────────────────────────────────────────────────────────────────

CHUNK_SIZE    = 400
CHUNK_OVERLAP = 80
MODEL_NAME    = "all-MiniLM-L6-v2"

SOURCE_URL = "https://www.sefaria.org/{book}"

# ─────────────────────────────────────────────────────────────────
# Category / book sets
# ─────────────────────────────────────────────────────────────────

TORAH_BOOKS = {"Genesis", "Exodus", "Leviticus", "Numbers", "Deuteronomy"}

NEVIIM_BOOKS = {
    "Joshua", "Judges", "I Samuel", "II Samuel", "I Kings", "II Kings",
    "Isaiah", "Jeremiah", "Ezekiel",
    "Hosea", "Joel", "Amos", "Obadiah", "Jonah", "Micah",
    "Nahum", "Habakkuk", "Zephaniah", "Haggai", "Zechariah", "Malachi",
}

KETUVIM_BOOKS = {
    "Psalms", "Proverbs", "Job", "Song of Songs", "Ruth",
    "Lamentations", "Ecclesiastes", "Esther", "Daniel",
    "Ezra", "Nehemiah", "I Chronicles", "II Chronicles",
}

MISHNAH_BOOKS = {"Pirkei Avot"}

# ─────────────────────────────────────────────────────────────────
# Genre map (Jewish literary classification)
# ─────────────────────────────────────────────────────────────────

GENRE_MAP: dict[str, str] = {
    "Genesis": "Torah", "Exodus": "Torah", "Leviticus": "Torah",
    "Numbers": "Torah", "Deuteronomy": "Torah",
    "Joshua": "Former Prophets", "Judges": "Former Prophets",
    "I Samuel": "Former Prophets", "II Samuel": "Former Prophets",
    "I Kings": "Former Prophets", "II Kings": "Former Prophets",
    "Isaiah": "Latter Prophets", "Jeremiah": "Latter Prophets",
    "Ezekiel": "Latter Prophets",
    "Hosea": "Twelve Prophets", "Joel": "Twelve Prophets",
    "Amos": "Twelve Prophets", "Obadiah": "Twelve Prophets",
    "Jonah": "Twelve Prophets", "Micah": "Twelve Prophets",
    "Nahum": "Twelve Prophets", "Habakkuk": "Twelve Prophets",
    "Zephaniah": "Twelve Prophets", "Haggai": "Twelve Prophets",
    "Zechariah": "Twelve Prophets", "Malachi": "Twelve Prophets",
    "Psalms": "Tehillim", "Proverbs": "Wisdom", "Job": "Wisdom",
    "Song of Songs": "Megillot", "Ruth": "Megillot",
    "Lamentations": "Megillot", "Ecclesiastes": "Megillot",
    "Esther": "Megillot",
    "Daniel": "Writings", "Ezra": "Writings", "Nehemiah": "Writings",
    "I Chronicles": "Writings", "II Chronicles": "Writings",
    "Pirkei Avot": "Mishnah",
}

# ─────────────────────────────────────────────────────────────────
# TOPIC PREAMBLE MAP  (English only)
# ─────────────────────────────────────────────────────────────────

TOPIC_PREAMBLES: list[tuple[str, int, int, str]] = [
    # ── Torah ──
    ("Genesis", 1, 2,
     "Creation. Bereishit. God creates the world. In the beginning. "
     "Six days of creation. Seventh day rest. Shabbat. "
     "Adam and Eve. Garden of Eden. Origin of humanity. "
     "Image of God. Tzelem Elohim."),
    ("Genesis", 3, 4,
     "The Fall. Adam and Eve sin. Forbidden fruit. Serpent. "
     "Expulsion from Eden. Cain and Abel. First sin. "
     "Consequences of disobedience."),
    ("Genesis", 6, 9,
     "Noah and the flood. Noah's ark. God judges the world. "
     "Rainbow covenant. God's promise to Noah. Noahide laws. "
     "New beginning after judgment."),
    ("Genesis", 12, 17,
     "Call of Abraham. Avraham. Lech Lecha. Leave your country. "
     "Abrahamic covenant. Brit. God's promise to Abraham. "
     "Father of many nations. Circumcision. Brit milah. "
     "Hagar and Ishmael. Covenant between the parts."),
    ("Genesis", 18, 19,
     "Abraham and the three visitors. Hospitality. Hachnasat orchim. "
     "Sodom and Gomorrah. Lot. Abraham argues with God. "
     "Justice and mercy. Tzedek."),
    ("Genesis", 22, 22,
     "Binding of Isaac. Akeidah. Akedat Yitzchak. Abraham's test of faith. "
     "God provides a ram. Mount Moriah. Faith and obedience."),
    ("Genesis", 25, 28,
     "Jacob and Esau. Birthright. Blessing of Isaac. "
     "Jacob's ladder. Jacob's dream at Bethel. "
     "Wrestling with the angel. Israel. Yaakov becomes Yisrael."),
    ("Genesis", 37, 45,
     "Joseph and his brothers. Yosef. Coat of many colors. "
     "Joseph sold into slavery. Potiphar. Dreams of Pharaoh. "
     "Joseph in Egypt. Forgiveness. Family reconciliation. "
     "Divine providence. Hashgacha pratit."),
    ("Exodus", 1, 2,
     "Slavery in Egypt. Israelites oppressed. Birth of Moses. "
     "Moshe. Moses in the bulrushes. Pharaoh's daughter."),
    ("Exodus", 3, 4,
     "Moses and the burning bush. I am who I am. Ehyeh asher Ehyeh. "
     "God calls Moses. God's name. Hashem. "
     "God hears the cry of his people."),
    ("Exodus", 5, 12,
     "Ten plagues. Eser makot. Let my people go. "
     "Blood frogs lice flies pestilence boils hail locusts darkness. "
     "Death of the firstborn. Passover. Pesach. Paschal lamb. "
     "Exodus from Egypt. Yetziat Mitzrayim. Liberation. Freedom."),
    ("Exodus", 13, 15,
     "Crossing the Red Sea. Splitting of the sea. Kriat Yam Suf. "
     "Song of the Sea. Shirat HaYam. Miriam's song. "
     "Deliverance from Egypt. God saves Israel."),
    ("Exodus", 19, 20,
     "Revelation at Sinai. Matan Torah. Giving of the Torah. "
     "Ten Commandments. Aseret HaDibrot. "
     "You shall have no other gods. Do not make idols. "
     "Do not take God's name in vain. Remember the Sabbath. Shabbat. "
     "Honor your father and mother. Kibbud av va'em. "
     "Do not murder. Do not commit adultery. "
     "Do not steal. Do not bear false witness. Do not covet. "
     "Moral law of God. Covenant at Sinai."),
    ("Exodus", 21, 24,
     "Mishpatim. Laws and ordinances. Civil law. "
     "Eye for an eye. Damages. Justice. Mishpat. "
     "Treatment of servants. Laws of property. "
     "Covenant Code."),
    ("Exodus", 25, 31,
     "Tabernacle. Mishkan. Ark of the Covenant. Aron HaBrit. "
     "Menorah. Table of showbread. Priestly garments. "
     "God dwelling among the people. Shechina."),
    ("Exodus", 32, 34,
     "Golden calf. Chet ha'egel. Sin of the golden calf. "
     "Moses breaks the tablets. God's mercy. Thirteen attributes of mercy. "
     "Second set of tablets. Teshuvah. Repentance."),
    ("Leviticus", 1, 7,
     "Sacrifices. Korbanot. Burnt offering. Olah. "
     "Meal offering. Mincha. Peace offering. Shelamim. "
     "Sin offering. Chatat. Guilt offering. Asham. "
     "Temple worship. Atonement through sacrifice."),
    ("Leviticus", 16, 16,
     "Yom Kippur. Day of Atonement. Scapegoat. Azazel. "
     "High Priest enters Holy of Holies. Atonement for sins. "
     "Kapparah. Confession. Vidui."),
    ("Leviticus", 19, 19,
     "Holiness Code. Kedoshim. Be holy for I am holy. "
     "Love your neighbor as yourself. V'ahavta l'reacha kamocha. "
     "Do not steal. Do not lie. Do not deceive. "
     "Justice. Leave gleanings for the poor. Leket. "
     "Respect for the elderly. Ethics. Moral living."),
    ("Leviticus", 23, 23,
     "Jewish festivals. Moadim. Appointed times. "
     "Shabbat. Passover. Pesach. Shavuot. Weeks. "
     "Rosh Hashanah. Yom Kippur. Sukkot. Tabernacles. "
     "Holy days. Sacred calendar. Jewish holidays."),
    ("Numbers", 13, 14,
     "Spies in the land of Canaan. Twelve spies. Meraglim. "
     "Caleb and Joshua. Lack of faith. "
     "Forty years in the wilderness. Punishment."),
    ("Numbers", 22, 24,
     "Balaam. Bilaam. Talking donkey. Balaam blesses Israel. "
     "How good are your tents O Jacob. Mah tovu."),
    ("Deuteronomy", 4, 4,
     "Moses exhorts Israel. Remember Sinai. "
     "Do not forget God's commandments. Torah study. Talmud Torah."),
    ("Deuteronomy", 6, 6,
     "Shema Yisrael. Hear O Israel. The Lord our God the Lord is one. "
     "V'ahavta. Love the Lord your God with all your heart. "
     "Teach these words to your children. Mezuzah. Tefillin. "
     "Jewish creed. Monotheism. Oneness of God. Jewish prayer."),
    ("Deuteronomy", 8, 8,
     "Remember God in prosperity. Do not forget. "
     "Land flowing with milk and honey. Seven species. "
     "Gratitude to God. Birkat HaMazon. Grace after meals."),
    ("Deuteronomy", 11, 11,
     "Reward and punishment. Blessings for obedience. "
     "Curses for disobedience. Second paragraph of Shema. "
     "Rain in its season. Land of Israel."),
    ("Deuteronomy", 16, 16,
     "Three pilgrimage festivals. Shalosh Regalim. "
     "Pesach. Shavuot. Sukkot. "
     "Rejoice before the Lord. Justice justice shall you pursue. "
     "Tzedek tzedek tirdof."),
    ("Deuteronomy", 28, 30,
     "Blessings and curses. Consequences of following or abandoning Torah. "
     "Covenant renewal. Teshuva. Return to God. "
     "Choose life. Uvacharta bachaim."),
    ("Deuteronomy", 31, 34,
     "Moses' farewell. Song of Moses. Haazinu. "
     "Blessing of the tribes. Moses dies on Mount Nebo. "
     "Joshua succeeds Moses. Torah is given to all Israel. "
     "Simchat Torah."),

    # ── Prophets (selected key chapters) ──
    ("Isaiah", 1, 1,
     "Isaiah's vision. Israel's rebellion. "
     "Come let us reason together. Sins like scarlet white as snow. "
     "Justice and repentance."),
    ("Isaiah", 2, 2,
     "Messianic prophecy. End of days. Acharit hayamim. "
     "Swords into plowshares. Nation shall not lift up sword against nation. "
     "Peace. Shalom. House of the Lord."),
    ("Isaiah", 6, 6,
     "Isaiah's call. Holy holy holy. Kadosh kadosh kadosh. "
     "Throne of God. Seraphim. Here am I send me. Hineini."),
    ("Isaiah", 11, 11,
     "Messianic king. Branch of Jesse. Mashiach. "
     "Wolf shall dwell with the lamb. Peace in the messianic age. "
     "Spirit of wisdom and understanding."),
    ("Isaiah", 40, 40,
     "Comfort my people. Nachamu. "
     "Those who wait on the Lord shall renew their strength. "
     "Mount up with wings like eagles. "
     "God does not grow tired or weary. Hope in God."),
    ("Isaiah", 42, 42,
     "Servant of the Lord. Eved Hashem. Light to the nations. "
     "Or lagoyim. Justice. Mishpat. "
     "A bruised reed he will not break."),
    ("Isaiah", 53, 53,
     "Suffering servant. He was wounded for our transgressions. "
     "Man of sorrows. Led like a lamb to slaughter. "
     "Atonement through suffering. Prophetic passage."),
    ("Isaiah", 58, 58,
     "True fasting. What God desires. "
     "Feed the hungry. Clothe the naked. "
     "Social justice. Tzedakah. Tikkun olam."),
    ("Jeremiah", 29, 29,
     "Letter to the exiles. Seek the welfare of the city. "
     "Plans for welfare and not for evil. Hope and a future. "
     "Seek God and find God. Exile. Galut."),
    ("Jeremiah", 31, 31,
     "New covenant. Brit chadasha. "
     "I will put my Torah in their hearts. "
     "Return of the exiles. Comfort. Rachel weeping for her children."),
    ("Ezekiel", 37, 37,
     "Valley of dry bones. Resurrection. Techiyat hametim. "
     "Restoration of Israel. God breathes life. "
     "Hope for the nation. Reunion of Israel and Judah."),
    ("Micah", 6, 6,
     "What does the Lord require. Act justly love mercy walk humbly. "
     "Aseh mishpat. Ahavat chesed. Hatznea lechet. "
     "Jewish ethics. Moral living."),
    ("Jonah", 1, 4,
     "Jonah and the whale. Jonah flees from God. Nineveh. "
     "Repentance. Teshuvah. God's mercy to all nations. "
     "Read on Yom Kippur afternoon."),

    # ── Writings (selected) ──
    ("Psalms", 1, 1,
     "Blessed is the one who does not walk with the wicked. "
     "Delight in the Torah of the Lord. Tree planted by streams of water. "
     "Righteous versus wicked. Ashrei."),
    ("Psalms", 19, 19,
     "The heavens declare the glory of God. "
     "Torah of the Lord is perfect. Torat Hashem temimah. "
     "Reviving the soul. Commandments enlighten the eyes."),
    ("Psalms", 23, 23,
     "The Lord is my shepherd. Mizmor le'David. "
     "I shall not want. Green pastures still waters. "
     "Valley of the shadow of death. Fear no evil. "
     "Goodness and mercy. Comfort in suffering."),
    ("Psalms", 27, 27,
     "The Lord is my light and my salvation. Ori v'yishi. "
     "Whom shall I fear. Seek God's face. "
     "Recited during Elul and High Holidays."),
    ("Psalms", 51, 51,
     "Have mercy on me O God. Create in me a clean heart. "
     "Psalm of repentance. Confession of sin. "
     "Broken and contrite heart. Teshuvah."),
    ("Psalms", 90, 90,
     "Prayer of Moses. Lord you have been our dwelling place. "
     "A thousand years in your sight are like yesterday. "
     "Teach us to number our days."),
    ("Psalms", 91, 91,
     "He who dwells in the shelter of the Most High. "
     "Under the shadow of the Almighty. "
     "Protection of God. No harm will befall you. "
     "Angels guard you. Refuge in God."),
    ("Psalms", 104, 104,
     "Creation psalm. Bless the Lord O my soul. "
     "God's majesty in nature. "
     "Leviathan. Bread from the earth. Wine gladdens the heart."),
    ("Psalms", 119, 119,
     "Your word is a lamp to my feet. Light to my path. "
     "Love of Torah. Meditation on God's word. "
     "Longest psalm. Aleph-bet acrostic."),
    ("Psalms", 137, 137,
     "By the rivers of Babylon. Exile. Galut. "
     "If I forget you O Jerusalem. Al naharot Bavel. "
     "Mourning for Zion. Remembering Jerusalem."),
    ("Psalms", 145, 145,
     "Ashrei. Blessed are those who dwell in your house. "
     "God is gracious and compassionate. "
     "God is near to all who call upon him. Daily prayer."),
    ("Proverbs", 1, 4,
     "Beginning of wisdom is fear of the Lord. "
     "Reishit chochmah yirat Hashem. "
     "Wisdom and instruction. Mussar. Ethics. "
     "Trust in God with all your heart."),
    ("Proverbs", 31, 31,
     "Woman of valor. Eishet chayil. "
     "Who can find a woman of valor. Her worth is far above rubies. "
     "Praised on Shabbat evening. Virtuous woman."),
    ("Job", 1, 2,
     "Job's suffering. Satan tests Job. Theodicy. "
     "Why do the righteous suffer. "
     "God gives and God takes away. Blessed be the name of the Lord."),
    ("Job", 38, 42,
     "God answers Job from the whirlwind. Where were you when I laid the earth's foundation. "
     "Mystery of God's ways. Human limitation. "
     "Job's restoration. Faith through suffering."),
    ("Ecclesiastes", 1, 3,
     "Vanity of vanities. Havel havalim. Kohelet. "
     "Nothing new under the sun. A time for everything. "
     "To every thing there is a season. Wisdom and meaning of life."),
    ("Ecclesiastes", 12, 12,
     "Remember your Creator in the days of your youth. "
     "Fear God and keep his commandments. "
     "End of Kohelet. Meaning of life. Purpose."),
    ("Esther", 1, 10,
     "Story of Esther. Purim. Megillat Esther. "
     "Queen Esther. Mordechai. Haman. "
     "God's hidden hand. Salvation of the Jews. "
     "For such a time as this. V'nahafoch hu."),
    ("Ruth", 1, 4,
     "Ruth and Naomi. Loyalty. Chesed. Kindness. "
     "Where you go I will go. Ruth the Moabite. "
     "Conversion to Judaism. Giyur. "
     "Read on Shavuot. Ancestor of King David."),
    ("Lamentations", 1, 5,
     "Eicha. Destruction of the Temple. Churban. "
     "Mourning for Jerusalem. Tisha B'Av. "
     "Exile and loss. God's faithfulness endures."),
    ("Daniel", 1, 6,
     "Daniel in Babylon. Daniel and the lion's den. "
     "Shadrach Meshach and Abednego. Fiery furnace. "
     "Faith under persecution. Kiddush Hashem."),
    ("Song of Songs", 1, 8,
     "Shir HaShirim. Song of Solomon. Love poetry. "
     "Allegory of God's love for Israel. "
     "Read on Passover. My beloved is mine and I am his. "
     "Love. Ahavah."),

    # ── Pirkei Avot ──
    ("Pirkei Avot", 1, 1,
     "Moses received the Torah at Sinai. Transmission of the Oral Torah. "
     "Mesorah. Chain of tradition. "
     "Be deliberate in judgment. Raise many students. Make a fence for the Torah. "
     "Ethics of the Fathers. Pirkei Avot."),
    ("Pirkei Avot", 2, 2,
     "Hillel's teachings. If I am not for myself who will be for me. "
     "Do not separate from the community. "
     "Torah study. Derech eretz. Good character. Middot."),
    ("Pirkei Avot", 3, 3,
     "Rabbi Akiva. Beloved is man for he was created in God's image. "
     "Everything is foreseen but freedom of choice is given. "
     "World judged by goodness. Torah and derech eretz."),
    ("Pirkei Avot", 4, 4,
     "Who is wise. He who learns from every person. "
     "Who is mighty. He who conquers his impulse. "
     "Who is rich. He who is happy with his lot. "
     "Who is honored. He who honors others. "
     "Ben Zoma. Jewish ethics. Character development."),
    ("Pirkei Avot", 5, 5,
     "Ten things were created on the eve of Shabbat. "
     "Seven qualities of a wise person. "
     "Four types of students. Four types of charity givers. "
     "Numerical teachings. Jewish ethics."),
    ("Pirkei Avot", 6, 6,
     "Torah is acquired through forty-eight qualities. "
     "Torah study. Love of learning. "
     "Crown of Torah. Keter Torah. "
     "Kinyan Torah. Qualities of a Torah scholar."),
]


def _get_topic_preamble(book: str, chapter: int) -> str:
    for (b, ch_start, ch_end, preamble) in TOPIC_PREAMBLES:
        if b == book and ch_start <= chapter <= ch_end:
            return preamble.strip()
    return ""


# ─────────────────────────────────────────────────────────────────
# SYNONYM EXPANSION MAP  (English only)
# ─────────────────────────────────────────────────────────────────

SYNONYM_EXPANSIONS: list[tuple[list[str], str]] = [
    (["torah", "law of moses", "five books", "pentateuch", "chumash"],
     "What is the Torah. Five books of Moses. Chumash. "
     "Written Torah. Torah she'bichtav. Jewish scripture."),
    (["talmud", "oral torah", "oral law", "mishnah", "gemara"],
     "What is the Talmud. Oral Torah. Torah she'b'al peh. "
     "Mishnah and Gemara. Rabbinic teachings. Jewish learning."),
    (["shabbat", "sabbath", "seventh day", "day of rest"],
     "What is Shabbat. Sabbath. Day of rest. "
     "Remember the Sabbath day. Keep it holy. "
     "Shabbat candles. Kiddush. Havdalah. "
     "Jewish Sabbath. Friday night. Oneg Shabbat."),
    (["pray", "prayer", "tefillah", "amidah", "shemoneh esrei",
      "shema", "siddur"],
     "Jewish prayer. Tefillah. How to pray in Judaism. "
     "Shema. Amidah. Shemoneh Esrei. Siddur. "
     "Three daily prayers. Shacharit Mincha Maariv."),
    (["messiah", "mashiach", "moshiach", "redemption", "geulah"],
     "Who is the Messiah. Mashiach. Jewish belief about the Messiah. "
     "Messianic age. Redemption. Geulah. World to come. Olam haba."),
    (["repent", "teshuvah", "teshuva", "atonement", "forgive",
      "yom kippur", "kapparah"],
     "Teshuvah. Repentance in Judaism. How to repent. "
     "Yom Kippur. Day of Atonement. Forgiveness. "
     "Return to God. Vidui. Confession."),
    (["covenant", "brit", "bris", "circumcis"],
     "Covenant. Brit. Brit milah. Circumcision. "
     "God's covenant with Abraham. Covenant with Israel. "
     "Chosen people. Am segulah."),
    (["kosher", "kashrut", "dietary", "treif", "milk and meat"],
     "Kashrut. Kosher dietary laws. What is kosher. "
     "Separation of milk and meat. Forbidden foods. "
     "Shechita. Kosher animals."),
    (["mitzvah", "commandment", "mitzvot", "613"],
     "Mitzvot. 613 commandments. What are the commandments. "
     "Positive and negative commandments. "
     "Taryag mitzvot. Jewish law. Halacha."),
    (["charity", "tzedakah", "tzedaka", "giving", "tikkun olam",
      "justice", "tzedek"],
     "Tzedakah. Charity in Judaism. Giving to the poor. "
     "Tikkun olam. Repairing the world. Social justice. "
     "Justice justice shall you pursue."),
    (["death", "afterlife", "olam haba", "world to come",
      "resurrection", "soul", "neshamah"],
     "Jewish views on death and afterlife. Olam haba. World to come. "
     "Resurrection of the dead. Techiyat hametim. "
     "Soul. Neshamah. Gan Eden. Gehinnom."),
    (["passover", "pesach", "seder", "matzah", "exodus",
      "haggadah", "liberation"],
     "Passover. Pesach. Seder. Haggadah. "
     "Exodus from Egypt. Yetziat Mitzrayim. "
     "Matzah. Four cups. Four questions. "
     "Freedom. Liberation. Slavery to freedom."),
    (["sukkot", "tabernacles", "lulav", "etrog", "sukkah"],
     "Sukkot. Feast of Tabernacles. Sukkah. "
     "Four species. Lulav and etrog. "
     "Joy. Simcha. Harvest festival."),
    (["rosh hashanah", "new year", "shofar", "tishrei"],
     "Rosh Hashanah. Jewish New Year. Shofar. "
     "Day of Judgment. Yom HaDin. "
     "Book of Life. Teshuvah. Repentance."),
    (["purim", "esther", "haman", "mordechai"],
     "Purim. Megillat Esther. Story of Esther. "
     "Haman. Mordechai. Salvation of the Jews. "
     "Joy and celebration. Mishloach manot."),
    (["shavuot", "weeks", "receiving the torah", "matan torah",
      "ruth", "ten commandments"],
     "Shavuot. Festival of Weeks. Receiving the Torah. "
     "Matan Torah. Revelation at Sinai. "
     "Book of Ruth. Dairy foods. Torah study all night. Tikkun leil Shavuot."),
    (["temple", "beit hamikdash", "holy of holies", "sacrifice",
      "korban", "jerusalem"],
     "Beit HaMikdash. Holy Temple in Jerusalem. "
     "Sacrifices. Korbanot. Holy of Holies. "
     "Destruction of the Temple. Churban. Tisha B'Av."),
    (["israel", "eretz yisrael", "promised land", "zion", "jerusalem"],
     "Eretz Yisrael. Land of Israel. Promised Land. "
     "Zion. Jerusalem. Holy Land. "
     "Return to Zion. Love of Israel."),
    (["study", "learn", "talmud torah", "yeshiva", "chavruta"],
     "Torah study. Talmud Torah. Learning. "
     "Yeshiva. Chavruta study. "
     "Study is equal to all the commandments. "
     "Lifelong learning in Judaism."),
    (["ethics", "mussar", "middot", "character", "virtue",
      "derech eretz", "golden rule"],
     "Jewish ethics. Mussar. Middot. Character traits. "
     "Derech eretz. Proper conduct. "
     "Love your neighbor as yourself. Hillel's golden rule. "
     "What is hateful to you do not do to others."),
    (["marriage", "kiddushin", "wedding", "ketubah", "family"],
     "Jewish marriage. Kiddushin. Ketubah. "
     "Shalom bayit. Peace in the home. "
     "Family. Mishpacha. Jewish wedding customs."),
]


def _get_synonym_expansion(text: str) -> str:
    text_lower = text.lower()
    additions = []
    for (triggers, expansion) in SYNONYM_EXPANSIONS:
        if any(t in text_lower for t in triggers):
            additions.append(expansion)
    return " ".join(additions)


# ─────────────────────────────────────────────────────────────────
# Chunking helper
# ─────────────────────────────────────────────────────────────────

def chunk_text(text: str, size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[str]:
    words = text.split()
    chunks = []
    for i in range(0, len(words), size - overlap):
        chunk = " ".join(words[i: i + size])
        if len(chunk.strip()) > 40:
            chunks.append(chunk)
    return chunks


# ─────────────────────────────────────────────────────────────────
# Load corpus
# ─────────────────────────────────────────────────────────────────

print("Loading corpus...")
corpus = json.loads(CORPUS_PATH.read_text(encoding="utf-8"))
print(f"Loaded {len(corpus):,} entries")

# ─────────────────────────────────────────────────────────────────
# Chunking — with semantic enrichment for English
# ─────────────────────────────────────────────────────────────────

print("\nChunking corpus...")
all_chunks = []

for item in tqdm(corpus, desc="Chunking"):
    if isinstance(item, dict):
        raw_text = item.get("text", "")
        section  = item.get("section") or item.get("id") or "unknown"
        category = item.get("category", "Unknown")
        language = item.get("language", "en")
    else:
        raw_text = str(item)
        section  = "unknown"
        category = "Unknown"
        language = "en"

    if not raw_text.strip():
        continue

    # Determine category from book sets if not set
    if category == "Unknown":
        if section in TORAH_BOOKS:
            category = "Torah"
        elif section in NEVIIM_BOOKS:
            category = "Nevi'im (Prophets)"
        elif section in KETUVIM_BOOKS:
            category = "Ketuvim (Writings)"
        elif section in MISHNAH_BOOKS:
            category = "Mishnah"

    genre      = GENRE_MAP.get(section, "General")
    source_url = SOURCE_URL.format(book=section.replace(" ", "_"))

    # Try to extract chapter number from verse text (e.g., "1 In the beginning...")
    # This is approximate — we use it for topic preamble lookup
    chapter = 0
    try:
        chapter = int(item.get("chapter", 0))
    except (ValueError, TypeError):
        pass

    for raw_chunk in chunk_text(raw_text):
        parts = []

        # English: full semantic enrichment
        topic = _get_topic_preamble(section, chapter)
        if topic:
            parts.append(topic)
        parts.append(f"Book: {section}. Category: {category}. Genre: {genre}.")
        parts.append(raw_chunk)
        synonyms = _get_synonym_expansion(raw_chunk)
        if synonyms:
            parts.append(synonyms)

        embed_text = " ".join(parts)

        all_chunks.append({
            "text":       raw_chunk,
            "embed_text": embed_text,
            "source":     section,
            "book":       section,
            "category":   category,
            "genre":      genre,
            "religion":   "Judaism",
            "language":   language,
            "source_url": source_url,
        })

print(f"\nTotal chunks: {len(all_chunks):,}")

# ─────────────────────────────────────────────────────────────────
# SQLite
# ─────────────────────────────────────────────────────────────────

print(f"\nBuilding {CHUNKS_DB_PATH.name} ...")

if CHUNKS_DB_PATH.exists():
    CHUNKS_DB_PATH.unlink()

con = sqlite3.connect(str(CHUNKS_DB_PATH))
con.executescript("""
    CREATE TABLE chunks (
        id        INTEGER PRIMARY KEY,
        text      TEXT    NOT NULL,
        book      TEXT    NOT NULL DEFAULT '',
        category  TEXT    NOT NULL DEFAULT '',
        genre     TEXT    NOT NULL DEFAULT '',
        source    TEXT    NOT NULL DEFAULT '',
        religion  TEXT    NOT NULL DEFAULT 'Judaism',
        language  TEXT    NOT NULL DEFAULT 'en'
    );

    CREATE INDEX idx_religion_language ON chunks (religion, language);
    CREATE INDEX idx_book              ON chunks (book);
""")

con.executemany(
    "INSERT INTO chunks (id, text, book, category, genre, source, religion, language) "
    "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
    [
        (
            i,
            c["text"],
            c.get("book",     ""),
            c.get("category", ""),
            c.get("genre",    ""),
            c.get("source",   ""),
            c.get("religion", "Judaism"),
            c.get("language", "en"),
        )
        for i, c in enumerate(all_chunks)
    ],
)

con.commit()
con.close()

db_mb = CHUNKS_DB_PATH.stat().st_size / 1_048_576
print(f"{CHUNKS_DB_PATH.name} saved  ({db_mb:.1f} MB)")

# chunks.json backup (without embed_text)
CHUNKS_PATH.write_text(
    json.dumps(
        [{k: v for k, v in c.items() if k != "embed_text"} for c in all_chunks],
        indent=2, ensure_ascii=False,
    ),
    encoding="utf-8",
)
print(f"chunks.json saved")

# ─────────────────────────────────────────────────────────────────
# Embeddings
# ─────────────────────────────────────────────────────────────────

print("\nLoading embedding model...")
model = SentenceTransformer(MODEL_NAME)

print("Creating embeddings...")
embeddings = model.encode(
    [c["embed_text"] for c in all_chunks],
    batch_size=64,
    show_progress_bar=True,
    convert_to_numpy=True,
)

np.save(EMBEDDINGS_PATH, embeddings)
print(f"Embeddings saved  shape: {embeddings.shape}")

# ─────────────────────────────────────────────────────────────────
# FAISS index
# ─────────────────────────────────────────────────────────────────

print("\nBuilding FAISS index...")
faiss.normalize_L2(embeddings)
index = faiss.IndexFlatIP(embeddings.shape[1])
index.add(embeddings)
faiss.write_index(index, str(FAISS_PATH))
print(f"FAISS index saved  ({index.ntotal:,} vectors)")

# ─────────────────────────────────────────────────────────────────
# Summary
# ─────────────────────────────────────────────────────────────────

print("\n" + "─" * 60)
print("Done. Output files:")
for path, note in [
    (CHUNKS_DB_PATH,  "← runtime (upload to HuggingFace)"),
    (FAISS_PATH,      "← runtime (upload to HuggingFace)"),
    (EMBEDDINGS_PATH, "← local backup"),
    (CHUNKS_PATH,     "← local backup"),
]:
    mb = path.stat().st_size / 1_048_576
    print(f"  {path.name:<28} {mb:>7.1f} MB   {note}")
print("─" * 60)
print(f"\nTotal chunks embedded: {len(all_chunks):,}")
