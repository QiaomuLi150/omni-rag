"""A small deterministic German and Italian glossary of financial words, for matching a question to English table rows.

No model call.  Each entry maps a word of the question (lower case, accents folded: ``ü`` -> ``u``, ``ß`` -> ``ss``) to the
English words a statement's row label would use.  German compounds are split by listed parts.  Words that carry no
content (verbs of asking, fillers) map to nothing.  Names of the institutions in the corpus are listed so they are not
taken for line items.

The words were chosen from general financial vocabulary; the frequency list of the other-language ``rules`` questions
was consulted to see which everyday words (not which answers) were missing.  The glossary has not been measured on
held-out questions; its coverage on them is to be measured at freeze time, not assumed.
"""

from __future__ import annotations

import re
import unicodedata
from typing import Dict, List, Optional, Tuple


def fold(word: str) -> str:
    w = word.lower().replace("ß", "ss").replace("’", "'")
    return "".join(c for c in unicodedata.normalize("NFKD", w) if not unicodedata.combining(c))


# institutions named in the corpus (not line items)
ENTITIES = {"citigroup", "citi", "citicorp", "jpmorgan", "jp", "chase", "morgan", "stanley", "goldman", "sachs", "america", "bofa", "wells", "fargo",
            "inc", "corp", "co", "ag", "plc", "llc", "us", "usa", "u.s.", "firm", "konzern", "gruppe", "banca", "bank", "banco"}

# words of asking, comparing and filling; they name no row
FILLER = set("""
hoch viel viele wieviel wie welche welcher welches welchen welchem was wer wann wo wird werden wurde wurden ist sind war waren hat haben hatte hatten sein
ihre ihr ihrer ihren seine sein sich durch unter bei zu zum zur nach vor uber aus von mit ohne gegen auf im am an ans um bis auch noch nur sowohl als
dass wenn kann konnen konnte gibt geben angeben angegeben gemeldete gemeldeten gemeldet extrahieren identifizieren beschreiben erklaren nennen berechnen
bitte jahr jahre ende anfang ende
indicare indica indicato fornire fornisci descrivere descrivi identificare estrarre calcolare calcola quanto quanti quale quali cosa come chi quando dove
e ed o ma se che chi cui non piu pi sia stato stata stati state era erano ha hanno e' sono essere avere viene vengono viene venire parte alla alle allo agli
al ai nel nella nello nelle negli nei sul sulla sullo sulle sugli sui dal dalla dallo dalle dagli dai da di del della dello delle degli dei un una uno
con per tra fra su in il lo la le gli i riportato riportata riportati riportate evidenziato evidenziata indicata indicato nell'ambito ambito
""".split())

# word -> English words (a bag; order does not matter for matching)
WORDS: Dict[str, str] = {
    # German
    "umsatz": "revenue", "umsatze": "revenue", "ertrag": "income", "ertrage": "income", "einnahmen": "revenue", "erlose": "revenue", "gewinn": "income",
    "nettogewinn": "net income", "nettoertrag": "net income", "reingewinn": "net income", "ergebnis": "income", "jahresuberschuss": "net income",
    "zinsen": "interest", "zins": "interest", "nettozinsertrag": "net interest income", "zinsertrag": "interest income", "zinsertrage": "interest income",
    "zinsaufwand": "interest expense", "aufwand": "expense", "aufwendungen": "expense", "kosten": "expense", "ausgaben": "expense",
    "betriebskosten": "operating expense", "betriebsaufwand": "operating expense", "verwaltungskosten": "administrative expense",
    "aktie": "share", "aktien": "share", "aktienruckkauf": "share repurchase", "aktienruckkaufe": "share repurchase", "aktienruckkaufprogramm": "share repurchase",
    "ruckkauf": "repurchase", "ruckkaufe": "repurchase", "dividende": "dividend", "dividenden": "dividend", "ausschuttung": "dividend",
    "kapital": "capital", "eigenkapital": "equity", "kapitalquote": "capital ratio", "kapitalquoten": "capital ratio", "kernkapital": "tier 1 capital",
    "kapitalrendite": "return on capital", "eigenkapitalrendite": "return on equity", "quote": "ratio", "verhaltnis": "ratio", "kennzahl": "ratio",
    "risikogewichtete": "risk-weighted", "risikogewichteten": "risk-weighted", "aktiva": "assets", "aktiven": "assets", "vermogenswerte": "assets",
    "vermogen": "assets", "passiva": "liabilities", "verbindlichkeiten": "liabilities", "schulden": "debt", "verbindlichkeit": "liability",
    "einlagen": "deposits", "kredite": "loans", "darlehen": "loans", "kreditportfolio": "loans", "kreditverluste": "credit losses", "kreditverlustvorsorge": "allowance credit losses",
    "wertberichtigung": "allowance", "ruckstellungen": "provision", "ruckstellung": "provision", "vorsorge": "provision", "steuern": "tax", "steuer": "tax", "ertragsteuern": "income tax",
    "latenten": "deferred", "latente": "deferred", "steueranspruche": "tax assets", "provisionen": "fee", "gebuhren": "fee", "provisionsertrag": "fee income",
    "wertpapiere": "securities", "derivate": "derivatives", "bilanz": "balance sheet", "bilanzsumme": "total assets", "gesamtvermogen": "total assets",
    "gesamtwert": "total value", "gesamt": "total", "insgesamt": "total", "summe": "total", "netto": "net", "brutto": "gross", "durchschnitt": "average",
    "durchschnittlich": "average", "wert": "value", "werte": "value", "fair": "fair", "marktwert": "fair value", "zeitwert": "fair value",
    "wachstum": "growth", "anstieg": "increase", "gestiegen": "increase", "zunahme": "increase", "erhohung": "increase", "gesunken": "decrease",
    "ruckgang": "decrease", "abnahme": "decrease", "veranderung": "change", "veranderungen": "change", "unterschied": "difference", "unterschieden": "difference",
    "vergleichen": "compare", "vergleich": "compare", "vs": "versus", "prozent": "percent", "prozentuale": "percent", "prozentsatz": "percent", "basispunkte": "basis points",
    "basispunkten": "basis points", "milliarden": "billion", "milliarde": "billion", "millionen": "million", "million": "million", "dollar": "dollar",
    "investmentbanking": "investment banking", "handel": "trading", "handelsertrag": "trading revenue", "vergutung": "compensation", "personalaufwand": "compensation expense",
    "standardansatz": "standardized approach", "fortgeschrittener": "advanced", "ansatz": "approach", "puffer": "buffer", "anforderung": "requirement", "mindestanforderung": "requirement",
    "transformationskosten": "transformation expense", "rechtsstreitigkeiten": "litigation", "prozessrisiken": "litigation", "rechtskosten": "legal expense",
    "kreditrisiko": "credit risk", "marktrisiko": "market risk", "liquiditat": "liquidity", "liquiditatsdeckungsquote": "liquidity coverage ratio", "hebelquote": "leverage ratio",
    "restricted": "restricted", "leistungsbasierte": "performance", "leistungszeitraum": "performance period", "mitarbeiter": "employee", "vorstand": "board",
    "einkommen": "income", "cashflow": "cash flow", "geldfluss": "cash flow", "rendite": "return", "marge": "margin", "zinsmarge": "net interest margin",
    # Italian
    "ricavi": "revenue", "ricavo": "revenue", "fatturato": "revenue", "utile": "income", "utili": "income", "reddito": "income", "profitto": "income", "profitti": "income",
    "interessi": "interest", "interesse": "interest", "costi": "expense", "costo": "expense", "spese": "expense", "spesa": "expense", "oneri": "expense",
    "azioni": "share", "azione": "share", "riacquisto": "repurchase", "riacquisti": "repurchase", "dividendo": "dividend", "dividendi": "dividend",
    "capitale": "capital", "patrimonio": "equity", "rapporto": "ratio", "indice": "ratio", "coefficiente": "ratio", "attivita": "assets", "attivo": "assets", "passivita": "liabilities",
    "debiti": "debt", "debito": "debt", "prestiti": "loans", "prestito": "loans", "crediti": "loans", "depositi": "deposits", "deposito": "deposit", "derivati": "derivatives",
    "titoli": "securities", "commissioni": "fee", "commissione": "fee", "imposte": "tax", "tasse": "tax", "fiscali": "tax", "differite": "deferred", "accantonamenti": "provision",
    "accantonamento": "provision", "perdite": "losses", "perdita": "loss", "totale": "total", "complessivo": "total", "complessiva": "total", "netto": "net", "netti": "net",
    "lordo": "gross", "medio": "average", "media": "average", "valore": "value", "equo": "fair", "crescita": "growth", "aumento": "increase", "aumentato": "increase",
    "incremento": "increase", "riduzione": "decrease", "ridurre": "decrease", "diminuzione": "decrease", "calo": "decrease", "variazione": "change", "variazioni": "change",
    "cambiamenti": "change", "cambiamento": "change", "differenza": "difference", "confronto": "compare", "confrontare": "compare", "percentuale": "percent",
    "punti": "points", "pb": "basis points", "miliardi": "billion", "miliardo": "billion", "milioni": "million", "dollari": "dollar", "margine": "margin", "rendimento": "return",
    "banca": "bank", "gestione": "management", "programma": "program", "finanziamento": "funding", "finanziamenti": "funding", "rimborso": "repayment", "ricavi_netti": "net revenue",
    "investimento": "investment", "investimenti": "investment", "commerciale": "commercial", "livelli": "level", "livello": "level", "liquidita": "liquidity", "leva": "leverage",
    "rischio": "risk", "rischi": "risk", "credito": "credit", "mercato": "market", "stipendi": "compensation", "compensi": "compensation", "dipendenti": "employee",
    "segmento": "segment", "segmenti": "segment", "servizi": "services", "riportato": "", "tutte": "", "serie": "series",
}

# German compound parts (matched inside a long word, no order): part -> English
PARTS: List[Tuple[str, str]] = [
    ("zins", "interest"), ("ertrag", "income"), ("gewinn", "income"), ("aufwand", "expense"), ("kosten", "expense"), ("aktien", "share"), ("ruckkauf", "repurchase"),
    ("kapital", "capital"), ("risiko", "risk"), ("kredit", "credit"), ("verlust", "loss"), ("vorsorge", "provision"), ("steuer", "tax"), ("vermogen", "assets"),
    ("einlage", "deposit"), ("bilanz", "balance sheet"), ("quote", "ratio"), ("handel", "trading"), ("umsatz", "revenue"), ("dividend", "dividend"),
]

_DE_FUNCTION = {"der", "die", "das", "und", "ist", "von", "den", "dem", "des", "wie", "welche", "welcher", "hat", "im", "mit", "auf", "fur", "zwischen", "als", "sind",
                "wurde", "nach", "einer", "eine", "geben", "sie"}
_IT_FUNCTION = {"il", "la", "le", "di", "del", "della", "che", "per", "nel", "quali", "quale", "sono", "gli", "dei", "delle", "tra", "come", "presso", "fornire", "e"}


def language_of(words: List[str]) -> str:
    folded = [fold(w) for w in words]
    de = sum(w in _DE_FUNCTION or w in {"der", "die", "das", "und", "ist"} for w in folded)
    it = sum(w in _IT_FUNCTION for w in folded)
    return "de" if de > it else ("it" if it > de else "unknown")


def _function_words() -> set:
    from src.gateway.query_language import _ENGLISH, _OTHER

    return {fold(w) for w in set(_ENGLISH) | set(_OTHER)} | _DE_FUNCTION | _IT_FUNCTION


_FUNCTION = None


def translate_word(word: str) -> Optional[str]:
    """English words for one word, '' if it names nothing (filler, function word or entity), None if unknown."""
    global _FUNCTION
    if _FUNCTION is None:
        _FUNCTION = _function_words()
    f = fold(word)
    if f in ENTITIES or f in FILLER or f in _FUNCTION or f.isdigit():
        return ""
    if f in WORDS:
        return WORDS[f]
    if len(f) >= 9:                                      # a German compound: every listed part found in it
        found = [en for part, en in PARTS if part in f]
        if found:
            return " ".join(dict.fromkeys(" ".join(found).split()))
    return None


def translate(words: List[str]) -> Tuple[List[str], List[str]]:
    """(English words, original words the glossary could not translate); fillers and entities are dropped."""
    out: List[str] = []
    unknown: List[str] = []
    for w in words:
        t = translate_word(w)
        if t is None:
            unknown.append(w)
        elif t:
            out.extend(t.split())
    return out, unknown
