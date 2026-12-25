"""UI translations for OpenDub — every language listed under Target language (plus Arabic).

English strings are the keys; `_t(s)` returns the translation for the active UI language (English
falls back to the key itself). UI_LANGS is the UI-language selector list; "auto" resolves via the
OS UI language. Engine log lines, dialogs' body text and voice/language/device names stay as-is
(target-language dropdown names are localized via TARGET_LABELS_I18N / AUTO_WORDS).
"""
from __future__ import annotations

UI_LANGS = (
    ("en", "English"),
    ("es", "Español"),
    ("fr", "Français"),
    ("de", "Deutsch"),
    ("it", "Italiano"),
    ("pt", "Português"),
    ("ru", "Русский"),
    ("ja", "日本語"),
    ("ko", "한국어"),
    ("zh", "中文"),
    ("ar", "العربية"),
)
UI_LANG_LABEL_BY_CODE = dict(UI_LANGS)
UI_LANG_CODE_BY_LABEL = {lbl: code for code, lbl in UI_LANGS}

_UI_LANG = "en"

# Windows LCID primary language id -> UI language code (the 10 target languages + Arabic 0x01)
_WIN_LANGID = {0x09: "en", 0x0A: "es", 0x0C: "fr", 0x07: "de", 0x10: "it", 0x16: "pt",
               0x19: "ru", 0x11: "ja", 0x12: "ko", 0x04: "zh", 0x01: "ar"}


def system_ui_lang() -> str:
    """UI language from the OS UI language when one of UI_LANGS, else 'en'."""
    codes = set(UI_LANG_LABEL_BY_CODE)
    try:
        import os
        if os.name == "nt":
            import ctypes
            prim = ctypes.windll.kernel32.GetUserDefaultUILanguage() & 0x3FF
            if _WIN_LANGID.get(prim) in codes:
                return _WIN_LANGID[prim]
            buf = ctypes.create_unicode_buffer(85)
            if ctypes.windll.kernel32.GetUserDefaultLocaleName(buf, 85) and buf.value:
                sub = buf.value.split("-")[0].lower()
                if sub in codes:
                    return sub
        else:
            for k in ("LC_ALL", "LC_MESSAGES", "LANG", "LANGUAGE"):
                v = str(os.environ.get(k, "")).strip().lower()
                sub = v.split(":")[0].split(".")[0].split("_")[0]
                if sub in codes:
                    return sub
    except Exception:
        pass
    return "en"


def set_ui_lang(code: str) -> str:
    """Select the UI language ('en'/'es'/…/'ar'; 'auto' -> OS UI language). Returns the active code."""
    global _UI_LANG
    c = str(code or "auto").strip().lower()
    if c == "auto":
        c = system_ui_lang()
    _UI_LANG = c if c in UI_LANG_LABEL_BY_CODE else "en"
    return _UI_LANG


def current_ui_lang() -> str:
    return _UI_LANG


def _t(s: str) -> str:
    """Translate an English UI string for the current UI language (falls back to English)."""
    if _UI_LANG == "en":
        return s
    return UI_STRINGS.get(_UI_LANG, {}).get(s, s)


# ---------- target-language dropdown names per UI language ----------
_T_CODES = ("en", "es", "fr", "de", "it", "pt", "ru", "ja", "ko", "zh")
TARGET_LABELS_I18N = {
    "en": ("English", "Spanish", "French", "German", "Italian", "Portuguese", "Russian", "Japanese", "Korean", "Chinese"),
    "es": ("Inglés", "Español", "Francés", "Alemán", "Italiano", "Portugués", "Ruso", "Japonés", "Coreano", "Chino"),
    "fr": ("Anglais", "Espagnol", "Français", "Allemand", "Italien", "Portugais", "Russe", "Japonais", "Coréen", "Chinois"),
    "de": ("Englisch", "Spanisch", "Französisch", "Deutsch", "Italienisch", "Portugiesisch", "Russisch", "Japanisch", "Koreanisch", "Chinesisch"),
    "it": ("Inglese", "Spagnolo", "Francese", "Tedesco", "Italiano", "Portoghese", "Russo", "Giapponese", "Coreano", "Cinese"),
    "pt": ("Inglês", "Espanhol", "Francês", "Alemão", "Italiano", "Português", "Russo", "Japonês", "Coreano", "Chinês"),
    "ru": ("Английский", "Испанский", "Французский", "Немецкий", "Итальянский", "Португальский", "Русский", "Японский", "Корейский", "Китайский"),
    "ja": ("英語", "スペイン語", "フランス語", "ドイツ語", "イタリア語", "ポルトガル語", "ロシア語", "日本語", "韓国語", "中国語"),
    "ko": ("영어", "스페인어", "프랑스어", "독일어", "이탈리아어", "포르투갈어", "러시아어", "일본어", "한국어", "중국어"),
    "zh": ("英语", "西班牙语", "法语", "德语", "意大利语", "葡萄牙语", "俄语", "日语", "韩语", "中文"),
    "ar": ("الإنجليزية", "الإسبانية", "الفرنسية", "الألمانية", "الإيطالية", "البرتغالية", "الروسية", "اليابانية", "الكورية", "الصينية"),
}
AUTO_WORDS = {"en": "Auto", "es": "Automático", "fr": "Automatique", "de": "Automatisch", "it": "Automatico",
              "pt": "Automático", "ru": "Авто", "ja": "自動", "ko": "자동", "zh": "自动", "ar": "تلقائي"}


def ui_target_label(lbl: str, lang: str | None = None) -> str:
    """Display label for a target-language combobox entry in UI language `lang` (default active)."""
    lang = lang or _UI_LANG
    if lang == "en" or lang not in TARGET_LABELS_I18N:
        return lbl
    names = dict(zip(TARGET_LABELS_I18N["en"], TARGET_LABELS_I18N[lang]))
    if lbl.startswith("Auto (") and lbl.endswith(")"):
        inner = lbl[6:-1]
        return AUTO_WORDS.get(lang, "Auto") + " (" + names.get(inner, inner) + ")"
    return names.get(lbl, lbl)


# ---------- UI string tables ----------
UI_STRINGS = {}

UI_STRINGS["es"] = {
    "Realtime Local Translation & Dubbing": "Traducción y doblaje local en tiempo real",
    "UI:": "Interfaz:",
    "○ TTS server …": "○ Servidor TTS …",
    "◌ TTS server loading…": "◌ Cargando servidor TTS…",
    "● TTS server ready": "● Servidor TTS listo",
    "○ TTS server not running": "○ Servidor TTS detenido",
    "Starting…": "Iniciando…",
    "Start TTS server": "Iniciar servidor TTS",
    "Stop TTS server": "Detener servidor TTS",
    "auto-start server": "iniciar servidor automáticamente",
    "Dark mode": "Modo oscuro",
    "Setup / Models…": "Configuración / Modelos…",
    "Voice": "Voz",
    "Voice:": "Voz:",
    "▶ Preview voice": "▶ Escuchar voz",
    "Any voice speaks every target language — the timbre is cloned, the language follows Target language.":
        "Cualquier voz habla todos los idiomas de destino: se clona el timbre y el idioma sigue al idioma de destino.",
    "Match voice to speaker gender": "Ajustar la voz al género del hablante",
    "Different voice per speaker (diarization)": "Voz distinta por hablante (diarización)",
    "Custom clip (3–30 s) — used when “Custom reference clip…” is selected:":
        "Clip personalizado (3–30 s) — se usa al seleccionar «Clip de referencia personalizado…»:",
    "Browse…": "Examinar…",
    "transcript (optional)": "transcripción (opcional)",
    "Audio": "Audio",
    "Capture mode:": "Modo de captura:",
    "System loopback": "Loopback del sistema",
    "App (Mute and Dub Over)": "App (silenciar y doblar encima)",
    "Loopback device:": "Dispositivo loopback:",
    "App to capture:": "App a capturar:",
    "Play dub to:": "Reproducir doblaje en:",
    "Refresh": "Actualizar",
    "OK": "Aceptar",
    "Cancel": "Cancelar",
    "Cancel download": "Cancelar descarga",
    "Keep waiting": "Seguir esperando",
    "Open download page": "Abrir página de descarga",
    "Use System loopback instead": "Usar loopback del sistema",
    "Keep System loopback": "Mantener loopback del sistema",
    "loading…": "cargando…",
    "Keep background music/noise (voices removed — App mode)":
        "Mantener música/ruido de fondo (sin voces — modo App)",
    "App mode: original audio → silent sink '{name}' while dubbing — you hear only the dub.":
        "Modo App: el audio original va a la salida silenciosa '{name}' mientras se dobla — solo oyes el doblaje.",
    "App mode: no silent sink found — install VB-CABLE (free, vb-audio.com/Cable) or Voicemeeter, or use System loopback.":
        "Modo App: no se encontró salida silenciosa — instala VB-CABLE (gratis, vb-audio.com/Cable) o Voicemeeter, o usa el loopback del sistema.",
    "App mode: the app's stream → private silent OpenDub sink — you hear only the dub.":
        "Modo App: el flujo de la app va a una salida silenciosa privada de OpenDub — solo oyes el doblaje.",
    "Engine": "Motor",
    "Source language:": "Idioma de origen:",
    "Max chunk (s):": "Tramo máx. (s):",
    "VAD floor:": "Umbral VAD:",
    "Silence gap (s):": "Pausa de silencio (s):",
    "Target language:": "Idioma de destino:",
    "Auto = PC language · English: whisper translate · others: transcribe → Hy-MT3 → Qwen3-TTS":
        "Auto = idioma del PC · Inglés: traducción con Whisper · otros: transcripción → Hy-MT3 → Qwen3-TTS",
    "Collapse repeated text (Whisper loop guard)": "Unir texto repetido (guarda contra bucles de Whisper)",
    "▶  Start dubbing": "▶  Iniciar doblaje",
    "■  Stop": "■  Detener",
    "Vol": "Vol",
    "Bg": "Fondo",
    "idle": "inactivo",
    "starting…": "iniciando…",
    "listening — dubbing live": "escuchando — doblaje en vivo",
    "closing…": "cerrando…",
    "error": "error",
    "error: TTS server not running": "error: el servidor TTS no está en marcha",
    "error: translator not running": "error: el traductor no está en marcha",
    "GPU {v} GB VRAM": "GPU {v} GB VRAM",
    "no NVIDIA GPU detected": "no se detectó GPU NVIDIA",
    "RAM {r} GB": "RAM {r} GB",
    "needs an NVIDIA GPU for real-time (CPU-only works but is slow)":
        "requiere una GPU NVIDIA para tiempo real (solo CPU funciona pero es lento)",
    "fits ✓": "cabe ✓",
    "tight — may fall back to CPU": "ajustado — puede pasar a CPU",
    "{parts}   |   whisper {m}: {dl} download, needs ~{v} GB VRAM ({note}) → {fit}":
        "{parts}   |   whisper {m}: descarga de {dl}, necesita ~{v} GB VRAM ({note}) → {fit}",
}

UI_STRINGS["fr"] = {
    "Realtime Local Translation & Dubbing": "Traduction et doublage locaux en temps réel",
    "UI:": "Interface :",
    "○ TTS server …": "○ Serveur TTS …",
    "◌ TTS server loading…": "◌ Chargement du serveur TTS…",
    "● TTS server ready": "● Serveur TTS prêt",
    "○ TTS server not running": "○ Serveur TTS arrêté",
    "Starting…": "Démarrage…",
    "Start TTS server": "Démarrer le serveur TTS",
    "Stop TTS server": "Arrêter le serveur TTS",
    "auto-start server": "démarrer le serveur automatiquement",
    "Dark mode": "Mode sombre",
    "Setup / Models…": "Configuration / Modèles…",
    "Voice": "Voix",
    "Voice:": "Voix :",
    "▶ Preview voice": "▶ Écouter la voix",
    "Any voice speaks every target language — the timbre is cloned, the language follows Target language.":
        "Toute voix parle toutes les langues cibles — le timbre est cloné, la langue suit la langue cible.",
    "Match voice to speaker gender": "Adapter la voix au genre du locuteur",
    "Different voice per speaker (diarization)": "Voix différente par locuteur (diarisation)",
    "Custom clip (3–30 s) — used when “Custom reference clip…” is selected:":
        "Extrait personnalisé (3–30 s) — utilisé avec « Extrait de référence personnalisé… » :",
    "Browse…": "Parcourir…",
    "transcript (optional)": "transcription (facultatif)",
    "Audio": "Audio",
    "Capture mode:": "Mode de capture :",
    "System loopback": "Loopback système",
    "App (Mute and Dub Over)": "App (couper et doubler par-dessus)",
    "Loopback device:": "Périphérique loopback :",
    "App to capture:": "App à capturer :",
    "Play dub to:": "Lire le doublage sur :",
    "Refresh": "Actualiser",
    "OK": "OK",
    "Cancel": "Annuler",
    "Cancel download": "Annuler le téléchargement",
    "Keep waiting": "Continuer d'attendre",
    "Open download page": "Ouvrir la page de téléchargement",
    "Use System loopback instead": "Utiliser le loopback système",
    "Keep System loopback": "Garder le loopback système",
    "loading…": "chargement…",
    "Keep background music/noise (voices removed — App mode)":
        "Conserver musique/bruit de fond (voix supprimées — mode App)",
    "App mode: original audio → silent sink '{name}' while dubbing — you hear only the dub.":
        "Mode App : l'audio d'origine va vers la sortie muette '{name}' pendant le doublage — vous n'entendez que le doublage.",
    "App mode: no silent sink found — install VB-CABLE (free, vb-audio.com/Cable) or Voicemeeter, or use System loopback.":
        "Mode App : aucune sortie muette trouvée — installez VB-CABLE (gratuit, vb-audio.com/Cable) ou Voicemeeter, ou utilisez le loopback système.",
    "App mode: the app's stream → private silent OpenDub sink — you hear only the dub.":
        "Mode App : le flux de l'app va vers une sortie muette privée OpenDub — vous n'entendez que le doublage.",
    "Engine": "Moteur",
    "Source language:": "Langue source :",
    "Max chunk (s):": "Segment max (s) :",
    "VAD floor:": "Seuil VAD :",
    "Silence gap (s):": "Pause de silence (s) :",
    "Target language:": "Langue cible :",
    "Auto = PC language · English: whisper translate · others: transcribe → Hy-MT3 → Qwen3-TTS":
        "Auto = langue du PC · Anglais : traduction Whisper · autres : transcription → Hy-MT3 → Qwen3-TTS",
    "Collapse repeated text (Whisper loop guard)": "Fusionner le texte répété (garde anti-boucles Whisper)",
    "▶  Start dubbing": "▶  Démarrer le doublage",
    "■  Stop": "■  Arrêter",
    "Vol": "Vol",
    "Bg": "Fond",
    "idle": "inactif",
    "starting…": "démarrage…",
    "listening — dubbing live": "écoute — doublage en direct",
    "closing…": "fermeture…",
    "error": "erreur",
    "error: TTS server not running": "erreur : le serveur TTS n'est pas lancé",
    "error: translator not running": "erreur : le traducteur n'est pas lancé",
    "GPU {v} GB VRAM": "GPU {v} Go VRAM",
    "no NVIDIA GPU detected": "aucun GPU NVIDIA détecté",
    "RAM {r} GB": "RAM {r} Go",
    "needs an NVIDIA GPU for real-time (CPU-only works but is slow)":
        "nécessite un GPU NVIDIA pour le temps réel (CPU seul fonctionne mais lentement)",
    "fits ✓": "convient ✓",
    "tight — may fall back to CPU": "juste — peut basculer sur CPU",
    "{parts}   |   whisper {m}: {dl} download, needs ~{v} GB VRAM ({note}) → {fit}":
        "{parts}   |   whisper {m} : téléchargement {dl}, nécessite ~{v} Go VRAM ({note}) → {fit}",
}

UI_STRINGS["de"] = {
    "Realtime Local Translation & Dubbing": "Lokale Übersetzung und Synchronisation in Echtzeit",
    "UI:": "Oberfläche:",
    "○ TTS server …": "○ TTS-Server …",
    "◌ TTS server loading…": "◌ TTS-Server wird geladen…",
    "● TTS server ready": "● TTS-Server bereit",
    "○ TTS server not running": "○ TTS-Server läuft nicht",
    "Starting…": "Startet…",
    "Start TTS server": "TTS-Server starten",
    "Stop TTS server": "TTS-Server stoppen",
    "auto-start server": "Server automatisch starten",
    "Dark mode": "Dunkelmodus",
    "Setup / Models…": "Einrichtung / Modelle…",
    "Voice": "Stimme",
    "Voice:": "Stimme:",
    "▶ Preview voice": "▶ Stimme anhören",
    "Any voice speaks every target language — the timbre is cloned, the language follows Target language.":
        "Jede Stimme spricht jede Zielsprache — die Klangfarbe wird geklont, die Sprache folgt der Zielsprache.",
    "Match voice to speaker gender": "Stimme an das Geschlecht des Sprechers anpassen",
    "Different voice per speaker (diarization)": "Andere Stimme pro Sprecher (Diarisierung)",
    "Custom clip (3–30 s) — used when “Custom reference clip…” is selected:":
        "Eigener Ausschnitt (3–30 s) — wird bei „Eigene Referenzaufnahme…“ verwendet:",
    "Browse…": "Durchsuchen…",
    "transcript (optional)": "Transkript (optional)",
    "Audio": "Audio",
    "Capture mode:": "Aufnahmemodus:",
    "System loopback": "System-Loopback",
    "App (Mute and Dub Over)": "App (stummschalten und überlagern)",
    "Loopback device:": "Loopback-Gerät:",
    "App to capture:": "App aufnehmen:",
    "Play dub to:": "Dub ausgeben auf:",
    "Refresh": "Aktualisieren",
    "OK": "OK",
    "Cancel": "Abbrechen",
    "Cancel download": "Download abbrechen",
    "Keep waiting": "Weiter warten",
    "Open download page": "Downloadseite öffnen",
    "Use System loopback instead": "Stattdessen System-Loopback verwenden",
    "Keep System loopback": "System-Loopback behalten",
    "loading…": "lädt…",
    "Keep background music/noise (voices removed — App mode)":
        "Hintergrundmusik/-rauschen behalten (Stimmen entfernt — App-Modus)",
    "App mode: original audio → silent sink '{name}' while dubbing — you hear only the dub.":
        "App-Modus: Originalton geht während des Dubbings an die stille Senke '{name}' — du hörst nur den Dub.",
    "App mode: no silent sink found — install VB-CABLE (free, vb-audio.com/Cable) or Voicemeeter, or use System loopback.":
        "App-Modus: keine stille Senke gefunden — installiere VB-CABLE (kostenlos, vb-audio.com/Cable) oder Voicemeeter oder nutze System-Loopback.",
    "App mode: the app's stream → private silent OpenDub sink — you hear only the dub.":
        "App-Modus: Der App-Stream geht an eine private stille OpenDub-Senke — du hörst nur den Dub.",
    "Engine": "Engine",
    "Source language:": "Quellsprache:",
    "Max chunk (s):": "Max. Abschnitt (s):",
    "VAD floor:": "VAD-Schwelle:",
    "Silence gap (s):": "Stille-Pause (s):",
    "Target language:": "Zielsprache:",
    "Auto = PC language · English: whisper translate · others: transcribe → Hy-MT3 → Qwen3-TTS":
        "Auto = PC-Sprache · Englisch: Whisper-Übersetzung · andere: Transkription → Hy-MT3 → Qwen3-TTS",
    "Collapse repeated text (Whisper loop guard)": "Wiederholten Text zusammenfassen (Whisper-Schleifenschutz)",
    "▶  Start dubbing": "▶  Dub starten",
    "■  Stop": "■  Stopp",
    "Vol": "Vol",
    "Bg": "Hintergr.",
    "idle": "inaktiv",
    "starting…": "startet…",
    "listening — dubbing live": "hört zu — Dub live",
    "closing…": "schließt…",
    "error": "Fehler",
    "error: TTS server not running": "Fehler: TTS-Server läuft nicht",
    "error: translator not running": "Fehler: Übersetzer läuft nicht",
    "GPU {v} GB VRAM": "GPU {v} GB VRAM",
    "no NVIDIA GPU detected": "keine NVIDIA-GPU gefunden",
    "RAM {r} GB": "RAM {r} GB",
    "needs an NVIDIA GPU for real-time (CPU-only works but is slow)":
        "benötigt eine NVIDIA-GPU für Echtzeit (nur CPU geht, ist aber langsam)",
    "fits ✓": "passt ✓",
    "tight — may fall back to CPU": "knapp — fällt evtl. auf CPU zurück",
    "{parts}   |   whisper {m}: {dl} download, needs ~{v} GB VRAM ({note}) → {fit}":
        "{parts}   |   whisper {m}: {dl} Download, braucht ~{v} GB VRAM ({note}) → {fit}",
}

UI_STRINGS["it"] = {
    "Realtime Local Translation & Dubbing": "Traduzione e doppiaggio locali in tempo reale",
    "UI:": "Interfaccia:",
    "○ TTS server …": "○ Server TTS …",
    "◌ TTS server loading…": "◌ Caricamento del server TTS…",
    "● TTS server ready": "● Server TTS pronto",
    "○ TTS server not running": "○ Server TTS non attivo",
    "Starting…": "Avvio…",
    "Start TTS server": "Avvia server TTS",
    "Stop TTS server": "Arresta server TTS",
    "auto-start server": "avvia il server automaticamente",
    "Dark mode": "Modalità scura",
    "Setup / Models…": "Configurazione / Modelli…",
    "Voice": "Voce",
    "Voice:": "Voce:",
    "▶ Preview voice": "▶ Ascolta voce",
    "Any voice speaks every target language — the timbre is cloned, the language follows Target language.":
        "Ogni voce parla tutte le lingue di destinazione — il timbro viene clonato, la lingua segue la lingua di destinazione.",
    "Match voice to speaker gender": "Abbina la voce al genere del parlante",
    "Different voice per speaker (diarization)": "Voce diversa per parlante (diarizzazione)",
    "Custom clip (3–30 s) — used when “Custom reference clip…” is selected:":
        "Clip personalizzata (3–30 s) — usata quando è selezionato «Clip di riferimento personalizzata…»:",
    "Browse…": "Sfoglia…",
    "transcript (optional)": "trascrizione (facoltativa)",
    "Audio": "Audio",
    "Capture mode:": "Modalità di cattura:",
    "System loopback": "Loopback di sistema",
    "App (Mute and Dub Over)": "App (muta e sovrapponi)",
    "Loopback device:": "Dispositivo loopback:",
    "App to capture:": "App da catturare:",
    "Play dub to:": "Riproduci il doppiaggio su:",
    "Refresh": "Aggiorna",
    "OK": "OK",
    "Cancel": "Annulla",
    "Cancel download": "Annulla download",
    "Keep waiting": "Continua ad attendere",
    "Open download page": "Apri la pagina di download",
    "Use System loopback instead": "Usa invece il loopback di sistema",
    "Keep System loopback": "Mantieni il loopback di sistema",
    "loading…": "caricamento…",
    "Keep background music/noise (voices removed — App mode)":
        "Mantieni musica/rumore di fondo (voci rimosse — modalità App)",
    "App mode: original audio → silent sink '{name}' while dubbing — you hear only the dub.":
        "Modalità App: l'audio originale va sull'uscita muta '{name}' durante il doppiaggio — senti solo il doppiaggio.",
    "App mode: no silent sink found — install VB-CABLE (free, vb-audio.com/Cable) or Voicemeeter, or use System loopback.":
        "Modalità App: nessuna uscita muta trovata — installa VB-CABLE (gratuito, vb-audio.com/Cable) o Voicemeeter, oppure usa il loopback di sistema.",
    "App mode: the app's stream → private silent OpenDub sink — you hear only the dub.":
        "Modalità App: il flusso dell'app va su un'uscita muta privata di OpenDub — senti solo il doppiaggio.",
    "Engine": "Motore",
    "Source language:": "Lingua di origine:",
    "Max chunk (s):": "Segmento max (s):",
    "VAD floor:": "Soglia VAD:",
    "Silence gap (s):": "Pausa di silenzio (s):",
    "Target language:": "Lingua di destinazione:",
    "Auto = PC language · English: whisper translate · others: transcribe → Hy-MT3 → Qwen3-TTS":
        "Auto = lingua del PC · Inglese: traduzione Whisper · altre: trascrizione → Hy-MT3 → Qwen3-TTS",
    "Collapse repeated text (Whisper loop guard)": "Unisci testo ripetuto (protezione dai loop di Whisper)",
    "▶  Start dubbing": "▶  Avvia doppiaggio",
    "■  Stop": "■  Arresta",
    "Vol": "Vol",
    "Bg": "Sottof.",
    "idle": "inattivo",
    "starting…": "avvio…",
    "listening — dubbing live": "in ascolto — doppiaggio in diretta",
    "closing…": "chiusura…",
    "error": "errore",
    "error: TTS server not running": "errore: il server TTS non è in esecuzione",
    "error: translator not running": "errore: il traduttore non è in esecuzione",
    "GPU {v} GB VRAM": "GPU {v} GB VRAM",
    "no NVIDIA GPU detected": "nessuna GPU NVIDIA rilevata",
    "RAM {r} GB": "RAM {r} GB",
    "needs an NVIDIA GPU for real-time (CPU-only works but is slow)":
        "serve una GPU NVIDIA per il tempo reale (solo CPU funziona ma è lenta)",
    "fits ✓": "adeguata ✓",
    "tight — may fall back to CPU": "stretta — può passare alla CPU",
    "{parts}   |   whisper {m}: {dl} download, needs ~{v} GB VRAM ({note}) → {fit}":
        "{parts}   |   whisper {m}: download {dl}, richiede ~{v} GB VRAM ({note}) → {fit}",
}

UI_STRINGS["pt"] = {
    "Realtime Local Translation & Dubbing": "Tradução e dublagem locais em tempo real",
    "UI:": "Interface:",
    "○ TTS server …": "○ Servidor TTS …",
    "◌ TTS server loading…": "◌ Carregando o servidor TTS…",
    "● TTS server ready": "● Servidor TTS pronto",
    "○ TTS server not running": "○ Servidor TTS parado",
    "Starting…": "Iniciando…",
    "Start TTS server": "Iniciar servidor TTS",
    "Stop TTS server": "Parar servidor TTS",
    "auto-start server": "iniciar servidor automaticamente",
    "Dark mode": "Modo escuro",
    "Setup / Models…": "Configuração / Modelos…",
    "Voice": "Voz",
    "Voice:": "Voz:",
    "▶ Preview voice": "▶ Ouvir voz",
    "Any voice speaks every target language — the timbre is cloned, the language follows Target language.":
        "Qualquer voz fala todos os idiomas de destino — o timbre é clonado e o idioma segue o idioma de destino.",
    "Match voice to speaker gender": "Ajustar a voz ao gênero do falante",
    "Different voice per speaker (diarization)": "Voz diferente por falante (diarização)",
    "Custom clip (3–30 s) — used when “Custom reference clip…” is selected:":
        "Clipe personalizado (3–30 s) — usado quando «Clipe de referência personalizado…» está selecionado:",
    "Browse…": "Procurar…",
    "transcript (optional)": "transcrição (opcional)",
    "Audio": "Áudio",
    "Capture mode:": "Modo de captura:",
    "System loopback": "Loopback do sistema",
    "App (Mute and Dub Over)": "App (silenciar e dublar por cima)",
    "Loopback device:": "Dispositivo loopback:",
    "App to capture:": "App para capturar:",
    "Play dub to:": "Reproduzir dublagem em:",
    "Refresh": "Atualizar",
    "OK": "OK",
    "Cancel": "Cancelar",
    "Cancel download": "Cancelar download",
    "Keep waiting": "Continuar esperando",
    "Open download page": "Abrir página de download",
    "Use System loopback instead": "Usar loopback do sistema",
    "Keep System loopback": "Manter loopback do sistema",
    "loading…": "carregando…",
    "Keep background music/noise (voices removed — App mode)":
        "Manter música/ruído de fundo (vozes removidas — modo App)",
    "App mode: original audio → silent sink '{name}' while dubbing — you hear only the dub.":
        "Modo App: o áudio original vai para a saída silenciosa '{name}' durante a dublagem — você ouve só a dublagem.",
    "App mode: no silent sink found — install VB-CABLE (free, vb-audio.com/Cable) or Voicemeeter, or use System loopback.":
        "Modo App: nenhuma saída silenciosa encontrada — instale o VB-CABLE (grátis, vb-audio.com/Cable) ou Voicemeeter, ou use o loopback do sistema.",
    "App mode: the app's stream → private silent OpenDub sink — you hear only the dub.":
        "Modo App: o fluxo do app vai para uma saída silenciosa privada do OpenDub — você ouve só a dublagem.",
    "Engine": "Motor",
    "Source language:": "Idioma de origem:",
    "Max chunk (s):": "Trecho máx. (s):",
    "VAD floor:": "Limite VAD:",
    "Silence gap (s):": "Pausa de silêncio (s):",
    "Target language:": "Idioma de destino:",
    "Auto = PC language · English: whisper translate · others: transcribe → Hy-MT3 → Qwen3-TTS":
        "Auto = idioma do PC · Inglês: tradução do Whisper · outros: transcrição → Hy-MT3 → Qwen3-TTS",
    "Collapse repeated text (Whisper loop guard)": "Unir texto repetido (proteção contra loops do Whisper)",
    "▶  Start dubbing": "▶  Iniciar dublagem",
    "■  Stop": "■  Parar",
    "Vol": "Vol",
    "Bg": "Fundo",
    "idle": "ocioso",
    "starting…": "iniciando…",
    "listening — dubbing live": "ouvindo — dublagem ao vivo",
    "closing…": "fechando…",
    "error": "erro",
    "error: TTS server not running": "erro: servidor TTS não está em execução",
    "error: translator not running": "erro: tradutor não está em execução",
    "GPU {v} GB VRAM": "GPU {v} GB VRAM",
    "no NVIDIA GPU detected": "nenhuma GPU NVIDIA detectada",
    "RAM {r} GB": "RAM {r} GB",
    "needs an NVIDIA GPU for real-time (CPU-only works but is slow)":
        "precisa de uma GPU NVIDIA para tempo real (só CPU funciona, mas é lento)",
    "fits ✓": "adequada ✓",
    "tight — may fall back to CPU": "apertada — pode cair para CPU",
    "{parts}   |   whisper {m}: {dl} download, needs ~{v} GB VRAM ({note}) → {fit}":
        "{parts}   |   whisper {m}: download {dl}, precisa de ~{v} GB VRAM ({note}) → {fit}",
}

UI_STRINGS["ru"] = {
    "Realtime Local Translation & Dubbing": "Локальный перевод и дубляж в реальном времени",
    "UI:": "Интерфейс:",
    "○ TTS server …": "○ Сервер TTS …",
    "◌ TTS server loading…": "◌ Загрузка сервера TTS…",
    "● TTS server ready": "● Сервер TTS готов",
    "○ TTS server not running": "○ Сервер TTS не запущен",
    "Starting…": "Запуск…",
    "Start TTS server": "Запустить сервер TTS",
    "Stop TTS server": "Остановить сервер TTS",
    "auto-start server": "автозапуск сервера",
    "Dark mode": "Тёмная тема",
    "Setup / Models…": "Настройка / Модели…",
    "Voice": "Голос",
    "Voice:": "Голос:",
    "▶ Preview voice": "▶ Прослушать голос",
    "Any voice speaks every target language — the timbre is cloned, the language follows Target language.":
        "Любой голос говорит на любом целевом языке — тембр клонируется, язык определяется целевым языком.",
    "Match voice to speaker gender": "Подбирать голос по полу говорящего",
    "Different voice per speaker (diarization)": "Разный голос для каждого говорящего (диаризация)",
    "Custom clip (3–30 s) — used when “Custom reference clip…” is selected:":
        "Свой фрагмент (3–30 с) — используется при выборе «Свой эталонный фрагмент…»:",
    "Browse…": "Обзор…",
    "transcript (optional)": "транскрипт (необязательно)",
    "Audio": "Аудио",
    "Capture mode:": "Режим захвата:",
    "System loopback": "Системный loopback",
    "App (Mute and Dub Over)": "Приложение (заглушить и наложить дубляж)",
    "Loopback device:": "Устройство loopback:",
    "App to capture:": "Захватываемое приложение:",
    "Play dub to:": "Воспроизводить дубляж на:",
    "Refresh": "Обновить",
    "OK": "ОК",
    "Cancel": "Отмена",
    "Cancel download": "Отменить загрузку",
    "Keep waiting": "Продолжить ожидание",
    "Open download page": "Открыть страницу загрузки",
    "Use System loopback instead": "Использовать системный loopback",
    "Keep System loopback": "Оставить системный loopback",
    "loading…": "загрузка…",
    "Keep background music/noise (voices removed — App mode)":
        "Сохранять фоновую музыку/шум (без голосов — режим приложения)",
    "App mode: original audio → silent sink '{name}' while dubbing — you hear only the dub.":
        "Режим приложения: исходный звук идёт в тихий выход '{name}' во время дубляжа — вы слышите только дубляж.",
    "App mode: no silent sink found — install VB-CABLE (free, vb-audio.com/Cable) or Voicemeeter, or use System loopback.":
        "Режим приложения: тихий выход не найден — установите VB-CABLE (бесплатно, vb-audio.com/Cable) или Voicemeeter либо используйте системный loopback.",
    "App mode: the app's stream → private silent OpenDub sink — you hear only the dub.":
        "Режим приложения: поток приложения идёт в приватный тихий выход OpenDub — вы слышите только дубляж.",
    "Engine": "Движок",
    "Source language:": "Язык источника:",
    "Max chunk (s):": "Макс. сегмент (с):",
    "VAD floor:": "Порог VAD:",
    "Silence gap (s):": "Пауза тишины (с):",
    "Target language:": "Целевой язык:",
    "Auto = PC language · English: whisper translate · others: transcribe → Hy-MT3 → Qwen3-TTS":
        "Авто = язык ПК · английский: перевод Whisper · другие: транскрипция → Hy-MT3 → Qwen3-TTS",
    "Collapse repeated text (Whisper loop guard)": "Сворачивать повторяющийся текст (защита от циклов Whisper)",
    "▶  Start dubbing": "▶  Начать дубляж",
    "■  Stop": "■  Стоп",
    "Vol": "Громк.",
    "Bg": "Фон",
    "idle": "ожидание",
    "starting…": "запуск…",
    "listening — dubbing live": "слушает — дубляж в эфире",
    "closing…": "закрытие…",
    "error": "ошибка",
    "error: TTS server not running": "ошибка: сервер TTS не запущен",
    "error: translator not running": "ошибка: переводчик не запущен",
    "GPU {v} GB VRAM": "GPU {v} ГБ VRAM",
    "no NVIDIA GPU detected": "GPU NVIDIA не обнаружен",
    "RAM {r} GB": "ОЗУ {r} ГБ",
    "needs an NVIDIA GPU for real-time (CPU-only works but is slow)":
        "для реального времени нужен GPU NVIDIA (только CPU работает, но медленно)",
    "fits ✓": "подходит ✓",
    "tight — may fall back to CPU": "впритык — возможен переход на CPU",
    "{parts}   |   whisper {m}: {dl} download, needs ~{v} GB VRAM ({note}) → {fit}":
        "{parts}   |   whisper {m}: загрузка {dl}, нужно ~{v} ГБ VRAM ({note}) → {fit}",
}

UI_STRINGS["ja"] = {
    "Realtime Local Translation & Dubbing": "リアルタイムのローカル翻訳・吹き替え",
    "UI:": "UI:",
    "○ TTS server …": "○ TTS サーバー …",
    "◌ TTS server loading…": "◌ TTS サーバーを読み込み中…",
    "● TTS server ready": "● TTS サーバー準備完了",
    "○ TTS server not running": "○ TTS サーバー停止中",
    "Starting…": "起動中…",
    "Start TTS server": "TTS サーバーを起動",
    "Stop TTS server": "TTS サーバーを停止",
    "auto-start server": "サーバーを自動起動",
    "Dark mode": "ダークモード",
    "Setup / Models…": "セットアップ / モデル…",
    "Voice": "音声",
    "Voice:": "音声:",
    "▶ Preview voice": "▶ 音声を試聴",
    "Any voice speaks every target language — the timbre is cloned, the language follows Target language.":
        "どの音声もすべてのターゲット言語を話せます — 声質がクローンされ、言語はターゲット言語に従います。",
    "Match voice to speaker gender": "話者の性別に音声を合わせる",
    "Different voice per speaker (diarization)": "話者ごとに異なる音声（ダイアライゼーション）",
    "Custom clip (3–30 s) — used when “Custom reference clip…” is selected:":
        "カスタムクリップ（3–30 秒）— 「カスタム参照クリップ…」選択時に使用:",
    "Browse…": "参照…",
    "transcript (optional)": "書き起こし（任意）",
    "Audio": "オーディオ",
    "Capture mode:": "キャプチャモード:",
    "System loopback": "システム ループバック",
    "App (Mute and Dub Over)": "アプリ（元音を消して吹き替え）",
    "Loopback device:": "ループバック デバイス:",
    "App to capture:": "キャプチャするアプリ:",
    "Play dub to:": "吹き替えの出力先:",
    "Refresh": "更新",
    "OK": "OK",
    "Cancel": "キャンセル",
    "Cancel download": "ダウンロードを中止",
    "Keep waiting": "待機を続ける",
    "Open download page": "ダウンロードページを開く",
    "Use System loopback instead": "システム ループバックを使う",
    "Keep System loopback": "システム ループバックを維持",
    "loading…": "読み込み中…",
    "Keep background music/noise (voices removed — App mode)":
        "BGM/環境音を残す（声を除去 — アプリモード）",
    "App mode: original audio → silent sink '{name}' while dubbing — you hear only the dub.":
        "アプリモード: 吹き替え中は元の音声をサイレント出力 '{name}' へ送ります — 吹き替えだけが聞こえます。",
    "App mode: no silent sink found — install VB-CABLE (free, vb-audio.com/Cable) or Voicemeeter, or use System loopback.":
        "アプリモード: サイレント出力が見つかりません — VB-CABLE（無料、vb-audio.com/Cable）または Voicemeeter をインストールするか、システム ループバックを使ってください。",
    "App mode: the app's stream → private silent OpenDub sink — you hear only the dub.":
        "アプリモード: アプリの音声を OpenDub 専用のサイレント出力へ送ります — 吹き替えだけが聞こえます。",
    "Engine": "エンジン",
    "Source language:": "元の言語:",
    "Max chunk (s):": "最大チャンク（秒）:",
    "VAD floor:": "VAD しきい値:",
    "Silence gap (s):": "無音の間隔（秒）:",
    "Target language:": "ターゲット言語:",
    "Auto = PC language · English: whisper translate · others: transcribe → Hy-MT3 → Qwen3-TTS":
        "自動 = PC の言語 · 英語: Whisper で翻訳 · その他: 文字起こし → Hy-MT3 → Qwen3-TTS",
    "Collapse repeated text (Whisper loop guard)": "繰り返しテキストをまとめる（Whisper ループ対策）",
    "▶  Start dubbing": "▶  吹き替え開始",
    "■  Stop": "■  停止",
    "Vol": "音量",
    "Bg": "BGM",
    "idle": "待機中",
    "starting…": "起動中…",
    "listening — dubbing live": "音声待機中 — 吹き替え実行中",
    "closing…": "終了中…",
    "error": "エラー",
    "error: TTS server not running": "エラー: TTS サーバーが起動していません",
    "error: translator not running": "エラー: 翻訳サーバーが起動していません",
    "GPU {v} GB VRAM": "GPU {v} GB VRAM",
    "no NVIDIA GPU detected": "NVIDIA GPU が検出されません",
    "RAM {r} GB": "RAM {r} GB",
    "needs an NVIDIA GPU for real-time (CPU-only works but is slow)":
        "リアルタイムには NVIDIA GPU が必要です（CPU のみでも動作しますが遅いです）",
    "fits ✓": "適合 ✓",
    "tight — may fall back to CPU": "ぎりぎり — CPU にフォールバックする可能性",
    "{parts}   |   whisper {m}: {dl} download, needs ~{v} GB VRAM ({note}) → {fit}":
        "{parts}   |   whisper {m}: ダウンロード {dl}、~{v} GB VRAM 必要（{note}）→ {fit}",
}

UI_STRINGS["ko"] = {
    "Realtime Local Translation & Dubbing": "실시간 로컬 번역 및 더빙",
    "UI:": "UI:",
    "○ TTS server …": "○ TTS 서버 …",
    "◌ TTS server loading…": "◌ TTS 서버 로딩 중…",
    "● TTS server ready": "● TTS 서버 준비됨",
    "○ TTS server not running": "○ TTS 서버 중지됨",
    "Starting…": "시작 중…",
    "Start TTS server": "TTS 서버 시작",
    "Stop TTS server": "TTS 서버 중지",
    "auto-start server": "서버 자동 시작",
    "Dark mode": "다크 모드",
    "Setup / Models…": "설정 / 모델…",
    "Voice": "음성",
    "Voice:": "음성:",
    "▶ Preview voice": "▶ 음성 미리 듣기",
    "Any voice speaks every target language — the timbre is cloned, the language follows Target language.":
        "모든 음성이 모든 대상 언어를 말합니다 — 음색은 복제되고 언어는 대상 언어를 따릅니다.",
    "Match voice to speaker gender": "화자 성별에 맞게 음성 선택",
    "Different voice per speaker (diarization)": "화자별 다른 음성(화자 분리)",
    "Custom clip (3–30 s) — used when “Custom reference clip…” is selected:":
        "사용자 지정 클립(3–30초) — ‘사용자 지정 참조 클립…’ 선택 시 사용:",
    "Browse…": "찾아보기…",
    "transcript (optional)": "전사(선택)",
    "Audio": "오디오",
    "Capture mode:": "캡처 모드:",
    "System loopback": "시스템 루프백",
    "App (Mute and Dub Over)": "앱(원본 음소거 후 더빙)",
    "Loopback device:": "루프백 장치:",
    "App to capture:": "캡처할 앱:",
    "Play dub to:": "더빙 재생 장치:",
    "Refresh": "새로 고침",
    "OK": "확인",
    "Cancel": "취소",
    "Cancel download": "다운로드 취소",
    "Keep waiting": "계속 기다리기",
    "Open download page": "다운로드 페이지 열기",
    "Use System loopback instead": "대신 시스템 루프백 사용",
    "Keep System loopback": "시스템 루프백 유지",
    "loading…": "로딩 중…",
    "Keep background music/noise (voices removed — App mode)":
        "배경 음악/소음 유지(음성 제거 — 앱 모드)",
    "App mode: original audio → silent sink '{name}' while dubbing — you hear only the dub.":
        "앱 모드: 더빙 중 원본 오디오를 무음 출력 '{name}'으로 보냅니다 — 더빙만 들립니다.",
    "App mode: no silent sink found — install VB-CABLE (free, vb-audio.com/Cable) or Voicemeeter, or use System loopback.":
        "앱 모드: 무음 출력을 찾을 수 없습니다 — VB-CABLE(무료, vb-audio.com/Cable) 또는 Voicemeeter를 설치하거나 시스템 루프백을 사용하세요.",
    "App mode: the app's stream → private silent OpenDub sink — you hear only the dub.":
        "앱 모드: 앱 오디오를 OpenDub 전용 무음 출력으로 보냅니다 — 더빙만 들립니다.",
    "Engine": "엔진",
    "Source language:": "원본 언어:",
    "Max chunk (s):": "최대 청크(초):",
    "VAD floor:": "VAD 하한:",
    "Silence gap (s):": "무음 간격(초):",
    "Target language:": "대상 언어:",
    "Auto = PC language · English: whisper translate · others: transcribe → Hy-MT3 → Qwen3-TTS":
        "자동 = PC 언어 · 영어: Whisper 번역 · 기타: 전사 → Hy-MT3 → Qwen3-TTS",
    "Collapse repeated text (Whisper loop guard)": "반복 텍스트 합치기(Whisper 루프 방지)",
    "▶  Start dubbing": "▶  더빙 시작",
    "■  Stop": "■  중지",
    "Vol": "음량",
    "Bg": "배경",
    "idle": "대기",
    "starting…": "시작 중…",
    "listening — dubbing live": "듣는 중 — 실시간 더빙",
    "closing…": "종료 중…",
    "error": "오류",
    "error: TTS server not running": "오류: TTS 서버가 실행 중이 아닙니다",
    "error: translator not running": "오류: 번역 서버가 실행 중이 아닙니다",
    "GPU {v} GB VRAM": "GPU {v} GB VRAM",
    "no NVIDIA GPU detected": "NVIDIA GPU가 감지되지 않음",
    "RAM {r} GB": "RAM {r} GB",
    "needs an NVIDIA GPU for real-time (CPU-only works but is slow)":
        "실시간에는 NVIDIA GPU가 필요합니다(CPU만으로도 되지만 느립니다)",
    "fits ✓": "적합 ✓",
    "tight — may fall back to CPU": "빠듯함 — CPU로 대체될 수 있음",
    "{parts}   |   whisper {m}: {dl} download, needs ~{v} GB VRAM ({note}) → {fit}":
        "{parts}   |   whisper {m}: 다운로드 {dl}, ~{v} GB VRAM 필요 ({note}) → {fit}",
}

UI_STRINGS["zh"] = {
    "Realtime Local Translation & Dubbing": "实时本地翻译与配音",
    "UI:": "界面：",
    "○ TTS server …": "○ TTS 服务器 …",
    "◌ TTS server loading…": "◌ 正在加载 TTS 服务器…",
    "● TTS server ready": "● TTS 服务器就绪",
    "○ TTS server not running": "○ TTS 服务器未运行",
    "Starting…": "正在启动…",
    "Start TTS server": "启动 TTS 服务器",
    "Stop TTS server": "停止 TTS 服务器",
    "auto-start server": "自动启动服务器",
    "Dark mode": "深色模式",
    "Setup / Models…": "设置 / 模型…",
    "Voice": "语音",
    "Voice:": "语音：",
    "▶ Preview voice": "▶ 试听语音",
    "Any voice speaks every target language — the timbre is cloned, the language follows Target language.":
        "任何语音都能说所有目标语言——音色会被克隆，语言由目标语言决定。",
    "Match voice to speaker gender": "按说话者性别匹配语音",
    "Different voice per speaker (diarization)": "每位说话者使用不同语音（说话人分离）",
    "Custom clip (3–30 s) — used when “Custom reference clip…” is selected:":
        "自定义片段（3–30 秒）——选择“自定义参考片段…”时使用：",
    "Browse…": "浏览…",
    "transcript (optional)": "文字稿（可选）",
    "Audio": "音频",
    "Capture mode:": "采集模式：",
    "System loopback": "系统回环",
    "App (Mute and Dub Over)": "应用（静音原声并叠加配音）",
    "Loopback device:": "回环设备：",
    "App to capture:": "要采集的应用：",
    "Play dub to:": "播放配音到：",
    "Refresh": "刷新",
    "OK": "确定",
    "Cancel": "取消",
    "Cancel download": "取消下载",
    "Keep waiting": "继续等待",
    "Open download page": "打开下载页面",
    "Use System loopback instead": "改用系统回环",
    "Keep System loopback": "保留系统回环",
    "loading…": "加载中…",
    "Keep background music/noise (voices removed — App mode)":
        "保留背景音乐/噪声（去除人声——应用模式）",
    "App mode: original audio → silent sink '{name}' while dubbing — you hear only the dub.":
        "应用模式：配音时原声被送往静音输出“{name}”——你只会听到配音。",
    "App mode: no silent sink found — install VB-CABLE (free, vb-audio.com/Cable) or Voicemeeter, or use System loopback.":
        "应用模式：未找到静音输出——请安装 VB-CABLE（免费，vb-audio.com/Cable）或 Voicemeeter，或使用系统回环。",
    "App mode: the app's stream → private silent OpenDub sink — you hear only the dub.":
        "应用模式：应用音频被送往 OpenDub 专用静音输出——你只会听到配音。",
    "Engine": "引擎",
    "Source language:": "源语言：",
    "Max chunk (s):": "最大分段（秒）：",
    "VAD floor:": "VAD 下限：",
    "Silence gap (s):": "静音间隔（秒）：",
    "Target language:": "目标语言：",
    "Auto = PC language · English: whisper translate · others: transcribe → Hy-MT3 → Qwen3-TTS":
        "自动 = 电脑语言 · 英语：Whisper 翻译 · 其他：转写 → Hy-MT3 → Qwen3-TTS",
    "Collapse repeated text (Whisper loop guard)": "合并重复文本（Whisper 循环保护）",
    "▶  Start dubbing": "▶  开始配音",
    "■  Stop": "■  停止",
    "Vol": "音量",
    "Bg": "背景",
    "idle": "空闲",
    "starting…": "正在启动…",
    "listening — dubbing live": "正在监听——实时配音中",
    "closing…": "正在关闭…",
    "error": "错误",
    "error: TTS server not running": "错误：TTS 服务器未运行",
    "error: translator not running": "错误：翻译服务器未运行",
    "GPU {v} GB VRAM": "GPU {v} GB 显存",
    "no NVIDIA GPU detected": "未检测到 NVIDIA GPU",
    "RAM {r} GB": "内存 {r} GB",
    "needs an NVIDIA GPU for real-time (CPU-only works but is slow)":
        "实时运行需要 NVIDIA GPU（仅 CPU 也能用，但很慢）",
    "fits ✓": "适合 ✓",
    "tight — may fall back to CPU": "紧张——可能回退到 CPU",
    "{parts}   |   whisper {m}: {dl} download, needs ~{v} GB VRAM ({note}) → {fit}":
        "{parts}   |   whisper {m}：下载 {dl}，需要约 {v} GB 显存（{note}）→ {fit}",
}

UI_STRINGS["ar"] = {
    "Realtime Local Translation & Dubbing": "ترجمة ودبلجة محلية فورية",
    "UI:": "الواجهة:",
    "○ TTS server …": "○ خادم TTS …",
    "◌ TTS server loading…": "◌ جارٍ تحميل خادم TTS…",
    "● TTS server ready": "● خادم TTS جاهز",
    "○ TTS server not running": "○ خادم TTS غير مشغّل",
    "Starting…": "جارٍ البدء…",
    "Start TTS server": "تشغيل خادم TTS",
    "Stop TTS server": "إيقاف خادم TTS",
    "auto-start server": "تشغيل الخادم تلقائيًا",
    "Dark mode": "الوضع الداكن",
    "Setup / Models…": "الإعداد / النماذج…",
    "Voice": "الأصوات",
    "Voice:": "الصوت:",
    "▶ Preview voice": "▶ معاينة الصوت",
    "Any voice speaks every target language — the timbre is cloned, the language follows Target language.":
        "أي صوت يتحدّث كل اللغات الهدف — يُستنسخ جرس الصوت واللغة تتبع اللغة الهدف.",
    "Match voice to speaker gender": "مطابقة الصوت مع جنس المتحدّث",
    "Different voice per speaker (diarization)": "صوت مختلف لكل متحدّث (تمييز المتحدثين)",
    "Custom clip (3–30 s) — used when “Custom reference clip…” is selected:":
        "مقطع مخصّص (3–30 ث) — يُستخدم عند اختيار «مقطع مرجعي مخصّص…»:",
    "Browse…": "استعراض…",
    "transcript (optional)": "النص المكتوب (اختياري)",
    "Audio": "الصوت",
    "Capture mode:": "وضع الالتقاط:",
    "System loopback": "التقاط صوت النظام (Loopback)",
    "App (Mute and Dub Over)": "تطبيق (كتم الأصل والدبلجة فوقه)",
    "Loopback device:": "جهاز Loopback:",
    "App to capture:": "التطبيق المطلوب التقاطه:",
    "Play dub to:": "تشغيل الدبلجة على:",
    "Refresh": "تحديث",
    "OK": "موافق",
    "Cancel": "إلغاء",
    "Cancel download": "إلغاء التنزيل",
    "Keep waiting": "متابعة الانتظار",
    "Open download page": "فتح صفحة التنزيل",
    "Use System loopback instead": "استخدام التقاط صوت النظام بدلًا من ذلك",
    "Keep System loopback": "الإبقاء على التقاط صوت النظام",
    "loading…": "جارٍ التحميل…",
    "Keep background music/noise (voices removed — App mode)":
        "إبقاء موسيقى/ضجيج الخلفية (بدون الأصوات — وضع التطبيق)",
    "App mode: original audio → silent sink '{name}' while dubbing — you hear only the dub.":
        "وضع التطبيق: صوت الأصل ← منفذ صامت '{name}' أثناء الدبلجة — تسمع الدبلجة فقط.",
    "App mode: no silent sink found — install VB-CABLE (free, vb-audio.com/Cable) or Voicemeeter, or use System loopback.":
        "وضع التطبيق: لا يوجد منفذ صامت — ثبّت VB-CABLE (مجاني، vb-audio.com/Cable) أو Voicemeeter، أو استخدم التقاط صوت النظام (Loopback).",
    "App mode: the app's stream → private silent OpenDub sink — you hear only the dub.":
        "وضع التطبيق: صوت التطبيق ← منفذ OpenDub الصامت — تسمع الدبلجة فقط.",
    "Engine": "المحرّك",
    "Source language:": "لغة المصدر:",
    "Max chunk (s):": "أقصى طول للمقطع (ث):",
    "VAD floor:": "حدّ VAD:",
    "Silence gap (s):": "فجوة الصمت (ث):",
    "Target language:": "اللغة الهدف:",
    "Auto = PC language · English: whisper translate · others: transcribe → Hy-MT3 → Qwen3-TTS":
        "تلقائي = لغة الحاسوب · الإنجليزية: ترجمة Whisper · غيرها: نسخ → Hy-MT3 → Qwen3-TTS",
    "Collapse repeated text (Whisper loop guard)": "دمج النص المكرّر (حارس تكرار Whisper)",
    "▶  Start dubbing": "▶  بدء الدبلجة",
    "■  Stop": "■  إيقاف",
    "Vol": "الصوت",
    "Bg": "الخلفية",
    "idle": "خامل",
    "starting…": "جارٍ البدء…",
    "listening — dubbing live": "يستمع — الدبلجة مباشرة",
    "closing…": "جارٍ الإغلاق…",
    "error": "خطأ",
    "error: TTS server not running": "خطأ: خادم TTS غير مشغّل",
    "error: translator not running": "خطأ: المترجم غير مشغّل",
    "GPU {v} GB VRAM": "كرت رسوميات {v} غ.ب VRAM",
    "no NVIDIA GPU detected": "لم يُعثر على كرت NVIDIA",
    "RAM {r} GB": "ذاكرة {r} غ.ب",
    "needs an NVIDIA GPU for real-time (CPU-only works but is slow)":
        "يتطلب كرت NVIDIA للزمن الحقيقي (CPU يعمل لكنه بطيء)",
    "fits ✓": "مناسب ✓",
    "tight — may fall back to CPU": "ضيّق — قد يتراجع إلى CPU",
    "{parts}   |   whisper {m}: {dl} download, needs ~{v} GB VRAM ({note}) → {fit}":
        "{parts}   |   whisper {m}: تنزيل {dl}، يحتاج ~{v} GB VRAM ({note}) → {fit}",
}
