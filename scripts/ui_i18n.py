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
    "Stop TTS Server": "Detener servidor TTS",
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
    "Keep background music/noise (Demucs removes voices — App mode)":
        "Mantener música/ruido de fondo (Demucs quita las voces — modo App)",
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
    "Stop TTS Server": "Arrêter le serveur TTS",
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
    "Keep background music/noise (Demucs removes voices — App mode)":
        "Conserver musique/bruit de fond (Demucs retire les voix — mode App)",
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
    "Stop TTS Server": "TTS-Server stoppen",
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
    "Keep background music/noise (Demucs removes voices — App mode)":
        "Hintergrundmusik/-rauschen behalten (Demucs entfernt Stimmen — App-Modus)",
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
    "Stop TTS Server": "Arresta server TTS",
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
    "Keep background music/noise (Demucs removes voices — App mode)":
        "Mantieni musica/rumore di fondo (Demucs rimuove le voci — modalità App)",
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
    "Stop TTS Server": "Parar servidor TTS",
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
    "Keep background music/noise (Demucs removes voices — App mode)":
        "Manter música/ruído de fundo (Demucs remove as vozes — modo App)",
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
    "Stop TTS Server": "Остановить сервер TTS",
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
    "Keep background music/noise (Demucs removes voices — App mode)":
        "Сохранять фоновую музыку/шум (Demucs убирает голоса — режим приложения)",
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
    "Stop TTS Server": "TTS サーバーを停止",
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
    "Keep background music/noise (Demucs removes voices — App mode)":
        "BGM/環境音を残す（Demucs が声を除去 — アプリモード）",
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
    "Stop TTS Server": "TTS 서버 중지",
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
    "Keep background music/noise (Demucs removes voices — App mode)":
        "배경 음악/소음 유지(Demucs가 음성 제거 — 앱 모드)",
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
    "Stop TTS Server": "停止 TTS 服务器",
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
    "Keep background music/noise (Demucs removes voices — App mode)":
        "保留背景音乐/噪声（Demucs 去除人声——应用模式）",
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
    "Stop TTS Server": "إيقاف خادم TTS",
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
    "Keep background music/noise (Demucs removes voices — App mode)":
        "إبقاء موسيقى/ضجيج الخلفية (Demucs يزيل الأصوات — وضع التطبيق)",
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

# ---------- click-only (i) info-card strings (merged into UI_STRINGS) ----------
_INFO_EN = [
    "Whisper model",
    "Lock",
    "Custom reference clip",
    "Speech recognition model. large-v3 = best quality (~3 GB VRAM); medium = balanced and ~1.5× faster on GPU (~0.2 s saved per 9 s chunk); small = fastest / CPU-friendly. Applied on next dub.",
    "Language spoken in the audio. Auto lets Whisper detect any of its 100 languages (the dropdown lists 35 common shortcuts); pick one explicitly to skip detection. Applied on next dub.",
    "On: Auto detects the source language once and keeps it for the whole session (fast, stable). Off: follows the audio and re-detects on every chunk — handles streams that switch languages, costs ~0.1 s extra per chunk on GPU (much more on CPU). Applies only when Source language is Auto.",
    "Longest audio sent to Whisper at once. Larger = more context but more latency; smaller = faster replies, choppier phrases. Default 9 s.",
    "Voice-activity threshold. Lower catches quieter speech; higher ignores more music and background noise. The threshold also rises automatically with louder audio.",
    "Quiet time that ends a chunk and sends it to transcription. Smaller = lower latency, more fragments; larger = fuller phrases.",
    "Language you hear in the dub. Auto = your PC's language (English if not voiced). English defaults to whisper transcribe → Hy-MT3 → Qwen3-TTS like other targets; uncheck 'Hy-MT3 for English' to use Whisper's faster direct translate instead. Non-English targets always use whisper transcribe → Hy-MT3 → Qwen3-TTS. Switches live.",
    "Collapses Whisper repetition loops (e.g. 'X. X. X.' → 'X.') before translation and TTS. Keep on to avoid repeated dubbing on music or noise.",
    "System loopback captures all PC audio and you still hear the original. App (Mute and Dub Over) captures only the chosen app and silences the original — you hear only the dub.",
    "Audio input device OpenDub listens to (a system loopback or monitor source). Refresh rescans devices.",
    "The running app whose audio is captured (and muted in App mode), e.g. your browser or player.",
    "Output device for the dubbed speech. Pick a separate device or headphones if you don't want the original to leak.",
    "App mode only: Demucs (HT-Demucs) removes voices and plays the music/noise bed under the dub. First bed appears after ~9–15 s. Important: Demucs removes ALL vocals — including sung vocals/lyrics in songs — so it will strip vocals from music and leave only instrumental music/noise under the dub. CPU (default) uses no VRAM, but needs ~5 GB of system RAM (working set ~4.9 GiB; private memory up to ~9.3 GiB) — low-RAM PCs (e.g. 8 GB) may not be able to run it. GPU (optional) uses ~8.4 GB free VRAM instead and needs onnxruntime-gpu — tick 'Use GPU' in Setup / Models.",
    "Timbre for the dub. Presets and cloned reference clips work with every target language — the spoken language follows Target language.",
    "Per chunk, picks a male/female voice from the selected voice bank that matches the detected speaker; keeps your chosen voice if its gender fits.",
    "Tracks speakers across the session with polyvoice and assigns each a different bank voice, gender-matched on first detection.",
    "Reference audio (3–30 s) plus an optional transcript for zero-shot voice cloning. Used when 'Custom reference clip…' is selected; a matching transcript improves results.",
    "Dub playback volume (0–100%). Applies live while dubbing.",
    "Background music/noise bed volume (0–100%) when Keep background is on. Applies live.",
    "Interface language. Rebuilds the window live; does not change the dubbing language.",
    "Starts the local Qwen3-TTS server automatically at launch and keeps it available for dubbing.",
    "Switches between the dark and light interface theme.",
]

_INFO_T = {
    "es": [
        "Modelo Whisper",
        "Bloquear",
        "Clip de referencia personalizado",
        "Modelo de reconocimiento de voz. large-v3 = mejor calidad (~3 GB VRAM); medium = equilibrado y ~1.5× más rápido en GPU (~0.2 s menos por fragmento de 9 s); small = más rápido / ideal para CPU. Se aplica en el siguiente doblaje.",
        "Idioma hablado en el audio. Auto permite que Whisper detecte cualquiera de sus 100 idiomas (el menú ofrece 35 accesos comunes); elige uno explícito para omitir la detección. Se aplica en el siguiente doblaje.",
        "Activado: Auto detecta el idioma de origen una vez y lo mantiene toda la sesión (rápido y estable). Desactivado: sigue el audio y vuelve a detectar en cada fragmento — útil para emisiones que cambian de idioma; cuesta ~0,1 s extra por fragmento en GPU (mucho más en CPU). Solo aplica cuando el idioma de origen es Auto.",
        "Audio más largo enviado a Whisper de una vez. Mayor = más contexto pero más latencia; menor = respuestas más rápidas, frases más cortadas. Por defecto 9 s.",
        "Umbral de actividad de voz. Más bajo detecta voz más suave; más alto ignora más música y ruido de fondo. El umbral también sube automáticamente con audio más fuerte.",
        "Tiempo de silencio que cierra un fragmento y lo envía a transcripción. Menor = menos latencia, más fragmentos; mayor = frases más completas.",
        "Idioma que oirás en el doblaje. Auto = idioma de tu PC (inglés si no tiene voz). Inglés usa la traducción directa de Whisper; otros destinos usan whisper transcribe → Hy-MT3 → Qwen3-TTS. Cambia en vivo.",
        "Colapsa bucles de repetición de Whisper (p. ej. 'X. X. X.' → 'X.') antes de la traducción y el TTS. Déjalo activado para evitar doblaje repetido con música o ruido.",
        "System loopback captura todo el audio del PC y sigues oyendo el original. App (Mute and Dub Over) captura solo la app elegida y silencia el original — solo oyes el doblaje.",
        "Dispositivo de entrada de audio que escucha OpenDub (loopback del sistema o fuente de monitor). Refresh vuelve a buscar dispositivos.",
        "La app en ejecución cuyo audio se captura (y silencia en modo App), p. ej. tu navegador o reproductor.",
        "Dispositivo de salida para la voz doblada. Elige otro dispositivo o auriculares si no quieres que se escape el original.",
        "Solo modo App: Demucs (HT-Demucs) quita las voces y reproduce la música/ruido de fondo bajo el doblaje. El primer fondo aparece tras ~9–15 s. CPU (por defecto) no usa VRAM, pero necesita ~5 GB de RAM del sistema (conjunto de trabajo ~4,9 GiB; memoria privada hasta ~9,3 GiB); equipos con poca RAM (p. ej., 8 GB) podrían no poder ejecutarlo. GPU (opcional) usa ~8,4 GB de VRAM libre y onnxruntime-gpu — marca «Use GPU» en Setup / Models.",
        "Timbre para el doblaje. Los ajustes y clips clonados funcionan con todos los idiomas de destino — el idioma hablado sigue al idioma de destino.",
        "Por fragmento, elige una voz masculina/femenina del banco seleccionado que coincida con el hablante detectado; conserva tu voz elegida si su género encaja.",
        "Sigue a los hablantes durante la sesión con polyvoice y asigna a cada uno una voz distinta del banco, ajustada por género en la primera detección.",
        "Audio de referencia (3–30 s) más una transcripción opcional para clonar voz sin entrenamiento. Se usa con 'Clip de referencia personalizado…'; una transcripción correcta mejora el resultado.",
        "Volumen del doblaje (0–100 %). Se aplica en vivo.",
        "Volumen de la música/ruido de fondo (0–100 %) con Keep background activado. Se aplica en vivo.",
        "Idioma de la interfaz. Reconstruye la ventana en vivo; no cambia el idioma del doblaje.",
        "Inicia el servidor local Qwen3-TTS automáticamente al abrir y lo mantiene disponible para el doblaje.",
        "Cambia entre el tema oscuro y claro de la interfaz.",
    ],
    "fr": [
        "Modèle Whisper",
        "Verrouiller",
        "Clip de référence personnalisé",
        "Modèle de reconnaissance vocale. large-v3 = meilleure qualité (~3 Go VRAM) ; medium = équilibré et ~1,5× plus rapide sur GPU (~0,2 s gagnées par segment de 9 s) ; small = plus rapide / adapté au CPU. Appliqué au prochain doublage.",
        "Langue parlée dans l'audio. Auto laisse Whisper détecter l'une de ses 100 langues (le menu propose 35 raccourcis courants) ; choisissez une langue explicite pour ignorer la détection. Appliqué au prochain doublage.",
        "Activé : Auto détecte la langue source une fois et la garde toute la session (rapide, stable). Désactivé : suit l'audio et redétecte à chaque segment — gère les flux qui changent de langue, coûte ~0,1 s de plus par segment sur GPU (beaucoup plus sur CPU). S'applique seulement si la langue source est Auto.",
        "Audio le plus long envoyé à Whisper d'un coup. Plus grand = plus de contexte mais plus de latence ; plus petit = réponses plus rapides, phrases plus hachées. Par défaut 9 s.",
        "Seuil d'activité vocale. Plus bas capte les voix faibles ; plus haut ignore davantage la musique et le bruit de fond. Le seuil monte aussi automatiquement avec un son plus fort.",
        "Temps de silence qui termine un segment et l'envoie à la transcription. Plus petit = moins de latence, plus de fragments ; plus grand = phrases plus complètes.",
        "Langue entendue dans le doublage. Auto = langue du PC (anglais si non doublée). L'anglais utilise la traduction directe de Whisper ; les autres cibles passent par whisper transcribe → Hy-MT3 → Qwen3-TTS. Change en direct.",
        "Réduit les boucles de répétition de Whisper (ex. 'X. X. X.' → 'X.') avant la traduction et le TTS. Laissez activé pour éviter un doublage répété sur la musique ou le bruit.",
        "System loopback capture tout l'audio du PC et vous entendez encore l'original. App (Mute and Dub Over) capture uniquement l'application choisie et coupe l'original — vous n'entendez que le doublage.",
        "Périphérique d'entrée audio écouté par OpenDub (loopback système ou source de monitoring). Refresh relance la recherche.",
        "L'application en cours dont l'audio est capturé (et coupé en mode App), p. ex. votre navigateur ou lecteur.",
        "Périphérique de sortie pour la voix doublée. Choisissez un autre périphérique ou un casque si vous ne voulez pas que l'original fuite.",
        "Mode App uniquement : Demucs (HT-Demucs) retire les voix et joue le lit musique/bruit sous le doublage. Premier lit après ~9–15 s. CPU (par défaut) n'utilise pas de VRAM, mais demande ~5 Go de RAM système (ensemble de travail ~4,9 Gio ; mémoire privée jusqu'à ~9,3 Gio) — les PC à faible RAM (p. ex. 8 Go) risquent de ne pas pouvoir l'exécuter. GPU (optionnel) utilise ~8,4 Go de VRAM libre et onnxruntime-gpu — cochez « Use GPU » dans Setup / Models.",
        "Timbre du doublage. Les préréglages et clips clonés fonctionnent avec toutes les langues cibles — la langue parlée suit la langue cible.",
        "Par segment, choisit une voix masculine/féminine de la banque sélectionnée correspondant au locuteur détecté ; garde votre voix choisie si son genre convient.",
        "Suit les locuteurs pendant la session avec polyvoice et attribue à chacun une voix différente de la banque, accordée au genre dès la première détection.",
        "Audio de référence (3–30 s) et transcription facultative pour le clonage de voix sans entraînement. Utilisé avec 'Clip de référence personnalisé…' ; une transcription fidèle améliore le résultat.",
        "Volume du doublage (0–100 %). Appliqué en direct.",
        "Volume du lit musique/bruit de fond (0–100 %) quand Keep background est activé. Appliqué en direct.",
        "Langue de l'interface. Reconstruit la fenêtre en direct ; ne change pas la langue du doublage.",
        "Démarre automatiquement le serveur local Qwen3-TTS au lancement et le garde disponible pour le doublage.",
        "Bascule entre le thème sombre et clair de l'interface.",
    ],
    "de": [
        "Whisper-Modell",
        "Sperren",
        "Eigener Referenzclip",
        "Spracherkennungsmodell. large-v3 = beste Qualität (~3 GB VRAM); medium = ausgewogen und ~1,5× schneller auf der GPU (~0,2 s gespart pro 9-s-Block); small = am schnellsten / CPU-freundlich. Gilt ab dem nächsten Dub.",
        "Im Audio gesprochene Sprache. Auto lässt Whisper jede seiner 100 Sprachen erkennen (das Menü bietet 35 gängige Schnellauswahlen); wähle eine Sprache explizit, um die Erkennung zu überspringen. Gilt ab dem nächsten Dub.",
        "An: Auto erkennt die Quellsprache einmal und behält sie für die ganze Sitzung (schnell, stabil). Aus: folgt dem Audio und erkennt für jeden Block neu — für Streams mit Sprachwechsel, kostet ~0,1 s mehr pro Block auf GPU (auf CPU viel mehr). Gilt nur bei Quellsprache Auto.",
        "Längstes Audio, das auf einmal an Whisper geht. Größer = mehr Kontext, aber mehr Latenz; kleiner = schnellere Antworten, kürzere Sätze. Standard 9 s.",
        "Sprachaktivitätsschwelle. Niedriger erfasst leisere Sprache; höher ignoriert mehr Musik und Hintergrundgeräusche. Die Schwelle steigt außerdem automatisch bei lauterem Ton.",
        "Stillezeit, die einen Block beendet und an die Transkription schickt. Kleiner = weniger Latenz, mehr Fragmente; größer = vollständigere Sätze.",
        "Sprache, die im Dub zu hören ist. Auto = Sprache deines PCs (Englisch, falls nicht vertont). Englisch nutzt die direkte Whisper-Übersetzung; andere Ziele nutzen whisper transcribe → Hy-MT3 → Qwen3-TTS. Wechselt live.",
        "Fasst Whisper-Wiederholungsschleifen (z. B. 'X. X. X.' → 'X.') vor Übersetzung und TTS zusammen. An lassen, um wiederholtes Dubbing bei Musik oder Rauschen zu vermeiden.",
        "System-Loopback nimmt den gesamten PC-Ton auf, das Original bleibt hörbar. App (Mute and Dub Over) nimmt nur die gewählte App auf und schaltet das Original stumm — du hörst nur den Dub.",
        "Audioeingabegerät, das OpenDub abhört (System-Loopback oder Monitor-Quelle). Refresh sucht Geräte neu.",
        "Die laufende App, deren Ton aufgenommen (und im App-Modus stummgeschaltet) wird, z. B. Browser oder Player.",
        "Ausgabegerät für die gedubbte Stimme. Wähle ein anderes Gerät oder Kopfhörer, wenn das Original nicht durchklingen soll.",
        "Nur App-Modus: Demucs (HT-Demucs) entfernt Stimmen und spielt Musik/Rauschen unter dem Dub ab. Erste Bettschicht nach ~9–15 s. CPU (Standard) braucht keinen VRAM, aber ~5 GB System-RAM (Arbeitssatz ~4,9 GiB; privater Speicher bis ~9,3 GiB) — PCs mit wenig RAM (z. B. 8 GB) können es evtl. nicht ausführen. GPU (optional) nutzt stattdessen ~8,4 GB freien VRAM und onnxruntime-gpu — in Setup / Models „Use GPU“ anhaken.",
        "Klangfarbe für den Dub. Presets und geklonte Referenzclips funktionieren mit jeder Zielsprache — die gesprochene Sprache folgt der Zielsprache.",
        "Wählt pro Block eine männliche/weibliche Stimme aus der gewählten Bank passend zum erkannten Sprecher; behält die eigene Stimme, wenn deren Geschlecht passt.",
        "Verfolgt Sprecher über die Sitzung mit polyvoice und weist jedem eine eigene Bankstimme zu, beim ersten Erkennen geschlechtsangepasst.",
        "Referenzaudio (3–30 s) plus optionales Transkript für Zero-Shot-Stimmklonung. Wird bei 'Eigener Referenzclip…' verwendet; ein passendes Transkript verbessert das Ergebnis.",
        "Dub-Lautstärke (0–100 %). Gilt live.",
        "Lautstärke von Musik/Hintergrundrauschen (0–100 %), wenn Keep background an ist. Gilt live.",
        "Sprache der Oberfläche. Baut das Fenster live neu auf; ändert nicht die Dubbing-Sprache.",
        "Startet den lokalen Qwen3-TTS-Server beim Öffnen automatisch und hält ihn für das Dubbing bereit.",
        "Wechselt zwischen dunklem und hellem Oberflächendesign.",
    ],
    "it": [
        "Modello Whisper",
        "Blocca",
        "Clip di riferimento personalizzato",
        "Modello di riconoscimento vocale. large-v3 = qualità migliore (~3 GB VRAM); medium = equilibrato e ~1,5× più veloce su GPU (~0,2 s risparmiati per blocco di 9 s); small = più veloce / adatto a CPU. Applicato al prossimo doppiaggio.",
        "Lingua parlata nell'audio. Auto lascia che Whisper rilevi una qualsiasi delle sue 100 lingue (il menu offre 35 scorciatoie comuni); scegli una lingua esplicita per saltare il rilevamento. Applicato al prossimo doppiaggio.",
        "Attivo: Auto rileva la lingua sorgente una volta e la mantiene per tutta la sessione (veloce, stabile). Spento: segue l'audio e rileva di nuovo ogni blocco — gestisce stream che cambiano lingua, costa ~0,1 s in più per blocco su GPU (molto di più su CPU). Vale solo con lingua sorgente Auto.",
        "Audio più lungo inviato a Whisper in una volta. Più grande = più contesto ma più latenza; più piccolo = risposte più rapide, frasi più spezzate. Predefinito 9 s.",
        "Soglia di attività vocale. Più bassa cattura voci più flebili; più alta ignora più musica e rumore di fondo. La soglia si alza anche automaticamente con audio più forte.",
        "Tempo di silenzio che chiude un blocco e lo invia alla trascrizione. Minore = meno latenza, più frammenti; maggiore = frasi più complete.",
        "Lingua che senti nel doppiaggio. Auto = lingua del PC (inglese se non doppiata). L'inglese usa la traduzione diretta di Whisper; gli altri target usano whisper transcribe → Hy-MT3 → Qwen3-TTS. Cambia in diretta.",
        "Riduce i loop di ripetizione di Whisper (es. 'X. X. X.' → 'X.') prima di traduzione e TTS. Tienilo attivo per evitare doppiaggi ripetuti su musica o rumore.",
        "System loopback cattura tutto l'audio del PC e senti ancora l'originale. App (Mute and Dub Over) cattura solo l'app scelta e silenzia l'originale — senti solo il doppiaggio.",
        "Dispositivo di ingresso audio ascoltato da OpenDub (loopback di sistema o sorgente monitor). Refresh ripete la ricerca.",
        "L'app in esecuzione di cui viene catturato l'audio (e silenziato in modalità App), es. browser o player.",
        "Dispositivo di uscita per la voce doppiata. Scegli un altro dispositivo o cuffie se non vuoi che l'originale sfugga.",
        "Solo modalità App: Demucs (HT-Demucs) rimuove le voci e riproduce musica/rumore sotto il doppiaggio. Primo letto dopo ~9–15 s. CPU (predefinita) non usa VRAM, ma richiede ~5 GB di RAM di sistema (working set ~4,9 GiB; memoria privata fino a ~9,3 GiB) — PC con poca RAM (es. 8 GB) potrebbero non riuscire a eseguirlo. GPU (opzionale) usa ~8,4 GB di VRAM libera e onnxruntime-gpu — spunta «Use GPU» in Setup / Models.",
        "Timbro del doppiaggio. Preset e clip clonati funzionano con ogni lingua di destinazione — la lingua parlata segue la lingua di destinazione.",
        "Per blocco, sceglie una voce maschile/femminile dalla banca selezionata che corrisponda all'interlocutore rilevato; mantiene la voce scelta se il genere è adatto.",
        "Traccia gli interlocutori durante la sessione con polyvoice e assegna a ciascuno una voce diversa dalla banca, abbinata al genere al primo rilevamento.",
        "Audio di riferimento (3–30 s) più una trascrizione facoltativa per clonare la voce senza addestramento. Usato con 'Clip di riferimento personalizzato…'; una trascrizione corretta migliora il risultato.",
        "Volume del doppiaggio (0–100%). Si applica in diretta.",
        "Volume di musica/rumore di fondo (0–100%) con Keep background attivo. Si applica in diretta.",
        "Lingua dell'interfaccia. Ricostruisce la finestra in diretta; non cambia la lingua del doppiaggio.",
        "Avvia automaticamente il server locale Qwen3-TTS all'apertura e lo mantiene pronto per il doppiaggio.",
        "Passa tra tema scuro e chiaro dell'interfaccia.",
    ],
    "pt": [
        "Modelo Whisper",
        "Bloquear",
        "Clipe de referência personalizado",
        "Modelo de reconhecimento de fala. large-v3 = melhor qualidade (~3 GB VRAM); medium = equilibrado e ~1,5× mais rápido na GPU (~0,2 s a menos por bloco de 9 s); small = mais rápido / ideal para CPU. Aplicado na próxima dublagem.",
        "Idioma falado no áudio. Auto deixa o Whisper detectar qualquer um dos seus 100 idiomas (o menu traz 35 atalhos comuns); escolha um idioma explícito para pular a detecção. Aplicado na próxima dublagem.",
        "Ligado: Auto detecta o idioma de origem uma vez e o mantém na sessão inteira (rápido, estável). Desligado: acompanha o áudio e redetecta a cada trecho — útil para transmissões que trocam de idioma, custa ~0,1 s a mais por trecho na GPU (muito mais na CPU). Vale só quando o idioma de origem é Auto.",
        "Áudio mais longo enviado ao Whisper de uma vez. Maior = mais contexto, mas mais latência; menor = respostas mais rápidas, frases mais picadas. Padrão 9 s.",
        "Limite de atividade de voz. Mais baixo capta fala mais suave; mais alto ignora mais música e ruído de fundo. O limite também sobe automaticamente com áudio mais alto.",
        "Tempo de silêncio que encerra um trecho e o envia à transcrição. Menor = menos latência, mais fragmentos; maior = frases mais completas.",
        "Idioma que você ouve na dublagem. Auto = idioma do PC (inglês se não houver voz). Inglês usa a tradução direta do Whisper; outros destinos usam whisper transcribe → Hy-MT3 → Qwen3-TTS. Muda ao vivo.",
        "Colapsa loops de repetição do Whisper (ex. 'X. X. X.' → 'X.') antes da tradução e do TTS. Deixe ligado para evitar dublagem repetida com música ou ruído.",
        "System loopback captura todo o áudio do PC e você ainda ouve o original. App (Mute and Dub Over) captura só o app escolhido e silencia o original — você ouve só a dublagem.",
        "Dispositivo de entrada de áudio que o OpenDub escuta (loopback do sistema ou fonte de monitoramento). Refresh procura dispositivos de novo.",
        "O app em execução cujo áudio é capturado (e silenciado no modo App), ex. seu navegador ou player.",
        "Dispositivo de saída para a fala dublada. Escolha outro dispositivo ou fones se não quiser que o original vaze.",
        "Só modo App: Demucs (HT-Demucs) remove as vozes e toca a música/ruído de fundo sob a dublagem. Primeiro leito após ~9–15 s. CPU (padrão) não usa VRAM, mas precisa de ~5 GB de RAM do sistema (working set ~4,9 GiB; memória privada até ~9,3 GiB) — PCs com pouca RAM (ex.: 8 GB) podem não conseguir executar. GPU (opcional) usa ~8,4 GB de VRAM livre e onnxruntime-gpu — marque «Use GPU» em Setup / Models.",
        "Timbre da dublagem. Presets e clipes clonados funcionam com todos os idiomas de destino — o idioma falado segue o idioma de destino.",
        "Por trecho, escolhe uma voz masculina/feminina do banco selecionado que combine com o falante detectado; mantém sua voz escolhida se o gênero bater.",
        "Acompanha os falantes na sessão com polyvoice e atribui a cada um uma voz diferente do banco, ajustada ao gênero na primeira detecção.",
        "Áudio de referência (3–30 s) mais transcrição opcional para clonagem de voz sem treino. Usado com 'Clipe de referência personalizado…'; uma transcrição correta melhora o resultado.",
        "Volume da dublagem (0–100%). Aplica ao vivo.",
        "Volume da música/ruído de fundo (0–100%) com Keep background ligado. Aplica ao vivo.",
        "Idioma da interface. Reconstrói a janela ao vivo; não muda o idioma da dublagem.",
        "Inicia o servidor local Qwen3-TTS automaticamente ao abrir e o mantém disponível para a dublagem.",
        "Alterna entre tema escuro e claro da interface.",
    ],
    "ru": [
        "Модель Whisper",
        "Зафиксировать",
        "Свой референс-клип",
        "Модель распознавания речи. large-v3 = лучшее качество (~3 ГБ VRAM); medium = баланс и ~1,5× быстрее на GPU (~0,2 с экономии на 9-секундном фрагменте); small = быстрее всего / подходит для CPU. Применяется при следующем дубляже.",
        "Язык речи в аудио. Auto позволяет Whisper определить любой из его 100 языков (в списке — 35 частых вариантов); выберите язык вручную, чтобы отключить определение. Применяется при следующем дубляже.",
        "Вкл.: Auto определяет исходный язык один раз и держит его всю сессию (быстро, стабильно). Выкл.: следит за аудио и определяет заново на каждом фрагменте — для потоков со сменой языка; стоит ~0,1 с доп. на фрагмент на GPU (на CPU намного больше). Работает только при языке источника Auto.",
        "Максимальная длина аудио, отправляемого в Whisper за раз. Больше = больше контекста, но выше задержка; меньше = быстрее ответ, фразы дробнее. По умолчанию 9 с.",
        "Порог речевой активности. Ниже — ловит тихую речь; выше — сильнее игнорирует музыку и шум. Порог также автоматически повышается при более громком звуке.",
        "Тишина, после которой фрагмент закрывается и уходит на расшифровку. Меньше = меньше задержка, больше фрагментов; больше = целостнее фразы.",
        "Язык, который вы слышите в дубляже. Auto = язык ПК (английский, если озвучка недоступна). Английский использует прямой перевод Whisper; остальные — whisper transcribe → Hy-MT3 → Qwen3-TTS. Переключается на лету.",
        "Схлопывает циклы повторов Whisper (напр. 'X. X. X.' → 'X.') до перевода и TTS. Оставляйте включённым, чтобы не дублировать повторы под музыку или шум.",
        "System loopback захватывает весь звук ПК, оригинал остаётся слышен. App (Mute and Dub Over) захватывает только выбранное приложение и глушит оригинал — слышно только дубляж.",
        "Аудиовход, который слушает OpenDub (системный loopback или источник мониторинга). Refresh заново ищет устройства.",
        "Запущенное приложение, звук которого захватывается (и глушится в режиме App), напр. браузер или плеер.",
        "Устройство вывода для дубляжа. Выберите другое устройство или наушники, если не хотите слышать оригинал.",
        "Только режим App: Demucs (HT-Demucs) удаляет голоса и играет музыку/шум под дубляжом. Первый слой через ~9–15 с. CPU (по умолчанию) не использует VRAM, но требует ~5 ГБ системной RAM (рабочий набор ~4,9 ГиБ; частная память до ~9,3 ГиБ) — на ПК с малой RAM (например, 8 ГБ) может не хватить памяти. GPU (опционально) использует ~8,4 ГБ свободной VRAM и onnxruntime-gpu — отметьте «Use GPU» в Setup / Models.",
        "Тембр для дубляжа. Пресеты и клонированные клипы работают с любым целевым языком — язык речи задаётся целевым языком.",
        "На каждый фрагмент выбирает мужской/женский голос из выбранного банка под определённого говорящего; оставляет ваш голос, если его пол подходит.",
        "Отслеживает говорящих в течение сессии через polyvoice и назначает каждому свой голос из банка с подбором по полу при первом определении.",
        "Референс-аудио (3–30 с) и необязательная транскрипция для клонирования голоса без обучения. Используется при 'Свой референс-клип…'; верная транскрипция улучшает результат.",
        "Громкость дубляжа (0–100%). Применяется на лету.",
        "Громкость музыкального/шумового фона (0–100%) при включённом Keep background. Применяется на лету.",
        "Язык интерфейса. Перестраивает окно на лету; язык дубляжа не меняется.",
        "Автоматически запускает локальный сервер Qwen3-TTS при старте и держит его готовым к дубляжу.",
        "Переключает тёмную и светлую тему интерфейса.",
    ],
    "ja": [
        "Whisper モデル",
        "固定",
        "カスタム参照クリップ",
        "音声認識モデル。large-v3 = 最高品質（~3 GB VRAM）、medium = バランス型で GPU では約1.5倍高速（9秒チャンクあたり約0.2秒短縮）、small = 最速 / CPU 向け。次のダビング時に適用。",
        "音声で話されている言語。Auto は Whisper の 100 言語すべてから自動検出します（ドロップダウンはよく使う 35 言語のショートカット）。検出を省くには言語を明示的に選択してください。次のダビング時に適用。",
        "オン：Auto は元の言語を一度検出し、セッション中固定します（高速・安定）。オフ：音声に追従してチャンクごとに再検出 — 言語が切り替わる配信向け。GPU ではチャンクあたり約 0.1 秒増（CPU では大幅増）。元の言語が Auto のときのみ有効。",
        "Whisper に一度に送る音声の最大長。大きい = 文脈は増えるが遅延増。小さい = 応答が速く、フレーズは細切れに。既定 9 秒。",
        "音声アクティビティのしきい値。低いほど小さな声を拾い、高いほど音楽や背景ノイズを無視。また、音が大きいとしきい値は自動で上がります。",
        "チャンクを区切って文字起こしへ送る無音時間。小さい = 低遅延・断片増。大きい = フレーズがまとまる。",
        "ダブで聞こえる言語。Auto = PC の言語（未対応なら英語）。英語は Whisper の直接翻訳、その他は whisper transcribe → Hy-MT3 → Qwen3-TTS。ライブ切替可能。",
        "翻訳・TTS の前に Whisper の繰り返しループ（例 'X. X. X.' → 'X.'）をまとめます。音楽やノイズでの連続ダブを防ぐためオン推奨。",
        "System loopback は PC 全体の音声を取得し、元の音も聞こえます。App (Mute and Dub Over) は選択アプリのみ取得して元音を消音 — ダブだけが聞こえます。",
        "OpenDub が聞き取る音声入力デバイス（システム loopback またはモニターソース）。Refresh で再検索。",
        "音声を取得（App モードでは消音）する実行中のアプリ。例：ブラウザやプレーヤー。",
        "ダブ音声の出力デバイス。元音を漏らしたくなければ別デバイスやヘッドホンを使用。",
        "App モード限定：Demucs（HT-Demucs）が声を除去し、音楽/ノイズのベッドをダブの下に再生。最初のベッドは約 9〜15 秒後。CPU（既定）は VRAM を使いませんが、システム RAM を約 5 GB 使用します（ワーキングセット約 4.9 GiB、プライベートメモリ最大約 9.3 GiB）— 低 RAM の PC（例：8 GB）では実行できない場合があります。GPU（オプション）は代わりに空き VRAM 約 8.4 GB と onnxruntime-gpu が必要です — Setup / Models で「Use GPU」にチェック。",
        "ダブの声質。プリセットやクローンクリップは全ターゲット言語で使用可能 — 話す言語はターゲット言語に従います。",
        "チャンクごとに、検出した話者に合う男性/女性の声を選択中のボイスバンクから選びます。選択中の声の性別が一致すればそれを維持。",
        "polyvoice でセッション中の話者を追跡し、初回検出時に性別を合わせた別々のバンク音声を割り当てます。",
        "ゼロショット音声クローン用の参照音声（3〜30 秒）と任意の書き起こし。「カスタム参照クリップ…」選択時に使用。一致する書き起こしで精度向上。",
        "ダブ音量（0〜100%）。ライブで反映。",
        "Keep background オン時の背景音楽/ノイズ音量（0〜100%）。ライブで反映。",
        "UI 言語。ウィンドウをライブ再構築。ダブ言語は変わりません。",
        "起動時にローカル Qwen3-TTS サーバーを自動起動し、ダブ用に待機させます。",
        "ダーク/ライトのテーマを切り替えます。",
    ],
    "ko": [
        "Whisper 모델",
        "고정",
        "사용자 지정 참조 클립",
        "음성 인식 모델. large-v3 = 최고 품질(~3 GB VRAM), medium = 균형 및 GPU에서 ~1.5× 빠름(9초 청크당 ~0.2초 절약), small = 가장 빠름 / CPU 친화적. 다음 더빙 시 적용.",
        "오디오에서 말하는 언어. Auto는 Whisper의 100개 언어 중 어디서든 자동 감지합니다(드롭다운은 자주 쓰는 35개 바로가기). 감지를 건너뛰려면 언어를 직접 선택하세요. 다음 더빙 시 적용.",
        "켜짐: Auto가 원본 언어를 한 번 감지해 세션 동안 유지(빠르고 안정적). 꺼짐: 오디오를 따라가며 청크마다 다시 감지 — 언어가 바뀌는 스트림용, GPU에서 청크당 ~0.1초 추가(CPU에서는 훨씬 큼). 원본 언어가 Auto일 때만 적용.",
        "Whisper로 한 번에 보내는 최대 오디오 길이. 클수록 문맥은 늘고 지연도 늘어남; 작을수록 응답이 빠르고 문장이 잘게 나뉨. 기본 9초.",
        "음성 활동 임계값. 낮을수록 조용한 말도 잡고, 높을수록 음악과 배경 소음을 더 무시. 또한 소리가 커지면 임계값이 자동으로 올라갑니다.",
        "청크를 끝내고 전사를 보내는 무음 시간. 작을수록 지연이 줄고 조각이 늘어남; 클수록 문장이 온전해짐.",
        "더빙에서 들리는 언어. Auto = PC 언어(지원 안 되면 영어). 영어는 Whisper 직접 번역, 다른 대상은 whisper transcribe → Hy-MT3 → Qwen3-TTS. 실시간 전환.",
        "번역과 TTS 전에 Whisper 반복 루프(예 'X. X. X.' → 'X.')를 합칩니다. 음악/소음에서 반복 더빙을 막으려면 켜 두세요.",
        "System loopback은 PC 전체 오디오를 캡처하고 원본도 들립니다. App (Mute and Dub Over)은 선택한 앱만 캡처하고 원본을 음소거 — 더빙만 들립니다.",
        "OpenDub이 수신하는 오디오 입력 장치(시스템 loopback 또는 모니터 소스). Refresh로 장치를 다시 검색.",
        "오디오를 캡처(및 App 모드에서 음소거)할 실행 중 앱. 예: 브라우저, 플레이어.",
        "더빙 음성 출력 장치. 원본이 새는 게 싫으면 다른 장치나 헤드폰을 사용하세요.",
        "App 모드 전용: Demucs(HT-Demucs)가 음성을 제거하고 음악/소음 베드를 더빙 아래에 재생. 첫 베드는 ~9–15초 후. CPU(기본)는 VRAM을 사용하지 않지만 시스템 RAM을 약 5 GB 사용합니다(작업 세트 ~4.9 GiB, 프라이빗 메모리 최대 ~9.3 GiB) — RAM이 적은 PC(예: 8 GB)에서는 실행하지 못할 수 있습니다. GPU(선택)는 대신 여유 VRAM ~8.4 GB와 onnxruntime-gpu가 필요합니다 — Setup / Models에서 'Use GPU'를 선택하세요.",
        "더빙 음색. 프리셋과 복제 참조 클립은 모든 대상 언어에서 작동 — 말하는 언어는 대상 언어를 따릅니다.",
        "청크마다 감지된 화자에 맞는 남성/여성 음성을 선택된 음성 은행에서 고르며, 선택한 음성의 성별이 맞으면 유지.",
        "polyvoice로 세션 중 화자를 추적하고 첫 감지 시 성별을 맞춘 서로 다른 은행 음성을 각자에게 배정.",
        "제로샷 음성 복제용 참조 오디오(3–30초)와 선택적 전사. '사용자 지정 참조 클립…' 선택 시 사용; 일치하는 전사가 있으면 품질 향상.",
        "더빙 재생 볼륨(0–100%). 실시간 적용.",
        "Keep background 켜짐 시 배경 음악/소음 볼륨(0–100%). 실시간 적용.",
        "인터페이스 언어. 창을 실시간 재구성하며 더빙 언어는 바뀌지 않습니다.",
        "시작 시 로컬 Qwen3-TTS 서버를 자동 실행하고 더빙용으로 유지.",
        "어두운/밝은 인터페이스 테마 전환.",
    ],
    "zh": [
        "Whisper 模型",
        "锁定",
        "自定义参考片段",
        "语音识别模型。large-v3 = 最佳质量（约 3 GB 显存）；medium = 均衡，GPU 上约快 1.5 倍（每 9 秒片段约省 0.2 秒）；small = 最快 / 适合 CPU。下次配音时生效。",
        "音频中说的语言。Auto 让 Whisper 自动检测其全部 100 种语言（下拉菜单提供 35 种常用快捷选项）；明确选择语言可跳过检测。下次配音时生效。",
        "开：Auto 检测一次源语言并在整个会话中保持（快且稳定）。关：跟随音频并在每个片段重新检测 — 适合会切换语言的直播，GPU 上每片段多约 0.1 秒（CPU 上多得多）。仅当源语言为 Auto 时有效。",
        "一次发送给 Whisper 的最长音频。越大 = 上下文越多但延迟越高；越小 = 回复更快、句子更碎。默认 9 秒。",
        "语音活动阈值。越低越能捕捉小声；越高越能忽略音乐和背景噪声。声音变大时阈值也会自动上调。",
        "结束片段并送去转录的静音时长。越小 = 延迟更低、片段更多；越大 = 句子更完整。",
        "配音中听到的语言。Auto = 你的电脑语言（不支持时用英语）。英语直接使用 Whisper 翻译；其他目标使用 whisper transcribe → Hy-MT3 → Qwen3-TTS。可实时切换。",
        "在翻译和 TTS 前合并 Whisper 重复循环（如 'X. X. X.' → 'X.'）。保持开启可避免音乐或噪声下重复配音。",
        "System loopback 捕获全部电脑音频，仍能听到原声。App (Mute and Dub Over) 只捕获所选应用并静音原声 — 只听到配音。",
        "OpenDub 监听的音频输入设备（系统 loopback 或监听源）。Refresh 会重新扫描设备。",
        "被捕获（并在 App 模式下静音）的正在运行的应用，例如浏览器或播放器。",
        "配音语音的输出设备。不想漏出原声就选其他设备或耳机。",
        "仅 App 模式：Demucs（HT-Demucs）去除人声，并在配音下播放音乐/噪声底。第一段底声约 9–15 秒后出现。CPU（默认）不占显存，但需要约 5 GB 系统内存（工作集约 4.9 GiB；私有内存最高约 9.3 GiB）——低内存电脑（如 8 GB）可能无法运行。GPU（可选）改用约 8.4 GB 空闲显存并需要 onnxruntime-gpu——在 Setup / Models 中勾选“Use GPU”。",
        "配音音色。预设和克隆参考片段适用于所有目标语言 — 说的语言由目标语言决定。",
        "每个片段从所选声音库中挑选与检测到的说话人性别匹配的男/女声；若当前声音性别匹配则保留。",
        "使用 polyvoice 在会话中跟踪说话人，并在首次检测时按性别为每人分配不同的声音库音色。",
        "用于零样本声音克隆的参考音频（3–30 秒）和可选文字稿。选择“自定义参考片段…”时使用；匹配的文字稿能提升效果。",
        "配音播放音量（0–100%）。实时生效。",
        "开启 Keep background 时的背景音乐/噪声音量（0–100%）。实时生效。",
        "界面语言。实时重建窗口；不改变配音语言。",
        "启动时自动启动本地 Qwen3-TTS 服务器，并保持可供配音使用。",
        "在深色和浅色界面主题之间切换。",
    ],
    "ar": [
        "طراز Whisper",
        "قفل",
        "مقطع مرجعي مخصص",
        "طراز التعرّف على الكلام. large-v3 = أفضل جودة (~3 غ.ب VRAM)؛ medium = متوازن وأسرع بنحو 1.5× على GPU (~0.2 ث أقل لكل مقطع 9 ث)؛ small = الأسرع / مناسب لوحدة المعالجة. يُطبَّق عند الدبلجة التالية.",
        "اللغة المنطوقة في الصوت. يتيح Auto لـ Whisper اكتشاف أي من لغاته الـ100 (القائمة تعرض 35 اختصاراً شائعاً)؛ اختر لغة صريحة لتخطي الاكتشاف. يُطبَّق عند الدبلجة التالية.",
        "تشغيل: يكتشف Auto لغة المصدر مرة واحدة ويحتفظ بها طوال الجلسة (سريع وثابت). إيقاف: يتابع الصوت ويعيد الاكتشاف لكل مقطع — مناسب للبث الذي يغيّر لغته، ويكلّف ~0.1 ثانية إضافية لكل مقطع على GPU (أكثر بكثير على CPU). ينطبق فقط عندما تكون لغة المصدر Auto.",
        "أطول صوت يُرسل إلى Whisper دفعة واحدة. أكبر = سياق أكثر لكن تأخر أعلى؛ أصغر = ردود أسرع وعبارات أكثر تقطيعاً. الافتراضي 9 ثوانٍ.",
        "عتبة نشاط الصوت. أقل تلتقط الكلام الهادئ؛ أعلى تتجاهل المزيد من الموسيقى والضوضاء الخلفية. كما ترتفع العتبة تلقائياً مع الصوت الأعلى.",
        "مدة الصمت التي تُنهي المقطع وترسله للنسخ. أصغر = تأخر أقل ومقاطع أكثر؛ أكبر = عبارات أكمل.",
        "اللغة التي تسمعها في الدبلجة. Auto = لغة حاسوبك (الإنجليزية إن لم تكن مدعومة صوتياً). الإنجليزية تستخدم ترجمة Whisper مباشرة؛ والأهداف الأخرى تستخدم whisper transcribe → Hy-MT3 → Qwen3-TTS. تُبدَّل مباشرة.",
        "يدمج حلقات تكرار Whisper (مثل 'X. X. X.' → 'X.') قبل الترجمة وTTS. أبقِه مفعّلاً لتجنّب تكرار الدبلجة مع الموسيقى أو الضوضاء.",
        "System loopback يلتقط كل صوت الحاسوب وتبقى تسمع الأصل. App (Mute and Dub Over) يلتقط التطبيق المختار فقط ويكتم الأصل — تسمع الدبلجة فقط.",
        "جهاز إدخال الصوت الذي يستمع إليه OpenDub (loopback النظام أو مصدر مراقبة). Refresh يعيد البحث عن الأجهزة.",
        "التطبيق قيد التشغيل الذي يُلتقط صوته (ويُكتم في وضع App)، مثل المتصفح أو المشغّل.",
        "جهاز إخراج الصوت المدبلج. اختر جهازاً آخر أو سماعات إذا لم تُرد تسرّب الأصل.",
        "وضع App فقط: يزيل Demucs (HT-Demucs) الأصوات ويشغّل خلفية الموسيقى/الضوضاء تحت الدبلجة. أول خلفية بعد ~9–15 ثانية. CPU (افتراضي) لا يستخدم VRAM، لكنه يحتاج ~5 غ.ب من RAM النظام (مجموعة العمل ~4.9 GiB؛ ذاكرة خاصة حتى ~9.3 GiB) — قد لا تتمكن الأجهزة ذات RAM المنخفضة (مثل 8 غ.ب) من تشغيله. GPU (اختياري) يستخدم بدلاً من ذلك ~8.4 غ.ب VRAM حرة وonnxruntime-gpu — فعّل «Use GPU» في Setup / Models.",
        "جرس صوت الدبلجة. الإعدادات والمقاطع المستنسخة تعمل مع كل لغة هدف — اللغة المنطوقة تتبع لغة الهدف.",
        "لكل مقطع، يختار صوتاً ذكراً/أنثوياً من مكتب الأصوات المحدد يطابق المتحدث المكتشف؛ ويُبقي صوتك المختار إن كان جنسه مناسباً.",
        "يتابع المتحدثين خلال الجلسة عبر polyvoice ويخصص لكل واحد صوتاً مختلفاً من المكتب، مع مطابقة الجنس عند أول اكتشاف.",
        "صوت مرجعي (3–30 ثانية) مع نص اختياري لاستنساخ الصوت بدون تدريب. يُستخدم عند اختيار 'مقطع مرجعي مخصص…'؛ النص المطابق يحسّن النتيجة.",
        "مستوى صوت الدبلجة (0–100%). يُطبَّق مباشرة.",
        "مستوى خلفية الموسيقى/الضوضاء (0–100%) عند تفعيل Keep background. يُطبَّق مباشرة.",
        "لغة الواجهة. يعيد بناء النافذة مباشرة؛ ولا يغيّر لغة الدبلجة.",
        "يشغّل خادم Qwen3-TTS المحلي تلقائياً عند البدء ويبقيه جاهزاً للدبلجة.",
        "يبدّل بين سمة الواجهة الداكنة والفاتحة.",
    ],
}

_INFO_EN += ['Updates', 'Checks the source git checkout for changed app files and, if it has a git remote, for new commits on origin. Install runs git pull --ff-only only when the checkout is clean, then syncs changed app files into this folder — models, config and outputs stay untouched. Auto-update does this at startup and every 4 hours; restart OpenDub to apply new code. Set update_repo in opendub-config.json if the source checkout is elsewhere.', 'Updates: idle', 'Check for updates', 'Install update', 'Auto-update', 'Checking for updates…', 'Up to date', 'Update available', 'Updated — restart OpenDub', 'Update failed', 'No update source']

_INFO_T['es'] += ['Actualizaciones', 'Comprueba si hay archivos de la app cambiados en el checkout git de origen y, si tiene remoto git, si hay commits nuevos en origin. Instalar ejecuta git pull --ff-only solo si el checkout está limpio y luego sincroniza los archivos cambiados en esta carpeta — modelos, config y salidas no se tocan. Auto-actualizar lo hace al iniciar y cada 4 horas; reinicia OpenDub para aplicar el código nuevo. Define update_repo en opendub-config.json si el checkout de origen está en otro sitio.', 'Actualizaciones: inactivo', 'Buscar actualizaciones', 'Instalar actualización', 'Auto-actualizar', 'Buscando actualizaciones…', 'Al día', 'Actualización disponible', 'Actualizado — reinicia OpenDub', 'Falló la actualización', 'Sin origen de actualización']
_INFO_T['fr'] += ['Mises à jour', "Vérifie les fichiers de l'app modifiés dans le checkout git source et, s'il a un dépôt distant, les nouveaux commits sur origin. Installer lance git pull --ff-only seulement si le checkout est propre, puis synchronise les fichiers modifiés dans ce dossier — modèles, config et sorties restent intacts. Auto-update le fait au démarrage et toutes les 4 heures ; redémarrez OpenDub pour appliquer le nouveau code. Définissez update_repo dans opendub-config.json si le checkout source est ailleurs.", 'Mises à jour : inactif', 'Vérifier les mises à jour', 'Installer la mise à jour', 'Mise à jour auto', 'Vérification des mises à jour…', 'À jour', 'Mise à jour disponible', 'Mis à jour — redémarrez OpenDub', 'Échec de la mise à jour', 'Aucune source de mise à jour']
_INFO_T['de'] += ['Updates', 'Prüft den Quell-Git-Checkout auf geänderte App-Dateien und, falls ein Git-Remote vorhanden ist, auf neue Commits auf origin. Installieren führt git pull --ff-only nur bei sauberem Checkout aus und synchronisiert geänderte App-Dateien in diesen Ordner — Modelle, Config und Ausgaben bleiben unberührt. Auto-Update macht das beim Start und alle 4 Stunden; OpenDub neu starten, um den neuen Code zu nutzen. Setze update_repo in opendub-config.json, wenn der Quell-Checkout woanders liegt.', 'Updates: inaktiv', 'Nach Updates suchen', 'Update installieren', 'Auto-Update', 'Suche nach Updates…', 'Aktuell', 'Update verfügbar', 'Aktualisiert — OpenDub neu starten', 'Update fehlgeschlagen', 'Keine Update-Quelle']
_INFO_T['it'] += ['Aggiornamenti', "Controlla i file dell'app modificati nel checkout git sorgente e, se ha un remoto git, i nuovi commit su origin. Installa esegue git pull --ff-only solo se il checkout è pulito, poi sincronizza i file modificati in questa cartella — modelli, config e output restano intatti. Auto-aggiorna lo fa all'avvio e ogni 4 ore; riavvia OpenDub per applicare il nuovo codice. Imposta update_repo in opendub-config.json se il checkout sorgente è altrove.", 'Aggiornamenti: inattivo', 'Cerca aggiornamenti', 'Installa aggiornamento', 'Auto-aggiorna', 'Ricerca aggiornamenti…', 'Aggiornato', 'Aggiornamento disponibile', 'Aggiornato — riavvia OpenDub', 'Aggiornamento non riuscito', 'Nessuna origine aggiornamenti']
_INFO_T['pt'] += ['Atualizações', 'Verifica arquivos do app alterados no checkout git de origem e, se houver remoto git, novos commits em origin. Instalar executa git pull --ff-only só quando o checkout está limpo, depois sincroniza os arquivos alterados nesta pasta — modelos, config e saídas ficam intactos. Atualização automática faz isso ao iniciar e a cada 4 horas; reinicie o OpenDub para aplicar o novo código. Defina update_repo em opendub-config.json se o checkout de origem estiver em outro lugar.', 'Atualizações: ocioso', 'Verificar atualizações', 'Instalar atualização', 'Atualização automática', 'Verificando atualizações…', 'Atualizado', 'Atualização disponível', 'Atualizado — reinicie o OpenDub', 'Falha na atualização', 'Sem origem de atualização']
_INFO_T['ru'] += ['Обновления', 'Проверяет изменённые файлы приложения в исходном git-репозитории и, если есть git remote, новые коммиты в origin. Установка запускает git pull --ff-only только при чистом репозитории, затем синхронизирует изменённые файлы в эту папку — модели, конфиг и выводы не затрагиваются. Автообновление делает это при запуске и каждые 4 часа; перезапустите OpenDub, чтобы применить новый код. Укажите update_repo в opendub-config.json, если исходный репозиторий находится в другом месте.', 'Обновления: ожидание', 'Проверить обновления', 'Установить обновление', 'Автообновление', 'Проверка обновлений…', 'Актуально', 'Доступно обновление', 'Обновлено — перезапустите OpenDub', 'Ошибка обновления', 'Нет источника обновлений']
_INFO_T['ja'] += ['アップデート', 'ソースの git チェックアウトで変更されたアプリファイルと、git リモートがある場合は origin の新しいコミットを確認します。インストールはチェックアウトがクリーンなときのみ git pull --ff-only を実行し、変更されたアプリファイルをこのフォルダに同期します — モデル、設定、出力はそのままです。自動更新は起動時と 4 時間ごとに実行。新しいコードは OpenDub の再起動後に有効です。ソースが別の場所なら opendub-config.json の update_repo を設定してください。', 'アップデート: 待機中', 'アップデートを確認', 'アップデートをインストール', '自動更新', 'アップデートを確認中…', '最新です', 'アップデートがあります', '更新済み — OpenDub を再起動', 'アップデート失敗', '更新元がありません']
_INFO_T['ko'] += ['업데이트', '소스 git 체크아웃의 변경된 앱 파일과 git 원격이 있으면 origin의 새 커밋을 확인합니다. 설치는 체크아웃이 깨끗할 때만 git pull --ff-only를 실행한 뒤 변경된 앱 파일을 이 폴더로 동기화합니다 — 모델, 설정, 출력은 그대로 유지됩니다. 자동 업데이트는 시작 시와 4시간마다 실행되며, 새 코드는 OpenDub을 재시작해야 적용됩니다. 소스 체크아웃이 다른 곳이면 opendub-config.json의 update_repo를 설정하세요.', '업데이트: 대기', '업데이트 확인', '업데이트 설치', '자동 업데이트', '업데이트 확인 중…', '최신 상태', '업데이트 사용 가능', '업데이트됨 — OpenDub 재시작', '업데이트 실패', '업데이트 소스 없음']
_INFO_T['zh'] += ['更新', '检查源 git 检出中已更改的应用文件；如果有 git 远程，还会检查 origin 上的新提交。安装仅在检出干净时运行 git pull --ff-only，然后把更改的应用文件同步到此文件夹 — 模型、配置和输出不受影响。自动更新在启动时及每 4 小时运行一次；重启 OpenDub 后新代码生效。如果源检出在别处，请在 opendub-config.json 中设置 update_repo。', '更新：空闲', '检查更新', '安装更新', '自动更新', '正在检查更新…', '已是最新', '有可用更新', '已更新 — 请重启 OpenDub', '更新失败', '没有更新源']
_INFO_T['ar'] += ['التحديثات', 'يفحص ملفات التطبيق المتغيرة في مستودع git المصدر، وإن كان له remote في git فيفحص الالتزامات الجديدة على origin. التثبيت يشغّل git pull --ff-only فقط عندما يكون المستودع نظيفاً، ثم يزامن الملفات المتغيرة إلى هذا المجلد — الطرازات والإعداد والمخرجات تبقى دون مساس. التحديث التلقائي يفعل ذلك عند البدء وكل 4 ساعات؛ أعد تشغيل OpenDub لتطبيق الشيفرة الجديدة. اضبط update_repo في opendub-config.json إذا كان المستودع المصدر في مكان آخر.', 'التحديثات: خامل', 'التحقق من التحديثات', 'تثبيت التحديث', 'تحديث تلقائي', 'جارٍ التحقق من التحديثات…', 'محدَّث', 'يتوفر تحديث', 'تم التحديث — أعد تشغيل OpenDub', 'فشل التحديث', 'لا مصدر تحديث']

_INFO_EN += [
    "Microphone:",
    "Audio input device OpenDub listens to in Microphone mode (a microphone, headset, or virtual input). Refresh rescans input devices. Use headphones or a virtual output for the dub to avoid acoustic feedback.",
    "Mute mic while dub plays",
    "When on, microphone capture pauses while the dub plays so speakers cannot feed the dub back into the mic. Turn off when using headphones or a virtual output if you want to keep speaking during playback.",
    "System loopback captures all PC audio and you still hear the original. App (Mute and Dub Over) captures only the chosen app and silences the original — you hear only the dub. Microphone captures an input device and dubs your speech live.",
]

_INFO_EXTRA_T = {
    "es": [
        "Micrófono:",
        "Dispositivo de entrada de audio que OpenDub escucha en modo Micrófono (un micrófono, auriculares o una entrada virtual). Refresh vuelve a buscar dispositivos de entrada. Usa auriculares o una salida virtual para el doblaje y evitar realimentación acústica.",
        "Silenciar el micrófono mientras suena el doblaje",
        "Activado: la captura del micrófono se pausa mientras suena el doblaje para que los altavoces no devuelvan el doblaje al micrófono. Desactívalo si usas auriculares o una salida virtual y quieres seguir hablando durante la reproducción.",
        "System loopback captura todo el audio del PC y sigues oyendo el original. App (Mute and Dub Over) captura solo la app elegida y silencia el original — solo oyes el doblaje. Micrófono captura un dispositivo de entrada y dobla tu voz en vivo.",
    ],
    "fr": [
        "Microphone :",
        "Périphérique d'entrée audio qu'OpenDub écoute en mode Microphone (micro, casque ou entrée virtuelle). Refresh relance la recherche des périphériques d'entrée. Utilisez un casque ou une sortie virtuelle pour le doublage afin d'éviter tout larsen.",
        "Couper le micro pendant la lecture du doublage",
        "Activé : la capture du micro se met en pause pendant la lecture du doublage pour que les haut-parleurs ne renvoient pas le doublage dans le micro. Désactivez-le avec un casque ou une sortie virtuelle si vous voulez continuer à parler pendant la lecture.",
        "System loopback capture tout l'audio du PC et vous entendez encore l'original. App (Mute and Dub Over) capture uniquement l'application choisie et coupe l'original — vous n'entendez que le doublage. Microphone capture un périphérique d'entrée et double votre voix en direct.",
    ],
    "de": [
        "Mikrofon:",
        "Audioeingabegerät, das OpenDub im Mikrofonmodus abhört (Mikrofon, Headset oder virtuelle Eingabe). Refresh sucht Eingabegeräte neu. Nutze Kopfhörer oder eine virtuelle Ausgabe für den Dub, um akustische Rückkopplung zu vermeiden.",
        "Mikrofon während der Dub-Wiedergabe stummschalten",
        "An: Die Mikrofonaufnahme pausiert während der Dub-Wiedergabe, damit Lautsprecher den Dub nicht ins Mikrofon zurückspielen. Aus lassen, wenn du Kopfhörer oder eine virtuelle Ausgabe nutzt und während der Wiedergabe weitersprechen willst.",
        "System-Loopback nimmt den gesamten PC-Ton auf, das Original bleibt hörbar. App (Mute and Dub Over) nimmt nur die gewählte App auf und schaltet das Original stumm — du hörst nur den Dub. Mikrofon nimmt ein Eingabegerät auf und vertont deine Sprache live.",
    ],
    "it": [
        "Microfono:",
        "Dispositivo di ingresso audio ascoltato da OpenDub in modalità Microfono (microfono, cuffie o ingresso virtuale). Refresh ripete la ricerca dei dispositivi di ingresso. Usa cuffie o un'uscita virtuale per il doppiaggio per evitare retroazione acustica.",
        "Muta il microfono durante la riproduzione del doppiaggio",
        "Attivo: la cattura del microfono si mette in pausa mentre il doppiaggio viene riprodotto, così gli altoparlanti non rimandano il doppiaggio nel microfono. Disattivalo con cuffie o un'uscita virtuale se vuoi continuare a parlare durante la riproduzione.",
        "System loopback cattura tutto l'audio del PC e senti ancora l'originale. App (Mute and Dub Over) cattura solo l'app scelta e silenzia l'originale — senti solo il doppiaggio. Microfono cattura un dispositivo di ingresso e doppia la tua voce in diretta.",
    ],
    "pt": [
        "Microfone:",
        "Dispositivo de entrada de áudio que o OpenDub escuta no modo Microfone (microfone, headset ou entrada virtual). Refresh volta a procurar dispositivos de entrada. Use fones ou uma saída virtual para a dublagem e evitar realimentação acústica.",
        "Silenciar microfone enquanto a dublagem toca",
        "Ligado: a captura do microfone pausa enquanto a dublagem toca, para que os alto-falantes não devolvam a dublagem ao microfone. Desligue ao usar fones ou uma saída virtual se quiser continuar falando durante a reprodução.",
        "System loopback captura todo o áudio do PC e você ainda ouve o original. App (Mute and Dub Over) captura só o app escolhido e silencia o original — você ouve só a dublagem. Microfone captura um dispositivo de entrada e dubla sua fala ao vivo.",
    ],
    "ru": [
        "Микрофон:",
        "Аудиовход, который OpenDub слушает в режиме микрофона (микрофон, гарнитура или виртуальный вход). Refresh заново ищет устройства ввода. Используйте наушники или виртуальный вывод для дубляжа, чтобы избежать акустической обратной связи.",
        "Отключать микрофон во время воспроизведения дубляжа",
        "Вкл.: захват микрофона приостанавливается во время воспроизведения дубляжа, чтобы динамики не возвращали дубляж в микрофон. Выкл., если используете наушники или виртуальный вывод и хотите говорить во время воспроизведения.",
        "System loopback захватывает весь звук ПК, оригинал остаётся слышен. App (Mute and Dub Over) захватывает только выбранное приложение и глушит оригинал — слышно только дубляж. Микрофон захватывает устройство ввода и дублирует вашу речь вживую.",
    ],
    "ja": [
        "マイク:",
        "マイクモードで OpenDub が聞き取る音声入力デバイス（マイク、ヘッドセット、仮想入力）。Refresh で入力デバイスを再検索します。ハウリングを防ぐには、ダブ出力にヘッドホンまたは仮想出力を使ってください。",
        "ダブ再生中はマイクをミュート",
        "オン：ダブ再生中はマイクの取り込みを一時停止し、スピーカーからダブがマイクに戻るのを防ぎます。再生中も話し続けたい場合は、ヘッドホンや仮想出力を使うときにオフにしてください。",
        "System loopback は PC 全体の音声を取得し、元の音も聞こえます。App (Mute and Dub Over) は選択アプリのみ取得して元音を消音 — ダブだけが聞こえます。マイクは入力デバイスを取得し、あなたの声をライブで吹き替えます。",
    ],
    "ko": [
        "마이크:",
        "마이크 모드에서 OpenDub이 듣는 오디오 입력 장치(마이크, 헤드셋 또는 가상 입력)입니다. Refresh로 입력 장치를 다시 검색합니다. 음향 피드백을 막으려면 더빙 출력에 헤드폰이나 가상 출력을 사용하세요.",
        "더빙 재생 중 마이크 음소거",
        "켜짐: 더빙이 재생되는 동안 마이크 캡처를 일시 중지하여 스피커의 더빙이 마이크로 다시 들어오지 않게 합니다. 재생 중에도 계속 말하려면 헤드폰이나 가상 출력을 사용할 때 끄세요.",
        "System loopback은 PC의 모든 오디오를 캡처하며 원본도 들립니다. App (Mute and Dub Over)은 선택한 앱만 캡처하고 원본을 음소거합니다 — 더빙만 들립니다. 마이크는 입력 장치를 캡처해 말을 실시간으로 더빙합니다.",
    ],
    "zh": [
        "麦克风：",
        "麦克风模式下 OpenDub 监听的音频输入设备（麦克风、耳机或虚拟输入）。Refresh 重新扫描输入设备。为配音选择耳机或虚拟输出可避免声学反馈。",
        "播放配音时静音麦克风",
        "开启：配音播放期间暂停麦克风采集，避免扬声器把配音回送给麦克风。如果使用耳机或虚拟输出并希望播放时继续说话，请关闭此项。",
        "System loopback 采集全部电脑音频，你仍能听到原声。App (Mute and Dub Over) 只采集所选应用并静音原声 — 只听到配音。麦克风采集输入设备并实时为你的语音配音。",
    ],
    "ar": [
        "ميكروفون:",
        "جهاز إدخال الصوت الذي يستمع إليه OpenDub في وضع الميكروفون (ميكروفون أو سماعة رأس أو إدخال افتراضي). Refresh يعيد البحث عن أجهزة الإدخال. استخدم سماعات رأس أو مخرجاً افتراضياً للدبلجة لتجنّب التغذية الراجعة الصوتية.",
        "كتم الميكروفون أثناء تشغيل الدبلجة",
        "مفعّل: يتوقف التقاط الميكروفون أثناء تشغيل الدبلجة حتى لا تعيد السماعات الدبلجة إلى الميكروفون. أوقفه عند استخدام سماعات رأس أو مخرج افتراضي إذا أردت متابعة الكلام أثناء التشغيل.",
        "System loopback يلتقط كل صوت الحاسوب وتبقى تسمع الأصل. App (Mute and Dub Over) يلتقط التطبيق المختار فقط ويكتم الأصل — تسمع الدبلجة فقط. الميكروفون يلتقط جهاز إدخال ويُدبلج كلامك مباشرة.",
    ],
}
for _lang, _vals in _INFO_EXTRA_T.items():
    _INFO_T.setdefault(_lang, []).extend(_vals)

_UI_EXTRA_T = {
    "es": {
        "Microphone": "Micrófono",
        "Microphone:": "Micrófono:",
        "Mute mic while dub plays": "Silenciar el micrófono mientras suena el doblaje",
        "Microphone mode: use headphones or a virtual output in Play dub to so the mic does not hear the dub.":
            "Modo micrófono: usa auriculares o una salida virtual en «Reproducir doblaje en» para que el micrófono no oiga el doblaje.",
    },
    "fr": {
        "Microphone": "Microphone",
        "Microphone:": "Microphone :",
        "Mute mic while dub plays": "Couper le micro pendant la lecture du doublage",
        "Microphone mode: use headphones or a virtual output in Play dub to so the mic does not hear the dub.":
            "Mode micro : utilisez un casque ou une sortie virtuelle dans « Lire le doublage sur » pour que le micro n’entende pas le doublage.",
    },
    "de": {
        "Microphone": "Mikrofon",
        "Microphone:": "Mikrofon:",
        "Mute mic while dub plays": "Mikrofon während der Dub-Wiedergabe stummschalten",
        "Microphone mode: use headphones or a virtual output in Play dub to so the mic does not hear the dub.":
            "Mikrofonmodus: Nutze Kopfhörer oder eine virtuelle Ausgabe bei „Dub ausgeben auf“, damit das Mikrofon den Dub nicht hört.",
    },
    "it": {
        "Microphone": "Microfono",
        "Microphone:": "Microfono:",
        "Mute mic while dub plays": "Muta il microfono durante la riproduzione del doppiaggio",
        "Microphone mode: use headphones or a virtual output in Play dub to so the mic does not hear the dub.":
            "Modalità microfono: usa cuffie o un'uscita virtuale in «Riproduci il doppiaggio su» così il microfono non sente il doppiaggio.",
    },
    "pt": {
        "Microphone": "Microfone",
        "Microphone:": "Microfone:",
        "Mute mic while dub plays": "Silenciar microfone enquanto a dublagem toca",
        "Microphone mode: use headphones or a virtual output in Play dub to so the mic does not hear the dub.":
            "Modo microfone: use fones ou uma saída virtual em «Reproduzir dublagem em» para o microfone não ouvir a dublagem.",
    },
    "ru": {
        "Microphone": "Микрофон",
        "Microphone:": "Микрофон:",
        "Mute mic while dub plays": "Отключать микрофон во время воспроизведения дубляжа",
        "Microphone mode: use headphones or a virtual output in Play dub to so the mic does not hear the dub.":
            "Режим микрофона: используйте наушники или виртуальный вывод в «Воспроизводить дубляж на», чтобы микрофон не слышал дубляж.",
    },
    "ja": {
        "Microphone": "マイク",
        "Microphone:": "マイク:",
        "Mute mic while dub plays": "ダブ再生中はマイクをミュート",
        "Microphone mode: use headphones or a virtual output in Play dub to so the mic does not hear the dub.":
            "マイクモード：マイクがダブを拾わないよう、「吹き替えの出力先」でヘッドホンまたは仮想出力を選んでください。",
    },
    "ko": {
        "Microphone": "마이크",
        "Microphone:": "마이크:",
        "Mute mic while dub plays": "더빙 재생 중 마이크 음소거",
        "Microphone mode: use headphones or a virtual output in Play dub to so the mic does not hear the dub.":
            "마이크 모드: 마이크가 더빙을 듣지 않도록 '더빙 재생 장치'에서 헤드폰이나 가상 출력을 선택하세요.",
    },
    "zh": {
        "Microphone": "麦克风",
        "Microphone:": "麦克风：",
        "Mute mic while dub plays": "播放配音时静音麦克风",
        "Microphone mode: use headphones or a virtual output in Play dub to so the mic does not hear the dub.":
            "麦克风模式：请在“播放配音到”中选择耳机或虚拟输出，避免麦克风听到配音。",
    },
    "ar": {
        "Microphone": "ميكروفون",
        "Microphone:": "ميكروفون:",
        "Mute mic while dub plays": "كتم الميكروفون أثناء تشغيل الدبلجة",
        "Microphone mode: use headphones or a virtual output in Play dub to so the mic does not hear the dub.":
            "وضع الميكروفون: استخدم سماعات رأس أو مخرجاً افتراضياً في «تشغيل الدبلجة على» حتى لا يلتقط الميكروفون الدبلجة.",
    },
}
for _lang, _extra in _UI_EXTRA_T.items():
    UI_STRINGS.setdefault(_lang, {}).update(_extra)

for _lang, _vals in _INFO_T.items():
    UI_STRINGS.setdefault(_lang, {}).update(dict(zip(_INFO_EN, _vals)))

# ---------- updates info card (git source + portable release manifest) ----------
_UPDATES_TIP_EN = (
    "Checks for updates. Source git checkouts follow their current branch (git fetch/pull --ff-only when "
    "clean, then sync changed app files). Portable installs check the published release manifest, verify "
    "SHA-256, and stage app/runtime updates; models, config and outputs stay untouched. Auto-update does "
    "this at startup and every 4 hours; restart OpenDub to apply new code. Config: update_repo, "
    "update_manifest_url."
)
_UPDATES_TIP_T = {
    "es": "Comprueba si hay actualizaciones. Los checkouts git de origen siguen su rama actual (git fetch/pull --ff-only si está limpio y luego sincroniza los archivos cambiados de la app). Las instalaciones portables consultan el manifiesto de la release publicada, verifican SHA-256 y preparan actualizaciones de app/runtime; modelos, configuración y salidas no se tocan. Auto-actualizar lo hace al iniciar y cada 4 horas; reinicia OpenDub para aplicar el código nuevo. Config: update_repo, update_manifest_url.",
    "fr": "Vérifie les mises à jour. Les checkouts git source suivent leur branche actuelle (git fetch/pull --ff-only s'il est propre, puis synchronisation des fichiers d'app modifiés). Les installations portables consultent le manifeste de la release publiée, vérifient le SHA-256 et préparent les mises à jour app/runtime ; modèles, config et sorties restent intacts. Auto-update le fait au démarrage et toutes les 4 heures ; redémarrez OpenDub pour appliquer le nouveau code. Config : update_repo, update_manifest_url.",
    "de": "Prüft auf Updates. Git-Quellcheckouts folgen ihrem aktuellen Branch (git fetch/pull --ff-only, wenn sauber, dann geänderte App-Dateien synchronisieren). Portable-Installationen prüfen das veröffentlichte Release-Manifest, verifizieren SHA-256 und bereiten App/Runtime-Updates vor; Modelle, Config und Ausgaben bleiben unberührt. Auto-Update macht das beim Start und alle 4 Stunden; OpenDub neu starten, um neuen Code anzuwenden. Config: update_repo, update_manifest_url.",
    "it": "Controlla gli aggiornamenti. I checkout git sorgente seguono il loro branch attuale (git fetch/pull --ff-only se pulito, poi sincronizzazione dei file app modificati). Le installazioni portatili consultano il manifest della release pubblicata, verificano SHA-256 e preparano aggiornamenti app/runtime; modelli, config e output restano intatti. Auto-aggiorna lo fa all'avvio e ogni 4 ore; riavvia OpenDub per applicare il nuovo codice. Config: update_repo, update_manifest_url.",
    "pt": "Verifica atualizações. Checkouts git de origem seguem seu branch atual (git fetch/pull --ff-only quando limpo, depois sincroniza arquivos alterados do app). Instalações portáteis consultam o manifesto da release publicada, verificam SHA-256 e preparam atualizações de app/runtime; modelos, config e saídas ficam intactos. Atualização automática faz isso ao iniciar e a cada 4 horas; reinicie o OpenDub para aplicar o código novo. Config: update_repo, update_manifest_url.",
    "ru": "Проверяет обновления. Исходные git-репозитории следуют текущей ветке (git fetch/pull --ff-only, если чисто, затем синхронизация изменённых файлов приложения). Портативные установки проверяют опубликованный манифест релиза, сверяют SHA-256 и готовят обновления app/runtime; модели, конфиг и выводы не затрагиваются. Автообновление делает это при запуске и каждые 4 часа; перезапустите OpenDub, чтобы применить новый код. Конфиг: update_repo, update_manifest_url.",
    "ja": "アップデートを確認します。ソースの git チェックアウトは現在のブランチに従い（クリーンなら git fetch/pull --ff-only、その後変更されたアプリファイルを同期）、ポータブル版は公開リリースのマニフェストを取得して SHA-256 を検証し、アプリ/ランタイムの更新をステージします。モデル・設定・出力は変更しません。自動更新は起動時と 4 時間ごと。新しいコードは OpenDub の再起動後に有効です。設定: update_repo, update_manifest_url。",
    "ko": "업데이트를 확인합니다. 소스 git 체크아웃은 현재 브랜치를 따르며(깨끗할 때 git fetch/pull --ff-only 후 변경된 앱 파일 동기화), 포터블 설치는 공개 릴리스 매니페스트를 확인하고 SHA-256을 검증해 앱/런타임 업데이트를 준비합니다. 모델, 설정, 출력은 그대로 유지됩니다. 자동 업데이트는 시작 시와 4시간마다 실행되며 새 코드는 OpenDub 재시작 후 적용됩니다. 설정: update_repo, update_manifest_url.",
    "zh": "检查更新。源码 git 检出跟随当前分支（干净时执行 git fetch/pull --ff-only，然后同步修改的应用文件）；便携版检查已发布版本的清单、校验 SHA-256，并暂存应用/运行时更新；模型、配置和输出不受影响。自动更新在启动时及每 4 小时运行；重启 OpenDub 后新代码生效。配置：update_repo、update_manifest_url。",
    "ar": "يتحقق من التحديثات. مستودعات git المصدرية تتبع الفرع الحالي (git fetch/pull --ff-only عند نظافة المستودع ثم مزامنة ملفات التطبيق المتغيرة)؛ التثبيتات المحمولة تقرأ بيان الإصدار المنشور وتتحقق من SHA-256 وتجهّز تحديثات التطبيق/بيئة التشغيل؛ الطرازات والإعداد والمخرجات تبقى دون تغيير. التحديث التلقائي يفعل ذلك عند البدء وكل 4 ساعات؛ أعد تشغيل OpenDub لتطبيق الشيفرة الجديدة. الإعداد: update_repo، update_manifest_url.",
}
for _lang, _txt in _UPDATES_TIP_T.items():
    UI_STRINGS.setdefault(_lang, {})[_UPDATES_TIP_EN] = _txt

# ---------- voice/gender/diarization info cards: preserve original body + terse appendage ----------
_VOICE_BASE_EN = ("Presets and cloned reference clips work with every target language — "
                  "the spoken language follows Target language.")
_VOICE_BASE_T = {
    "es": "Los preajustes y los clips de referencia clonados funcionan con todos los idiomas de destino — el idioma hablado sigue al idioma de destino.",
    "fr": "Les préréglages et les clips de référence clonés fonctionnent avec toutes les langues cibles — la langue parlée suit la langue cible.",
    "de": "Voreinstellungen und geklonte Referenzclips funktionieren mit jeder Zielsprache — die gesprochene Sprache folgt der Zielsprache.",
    "it": "Preset e clip di riferimento clonati funzionano con tutte le lingue di destinazione — la lingua parlata segue la lingua di destinazione.",
    "pt": "Predefinições e clipes de referência clonados funcionam com todos os idiomas de destino — o idioma falado segue o idioma de destino.",
    "ru": "Пресеты и клонированные референс-клипы работают с любым целевым языком — язык речи задаётся целевым языком.",
    "ja": "プリセットやクローン参照クリップは全ターゲット言語で使用可能 — 話す言語はターゲット言語に従います。",
    "ko": "프리셋과 복제 참조 클립은 모든 대상 언어에서 작동 — 말하는 언어는 대상 언어를 따릅니다.",
    "zh": "预设和克隆参考片段适用于所有目标语言 — 说的语言由目标语言决定。",
    "ar": "الإعدادات والمقاطع المرجعية المستنسخة تعمل مع كل لغة هدف — اللغة المنطوقة تتبع لغة الهدف.",
}
for _lang, _txt in _VOICE_BASE_T.items():
    UI_STRINGS.setdefault(_lang, {})[_VOICE_BASE_EN] = _txt
_TIPS_APPEND = {
    "voice": (
        _VOICE_BASE_EN,
        "Realtime clone clones the live speaker: (unlimited live speakers) builds a fresh clone "
        "from every chunk; (up to 8 live speakers) locks one ~8 s profile per tracked speaker and "
        "turns diarization on; uncheck diarization for (1 live speaker), one shared ~8 s profile.",
        {
            "es": "El Clon en tiempo real clona al hablante en vivo: (hablantes en vivo ilimitados) crea un clon nuevo en cada fragmento; (hasta 8 hablantes en vivo) fija un perfil de ~8 s por hablante rastreado y activa la diarización; desactívala para (1 hablante en vivo), un perfil compartido de ~8 s.",
            "fr": "Le Clone en temps réel clone le locuteur en direct : (locuteurs en direct illimités) crée un clone frais pour chaque segment ; (jusqu'à 8 locuteurs en direct) verrouille un profil d'environ 8 s par locuteur suivi et active la diarisation ; désactivez-la pour (1 locuteur en direct), un profil partagé d'environ 8 s.",
            "de": "Der Echtzeit-Klon klont den Sprecher live: (unbegrenzt viele Live-Sprecher) erstellt für jeden Block einen frischen Klon; (bis zu 8 Live-Sprecher) sperrt ein Profil von ~8 s pro erkanntem Sprecher und aktiviert die Diarisierung; deaktivieren für (1 Live-Sprecher), ein gemeinsames Profil von ~8 s.",
            "it": "Il Clone in tempo reale clona il parlante dal vivo: (parlanti dal vivo illimitati) crea un clone fresco per ogni segmento; (fino a 8 parlanti dal vivo) blocca un profilo di ~8 s per parlante tracciato e attiva la diarizzazione; disattivala per (1 parlante dal vivo), un profilo condiviso di ~8 s.",
            "pt": "O Clone em tempo real clona o falante ao vivo: (falantes ao vivo ilimitados) cria um clone novo a cada trecho; (até 8 falantes ao vivo) trava um perfil de ~8 s por falante rastreado e ativa a diarização; desative-a para (1 falante ao vivo), um perfil compartilhado de ~8 s.",
            "ru": "Клон в реальном времени клонирует живого говорящего: (неограниченно живых говорящих) создаёт новый клон для каждого фрагмента; (до 8 живых говорящих) фиксирует профиль ~8 с на каждого отслеживаемого говорящего и включает диаризацию; отключите её для (1 живой говорящий) — один общий профиль ~8 с.",
            "ja": "リアルタイムクローンはライブ話者をクローン：（ライブ話者無制限）はチャンクごとに新しいクローンを作成、（最大8人のライブ話者）は追跡話者ごとに約8秒のプロフィールを固定し話者分離を有効にします。無効にすると（ライブ話者1人）の共有プロフィール約8秒になります。",
            "ko": "실시간 복제는 라이브 화자를 복제합니다: (무제한 라이브 화자)는 청크마다 새로 복제하고, (최대 8명 라이브 화자)는 추적 화자마다 약 8초 프로필을 고정하고 화자 분리를 켭니다. 끄면 (라이브 화자 1명)의 공유 프로필 약 8초가 됩니다.",
            "zh": "实时克隆克隆实时说话人：（无限实时说话人）每个片段重新克隆一次；（最多 8 位实时说话人）为每个追踪说话人锁定约 8 秒的声音档案并开启说话人分离；关闭后为（1 位实时说话人），共用一个约 8 秒的档案。",
            "ar": "الاستنساخ المباشر يستنسخ المتحدث الحي: (متحدثون مباشرون بلا حدود) ينشئ استنساخًا جديدًا لكل مقطع؛ (حتى 8 متحدثين مباشرين) يثبّت ملفًا صوتيًا لقرابة 8 ثوانٍ لكل متحدث متتبَّع ويفعّل تمييز المتحدثين؛ أوقفه لـ(متحدث مباشر واحد) بملف مشترك لقرابة 8 ثوانٍ.",
        },
    ),
    "gender": (
        "Per chunk, picks a male/female voice from the selected voice bank that matches the detected "
        "speaker; keeps your chosen voice if its gender fits.",
        "Ignored with Realtime clone.",
        {
            "es": "Se ignora con Clon en tiempo real.",
            "fr": "Ignorée avec Clone en temps réel.",
            "de": "Wird beim Echtzeit-Klon ignoriert.",
            "it": "Ignorata con Clone in tempo reale.",
            "pt": "Ignorada com Clone em tempo real.",
            "ru": "Игнорируется с Клоном в реальном времени.",
            "ja": "リアルタイムクローン時は無視されます。",
            "ko": "실시간 복제 시 무시됩니다.",
            "zh": "实时克隆时忽略。",
            "ar": "يُتجاهل مع الاستنساخ المباشر.",
        },
    ),
    "diar": (
        "Tracks speakers across the session with polyvoice and assigns each a different bank voice, "
        "gender-matched on first detection.",
        "With Realtime clone (up to 8 live speakers), each tracked speaker gets a locked live voice; "
        "uncertain chunks reuse the last voice. Disabled in unlimited mode.",
        {
            "es": "Con Clon en tiempo real (hasta 8 hablantes en vivo), cada hablante rastreado recibe una voz en vivo fijada; los fragmentos inciertos reutilizan la última voz. Desactivado en modo ilimitado.",
            "fr": "Avec Clone en temps réel (jusqu'à 8 locuteurs en direct), chaque locuteur suivi reçoit une voix en direct verrouillée ; les segments incertains réutilisent la dernière voix. Désactivé en mode illimité.",
            "de": "Beim Echtzeit-Klon (bis zu 8 Live-Sprecher) erhält jeder erkannte Sprecher eine gesperrte Live-Stimme; unsichere Blöcke nutzen die letzte Stimme weiter. Im Unlimited-Modus deaktiviert.",
            "it": "Con Clone in tempo reale (fino a 8 parlanti dal vivo) ogni parlante tracciato riceve una voce dal vivo bloccata; i segmenti incerti riusano l'ultima voce. Disattivato in modalità illimitata.",
            "pt": "Com Clone em tempo real (até 8 falantes ao vivo), cada falante rastreado recebe uma voz ao vivo travada; trechos incertos reutilizam a última voz. Desativado no modo ilimitado.",
            "ru": "С Клоном в реальном времени (до 8 живых говорящих) каждый отслеживаемый говорящий получает закреплённый живой голос; неуверенные фрагменты используют последний голос. Отключено в неограниченном режиме.",
            "ja": "リアルタイムクローン（最大8人のライブ話者）時は追跡話者ごとに固定ライブ音声。不確実なチャンクは直前の音声を再利用。無制限モードでは無効。",
            "ko": "실시간 복제(최대 8명 라이브 화자) 시 추적 화자마다 고정 라이브 음성이 주어지며 불확실한 청크는 마지막 음성을 재사용합니다. 무제한 모드에서는 비활성화됩니다.",
            "zh": "实时克隆（最多 8 位实时说话人）时每位追踪说话人获得锁定的实时声音；不确定片段沿用上一个声音。无限实时说话人模式下禁用。",
            "ar": "مع الاستنساخ المباشر (حتى 8 متحدثين مباشرين) يحصل كل متحدث متتبَّع على صوت مباشر مثبّت؛ المقاطع غير المؤكدة تعيد استخدام آخر صوت. معطّل في الوضع غير المحدود.",
        },
    ),
}
_TIPS_FULL_EN = {}
for _key, (_base_en, _suffix_en, _tr) in _TIPS_APPEND.items():
    _full_en = _base_en + " " + _suffix_en
    _TIPS_FULL_EN[_key] = _full_en
    for _lang, _suffix in _tr.items():
        _base = UI_STRINGS.get(_lang, {}).get(_base_en) or _base_en
        UI_STRINGS.setdefault(_lang, {})[_full_en] = _base + " " + _suffix

# ---------- Changelog button ----------
_CHANGELOG_T = {
    "es": "Historial de cambios",
    "fr": "Journal des modifications",
    "de": "Änderungsprotokoll",
    "it": "Registro modifiche",
    "pt": "Registro de alterações",
    "ru": "Список изменений",
    "ja": "変更履歴",
    "ko": "변경 내역",
    "zh": "更新日志",
    "ar": "سجل التغييرات",
}
for _lang, _txt in _CHANGELOG_T.items():
    UI_STRINGS.setdefault(_lang, {})["Changelog"] = _txt

# ---------- Clear voices button + info card ----------
_CLEAR_VOICES_EN = (
    "Realtime clone only: discards the current live voice profiles (and diarization speaker IDs) so the "
    "next chunks rebuild voices from fresh speech. Use when a wrong voice gets locked."
)
_CLEAR_VOICES_BTN = {
    "es": "Borrar voces",
    "fr": "Effacer les voix",
    "de": "Stimmen löschen",
    "it": "Cancella voci",
    "pt": "Limpar vozes",
    "ru": "Сбросить голоса",
    "ja": "音声をクリア",
    "ko": "음성 지우기",
    "zh": "清除声音",
    "ar": "مسح الأصوات",
}
_CLEAR_VOICES_T = {
    "es": "Solo Clon en tiempo real: descarta los perfiles de voz en vivo actuales (y los ID de hablante de la diarización) para que los siguientes fragmentos reconstruyan las voces desde audio nuevo. Úsalo si se fijó una voz incorrecta.",
    "fr": "Clone en temps réel uniquement : supprime les profils de voix en direct actuels (et les ID de locuteur de la diarisation) pour que les segments suivants reconstruisent les voix à partir d'audio frais. À utiliser si une mauvaise voix s'est verrouillée.",
    "de": "Nur Echtzeit-Klon: verwirft die aktuellen Live-Stimmprofile (und die Sprecher-IDs der Diarisierung), damit die nächsten Blöcke Stimmen aus neuem Audio aufbauen. Nutzen, wenn eine falsche Stimme festgeschrieben wurde.",
    "it": "Solo Clone in tempo reale: scarta i profili vocali dal vivo attuali (e gli ID parlante della diarizzazione) così i segmenti successivi ricostruiscono le voci da audio nuovo. Usalo se si è bloccata una voce sbagliata.",
    "pt": "Somente Clone em tempo real: descarta os perfis de voz ao vivo atuais (e os IDs de falante da diarização) para que os próximos trechos reconstruam as vozes a partir de áudio novo. Use se uma voz errada ficou travada.",
    "ru": "Только Клон в реальном времени: сбрасывает текущие живые профили голоса (и ID говорящих диаризации), чтобы следующие фрагменты построили голоса заново из нового звука. Используйте, если закрепился неверный голос.",
    "ja": "リアルタイムクローン専用：現在のライブ音声プロファイル（および話者分離の話者 ID）を破棄し、次のチャンクから新しい音声で声を作り直します。誤った声が固定されたときに使用。",
    "ko": "실시간 복제 전용: 현재 라이브 음성 프로필(및 화자 분리 화자 ID)을 버리고 다음 청크부터 새 음성으로 다시 만듭니다. 잘못된 음성이 고정됐을 때 사용하세요.",
    "zh": "仅实时克隆：丢弃当前实时声音档案（及说话人分离的说话人 ID），让后续片段用新语音重建声音。用于错误声音被锁定时。",
    "ar": "للاستنساخ المباشر فقط: يتخلّص من ملفات الصوت المباشرة الحالية (ومعرّفات المتحدثين من تمييز المتحدثين) لإعادة بناء الأصوات من صوت جديد في المقاطع التالية. استخدمه إذا ثُبّت صوت خاطئ.",
}
for _lang, _txt in _CLEAR_VOICES_BTN.items():
    UI_STRINGS.setdefault(_lang, {})["Clear voices"] = _txt
    UI_STRINGS.setdefault(_lang, {})[_CLEAR_VOICES_EN] = _CLEAR_VOICES_T[_lang]

# ---------- Auto-reset voices option + info card ----------
_AUTO_RESET_EN = (
    "Realtime clone (1 live speaker / up to 8 live speakers) only: automatically resets live voice "
    "profiles and diarization speaker IDs every set number of seconds while dubbing, so the next "
    "chunks rebuild voices from fresh speech instead of keeping a locked voice. Same effect as Clear voices."
)
_AUTO_RESET_LABEL = {
    "es": "Restablecer voces automáticamente cada",
    "fr": "Réinitialiser automatiquement les voix toutes les",
    "de": "Stimmen automatisch zurücksetzen alle",
    "it": "Reimposta voci automaticamente ogni",
    "pt": "Redefinir vozes automaticamente a cada",
    "ru": "Автосброс голосов каждые",
    "ja": "音声を自動リセット（間隔）",
    "ko": "음성 자동 초기화 간격",
    "zh": "自动重置声音间隔",
    "ar": "إعادة ضبط الأصوات تلقائيًا كل",
}
_AUTO_RESET_T = {
    "es": "Solo Clon en tiempo real (1 hablante en vivo / hasta 8 hablantes en vivo): restablece automáticamente los perfiles de voz en vivo y los ID de hablante de la diarización cada cierto número de segundos durante el doblaje, para que los siguientes fragmentos reconstruyan las voces desde audio nuevo en lugar de mantener una voz fijada. Igual que Borrar voces.",
    "fr": "Clone en temps réel (1 locuteur en direct / jusqu'à 8 locuteurs en direct) uniquement : réinitialise automatiquement les profils de voix en direct et les ID de locuteur de la diarisation toutes les N secondes pendant le doublage, afin que les segments suivants reconstruisent les voix à partir d'audio frais au lieu de garder une voix verrouillée. Identique à Effacer les voix.",
    "de": "Nur Echtzeit-Klon (1 Live-Sprecher / bis zu 8 Live-Sprecher): setzt während des Dubbings alle eingestellten Sekunden automatisch die Live-Stimmprofile und die Sprecher-IDs der Diarisierung zurück, damit die nächsten Blöcke Stimmen aus neuem Audio aufbauen, statt eine festgeschriebene Stimme zu behalten. Wie Stimmen löschen.",
    "it": "Solo Clone in tempo reale (1 parlante dal vivo / fino a 8 parlanti dal vivo): reimposta automaticamente i profili vocali dal vivo e gli ID parlante della diarizzazione ogni N secondi durante il doppiaggio, così i segmenti successivi ricostruiscono le voci da audio nuovo invece di mantenere una voce bloccata. Come Cancella voci.",
    "pt": "Somente Clone em tempo real (1 falante ao vivo / até 8 falantes ao vivo): redefine automaticamente os perfis de voz ao vivo e os IDs de falante da diarização a cada número definido de segundos durante a dublagem, para que os próximos trechos reconstruam as vozes a partir de áudio novo em vez de manter uma voz travada. Igual a Limpar vozes.",
    "ru": "Только Клон в реальном времени (1 живой говорящий / до 8 живых говорящих): во время дубляжа автоматически сбрасывает живые профили голоса и ID говорящих диаризации каждые заданные секунды, чтобы следующие фрагменты построили голоса заново из нового звука, а не сохраняли закреплённый голос. То же, что Сбросить голоса.",
    "ja": "リアルタイムクローン（ライブ話者1人 / 最大8人のライブ話者）専用：ダブ中に設定した秒数ごとに、ライブ音声プロファイルと話者分離の話者 ID を自動でリセットし、固定された声を保ち続けずに次のチャンクから新しい音声で声を作り直します。「音声をクリア」と同じ動作。",
    "ko": "실시간 복제(라이브 화자 1명 / 최대 8명 라이브 화자) 전용: 더빙 중 설정한 초마다 라이브 음성 프로필과 화자 분리 화자 ID를 자동으로 초기화하여, 고정된 음성을 유지하지 않고 다음 청크부터 새 음성으로 다시 만듭니다. '음성 지우기'와 동일.",
    "zh": "仅实时克隆（1 位实时说话人 / 最多 8 位实时说话人）：配音时每隔设定的秒数自动重置实时声音档案和说话人分离的说话人 ID，让后续片段用新语音重建声音，而不是保留已锁定的声音。等同于“清除声音”。",
    "ar": "للاستنساخ المباشر (متحدث مباشر واحد / حتى 8 متحدثين مباشرين) فقط: يعيد ضبط ملفات الصوت المباشرة ومعرّفات المتحدثين من تمييز المتحدثين تلقائيًا كل عدد محدد من الثواني أثناء الدبلجة، لإعادة بناء الأصوات من صوت جديد في المقاطع التالية بدل الإبقاء على صوت مثبّت. مثل مسح الأصوات.",
}
for _lang, _txt in _AUTO_RESET_LABEL.items():
    UI_STRINGS.setdefault(_lang, {})["Auto-reset voices every"] = _txt
    UI_STRINGS.setdefault(_lang, {})[_AUTO_RESET_EN] = _AUTO_RESET_T[_lang]

# ---------- Graceful reset option + info card ----------
_GRACEFUL_RESET_EN = (
    "With diarization: when the auto-reset interval expires, waits for the tracked speaker "
    "to change before resetting voices, so the current speaker is not cut mid-turn. Without "
    "diarization (no speaker-change detection), falls back to the timed reset."
)
_GRACEFUL_RESET_LABEL = {
    "es": "Reinicio suave",
    "fr": "Réinitialisation progressive",
    "de": "Sanfter Reset",
    "it": "Reset graduale",
    "pt": "Redefinição suave",
    "ru": "Мягкий сброс",
    "ja": "段階的リセット",
    "ko": "완만한 초기화",
    "zh": "平滑重置",
    "ar": "إعادة ضبط سلسة",
}
_GRACEFUL_RESET_T = {
    "es": "Con diarización: cuando vence el intervalo de reinicio automático, espera a que cambie el hablante rastreado antes de restablecer las voces, para no cortar al hablante actual a mitad de turno. Sin diarización (no hay detección de cambio de hablante), vuelve al reinicio por tiempo.",
    "fr": "Avec la diarisation : lorsque l'intervalle de réinitialisation automatique expire, attend un changement de locuteur suivi avant de réinitialiser les voix, pour ne pas couper le locuteur en cours de tour. Sans diarisation (pas de détection de changement), revient à la réinitialisation minutée.",
    "de": "Mit Diarisierung: wartet nach Ablauf des Auto-Reset-Intervalls auf einen Sprecherwechsel, bevor die Stimmen zurückgesetzt werden, damit der aktuelle Sprecher nicht mitten im Satz wechselt. Ohne Diarisierung (keine Sprecherwechsel-Erkennung) greift der zeitgesteuerte Reset.",
    "it": "Con diarizzazione: allo scadere dell'intervallo di reset automatico attende un cambio di parlante prima di reimpostare le voci, per non interrompere il parlante attuale. Senza diarizzazione (nessun rilevamento del cambio) torna al reset a tempo.",
    "pt": "Com diarização: quando o intervalo de redefinição automática expira, espera pela mudança do falante rastreado antes de redefinir as vozes, para não cortar o falante atual. Sem diarização (sem detecção de mudança) volta à redefinição por tempo.",
    "ru": "С диаризацией: после срабатывания интервала автосброса ждёт смены отслеживаемого говорящего перед сбросом голосов, чтобы не обрывать текущего говорящего. Без диаризации (нет определения смены) используется сброс по таймеру.",
    "ja": "話者分離オン時：自動リセットの間隔が過ぎた後、追跡話者が切り替わるまで声のリセットを待ち、話し途中で声が変わらないようにします。話者分離オフ時（切り替え検出なし）は時間ベースのリセットになります。",
    "ko": "화자 분리 켜짐: 자동 초기화 간격이 지나면 추적 화자가 바뀔 때까지 음성 초기화를 기다려 말하는 도중에 음성이 바뀌지 않게 합니다. 화자 분리 꺼짐(전환 감지 없음)에서는 시간 기반 초기화로 동작합니다.",
    "zh": "开启说话人分离：自动重置间隔到期后，等待被追踪的说话人发生变化再重置声音，避免打断当前说话人。关闭说话人分离（无说话人变化检测）时退回定时重置。",
    "ar": "مع تمييز المتحدثين: عند انتهاء فترة إعادة الضبط التلقائية ينتظر تغيّر المتحدث المتتبَّع قبل إعادة ضبط الأصوات، حتى لا يُقطع المتحدث الحالي في منتصف حديثه. دون تمييز المتحدثين (لا يوجد كشف لتغيّر المتحدث) يعود إلى إعادة الضبط بالتوقيت.",
}
for _lang, _txt in _GRACEFUL_RESET_LABEL.items():
    UI_STRINGS.setdefault(_lang, {})["Graceful reset"] = _txt
    UI_STRINGS.setdefault(_lang, {})[_GRACEFUL_RESET_EN] = _GRACEFUL_RESET_T[_lang]

# ---------- Restart Now? dialog + Restart now button ----------
_RESTART_TITLE = "Restart Now?"
_RESTART_MSG = "OpenDub has been updated. Restart now to use the new version?"
_RESTART_T = {
    "es": ("¿Reiniciar ahora?", "OpenDub se ha actualizado. ¿Reiniciar ahora para usar la nueva versión?", "Sí", "No", "Reiniciar ahora"),
    "fr": ("Redémarrer maintenant ?", "OpenDub a été mis à jour. Redémarrer maintenant pour utiliser la nouvelle version ?", "Oui", "Non", "Redémarrer maintenant"),
    "de": ("Jetzt neu starten?", "OpenDub wurde aktualisiert. Jetzt neu starten, um die neue Version zu verwenden?", "Ja", "Nein", "Jetzt neu starten"),
    "it": ("Riavviare ora?", "OpenDub è stato aggiornato. Riavviare ora per usare la nuova versione?", "Sì", "No", "Riavvia ora"),
    "pt": ("Reiniciar agora?", "O OpenDub foi atualizado. Reiniciar agora para usar a nova versão?", "Sim", "Não", "Reiniciar agora"),
    "ru": ("Перезапустить сейчас?", "OpenDub обновлён. Перезапустить сейчас, чтобы использовать новую версию?", "Да", "Нет", "Перезапустить сейчас"),
    "ja": ("今すぐ再起動しますか？", "OpenDub が更新されました。今すぐ再起動して新しいバージョンを使いますか？", "はい", "いいえ", "今すぐ再起動"),
    "ko": ("지금 재시작할까요?", "OpenDub이 업데이트되었습니다. 지금 재시작하여 새 버전을 사용할까요?", "예", "아니요", "지금 재시작"),
    "zh": ("立即重启？", "OpenDub 已更新。立即重启以使用新版本吗？", "是", "否", "立即重启"),
    "ar": ("إعادة التشغيل الآن؟", "تم تحديث OpenDub. هل تريد إعادة التشغيل الآن لاستخدام الإصدار الجديد؟", "نعم", "لا", "إعادة التشغيل الآن"),
}
for _lang, (_title, _msg, _yes, _no, _btn) in _RESTART_T.items():
    UI_STRINGS.setdefault(_lang, {}).update({
        _RESTART_TITLE: _title, _RESTART_MSG: _msg, "Yes": _yes, "No": _no, "Restart now": _btn,
    })

# ---------- Log to file option + info card ----------
_LOGFILE_EN = (
    "Writes the session log (everything shown in the log box plus startup/build info) to "
    "logs/OpenDub-v<version>-YYYYMMDD-HHMMSS.log inside the app folder. Keeps the latest "
    "30 session logs. Off by default; enabling it also saves the current session so far. "
    "No audio or API keys are written."
)
_LOGFILE_T = {
    "es": ("Registrar en archivo", "Escribe el registro de la sesión (todo lo mostrado en el cuadro de registro más la información de inicio/compilación) en logs/OpenDub-v<version>-YYYYMMDD-HHMMSS.log dentro de la carpeta de la aplicación. Conserva los últimos 30 registros de sesión. Desactivado por defecto; activarlo también guarda la sesión actual hasta el momento. No se escriben audio ni claves de API."),
    "fr": ("Journaliser dans un fichier", "Écrit le journal de la session (tout ce qui s'affiche dans la zone de journal plus les infos de démarrage/compilation) dans logs/OpenDub-v<version>-YYYYMMDD-HHMMSS.log dans le dossier de l'application. Conserve les 30 derniers journaux de session. Désactivé par défaut ; l'activer enregistre aussi la session en cours jusqu'à présent. Aucun audio ni clé d'API n'est écrit."),
    "de": ("In Datei protokollieren", "Schreibt das Sitzungsprotokoll (alles im Protokollfeld plus Start-/Build-Informationen) in logs/OpenDub-v<version>-YYYYMMDD-HHMMSS.log im App-Ordner. Behält die letzten 30 Sitzungsprotokolle. Standardmäßig aus; beim Aktivieren wird auch die bisherige aktuelle Sitzung gespeichert. Keine Audiodaten oder API-Schlüssel werden geschrieben."),
    "it": ("Registra su file", "Scrive il registro della sessione (tutto ciò che appare nella casella registro più le informazioni di avvio/build) in logs/OpenDub-v<version>-YYYYMMDD-HHMMSS.log nella cartella dell'app. Mantiene gli ultimi 30 registri di sessione. Disattivato per impostazione predefinita; attivandolo salva anche la sessione corrente finora. Non vengono scritti audio né chiavi API."),
    "pt": ("Registrar em arquivo", "Grava o registro da sessão (tudo o que aparece na caixa de registro mais as informações de inicialização/build) em logs/OpenDub-v<version>-YYYYMMDD-HHMMSS.log na pasta do aplicativo. Mantém os 30 registros de sessão mais recentes. Desativado por padrão; ativá-lo também salva a sessão atual até agora. Nenhum áudio ou chave de API é gravado."),
    "ru": ("Записывать в файл", "Записывает журнал сеанса (всё, что отображается в поле журнала, плюс сведения о запуске/сборке) в logs/OpenDub-v<version>-YYYYMMDD-HHMMSS.log в папке приложения. Хранит последние 30 журналов сеансов. По умолчанию выключено; при включении сохраняется и текущий сеанс. Аудио и API-ключи не записываются."),
    "ja": ("ファイルにログを保存", "セッションログ（ログ欄に表示されるすべての内容と起動/ビルド情報）をアプリフォルダー内の logs/OpenDub-v<version>-YYYYMMDD-HHMMSS.log に書き込みます。最新 30 セッション分を保持します。既定ではオフ。オンにすると現在のセッションのこれまでのログも保存されます。音声や API キーは書き込みません。"),
    "ko": ("파일에 로그 저장", "세션 로그(로그 상자에 표시되는 모든 내용과 시작/빌드 정보)를 앱 폴더의 logs/OpenDub-v<version>-YYYYMMDD-HHMMSS.log에 기록합니다. 최근 세션 로그 30개를 유지합니다. 기본적으로 꺼져 있으며, 켜면 현재 세션의 지금까지 로그도 저장됩니다. 오디오나 API 키는 기록하지 않습니다."),
    "zh": ("记录到文件", "将会话日志（日志框中显示的所有内容以及启动/构建信息）写入应用文件夹中的 logs/OpenDub-v<version>-YYYYMMDD-HHMMSS.log。保留最近 30 个会话日志。默认关闭；开启时也会保存当前会话到目前为止的日志。不会写入音频或 API 密钥。"),
    "ar": ("حفظ السجل في ملف", "يكتب سجل الجلسة (كل ما يظهر في مربع السجل بالإضافة إلى معلومات البدء/البناء) في logs/OpenDub-v<version>-YYYYMMDD-HHMMSS.log داخل مجلد التطبيق. يحتفظ بآخر 30 سجل جلسة. معطّل افتراضيًا؛ وتفعيله يحفظ أيضًا الجلسة الحالية حتى الآن. لا تُكتب أي تسجيلات صوتية أو مفاتيح API."),
}
for _lang, (_lbl, _body) in _LOGFILE_T.items():
    UI_STRINGS.setdefault(_lang, {}).update({"Log to file": _lbl, _LOGFILE_EN: _body})

# ---------- Ramp up option + info card ----------
_RAMPUP_EN = (
    "Fresh dubs begin with shorter max-cut chunks for faster first sound, adapted to "
    "Max chunk and Silence gap: about 30% of Max chunk, then ×1.5 steps (at most 3), "
    "then Max chunk (12 s and 15 s chunks add one extra 80% step) — e.g. 9 s / 2 s gives "
    "2.7 → 4.1 → 6.1 → 9.0 s. The ramp restarts after Clear voices and auto-resets. "
    "Pause-ended chunks are unaffected. Applies on the next dub."
)
_RAMPUP_T = {
    "es": ("Arranque progresivo", "Los doblajes nuevos empiezan con fragmentos máximos más cortos para que el primer sonido llegue antes, adaptados a Fragmento máximo y Pausa de silencio: ~30 % del máximo, luego pasos ×1.5 (como máximo 3; los fragmentos de 12 s y 15 s añaden un paso extra del 80 %) y después el máximo — p. ej. 9 s / 2 s da 2.7 → 4.1 → 6.1 → 9.0 s. El arranque se reinicia tras Borrar voces y los reinicios automáticos. Los fragmentos cerrados por pausa no cambian. Se aplica en el próximo doblaje."),
    "fr": ("Montée en charge", "Les nouveaux doublages commencent par des segments max plus courts pour un premier son plus rapide, adaptés à Segment max et Silence : ~30 % du max, puis paliers ×1,5 (3 max ; les segments de 12 s et 15 s ajoutent un palier supplémentaire à 80 %), puis le max — ex. 9 s / 2 s donne 2,7 → 4,1 → 6,1 → 9,0 s. La montée en charge redémarre après Effacer les voix et les réinitialisations automatiques. Les segments terminés par une pause ne changent pas. S'applique au prochain doublage."),
    "de": ("Sanfter Start", "Neue Dubs starten mit kürzeren Maximalblöcken für schnelleren ersten Ton, angepasst an Max. Block und Stille-Pause: ~30 % des Maximums, dann ×1,5-Schritte (max. 3; 12-s- und 15-s-Blöcke erhalten einen zusätzlichen 80-%-Schritt), dann das Maximum — z. B. 9 s / 2 s ergibt 2,7 → 4,1 → 6,1 → 9,0 s. Der Sanftstart beginnt nach Stimmen löschen und automatischen Zurücksetzungen von vorn. Durch Pausen beendete Blöcke bleiben unverändert. Gilt ab dem nächsten Dub."),
    "it": ("Avvio progressivo", "I nuovi doppiaggi iniziano con blocchi massimi più corti per un primo suono più rapido, adattati a Blocco massimo e Pausa silenzio: ~30% del massimo, poi passi ×1,5 (max 3; i blocchi da 12 s e 15 s aggiungono un passaggio extra all'80%), poi il massimo — es. 9 s / 2 s dà 2,7 → 4,1 → 6,1 → 9,0 s. L'avvio progressivo riparte dopo Cancella voci e i riavvii automatici. I blocchi chiusi da pausa non cambiano. Si applica al prossimo doppiaggio."),
    "pt": ("Aumento gradual", "Novas dublagens começam com blocos máximos mais curtos para o primeiro som sair antes, adaptados a Bloco máximo e Pausa de silêncio: ~30% do máximo, depois passos ×1,5 (máx. 3; blocos de 12 s e 15 s ganham um passo extra de 80%), depois o máximo — ex.: 9 s / 2 s gera 2,7 → 4,1 → 6,1 → 9,0 s. O aumento gradual recomeça após Limpar vozes e redefinições automáticas. Blocos encerrados por pausa não mudam. Aplica-se na próxima dublagem."),
    "ru": ("Плавный разгон", "Новые дубляжи начинают с более коротких максимальных фрагментов для более быстрого первого звука, с учётом Макс. фрагмента и Паузы тишины: ~30 % максимума, затем шаги ×1,5 (не более 3; для блоков 12 и 15 с добавляется дополнительный шаг 80 %), затем максимум — например, 9 с / 2 с даёт 2,7 → 4,1 → 6,1 → 9,0 с. Разгон начинается заново после Сбросить голоса и автосбросов. Фрагменты, завершённые паузой, не меняются. Применяется со следующего дубляжа."),
    "ja": ("ランプアップ", "新しいダブでは最初の音を早く出すため、最大チャンクと無音ギャップに合わせて短い最大長から開始します：最大の約30%、次に×1.5刻み（最大3回。12秒・15秒のチャンクには80%の追加ステップあり）、その後は最大 — 例：9秒/2秒なら2.7→4.1→6.1→9.0秒。音声をクリアや自動リセットの後はランプアップが最初からやり直されます。無音で区切られたチャンクは変わりません。次回のダブから適用。"),
    "ko": ("점진적 확대", "새 더빙은 첫 소리를 빠르게 내기 위해 최대 청크와 무음 간격에 맞춰 짧은 최대 길이로 시작합니다: 최대의 약 30%, 다음 ×1.5 단계(최대 3회; 12초·15초 청크에는 80% 추가 단계 적용), 그 후 최대 — 예: 9초/2초 → 2.7→4.1→6.1→9.0초. 음성 지우기 및 자동 초기화 후에는 점진적 확대가 다시 시작됩니다. 무음으로 끝난 청크는 그대로입니다. 다음 더빙부터 적용."),
    "zh": ("渐进启动", "新配音会从较短的最大片段开始以便更快出声，并按最大片段与静音间隔自适应：约最大值的 30%，随后 ×1.5 递增（最多 3 次；12 秒和 15 秒片段额外增加一个 80% 台阶），然后到最大值——例如 9 秒 / 2 秒得到 2.7 → 4.1 → 6.1 → 9.0 秒。清除声音和自动重置后，渐进启动会重新开始。由停顿结束的片段不受影响。下次配音生效。"),
    "ar": ("بدء تدريجي", "تبدأ الدبلجات الجديدة بمقاطع قصوى أقصر لظهور الصوت الأول أسرع، متكيفة مع الحد الأقصى للمقطع وفجوة الصمت: نحو 30% من الحد الأقصى، ثم خطوات ×1.5 (3 كحد أقصى؛ المقاطع 12 و15 ث تحصل على خطوة إضافية 80%)، ثم الحد الأقصى — مثلاً 9 ث / 2 ث تعطي 2.7 → 4.1 → 6.1 → 9.0 ث. يُعاد بدء التدريج بعد مسح الأصوات وإعادة التعيين التلقائية. المقاطع المنتهية بوقفة لا تتغير. يُطبَق في الدبلجة التالية."),
}
for _lang, (_lbl, _body) in _RAMPUP_T.items():
    UI_STRINGS.setdefault(_lang, {}).update({"Ramp up": _lbl, _RAMPUP_EN: _body})

# ---------- Post Silence option + info card ----------
_AFTER_MUSIC_EN = (
    "Requires Ramp up. When checked, Ramp up restarts after a period without detected speech — "
    "including silence or music-only audio (5 s or more), or a chunk skipped as no-speech — so "
    "speech resuming after a silence/no-speech gap starts again with short fresh chunks (e.g. "
    "2.7 → 4.1 → 6.1 → 9.0 s). Uncheck to keep the current chunk limit across silence/no-speech "
    "gaps. Applies live."
)
_AFTER_MUSIC_T = {
    "es": ("Tras silencio",
           "Requiere Arranque progresivo. Si está marcada, el arranque progresivo se reinicia tras un periodo sin voz detectada —incluido silencio o audio solo musical (5 s o más), o un fragmento omitido por no contener voz—, de modo que al volver la voz tras una pausa sin voz se empieza de nuevo con fragmentos cortos (p. ej. 2.7 → 4.1 → 6.1 → 9.0 s). Desmárcala para mantener el límite actual durante silencios/pausas sin voz. Se aplica en vivo."),
    "fr": ("Après silence",
           "Nécessite Montée en charge. Si coché, la montée en charge redémarre après une période sans parole détectée — y compris silence ou audio musical seul (5 s ou plus), ou un segment ignoré faute de parole — afin que la reprise après une pause sans parole recommence par des segments courts (ex. 2,7 → 4,1 → 6,1 → 9,0 s). Décochez pour conserver la limite actuelle pendant les silences/pauses sans parole. S'applique en direct."),
    "de": ("Nach Stille",
           "Benötigt Sanfter Start. Wenn aktiviert, beginnt der Sanftstart nach einer Phase ohne erkannte Sprache neu — einschließlich Stille oder reiner Musik (5 s oder mehr) oder eines als sprachlos übersprungenen Blocks — sodass Sprache nach einer Sprachpause wieder mit kurzen frischen Blöcken startet (z. B. 2,7 → 4,1 → 6,1 → 9,0 s). Deaktivieren, um das aktuelle Blocklimit über Stille-/Sprachpausen hinweg zu behalten. Gilt live."),
    "it": ("Dopo silenzio",
           "Richiede Avvio progressivo. Se selezionato, l'avvio progressivo riparte dopo un periodo senza parlato rilevato — inclusi silenzio o solo musica (5 s o più), o un blocco saltato perché senza voce — così quando la voce riprende dopo una pausa senza voce si ricomincia con blocchi brevi (es. 2,7 → 4,1 → 6,1 → 9,0 s). Deseleziona per mantenere il limite attuale attraverso silenzi/pause senza voce. Si applica in tempo reale."),
    "pt": ("Pós-silêncio",
           "Requer Aumento gradual. Se marcado, o aumento gradual recomeça após um período sem fala detectada — incluindo silêncio ou áudio só de música (5 s ou mais), ou um bloco ignorado por não ter fala — para que a fala, ao voltar depois de uma pausa sem fala, comece de novo com blocos curtos (ex.: 2,7 → 4,1 → 6,1 → 9,0 s). Desmarque para manter o limite atual durante silêncios/pausas sem fala. Aplica-se ao vivo."),
    "ru": ("После тишины",
           "Требует Плавный разгон. Если включено, разгон начинается заново после периода без обнаруженной речи — включая тишину или только музыку (5 с и более) либо фрагмент, пропущенный как без речи, — чтобы после паузы без речи речь снова начиналась с коротких свежих фрагментов (напр., 2,7 → 4,1 → 6,1 → 9,0 с). Снимите флажок, чтобы сохранять текущий лимит на протяжении тишины/пауз без речи. Применяется в реальном времени."),
    "ja": ("無音の後",
           "「ランプアップ」が必要です。チェックすると、検出された発話がない期間 — 無音や音楽のみの音声（5 秒以上）、または発話なしとしてスキップされたチャンク — の後にランプアップが再開され、無音・発話なしの後で話し声が戻ると短いチャンクから新しく始まります（例：2.7 → 4.1 → 6.1 → 9.0 秒）。無音/発話なしの区間をまたいで現在のチャンク上限を維持するにはオフにしてください。ライブで適用されます。"),
    "ko": ("무음 후",
           "점진적 확대가 필요합니다. 선택하면 감지된 음성이 없는 기간 — 무음 또는 음악만 있는 오디오(5초 이상), 또는 음성 없음으로 건너뛴 청크 — 후에 점진적 확대가 다시 시작되어 무음/무발화 뒤에 음성이 돌아오면 짧은 청크부터 새로 시작합니다(예: 2.7 → 4.1 → 6.1 → 9.0초). 무음/무발화 구간을 넘어 현재 청크 제한을 유지하려면 끄세요. 실시간 적용됩니다."),
    "zh": ("静音之后",
           "需要渐进启动。勾选后，在检测不到语音的时段——包括静音或纯音乐（5 秒或以上），或被判定为无语音而跳过的片段——之后渐进启动会重新开始，因此静音/无语音后语音恢复时会重新从较短片段开始（例如 2.7 → 4.1 → 6.1 → 9.0 秒）。取消勾选则跨静音/无语音间隔保持当前片段上限。实时生效。"),
    "ar": ("بعد الصمت",
           "يتطلب بدء تدريجي. عند التحديد، يُعاد بدء التدريج بعد فترة بلا كلام مكتشف — بما فيها الصمت أو الموسيقى فقط (5 ث أو أكثر)، أو مقطع تم تخطيه لعدم وجود كلام — بحيث يبدأ الكلام مجددًا بمقاطع قصيرة بعد الصمت/انقطاع الكلام (مثل 2.7 ← 4.1 ← 6.1 ← 9.0 ث). ألغِ التحديد للحفاظ على الحد الحالي عبر فترات الصمت/انقطاع الكلام. يُطبَق مباشرةً."),
}
for _lang, (_lbl, _body) in _AFTER_MUSIC_T.items():
    UI_STRINGS.setdefault(_lang, {}).update({"Post Silence": _lbl, _AFTER_MUSIC_EN: _body})

# ---------- Overlap (s) option + info card ----------
_OVERLAP_EN = (
    "Audio carried from a max-cut chunk into the next chunk so words split at the boundary "
    "can complete (0.1–0.85 s, default 0.3). Uncheck to disable overlap. Larger overlap helps "
    "clipped words but adds more repeated boundary audio/text; pause-ended chunks are not "
    "overlapped. Applies live from the next boundary; changing it clears the pending overlap tail."
)
_OVERLAP_T = {
    "es": ("Solape (s):", "Audio que se arrastra de un fragmento cortado por máximo al siguiente para que se completen las palabras divididas en el límite (0.1–0.85 s, predeterminado 0.3). Desmárcalo para desactivar el solape. Más solape ayuda con palabras cortadas pero añade audio/texto repetido en el límite; los fragmentos terminados por pausa no se solapan. Se aplica en vivo desde el siguiente límite; cambiarlo borra el solape pendiente."),
    "fr": ("Chevauchement (s) :", "Audio repris d'un segment coupé au maximum dans le segment suivant pour compléter les mots coupés à la limite (0,1–0,85 s, par défaut 0,3). Décochez pour désactiver le chevauchement. Un chevauchement plus grand aide les mots coupés mais ajoute de l'audio/texte répété ; les segments terminés par une pause ne sont pas chevauchés. S'applique en direct dès la limite suivante ; le modifier efface le chevauchement en attente."),
    "de": ("Überlappung (s):", "Audio, das von einem maximal gekürzten Block in den nächsten übernommen wird, damit an der Grenze geteilte Wörter vollständig werden (0,1–0,85 s, Standard 0,3). Abwählen, um die Überlappung zu deaktivieren. Mehr Überlappung hilft bei abgeschnittenen Wörtern, fügt aber mehr wiederholtes Audio/Text an der Grenze hinzu; durch Pausen beendete Blöcke werden nicht überlappt. Gilt live ab der nächsten Grenze; eine Änderung verwirft den ausstehenden Überlapp."),
    "it": ("Sovrapposizione (s):", "Audio trasportato da un blocco tagliato al massimo al successivo per completare le parole divise al confine (0,1–0,85 s, predefinito 0,3). Deseleziona per disattivare la sovrapposizione. Una sovrapposizione maggiore aiuta le parole tagliate ma aggiunge audio/testo ripetuto; i blocchi chiusi da pausa non vengono sovrapposti. Si applica in tempo reale dal confine successivo; cambiarlo azzera la sovrapposizione in sospeso."),
    "pt": ("Sobreposição (s):", "Áudio levado de um bloco cortado no máximo para o próximo para completar palavras divididas na fronteira (0,1–0,85 s, padrão 0,3). Desmarque para desativar a sobreposição. Mais sobreposição ajuda palavras cortadas mas adiciona áudio/texto repetido; blocos encerrados por pausa não têm sobreposição. Aplica-se ao vivo a partir da próxima fronteira; alterá-lo limpa a sobreposição pendente."),
    "ru": ("Перекрытие (с):", "Аудио, переносимое из фрагмента, обрезанного по максимуму, в следующий, чтобы слова на границе завершились (0,1–0,85 с, по умолчанию 0,3). Снимите флажок, чтобы отключить перекрытие. Большее перекрытие помогает обрезанным словам, но добавляет повторяющееся аудио/текст; фрагменты, завершённые паузой, не перекрываются. Применяется вживую со следующей границы; изменение сбрасывает ожидающее перекрытие."),
    "ja": ("オーバーラップ (秒):", "最大で区切られたチャンクから次のチャンクへ音声を引き継ぎ、境界で分断された単語を完成させます（0.1～0.85秒、既定0.3）。チェックを外すとオーバーラップを無効にします。大きくすると欠けた単語に役立ちますが、境界の音声・テキストの重複が増えます。無音で終わるチャンクには適用されません。次の境界からライブで適用され、変更すると保留中のオーバーラップは破棄されます。"),
    "ko": ("겹침 (초):", "최대로 잘린 청크의 오디오를 다음 청크에 이어 붙여 경계에서 나뉜 단어를 완성합니다(0.1–0.85초, 기본 0.3). 선택을 해제하면 겹침을 끕니다. 크게 하면 잘린 단어에 도움이 되지만 경계의 중복 오디오/텍스트가 늘어납니다. 무음으로 끝난 청크에는 적용되지 않습니다. 다음 경계부터 실시간으로 적용되며 변경 시 대기 중인 겹침이 지워집니다."),
    "zh": ("重叠 (秒)：", "将按最大长度切分的片段末尾音频带入下一片段，使边界处被切断的单词得以完整（0.1–0.85 秒，默认 0.3）。取消勾选即可禁用重叠。较大的重叠有助于补全被切断的单词，但会增加边界重复的音频/文本；由停顿结束的片段不重叠。从下一处边界起实时生效；修改后会清除待处理的重叠。"),
    "ar": ("التداخل (ث):", "صوت يُنقل من المقطع المقطوع عند الحد الأقصى إلى المقطع التالي لإكمال الكلمات المقسومة عند الحد (0.1–0.85 ث، الافتراضي 0.3). ألغِ التحديد لتعطيل التداخل. التداخل الأكبر يساعد الكلمات المقطوعة لكنه يضيف صوتًا/نصًا مكررًا عند الحد؛ المقاطع المنتهية بوقفة لا تتداخل. يُطبَّق مباشرةً من الحد التالي؛ وتغييره يمسح التداخل المعلّق."),
}
for _lang, (_lbl, _body) in _OVERLAP_T.items():
    UI_STRINGS.setdefault(_lang, {}).update({"Overlap (s):": _lbl, _OVERLAP_EN: _body})

# ---------- Reset to defaults button + confirmation ----------
_RESET_TITLE = "Reset to defaults?"
_RESET_MSG = ("Reset all settings to the installation defaults? Current settings will be replaced. "
              "Models and custom reference files are not deleted.")
_RESET_T = {
    "es": ("Restablecer valores predeterminados", "¿Restablecer valores predeterminados?", "¿Restablecer toda la configuración a los valores predeterminados de la instalación? La configuración actual se reemplazará. Los modelos y los archivos de referencia personalizados no se eliminan."),
    "fr": ("Rétablir les valeurs par défaut", "Rétablir les valeurs par défaut ?", "Rétablir tous les paramètres sur les valeurs par défaut de l'installation ? Les paramètres actuels seront remplacés. Les modèles et les fichiers de référence personnalisés ne sont pas supprimés."),
    "de": ("Auf Standardwerte zurücksetzen", "Auf Standardwerte zurücksetzen?", "Alle Einstellungen auf die Installationsstandardwerte zurücksetzen? Aktuelle Einstellungen werden ersetzt. Modelle und eigene Referenzdateien werden nicht gelöscht."),
    "it": ("Ripristina valori predefiniti", "Ripristinare i valori predefiniti?", "Ripristinare tutte le impostazioni ai valori predefiniti dell'installazione? Le impostazioni attuali saranno sostituite. Modelli e file di riferimento personalizzati non vengono eliminati."),
    "pt": ("Restaurar padrões", "Restaurar padrões?", "Restaurar todas as configurações para os padrões da instalação? As configurações atuais serão substituídas. Modelos e arquivos de referência personalizados não são excluídos."),
    "ru": ("Сбросить настройки по умолчанию", "Сбросить настройки по умолчанию?", "Сбросить все параметры к значениям по умолчанию, заданным при установке? Текущие параметры будут заменены. Модели и пользовательские референс-файлы не удаляются."),
    "ja": ("デフォルトに戻す", "デフォルトに戻しますか？", "すべての設定をインストール時のデフォルトに戻しますか？現在の設定は置き換えられます。モデルとカスタム参照ファイルは削除されません。"),
    "ko": ("기본값으로 재설정", "기본값으로 재설정할까요?", "모든 설정을 설치 시 기본값으로 재설정할까요? 현재 설정은 대체됩니다. 모델과 사용자 지정 참조 파일은 삭제되지 않습니다."),
    "zh": ("恢复默认设置", "恢复默认设置？", "将所有设置恢复为安装默认值？当前设置将被替换。模型和自定义参考文件不会删除。"),
    "ar": ("إعادة الضبط إلى الافتراضي", "إعادة الضبط إلى الافتراضي؟", "هل تريد إعادة ضبط جميع الإعدادات إلى افتراضيات التثبيت؟ سيتم استبدال الإعدادات الحالية. لا تُحذف الطرازات وملفات المرجع المخصصة."),
}
for _lang, (_btn, _title, _msg) in _RESET_T.items():
    UI_STRINGS.setdefault(_lang, {}).update({
        "Reset to defaults": _btn, _RESET_TITLE: _title, _RESET_MSG: _msg,
    })

# ---------- Warm up Whisper option + info card ----------
_WARMUP_EN = (
    "On: while the TTS and translator servers start, load Whisper and run a short dummy "
    "transcription so model load and cold first-inference cost are hidden behind server "
    "startup. Off: load Whisper only after the servers are ready. Applies on the next Start."
)
_WARMUP_T = {
    "es": ("Precalentar Whisper", "Activado: mientras arrancan los servidores TTS y traductor, carga Whisper y ejecuta una breve transcripción de prueba para ocultar la carga del modelo y el coste de la primera inferencia tras el inicio de los servidores. Desactivado: carga Whisper solo cuando los servidores estén listos. Se aplica en el próximo Inicio."),
    "fr": ("Préchauffer Whisper", "Activé : pendant le démarrage des serveurs TTS et traducteur, charge Whisper et exécute une courte transcription factice pour masquer le chargement du modèle et le coût de la première inférence derrière le démarrage des serveurs. Désactivé : charge Whisper uniquement une fois les serveurs prêts. S'applique au prochain démarrage."),
    "de": ("Whisper vorwärmen", "An: Während TTS- und Übersetzerserver starten, wird Whisper geladen und eine kurze Testtranskription ausgeführt, sodass Modellladen und erste Inferenz hinter dem Serverstart verborgen sind. Aus: Whisper wird erst geladen, wenn die Server bereit sind. Gilt ab dem nächsten Start."),
    "it": ("Preriscalda Whisper", "Attivo: mentre i server TTS e traduttore si avviano, carica Whisper ed esegue una breve trascrizione di prova per nascondere il caricamento del modello e il costo della prima inferenza dietro l'avvio dei server. Spento: carica Whisper solo quando i server sono pronti. Si applica al prossimo avvio."),
    "pt": ("Aquecer Whisper", "Ligado: enquanto os servidores TTS e tradutor iniciam, carrega o Whisper e executa uma pequena transcrição de teste para esconder o carregamento do modelo e o custo da primeira inferência atrás da inicialização dos servidores. Desligado: carrega o Whisper só depois que os servidores estiverem prontos. Aplica-se na próxima inicialização."),
    "ru": ("Прогрев Whisper", "Вкл.: пока запускаются серверы TTS и переводчика, загружает Whisper и выполняет короткую пробную транскрипцию, скрывая загрузку модели и стоимость первого вывода за запуском серверов. Выкл.: Whisper загружается только после готовности серверов. Применяется при следующем запуске."),
    "ja": ("Whisper をウォームアップ", "オン：TTS と翻訳サーバーの起動中に Whisper を読み込み、短いダミー文字起こしを実行して、モデル読み込みと初回推論のコストをサーバー起動の裏に隠します。オフ：サーバー準備後にのみ Whisper を読み込みます。次回の開始から適用。"),
    "ko": ("Whisper 미리 준비", "켜짐: TTS 및 번역 서버가 시작되는 동안 Whisper를 로드하고 짧은 더미 전사를 실행해 모델 로드와 첫 추론 비용을 서버 시작 뒤로 숨깁니다. 꺼짐: 서버가 준비된 후에만 Whisper를 로드합니다. 다음 시작부터 적용."),
    "zh": ("预热 Whisper", "开启：在 TTS 和翻译服务器启动期间加载 Whisper 并执行一次简短试转写，把模型加载和首次推理开销隐藏在服务器启动时间内。关闭：仅在服务器就绪后加载 Whisper。下次开始生效。"),
    "ar": ("تسخين Whisper", "تشغيل: أثناء بدء خادمي TTS والمترجم، يتم تحميل Whisper وتشغيل تفريغ تجريبي قصير لإخفاء تحميل الطراز وتكلفة أول استدلال خلف بدء الخوادم. إيقاف: يُحمّل Whisper فقط بعد جاهزية الخوادم. يُطبق عند البدء التالي."),
}
for _lang, (_lbl, _body) in _WARMUP_T.items():
    UI_STRINGS.setdefault(_lang, {}).update({"Warm up Whisper": _lbl, _WARMUP_EN: _body})

# ---------- Record output checkbox ----------
_RECORD_OUTPUT_T = {
    "es": "Grabar salida",
    "fr": "Enregistrer la sortie",
    "de": "Ausgabe aufnehmen",
    "it": "Registra uscita",
    "pt": "Gravar saída",
    "ru": "Записать выход",
    "ja": "出力を録音",
    "ko": "출력 녹음",
    "zh": "录制输出",
    "ar": "تسجيل الخرج",
}
for _lang, _txt in _RECORD_OUTPUT_T.items():
    UI_STRINGS.setdefault(_lang, {})["Record output"] = _txt

# ---------- What you Hear recording mode + info card ----------
_WHAT_YOU_HEAR_LABEL = "What you Hear"
_WHAT_YOU_HEAR_T = {
    "es": "Lo que escuchas",
    "fr": "Ce que vous entendez",
    "de": "Was du hörst",
    "it": "Cosa senti",
    "pt": "O que você ouve",
    "ru": "Что вы слышите",
    "ja": "実際に聞こえる音",
    "ko": "실제로 듣는 소리",
    "zh": "实际听到的声音",
    "ar": "ما تسمعه",
}
for _lang, _txt in _WHAT_YOU_HEAR_T.items():
    UI_STRINGS.setdefault(_lang, {})[_WHAT_YOU_HEAR_LABEL] = _txt

_RECORD_OFF_LABEL = "Record off"
_RECORD_OFF_T = {
    "es": "Grabación off", "fr": "Enregistrement off", "de": "Aufnahme aus",
    "it": "Registrazione off", "pt": "Gravação off", "ru": "Запись выкл.",
    "ja": "録音オフ", "ko": "녹음 끄기", "zh": "录制关闭", "ar": "تسجيل متوقف",
}
for _lang, _txt in _RECORD_OFF_T.items():
    UI_STRINGS.setdefault(_lang, {})[_RECORD_OFF_LABEL] = _txt

_RECORD_MODE_INFO_EN = (
    "Record off: no recording. Record output: records only the dubbed voice (mono 48 kHz 16-bit WAV, "
    "after Vol) with the 15 s pre-roll and JSON/SRT/VTT sidecars; the original-music layer, "
    "Demucs bed and other layers are not included. What you Hear: records the final mixed output "
    "of the selected playback device — dub voice, original-music pass-through and Demucs bed — "
    "exactly as heard (Windows WASAPI loopback, mono 48 kHz, same sidecars; 15 s pre-roll is "
    "included only when available from the current session). Applies live: choosing a mode while "
    "dubbing starts/stops recording immediately."
)
_RECORD_MODE_INFO_T = {
    "es": "Grabación off: sin grabación. Grabar salida: graba solo la voz doblada (WAV mono 48 kHz 16 bits, tras Vol) con 15 s de pre-roll y archivos JSON/SRT/VTT; no incluye la música original ni la capa Demucs. Lo que escuchas: graba la mezcla final del dispositivo de reproducción seleccionado —voz doblada, música original y capa Demucs— tal como se oye (loopback WASAPI de Windows, mono 48 kHz, mismos archivos); el pre-roll de 15 s solo se incluye si está disponible en la sesión. Se aplica en vivo: elegir un modo mientras se dobla inicia o detiene la grabación de inmediato.",
    "fr": "Enregistrement off : aucun enregistrement. Enregistrer la sortie : enregistre uniquement la voix doublée (WAV mono 48 kHz 16 bits, après Vol) avec 15 s de pré-roll et les fichiers JSON/SRT/VTT ; la musique originale et le lit Demucs ne sont pas inclus. Ce que vous entendez : enregistre le mixage final du périphérique de lecture sélectionné — voix doublée, musique originale et lit Demucs — exactement tel qu'entendu (loopback WASAPI Windows, mono 48 kHz, mêmes fichiers ; le pré-roll de 15 s n'est inclus que s'il est disponible dans la session). S'applique en direct : choisir un mode pendant le doublage démarre ou arrête immédiatement l'enregistrement.",
    "de": "Aufnahme aus: keine Aufnahme. Ausgabe aufnehmen: nimmt nur die synchronisierte Stimme auf (Mono-WAV 48 kHz 16 Bit, nach Vol) mit 15 s Pre-Roll und JSON/SRT/VTT-Dateien; Originalmusik und Demucs-Bett sind nicht enthalten. Was du hörst: nimmt die endgültige Mischung des gewählten Wiedergabegeräts auf — Dub-Stimme, Originalmusik und Demucs-Bett — genau wie gehört (Windows-WASAPI-Loopback, Mono 48 kHz, gleiche Dateien; 15 s Pre-Roll nur, wenn in der Sitzung verfügbar). Wirkt live: Ein Moduswechsel während des Dubbings startet oder beendet die Aufnahme sofort.",
    "it": "Registrazione off: nessuna registrazione. Registra uscita: registra solo la voce doppiata (WAV mono 48 kHz 16 bit, dopo Vol) con 15 s di pre-roll e file JSON/SRT/VTT; musica originale e letto Demucs non sono inclusi. Cosa senti: registra il missaggio finale del dispositivo di riproduzione selezionato — voce doppiata, musica originale e letto Demucs — esattamente come si sente (loopback WASAPI di Windows, mono 48 kHz, stessi file; il pre-roll di 15 s è incluso solo se disponibile nella sessione). Si applica dal vivo: scegliere un modo durante il doppiaggio avvia o ferma subito la registrazione.",
    "pt": "Gravação off: sem gravação. Gravar saída: grava apenas a voz dublada (WAV mono 48 kHz 16 bits, após Vol) com 15 s de pré-roll e arquivos JSON/SRT/VTT; música original e camada Demucs não são incluídas. O que você ouve: grava a mixagem final do dispositivo de reprodução selecionado — voz dublada, música original e camada Demucs — exatamente como ouvido (loopback WASAPI do Windows, mono 48 kHz, mesmos arquivos; o pré-roll de 15 s só é incluído se disponível na sessão). Aplica ao vivo: escolher um modo durante a dublagem inicia ou para a gravação imediatamente.",
    "ru": "Запись выкл.: без записи. Записать выход: записывает только дублированный голос (моно WAV 48 кГц 16 бит, после Vol) с 15 с пре-ролла и файлами JSON/SRT/VTT; оригинальная музыка и слой Demucs не включаются. Что вы слышите: записывает итоговый микс выбранного устройства воспроизведения — дублированный голос, оригинальную музыку и слой Demucs — точно как слышно (WASAPI loopback Windows, моно 48 кГц, те же файлы; 15 с пре-ролла включаются только при наличии в сессии). Применяется в реальном времени: выбор режима во время дубляжа сразу запускает или останавливает запись.",
    "ja": "録音オフ：録音しません。出力を録音：ダブ音声のみを録音します（モノラル 48 kHz 16 bit WAV、Vol 適用後。15 秒のプリロールと JSON/SRT/VTT 付き。元の音楽や Demucs ベッドは含みません）。実際に聞こえる音：選択した再生デバイスの最終ミックス — ダブ音声、元の音楽パススルー、Demucs ベッド — をそのまま録音します（Windows WASAPI ループバック、モノラル 48 kHz、同じ付属ファイル。15 秒プリロールはセッション内で利用可能な場合のみ）。ライブ適用：ダビング中にモードを選ぶと即座に録音を開始/停止します。",
    "ko": "녹음 끄기: 녹음 안 함. 출력 녹음: 더빙 음성만 녹음합니다(모노 48 kHz 16비트 WAV, Vol 적용 후; 15초 프리롤 및 JSON/SRT/VTT 포함, 원본 음악과 Demucs 베드는 제외). 실제로 듣는 소리: 선택한 재생 장치의 최종 믹스 — 더빙 음성, 원본 음악 패스스루, Demucs 베드 — 를 들리는 그대로 녹음합니다(Windows WASAPI 루프백, 모노 48 kHz, 동일한 부가 파일; 15초 프리롤은 세션에 있을 때만 포함). 라이브 적용: 더빙 중 모드를 선택하면 즉시 녹음을 시작/중지합니다.",
    "zh": "录制关闭：不录音。录制输出：仅录制配音人声（单声道 48 kHz 16 位 WAV，已应用 Vol），包含 15 秒预录及 JSON/SRT/VTT 文件；不包含原始音乐和 Demucs 底层。实际听到的声音：录制所选播放设备的最终混音——配音人声、原始音乐直通和 Demucs 底层——与听到的完全一致（Windows WASAPI 环回，单声道 48 kHz，相同附带文件；15 秒预录仅在当前会话可用时包含）。实时生效：在配音过程中选择模式会立即开始或停止录音。",
    "ar": "تسجيل متوقف: بلا تسجيل. تسجيل الإخراج: يسجّل صوت الدبلجة فقط (WAV أحادي 48 ك.هرتز 16 بت بعد Vol) مع 15 ثانية تسجيل مسبق وملفات JSON/SRT/VTT؛ لا تشمل الموسيقى الأصلية وطبقة Demucs. ما تسمعه: يسجّل المزيج النهائي لجهاز التشغيل المحدد — صوت الدبلجة والموسيقى الأصلية وطبقة Demucs — كما يُسمع تمامًا (استرجاع WASAPI في Windows، أحادي 48 ك.هرتز، نفس الملفات؛ يُضمّن التسجيل المسبق 15 ثانية فقط إذا كان متاحًا في الجلسة). يُطبّق مباشرةً: اختيار وضع أثناء الدبلجة يبدأ أو يوقف التسجيل فورًا.",
}
for _lang, _body in _RECORD_MODE_INFO_T.items():
    UI_STRINGS.setdefault(_lang, {})[_RECORD_MODE_INFO_EN] = _body

# ---------- English via Hy-MT3 option + target hint translations ----------
TARGET_HINT_EN = "Auto = PC language · English + others: transcribe → Hy-MT3 (English direct translate if unchecked)"
_TARGET_HINT_T = {
    "es": "Auto = idioma del PC · Inglés y demás: transcripción → Hy-MT3 (inglés: traducción directa si se desmarca)",
    "fr": "Auto = langue du PC · anglais et autres : transcription → Hy-MT3 (anglais : traduction directe si décoché)",
    "de": "Auto = Sprache des PCs · Englisch u. a.: Transkription → Hy-MT3 (Englisch: direkte Übersetzung, wenn abgewählt)",
    "it": "Auto = lingua del PC · inglese e altri: trascrizione → Hy-MT3 (inglese: traduzione diretta se deselezionato)",
    "pt": "Auto = idioma do PC · inglês e outros: transcrição → Hy-MT3 (inglês: tradução direta se desmarcado)",
    "ru": "Авто = язык ПК · английский и другие: транскрипция → Hy-MT3 (английский: прямой перевод, если снять флажок)",
    "ja": "自動 = PC の言語 · 英語など：文字起こし → Hy-MT3（英語はチェックを外すと直接翻訳）",
    "ko": "자동 = PC 언어 · 영어 및 기타: 전사 → Hy-MT3 (영어는 선택 해제 시 직접 번역)",
    "zh": "自动 = 电脑语言 · 英语及其他：转写 → Hy-MT3（英语取消勾选时使用直接翻译）",
    "ar": "تلقائي = لغة الكمبيوتر · الإنجليزية وغيرها: تفريغ → Hy-MT3 (الإنجليزية: ترجمة مباشرة عند إلغاء التحديد)",
}
_ENGLISH_MT_LABEL = "Hy-MT3 for English"
_ENGLISH_MT_EN = (
    "On (default): English uses Whisper transcribe → Hy-MT3 → Qwen3-TTS like the other targets, "
    "preserving source wording before translation. Off: English uses Whisper's faster direct translate "
    "task (no Hy-MT3 server: lower latency and ~2 GB less VRAM, but moderately less accurate; only recommended on low-VRAM/RAM setups). Applies to "
    "English/Auto-English and switches live when Hy-MT3 is available; non-English targets always use Hy-MT3."
)
_ENGLISH_MT_T = {
    "es": ("Hy-MT3 para inglés", "Activado (predeterminado): el inglés usa Whisper transcripción → Hy-MT3 → Qwen3-TTS como los demás destinos, conservando el texto original antes de traducir. Desactivado: el inglés usa la tarea de traducción directa de Whisper, más rápida (sin Hy-MT3: menor latencia y ~2 GB menos de VRAM, pero moderadamente menos precisa; solo recomendado en equipos con poca VRAM/RAM). Se aplica a inglés/Auto-inglés y cambia en vivo cuando Hy-MT3 está disponible; los destinos no ingleses siempre usan Hy-MT3."),
    "fr": ("Hy-MT3 pour l'anglais", "Activé (par défaut) : l'anglais utilise Whisper transcription → Hy-MT3 → Qwen3-TTS comme les autres cibles, en conservant le texte source avant traduction. Désactivé : l'anglais utilise la tâche de traduction directe de Whisper, plus rapide (sans Hy-MT3 : latence plus faible et ~2 Go de VRAM en moins, mais modérément moins précise ; recommandé uniquement sur les configurations à faible VRAM/RAM). S'applique à l'anglais/Auto-anglais et se change en direct quand Hy-MT3 est disponible ; les cibles non anglaises utilisent toujours Hy-MT3."),
    "de": ("Hy-MT3 für Englisch", "Ein (Standard): Englisch nutzt Whisper Transkription → Hy-MT3 → Qwen3-TTS wie die anderen Ziele und bewahrt den Quelltext vor der Übersetzung. Aus: Englisch nutzt Whispers schnellere direkte Übersetzung (ohne Hy-MT3: geringere Latenz und ~2 GB weniger VRAM, aber mäßig weniger genau; nur für Systeme mit wenig VRAM/RAM empfohlen). Gilt für Englisch/Auto-Englisch und wechselt live, wenn Hy-MT3 verfügbar ist; nicht-englische Ziele nutzen immer Hy-MT3."),
    "it": ("Hy-MT3 per l'inglese", "Attivo (predefinito): l'inglese usa Whisper trascrizione → Hy-MT3 → Qwen3-TTS come gli altri target, preservando il testo originale prima della traduzione. Disattivo: l'inglese usa la traduzione diretta di Whisper, più veloce (senza Hy-MT3: latenza minore e ~2 GB di VRAM in meno, ma moderatamente meno accurata; consigliato solo su sistemi con VRAM/RAM ridotte). Si applica a inglese/Auto-inglese e cambia in diretta quando Hy-MT3 è disponibile; i target non inglesi usano sempre Hy-MT3."),
    "pt": ("Hy-MT3 para inglês", "Ligado (padrão): o inglês usa Whisper transcrição → Hy-MT3 → Qwen3-TTS como os outros destinos, preservando o texto original antes da tradução. Desligado: o inglês usa a tradução direta do Whisper, mais rápida (sem Hy-MT3: menor latência e ~2 GB menos VRAM, mas moderadamente menos precisa; recomendado apenas em sistemas com pouca VRAM/RAM). Aplica-se a inglês/Auto-inglês e muda ao vivo quando Hy-MT3 está disponível; destinos não ingleses sempre usam Hy-MT3."),
    "ru": ("Hy-MT3 для английского", "Вкл. (по умолчанию): английский использует Whisper транскрипция → Hy-MT3 → Qwen3-TTS, как другие цели, сохраняя исходный текст перед переводом. Выкл.: английский использует более быстрый прямой перевод Whisper (без Hy-MT3: меньше задержка и ~2 ГБ VRAM, но умеренно менее точно; рекомендуется только для систем с малым объёмом VRAM/RAM). Применяется к английскому/Авто-английскому и переключается на лету, когда Hy-MT3 доступен; другие цели всегда используют Hy-MT3."),
    "ja": ("英語用 Hy-MT3", "オン（既定）：英語も他の言語と同様に Whisper 文字起こし → Hy-MT3 → Qwen3-TTS を使い、翻訳前に元の文言を保持します。オフ：英語は Whisper の直接翻訳を使い高速化（Hy-MT3 なし：低レイテンシ・VRAM 約 2 GB 節約、ただし正確さは中程度に低下；VRAM/RAM の少ない環境でのみ推奨）。英語/Auto-英語に適用し、Hy-MT3 が利用可能ならライブ切替。英語以外は常に Hy-MT3。"),
    "ko": ("영어용 Hy-MT3", "켜짐(기본): 영어도 다른 대상처럼 Whisper 전사 → Hy-MT3 → Qwen3-TTS를 사용해 번역 전 원문을 보존합니다. 꺼짐: 영어는 더 빠른 Whisper 직접 번역을 사용합니다(Hy-MT3 없음: 지연과 VRAM 약 2GB 절약, 정확도는 다소 낮음; VRAM/RAM이 적은 환경에서만 권장). 영어/Auto-영어에 적용되며 Hy-MT3가 준비되면 라이브 전환; 비영어 대상은 항상 Hy-MT3."),
    "zh": ("英语：Hy-MT3", "开启（默认）：英语与其他目标一样使用 Whisper 转写 → Hy-MT3 → Qwen3-TTS，在翻译前保留原文。关闭：英语使用更快的 Whisper 直接翻译（无需 Hy-MT3：延迟更低、节省约 2 GB 显存，但准确性中等程度下降；仅推荐用于低显存/内存配置）。适用于英语/Auto-英语，Hy-MT3 可用时实时切换；非英语目标始终使用 Hy-MT3。"),
    "ar": ("Hy-MT3 للإنجليزية", "تشغيل (افتراضي): تستخدم الإنجليزية Whisper تفريغ → Hy-MT3 → Qwen3-TTS مثل الأهداف الأخرى مع الحفاظ على النص الأصلي قبل الترجمة. إيقاف: تستخدم الإنجليزية ترجمة Whisper المباشرة الأسرع (بدون Hy-MT3: زمن استجابة أقل و~2 غ.ب VRAM أقل، لكن أقل دقة إلى حد ما؛ يُنصح به فقط في الأجهزة ذات VRAM/RAM المنخفضة). يُطبق على الإنجليزية/التلقائي-الإنجليزية ويُبدّل مباشرة عند توفر Hy-MT3؛ الأهداف غير الإنجليزية تستخدم Hy-MT3 دائمًا."),
}
_TARGET_INFO_T = {
    "es": "Idioma que oirás en el doblaje. Auto = idioma de tu PC (inglés si no tiene voz). Inglés usa por defecto whisper transcripción → Hy-MT3 → Qwen3-TTS como otros destinos; desmarca «Hy-MT3 para inglés» para usar la traducción directa más rápida de Whisper. Los destinos no ingleses siempre usan whisper transcripción → Hy-MT3 → Qwen3-TTS. Cambia en vivo.",
    "fr": "Langue entendue dans le doublage. Auto = langue du PC (anglais si non doublée). L'anglais utilise par défaut whisper transcription → Hy-MT3 → Qwen3-TTS comme les autres cibles ; décochez « Hy-MT3 pour l'anglais » pour utiliser la traduction directe plus rapide de Whisper. Les cibles non anglaises utilisent toujours whisper transcription → Hy-MT3 → Qwen3-TTS. Changement en direct.",
    "de": "Sprache, die im Dub zu hören ist. Auto = Sprache deines PCs (Englisch, falls nicht vertont). Englisch nutzt standardmäßig whisper Transkription → Hy-MT3 → Qwen3-TTS wie andere Ziele; deaktiviere „Hy-MT3 für Englisch“, um Whispers schnellere direkte Übersetzung zu nutzen. Nicht-englische Ziele nutzen immer whisper Transkription → Hy-MT3 → Qwen3-TTS. Wechselt live.",
    "it": "Lingua che senti nel doppiaggio. Auto = lingua del PC (inglese se non doppiata). L'inglese usa per impostazione predefinita whisper trascrizione → Hy-MT3 → Qwen3-TTS come gli altri target; deseleziona «Hy-MT3 per l'inglese» per usare la traduzione diretta più veloce di Whisper. I target non inglesi usano sempre whisper trascrizione → Hy-MT3 → Qwen3-TTS. Cambia in diretta.",
    "pt": "Idioma que você ouve na dublagem. Auto = idioma do PC (inglês se não houver voz). Inglês usa por padrão whisper transcrição → Hy-MT3 → Qwen3-TTS como outros destinos; desmarque «Hy-MT3 para inglês» para usar a tradução direta mais rápida do Whisper. Destinos não ingleses sempre usam whisper transcrição → Hy-MT3 → Qwen3-TTS. Muda ao vivo.",
    "ru": "Язык, который вы слышите в дубляже. Auto = язык ПК (английский, если озвучка недоступна). Английский по умолчанию использует whisper транскрипция → Hy-MT3 → Qwen3-TTS, как и другие цели; снимите «Hy-MT3 для английского», чтобы использовать более быстрый прямой перевод Whisper. Неанглийские цели всегда используют whisper транскрипция → Hy-MT3 → Qwen3-TTS. Переключается на лету.",
    "ja": "ダブで聞こえる言語。Auto = PC の言語（未対応なら英語）。英語は既定で他の言語と同様に whisper 文字起こし → Hy-MT3 → Qwen3-TTS を使用；「英語用 Hy-MT3」を外すと Whisper の高速な直接翻訳になります。英語以外は常に whisper 文字起こし → Hy-MT3 → Qwen3-TTS。ライブ切替可能。",
    "ko": "더빙에서 들리는 언어. Auto = PC 언어(지원 안 되면 영어). 영어는 기본적으로 다른 대상처럼 whisper 전사 → Hy-MT3 → Qwen3-TTS를 사용하며, '영어용 Hy-MT3'을 끄면 Whisper의 더 빠른 직접 번역을 사용합니다. 비영어 대상은 항상 whisper 전사 → Hy-MT3 → Qwen3-TTS를 사용합니다. 실시간 전환.",
    "zh": "配音中听到的语言。Auto = 你的电脑语言（不支持时用英语）。英语默认像其他目标一样使用 whisper 转写 → Hy-MT3 → Qwen3-TTS；取消勾选“英语：Hy-MT3”即可使用更快的 Whisper 直接翻译。非英语目标始终使用 whisper 转写 → Hy-MT3 → Qwen3-TTS。可实时切换。",
    "ar": "اللغة التي تسمعها في الدبلجة. Auto = لغة حاسوبك (الإنجليزية إن لم تكن مدعومة صوتياً). الإنجليزية افتراضيًا تستخدم whisper تفريغ → Hy-MT3 → Qwen3-TTS مثل الأهداف الأخرى؛ ألغِ تحديد «Hy-MT3 للإنجليزية» لاستخدام ترجمة Whisper المباشرة الأسرع. الأهداف غير الإنجليزية تستخدم دائمًا whisper تفريغ → Hy-MT3 → Qwen3-TTS. تُبدَّل مباشرة.",
}
for _lang, _hint in _TARGET_HINT_T.items():
    UI_STRINGS.setdefault(_lang, {})[TARGET_HINT_EN] = _hint
for _lang, (_lbl, _body) in _ENGLISH_MT_T.items():
    UI_STRINGS.setdefault(_lang, {}).update({_ENGLISH_MT_LABEL: _lbl, _ENGLISH_MT_EN: _body})
for _lang, _body in _TARGET_INFO_T.items():
    UI_STRINGS.setdefault(_lang, {})[_INFO_EN[9]] = _body

_SPEED_EN = (
    "Dubbed voice playback speed (1.000–2.000×, steps of 0.025). Uses pitch-preserving "
    "time-stretch (WSOLA): tempo changes but pitch and tone stay the same. 1.000× is the "
    "original audio; changes apply from the next dubbed chunk."
)
_SPEED_T = {
    "es": ("Velocidad", "Velocidad de reproducción de la voz doblada (1,000–2,000×, pasos de 0,025). Usa estiramiento temporal con preservación de tono (WSOLA): cambia el tempo pero el tono y el timbre se mantienen. 1,000× es el audio original; los cambios se aplican desde el siguiente fragmento doblado."),
    "fr": ("Vitesse", "Vitesse de lecture de la voix doublée (1,000–2,000×, pas de 0,025). Utilise un étirement temporel préservant la hauteur (WSOLA) : le tempo change mais la hauteur et le timbre restent identiques. 1,000× correspond à l’audio d’origine ; les changements s’appliquent à partir du segment doublé suivant."),
    "de": ("Geschwindigkeit", "Wiedergabegeschwindigkeit der synchronisierten Stimme (1,000–2,000×, Schritte von 0,025). Nutzt tonhöhenerhaltendes Time-Stretching (WSOLA): Das Tempo ändert sich, Tonhöhe und Klang bleiben gleich. 1,000× ist das Originalaudio; Änderungen gelten ab dem nächsten synchronisierten Abschnitt."),
    "it": ("Velocità", "Velocità di riproduzione della voce doppiata (1,000–2,000×, passi di 0,025). Usa time-stretch che preserva l’altezza (WSOLA): cambia il tempo ma intonazione e timbro restano uguali. 1,000× è l’audio originale; le modifiche si applicano dal successivo segmento doppiato."),
    "pt": ("Velocidade", "Velocidade de reprodução da voz dublada (1,000–2,000×, passos de 0,025). Usa alongamento temporal que preserva o tom (WSOLA): o tempo muda, mas tom e timbre permanecem iguais. 1,000× é o áudio original; alterações valem a partir do próximo trecho dublado."),
    "ru": ("Скорость", "Скорость воспроизведения дублированного голоса (1,000–2,000×, шаг 0,025). Использует растяжение времени с сохранением высоты тона (WSOLA): темп меняется, а высота и тембр остаются прежними. 1,000× — исходное аудио; изменения применяются со следующего дублированного фрагмента."),
    "ja": ("速度", "吹き替え音声の再生速度（1.000～2.000×、0.025 刻み）。ピッチを保つタイムストレッチ（WSOLA）を使用し、テンポだけが変わり、ピッチと音質はそのままです。1.000× は元の音声で、変更は次の吹き替えチャンクから適用されます。"),
    "ko": ("속도", "더빙 음성 재생 속도(1.000~2.000×, 0.025 단위). 피치를 보존하는 타임 스트레치(WSOLA)를 사용해 템포만 바뀌고 피치와 음색은 그대로 유지됩니다. 1.000×는 원본 오디오이며 변경은 다음 더빙 청크부터 적용됩니다."),
    "zh": ("速度", "配音播放速度（1.000–2.000 倍，步进 0.025）。使用保持音高的时间伸缩（WSOLA）：只改变速度，音高和音色保持不变。1.000× 为原始音频；更改从下一个配音片段开始生效。"),
    "ar": ("السرعة", "سرعة تشغيل الصوت المدبلج (1.000–2.000×، بخطوات 0.025). يستخدم تمددًا زمنيًا يحافظ على النغمة (WSOLA): يتغير الإيقاع فقط وتبقى النغمة والجرس كما هما. 1.000× هو الصوت الأصلي؛ تُطبَّق التغييرات بدءًا من المقطع المدبلج التالي."),
}
for _lang, (_lbl, _body) in _SPEED_T.items():
    UI_STRINGS.setdefault(_lang, {}).update({"Speed": _lbl, _SPEED_EN: _body})

# ---------- Clear log button ----------
_CLEAR_LOG_T = {
    "es": "Borrar",
    "fr": "Effacer",
    "de": "Leeren",
    "it": "Cancella",
    "pt": "Limpar",
    "ru": "Очистить",
    "ja": "クリア",
    "ko": "지우기",
    "zh": "清除",
    "ar": "مسح",
}
for _lang, _txt in _CLEAR_LOG_T.items():
    UI_STRINGS.setdefault(_lang, {})["Clear"] = _txt

# ---------- Verbose checkbox ----------
_VERBOSE_T = {
    "es": "Verboso",
    "fr": "Verbeux",
    "de": "Ausführlich",
    "it": "Dettagliato",
    "pt": "Detalhado",
    "ru": "Подробно",
    "ja": "詳細",
    "ko": "상세",
    "zh": "详细",
    "ar": "مفصل",
}
for _lang, _txt in _VERBOSE_T.items():
    UI_STRINGS.setdefault(_lang, {})["Verbose"] = _txt

# ---------- Same-language MT bypass option + info card ----------
_SAME_BYPASS_LABEL = "Bypass on target language"
_SAME_BYPASS_EN = (
    "Off (default): dubbing routes always translate with Hy-MT3, even when the source language "
    "matches the target. Bypass on target language: when the detected (or fixed) source language "
    "equals the target language — for example English → English — OpenDub skips Hy-MT3 and TTS, "
    "mutes the Demucs background bed, and keeps the silent sink active so other apps stay muted "
    "while only the selected app's 48 kHz stereo audio is passed through (loopback is already "
    "audible). The accepted Whisper transcript is still shown in the log (`bypass transcript | …`) "
    "because Whisper already transcribes each chunk for language detection; no extra ASR pass or "
    "TTS/voice cloning runs. It watches for a new source language and resumes normal dubbing "
    "automatically when detected. The translator server still starts as usual with the route."
)
_SAME_BYPASS_T = {
    "es": (
        "Omitir en el idioma de destino",
        "Desactivado (predeterminado): las rutas de traducción siempre usan Hy-MT3, incluso si el idioma de origen coincide con el destino. Activado: cuando el idioma de origen detectado (o fijo) coincide con el destino —por ejemplo inglés → inglés—, OpenDub conserva la transcripción de Whisper, omite la solicitud a Hy-MT3 para ese fragmento y silencia la capa de fondo de Demucs mientras la ruta esté omitida. El enrutado no cambia hasta que el detector cambia a un nuevo idioma de origen; entonces se reevalúa automáticamente y Hy-MT3 se reanuda si el origen vuelve a ser distinto. El servidor traductor sigue iniciándose como siempre.",
    ),
    "fr": (
        "Contourner dans la langue cible",
        "Désactivé (par défaut) : les routes de traduction utilisent toujours Hy-MT3, même lorsque la langue source correspond à la cible. Activé : lorsque la langue source détectée (ou fixe) correspond à la langue cible — par exemple anglais → anglais —, OpenDub garde la transcription Whisper, ignore la requête Hy-MT3 pour ce segment, tout en coupant la couche de fond Demucs tant que le contournement est actif. Le routage reste inchangé jusqu'à ce que le détecteur passe à une nouvelle langue source ; il est alors réévalué automatiquement et Hy-MT3 reprend si la source redevient différente. Le serveur traducteur démarre toujours comme d'habitude.",
    ),
    "de": (
        "Bei Zielsprache umgehen",
        "Aus (Standard): Übersetzungsrouten verwenden immer Hy-MT3, auch wenn Quell- und Zielsprache übereinstimmen. An: Entspricht die erkannte (oder feste) Quellsprache der Zielsprache – zum Beispiel Englisch → Englisch –, behält OpenDub das Whisper-Transkript, überspringt die Hy-MT3-Anfrage für diesen Abschnitt und schaltet die Demucs-Hintergrundspur stumm, solange die Umgehung aktiv ist. Das Routing bleibt unverändert, bis die Spracherkennung zu einer neuen Quellsprache wechselt; dann wird automatisch neu bewertet und Hy-MT3 wieder verwendet, wenn die Quelle wieder abweicht. Der Übersetzerserver startet weiterhin wie gewohnt.",
    ),
    "it": (
        "Salta nella lingua di destinazione",
        "Spento (predefinito): le rotte di traduzione usano sempre Hy-MT3, anche quando la lingua di origine coincide con la destinazione. Acceso: quando la lingua di origine rilevata (o fissa) coincide con la destinazione — per esempio inglese → inglese —, OpenDub mantiene la trascrizione di Whisper, salta la richiesta a Hy-MT3 per quel segmento e silenzia il sottofondo Demucs finché il bypass è attivo. Il routing resta invariato finché il rilevatore non passa a una nuova lingua di origine; allora viene rivalutato automaticamente e Hy-MT3 riprende se l'origine torna diversa. Il server traduttore si avvia comunque come al solito.",
    ),
    "pt": (
        "Ignorar no idioma de destino",
        "Desligado (padrão): as rotas de tradução sempre usam Hy-MT3, mesmo quando o idioma de origem coincide com o destino. Ligado: quando o idioma de origem detectado (ou fixo) coincide com o destino — por exemplo inglês → inglês —, o OpenDub mantém a transcrição do Whisper, ignora a chamada ao Hy-MT3 para esse trecho e silencia a camada de fundo do Demucs enquanto o bypass estiver ativo. O roteamento permanece igual até o detector mudar para um novo idioma de origem; então é reavaliado automaticamente e o Hy-MT3 volta se a origem mudar de novo. O servidor tradutor continua iniciando normalmente.",
    ),
    "ru": (
        "Обходить на целевом языке",
        "Выкл. (по умолчанию): маршруты перевода всегда используют Hy-MT3, даже если исходный язык совпадает с целевым. Вкл.: если определённый (или фиксированный) исходный язык совпадает с целевым — например, английский → английский —, OpenDub сохраняет расшифровку Whisper, пропускает запрос к Hy-MT3 для этого фрагмента и приглушает фоновую дорожку Demucs, пока обход активен. Маршрутизация не меняется, пока детектор не переключится на новый исходный язык; затем она пересчитывается автоматически, и Hy-MT3 снова используется, если язык отличается. Сервер переводчика по-прежнему запускается как обычно.",
    ),
    "ja": (
        "対象言語ならバイパス",
        "オフ（既定）：翻訳ルートは、元言語と対象言語が一致しても常に Hy-MT3 を使用します。オン：検出された（または固定の）元言語が対象言語と一致すると—例：英語 → 英語—OpenDub は Whisper の文字起こしをそのまま使い、そのチャンクの Hy-MT3 リクエストを省略し、バイパス中は Demucs の背景レイヤーをミュートします。ルーティングは言語検出が新しい元言語に切り替わるまで維持され、切り替わると自動的に再評価され、元言語が異なれば Hy-MT3 が再開します。翻訳サーバーは通常どおり起動します。",
    ),
    "ko": (
        "대상 언어면 건너뛰기",
        "꺼짐(기본): 원본 언어와 대상 언어가 같아도 번역 경로는 항상 Hy-MT3를 사용합니다. 켜짐: 감지된(또는 고정된) 원본 언어가 대상 언어와 같으면—예: 영어 → 영어—OpenDub은 Whisper 전사문을 그대로 사용하고 해당 청크의 Hy-MT3 요청을 건너뛰며, 우회 중에는 Demucs 배경 레이어를 음소거합니다. 라우팅은 언어 감지기가 새 원본 언어로 전환할 때까지 유지되며, 전환되면 자동으로 다시 평가하고 원본 언어가 달라지면 Hy-MT3를 재개합니다. 번역 서버는 평소처럼 계속 시작됩니다.",
    ),
    "zh": (
        "目标语言相同时绕过",
        "关闭（默认）：即使源语言与目标语言相同，翻译路由也始终使用 Hy-MT3。开启：当检测到（或固定）的源语言与目标语言一致时——例如英语 → 英语——OpenDub 保留 Whisper 转写文本，跳过该片段的 Hy-MT3 请求，并在绕过期间将 Demucs 背景层静音。路由保持不变，直到检测器切换到新的源语言；随后会自动重新判断，若源语言再次不同则恢复使用 Hy-MT3。翻译服务器仍照常启动。",
    ),
    "ar": (
        "تجاوز عند تطابق اللغة الهدف",
        "إيقاف (افتراضي): تستخدم مسارات الترجمة Hy-MT3 دائمًا حتى عند تطابق لغة المصدر مع الهدف. تشغيل: عندما تطابق لغة المصدر المكتشفة (أو الثابتة) اللغة الهدف — مثل الإنجليزية → الإنجليزية — يحتفظ OpenDub بتفريغ Whisper ويتخطى طلب Hy-MT3 لذلك المقطع ويكتم طبقة خلفية Demucs أثناء تفعيل التجاوز. يبقى التوجيه كما هو حتى ينتقل كاشف اللغة إلى لغة مصدر جديدة، فيُعاد التقييم تلقائيًا ويُستأنف Hy-MT3 إذا اختلف المصدر مرة أخرى. يظل خادم المترجم يبدأ كالمعتاد.",
    ),
}
for _lang, (_lbl, _body) in _SAME_BYPASS_T.items():
    UI_STRINGS.setdefault(_lang, {}).update({_SAME_BYPASS_LABEL: _lbl, _SAME_BYPASS_EN: _body})

_OFF_T = {
    "es": "Desactivado", "fr": "Désactivé", "de": "Aus", "it": "Spento",
    "pt": "Desligado", "ru": "Выкл.", "ja": "オフ", "ko": "꺼짐", "zh": "关闭", "ar": "إيقاف",
}
for _lang, _txt in _OFF_T.items():
    UI_STRINGS.setdefault(_lang, {})["Off"] = _txt
_SAME_TRANSCRIPT_LABEL = "Transcript with Bypass MT"
_SAME_TRANSCRIPT_T = {
    "es": "Transcripción con Bypass MT",
    "fr": "Transcription avec Bypass MT",
    "de": "Transkript mit Bypass MT",
    "it": "Trascrizione con Bypass MT",
    "pt": "Transcrição com Bypass MT",
    "ru": "Расшифровка с обходом MT",
    "ja": "バイパス MT + 文字起こし",
    "ko": "MT 우회 + 전사",
    "zh": "绕过 MT 并显示转写",
    "ar": "تفريغ مع تجاوز MT",
}
for _lang, _txt in _SAME_TRANSCRIPT_T.items():
    UI_STRINGS.setdefault(_lang, {})[_SAME_TRANSCRIPT_LABEL] = _txt

# ---------- live music/speech pre-gate checkbox + info card ----------
_RAW_BYPASS_LABEL = "Bypass"
_RAW_BYPASS_INFO_EN = (
    "App mode only. While checked, you hear the selected app's original audio directly — no dubbing, "
    "translation, TTS, Demucs bed, music gate, or other effects; only Vol % applies. Whisper, Hy-MT3, "
    "TTS and Demucs stay loaded (muted, not stopped); dubbing keeps running in the background while muted, "
    "so chunks produced during bypass are not dropped. The current dub is muted in place and keeps its "
    "position, resuming where it left off when unchecked, and queued dub audio is kept. Uncheck to resume "
    "normal dubbing live."
)
_RAW_BYPASS_T = {
    "es": ("Saltar",
           "Solo modo App. Mientras está marcado, oyes el audio original de la app seleccionada directamente — sin doblaje, traducción, TTS, capa Demucs, puerta de música ni otros efectos; solo se aplica Vol %. Whisper, Hy-MT3, TTS y Demucs siguen cargados (silenciados, no detenidos); el doblaje sigue funcionando en segundo plano mientras está silenciado, por lo que los fragmentos producidos durante la omisión no se descartan. El doblaje actual se silencia en su sitio y conserva su posición, reanudándose donde iba al desmarcar, y el audio en cola se conserva. Desmárcalo para reanudar el doblaje normal en vivo."),
    "fr": ("Contourner",
           "Mode App uniquement. Coché, vous entendez directement l'audio d'origine de l'application sélectionnée — sans doublage, traduction, TTS, lit Demucs, portail musique ni autres effets ; seul Vol % s'applique. Whisper, Hy-MT3, TTS et Demucs restent chargés (coupés, pas arrêtés) ; le doublage continue de fonctionner en arrière-plan pendant qu'il est coupé, les segments produits pendant le contournement ne sont donc pas perdus. Le doublage en cours est coupé sur place et garde sa position, reprenant là où il en était au décochage, et l'audio en attente est conservé. Décochez pour reprendre le doublage normal en direct."),
    "de": ("Umgehen",
           "Nur App-Modus. Wenn aktiviert, hörst du das Original-Audio der gewählten App direkt — ohne Dub, Übersetzung, TTS, Demucs-Bett, Musik-Gate oder andere Effekte; nur Vol % gilt. Whisper, Hy-MT3, TTS und Demucs bleiben geladen (stummgeschaltet, nicht gestoppt); das Dubbing läuft im Hintergrund weiter, während es stumm ist, sodass während der Umgehung erzeugte Segmente nicht verworfen werden. Der aktuelle Dub wird an Ort und Stelle stummgeschaltet und behält seine Position, sodass er beim Deaktivieren dort weitermacht, wo er war; wartendes Dub-Audio bleibt erhalten. Deaktivieren, um normales Dubbing live fortzusetzen."),
    "it": ("Salta",
           "Solo modalità App. Se selezionato, senti direttamente l'audio originale dell'app selezionata — senza doppiaggio, traduzione, TTS, letto Demucs, gate musicale o altri effetti; si applica solo Vol %. Whisper, Hy-MT3, TTS e Demucs restano caricati (muti, non fermati); il doppiaggio continua a funzionare in background mentre è silenziato, quindi i segmenti prodotti durante l'omissione non vengono scartati. Il doppiaggio attuale viene silenziato sul posto e mantiene la posizione, riprendendo da dove era al deselezionamento, e l'audio in coda viene conservato. Deseleziona per riprendere il doppiaggio normale in tempo reale."),
    "pt": ("Ignorar",
           "Somente modo App. Marcado, você ouve o áudio original do app selecionado diretamente — sem dublagem, tradução, TTS, camada Demucs, portão de música ou outros efeitos; apenas Vol % se aplica. Whisper, Hy-MT3, TTS e Demucs continuam carregados (silenciados, não parados); a dublagem continua rodando em segundo plano enquanto silenciada, então os trechos produzidos durante a omissão não são descartados. A dublagem atual é silenciada no lugar e mantém a posição, retomando de onde parou ao desmarcar, e o áudio em fila é preservado. Desmarque para retomar a dublagem normal ao vivo."),
    "ru": ("Обход",
           "Только режим приложения. Когда включено, вы слышите исходное аудио выбранного приложения напрямую — без дубляжа, перевода, TTS, дорожки Demucs, музыкального гейта и других эффектов; применяется только Vol %. Whisper, Hy-MT3, TTS и Demucs остаются загруженными (приглушены, не остановлены); дубляж продолжает работать в фоне без звука, поэтому созданные во время обхода фрагменты не отбрасываются. Текущий дубляж приглушается на месте и сохраняет позицию, продолжая с того же места после снятия флажка, а ожидающий звук сохраняется. Снимите флажок, чтобы возобновить обычный дубляж."),
    "ja": ("バイパス",
           "App モード限定。チェック中は選択したアプリの元の音声を直接聞けます — ダビング、翻訳、TTS、Demucs ベッド、音楽ゲート、その他のエフェクトなし。Vol % のみ適用されます。Whisper、Hy-MT3、TTS、Demucs は読み込まれたまま（ミュートのみ、停止しない）で、ダビングはミュート中もバックグラウンドで動作を続けるため、バイパス中に生成されたセグメントは破棄されません。現在のダブはその場でミュートされ位置を保つため、外すとその続きから再開します。待機中のダブ音声も保持されます。外すと通常のダビングをライブで再開します。"),
    "ko": ("우회",
           "App 모드 전용. 선택하면 선택한 앱의 원본 오디오를 직접 듣습니다 — 더빙, 번역, TTS, Demucs 베드, 음악 게이트 또는 기타 효과 없음; Vol %만 적용됩니다. Whisper, Hy-MT3, TTS, Demucs는 로드된 상태로 유지(음소거만, 중지 안 함)되며 더빙은 음소거 중에도 백그라운드에서 계속 실행되어 우회 중 생성된 구간이 버려지지 않습니다. 현재 더빙은 제자리에서 음소거되고 위치를 유지해 해제 시 이어서 재생됩니다. 대기 중인 더빙 오디오도 보존됩니다. 해제하면 일반 더빙이 실시간으로 재개됩니다."),
    "zh": ("绕过",
           "仅 App 模式。勾选后直接听到所选应用的原始音频——无配音、翻译、TTS、Demucs 底层、音乐门控或其他效果；仅应用 Vol %。Whisper、Hy-MT3、TTS 和 Demucs 保持已加载（仅静音，不停止）；配音在静音期间仍在后台继续运行，因此绕过期间生成的片段不会被丢弃。当前配音会原地静音并保留位置，取消勾选后从原处继续，排队中的配音音频也会保留。取消勾选即可实时恢复普通配音。"),
    "ar": ("تجاوز",
           "وضع App فقط. عند التحديد تسمع صوت التطبيق المحدد الأصلي مباشرةً — بلا دبلجة أو ترجمة أو TTS أو طبقة Demucs أو بوابة الموسيقى أو أي مؤثرات أخرى؛ يُطبّق Vol % فقط. يبقى Whisper وHy-MT3 وTTS وDemucs محمّلين (مكتومين لا متوقفين)؛ تستمر الدبلجة في العمل بالخلفية أثناء الكتم، لذلك لا تُهمل المقاطع المنتجة أثناء التجاوز. تُكتم الدبلجة الحالية في مكانها وتحتفظ بموضعها لتستأنف من حيث توقفت عند إلغاء التحديد، ويُحتفظ بصوت الدبلجة المنتظر. ألغِ التحديد لاستئناف الدبلجة العادية مباشرةً."),
}
for _lang, (_lbl, _body) in _RAW_BYPASS_T.items():
    UI_STRINGS.setdefault(_lang, {}).update({_RAW_BYPASS_LABEL: _lbl, _RAW_BYPASS_INFO_EN: _body})

_MUSIC_GATE_LABEL = "Pass through music"
_MUSIC_GATE_INFO_EN = (
    "App mode only. When the FireRedVAD detector hears clear sustained music (speech ≤3%, ~1.25 s), "
    "the selected app's original audio is layered under the continuous dub (dub never stops; Demucs "
    "bed muted). Stays on through vocals and brief gaps; exits after sustained speech. While dubbing "
    "plays over music, the layer automatically ducks to 25% of its ramp/Bg gain and releases smoothly "
    "when the dub stops. Bg sets the music-layer volume live — try adjusting it for a better mix. "
    "1.5 s exponential fade/crossfade with the Demucs bed; CPU-only; applies live. Needs the FireRedVAD detector in Setup / Models "
    "(~2.3 MB). Per-window scores and duck changes are stored as hidden Verbose diagnostics."
)
_MUSIC_GATE_T = {
    "es": (
        "Pasar música",
        "Solo modo App. Cuando el detector FireRedVAD oye música, el audio original de la app seleccionada se superpone bajo el doblaje continuo (el doblaje nunca se detiene; la capa Demucs se silencia). Permanece activo con voces y breves pausas; se desactiva tras habla sostenida. Entra solo con música clara y sostenida (habla ≤3%, ~1,25 s). Mientras el doblaje suena sobre la música, la capa baja automáticamente al 25% de su ganancia de subida/Bg y vuelve suavemente al terminar; las puntuaciones por ventana y la atenuación quedan como diagnósticos ocultos de Verbose. Bg ajusta en vivo el volumen de la capa de música — pruébalo para una mejor mezcla. Fundido/crossfade exponencial de 1,5 s con la capa Demucs; solo CPU; se aplica en vivo. Requiere el detector FireRedVAD en Configuración / Modelos (~2,3 MB).",
    ),
    "fr": (
        "Laisser passer la musique",
        "Mode App uniquement. Quand le détecteur FireRedVAD entend de la musique, l'audio d'origine de l'application sélectionnée est ajouté sous le doublage continu (le doublage ne s'arrête jamais ; le lit Demucs est coupé). Reste actif avec les voix et les courtes pauses ; se coupe après une parole soutenue. N'entre que sur une musique claire et soutenue (parole ≤3 %, ~1,25 s). Quand le doublage passe sur la musique, la couche s'abaisse automatiquement à 25 % de son gain de montée/Bg puis remonte doucement à l'arrêt ; scores par fenêtre et atténuation sont enregistrés comme diagnostics masqués de Verbose. Bg règle en direct le volume de la couche musique — ajustez-le pour un meilleur mix. Fondu/crossfade exponentiel de 1,5 s avec le lit Demucs ; CPU uniquement ; s'applique en direct. Nécessite le détecteur FireRedVAD dans Configuration / Modèles (~2,3 Mo).",
    ),
    "de": (
        "Musik durchlassen",
        "Nur App-Modus. Wenn der FireRedVAD-Detektor Musik erkennt, wird das Original-Audio der gewählten App unter den durchgehenden Dub gelegt (Dub stoppt nie; Demucs-Bett stumm). Bleibt bei Gesang und kurzen Lücken aktiv; endet nach anhaltender Sprache. Startet nur bei klarer, anhaltender Musik (Sprache ≤3 %, ~1,25 s). Läuft der Dub über Musik, wird die Schicht automatisch auf 25 % ihrer Anstiegs-/Bg-Verstärkung gedämpft und danach weich angehoben; Fensterwerte und Dämpfung stehen als versteckte Verbose-Diagnosen im Log. Bg regelt die Lautstärke der Musikschicht live — zum besseren Mix anpassen. 1,5-s-Exponentialblende/Crossfade mit dem Demucs-Bett; nur CPU; wirkt live. Benötigt den FireRedVAD-Detektor in Einstellungen / Modelle (~2,3 MB).",
    ),
    "it": (
        "Lascia passare la musica",
        "Solo modalità App. Quando il rilevatore FireRedVAD sente musica, l'audio originale dell'app selezionata viene sovrapposto sotto il doppiaggio continuo (il doppiaggio non si ferma mai; letto Demucs silenziato). Resta attivo con voci e brevi pause; termina dopo parlato continuo. Entra solo con musica chiara e sostenuta (parlato ≤3%, ~1,25 s). Quando il doppiaggio suona sulla musica, il livello scende automaticamente al 25% del suo guadagno di salita/Bg e risale dolcemente alla fine; punteggi per finestra e attenuazione sono salvati come diagnostica nascosta di Verbose. Bg regola in tempo reale il volume del livello musicale — provalo per un mix migliore. Dissolvenza/crossfade esponenziale di 1,5 s con il letto Demucs; solo CPU; si applica in tempo reale. Richiede il rilevatore FireRedVAD in Impostazioni / Modelli (~2,3 MB).",
    ),
    "pt": (
        "Reproduzir música",
        "Somente modo App. Quando o detector FireRedVAD ouve música, o áudio original do app selecionado é sobreposto sob a dublagem contínua (a dublagem nunca para; a camada Demucs é silenciada). Permanece ativo com vozes e breves pausas; sai após fala sustentada. Entra só com música clara e sustentada (fala ≤3%, ~1,25 s). Enquanto a dublagem toca sobre a música, a camada abaixa automaticamente para 25% do seu ganho de subida/Bg e volta suavemente ao parar; pontuações por janela e atenuação ficam como diagnósticos ocultos de Verbose. Bg ajusta ao vivo o volume da camada de música — ajuste para uma melhor mixagem. Fade/crossfade exponencial de 1,5 s com a camada Demucs; apenas CPU; aplica ao vivo. Requer o detector FireRedVAD em Configurações / Modelos (~2,3 MB).",
    ),
    "ru": (
        "Пропускать музыку",
        "Только режим приложения. Когда детектор FireRedVAD слышит музыку, исходное аудио выбранного приложения добавляется поверх непрерывного дубляжа (дубляж не останавливается; дорожка Demucs приглушается). Остаётся активным при вокале и коротких паузах; отключается после устойчивой речи. Вход только на чистой устойчивой музыке (речь ≤3 %, ~1,25 с). Когда дубляж звучит поверх музыки, слой автоматически приглушается до 25 % усиления разгона/Bg и плавно возвращается после остановки; оценки окон и приглушение пишутся как скрытая диагностика Verbose. Bg регулирует громкость музыкального слоя в реальном времени — настройте для лучшего микса. Экспоненциальный фейд/кроссфейд 1,5 с с дорожкой Demucs; только CPU; применяется в реальном времени. Нужен детектор FireRedVAD в разделе Настройки / Модели (~2,3 МБ).",
    ),
    "ja": (
        "音楽をそのまま再生",
        "App モード限定。FireRedVAD 検出器が音楽を検知すると、選択したアプリの元の音声を連続ダブの下に重ねます（ダブは停止せず、Demucs ベッドはミュート）。ボーカルや短い無音でも継続し、持続する発話で解除。明瞭で持続する音楽（発話 ≤3%、約 1.25 秒）でのみ入り、ダブが音楽の上で鳴るとレイヤーはランプ/Bg ゲインの 25% まで自動的に下がり、終了時に滑らかに戻ります。窓ごとのスコアとダックは Verbose の隠し診断として保存。Bg で音楽レイヤーの音量をライブ調整できます — ミックスに合わせて調整してください。Demucs ベッドとの 1.5 秒の指数フェード/クロスフェード、CPU のみ、ライブ適用。Setup / Models に FireRedVAD 検出器が必要です（約 2.3 MB）。",
    ),
    "ko": (
        "음악 그대로 재생",
        "App 모드 전용. FireRedVAD 감지기가 음악을 들으면 선택한 앱의 원본 오디오를 연속 더빙 아래에 겹칩니다(더빙은 멈추지 않으며 Demucs 베드는 음소거). 보컬과 짧은 공백에서도 유지되며 지속적인 발화 후 해제됩니다. 명확하고 지속되는 음악(발화 ≤3%, ~1.25초)에서만 진입하며, 더빙이 음악 위에서 재생되면 레이어가 램프/Bg 게인의 25%로 자동 감쇠하고 끝나면 부드럽게 복귀합니다. 윈도별 점수와 감쇠는 Verbose 숨김 진단으로 기록됩니다. Bg로 음악 레이어 볼륨을 실시간 조절 — 더 나은 믹스를 위해 조정하세요. Demucs 베드와 1.5초 지수 페이드/크로스페이드, CPU 전용, 라이브 적용. Setup / Models에 FireRedVAD 감지기가 필요합니다(~2.3 MB).",
    ),
    "zh": (
        "直接播放音乐",
        "仅 App 模式。FireRedVAD 检测器听到音乐时，将所选应用的原始音频叠加在连续配音下方（配音不会停止；Demucs 底声静音）。人声和短暂间隙时保持开启，持续语音后退出。仅在清晰且持续的音乐（语音 ≤3%，约 1.25 秒）时进入；配音在音乐上播放时，音乐层自动降到其渐变/Bg 增益的 25%，结束后平滑恢复；逐窗分数和闪避记录为 Verbose 隐藏诊断。Bg 可实时调节音乐层音量——可尝试调整以获得更好的混音。与 Demucs 底层之间 1.5 秒指数渐变/交叉淡化；仅 CPU；实时生效。需要 Setup / Models 中的 FireRedVAD 检测器（约 2.3 MB）。",
    ),
    "ar": (
        "تمرير الموسيقى",
        "وضع App فقط. عندما يلتقط كاشف FireRedVAD الموسيقى، يُضاف صوت التطبيق المحدد الأصلي كطبقة أسفل الدبلجة المستمرة (الدبلجة لا تتوقف؛ طبقة Demucs مكتومة). يبقى مفعّلًا مع الغناء والفواصل القصيرة، ويتوقف بعد الكلام المستمر. يدخل فقط مع موسيقى واضحة ومستمرة (كلام ≤3٪، نحو 1.25 ث). عند تشغيل الدبلجة فوق الموسيقى تنخفض الطبقة تلقائيًا إلى 25% من كسب التصعيد/Bg وتعود بسلاسة عند التوقف؛ تُحفظ درجات النوافذ والتخفيض كتشخيصات Verbose مخفية. يتحكم Bg في مستوى صوت طبقة الموسيقى مباشرةً — جرّب تعديله لخلط أفضل. تلاشٍ أسي/تدرّج 1.5 ثانية مع طبقة Demucs؛ CPU فقط؛ يُطبّق مباشرةً. يتطلب كاشف FireRedVAD في Setup / Models (~2.3 MB).",
    ),
}
for _lang, (_lbl, _body) in _MUSIC_GATE_T.items():
    UI_STRINGS.setdefault(_lang, {}).update({_MUSIC_GATE_LABEL: _lbl, _MUSIC_GATE_INFO_EN: _body})

_MUSIC_RAMP_LABELS_T = {
    "es": ("Subir música", "Inicio %:", "Espera (s):", "Subida (s):"),
    "fr": ("Montée musique", "Début % :", "Maintien (s) :", "Montée (s) :"),
    "de": ("Musik hochfahren", "Start %:", "Halten (s):", "Anstieg (s):"),
    "it": ("Salita musica", "Inizio %:", "Attesa (s):", "Salita (s):"),
    "pt": ("Subir música", "Início %:", "Espera (s):", "Subida (s):"),
    "ru": ("Нарастание музыки", "Старт %:", "Удержание (с):", "Подъём (с):"),
    "ja": ("音楽をランプアップ", "開始 %:", "保持 (秒):", "ランプ (秒):"),
    "ko": ("음악 램프 업", "시작 %:", "유지 (초):", "램프 (초):"),
    "zh": ("音乐渐强", "起始 %:", "保持 (秒):", "渐强 (秒):"),
    "ar": ("تصعيد الموسيقى", "البداية %:", "الثبات (ث):", "التصعيد (ث):"),
}
for _lang, (_ramp, _start, _hold, _ramp_s) in _MUSIC_RAMP_LABELS_T.items():
    UI_STRINGS.setdefault(_lang, {}).update({
        "Ramp up music": _ramp, "Start %:": _start, "Hold (s):": _hold, "Ramp (s):": _ramp_s,
    })

_MUSIC_RAMP_INFO_EN = (
    "Jumping straight to full Bg volume when music returns can let the background "
    "overpower the dubbing voice — especially at layer handoffs where slight audio "
    "delays create hard edges.\n\n"
    "Ramp up music eases each music entry in: Start % is a share of Bg, so it starts "
    "at that fraction of live Bg, holds for Hold (s), then rises to 100% of live Bg "
    "over the Ramp (s) time (default 2 s, 0.1–8 s). "
    "This softens those edges so the voice stays clear while the music settles "
    "underneath. Applies from the next music entry.\n\n"
    "Disabled when the HarmoChrono backend is selected (its continuous low-latency bed uses "
    "direct 0.5 s crossfades and does not need the ramp); available only with Demucs."
)
_MUSIC_RAMP_INFO_T = {
    "es": (
        "Saltar directamente al volumen Bg completo cuando vuelve la música puede "
        "hacer que el fondo tape la voz del doblaje, sobre todo en los relevos de "
        "capa donde pequeños retrasos de audio crean cortes bruscos.\n\n"
        "Subir música suaviza cada entrada de música: Inicio % es una parte de Bg, "
        "así que empieza en esa fracción del Bg en vivo, se mantiene durante "
        "Espera (s) y luego sube hasta el 100% del Bg en vivo durante el "
        "tiempo Subida (s) (2 s por defecto, 0,1–8 s). Esto suaviza esos bordes para "
        "que la voz siga clara mientras la música se asienta debajo. Se aplica desde "
        "la siguiente entrada de música.\n\n"
        "Desactivado cuando se selecciona HarmoChrono (su lecho continuo de baja latencia usa "
        "fundidos cruzados directos de 0,5 s y no necesita la subida); disponible solo con Demucs."
    ),
    "fr": (
        "Passer directement au volume Bg complet au retour de la musique peut faire "
        "dominer le fond sur la voix du doublage — surtout lors des bascules de "
        "couche où de légers délais audio créent des ruptures brutales.\n\n"
        "Montée musique adoucit chaque entrée musicale : Début % est une part de Bg, "
        "elle démarre donc à cette fraction du Bg en direct, maintient pendant "
        "Maintien (s), puis monte jusqu'à 100 % du Bg en direct pendant le "
        "temps Montée (s) (2 s par défaut, 0,1–8 s). Cela adoucit ces transitions "
        "pour que la voix reste claire pendant que la musique s'installe dessous. "
        "S'applique dès l'entrée musicale suivante.\n\n"
        "Désactivé lorsque HarmoChrono est sélectionné (son lit continu à faible latence utilise "
        "des fondus croisés directs de 0,5 s et n'a pas besoin de la montée) ; disponible uniquement avec Demucs."
    ),
    "de": (
        "Springt die Musik direkt auf volle Bg-Lautstärke, kann der Hintergrund die "
        "Dub-Stimme übertönen — besonders an Schichtübergängen, an denen kleine "
        "Audioverzögerungen harte Kanten erzeugen.\n\n"
        "Musik hochfahren glättet jeden Musikeinstieg: Start % ist ein Anteil von Bg, "
        "der Pegel startet also bei diesem Anteil des aktiven Bg, hält für "
        "Halten (s) und steigt dann über die Anstieg (s)-Zeit "
        "(Standard 2 s, 0,1–8 s) auf 100 % des aktiven Bg. Das mildert diese Kanten, damit "
        "die Stimme klar bleibt, während die Musik darunter einschwingt. Gilt ab "
        "dem nächsten Musikeinstieg.\n\n"
        "Deaktiviert bei ausgewähltem HarmoChrono (sein kontinuierliches Bett mit geringer Latenz "
        "nutzt direkte 0,5-s-Überblendungen und braucht den Anstieg nicht); nur mit Demucs verfügbar."
    ),
    "it": (
        "Saltare direttamente al volume Bg pieno quando torna la musica può far sì "
        "che il sottofondo copra la voce del doppiaggio — soprattutto ai passaggi "
        "di livello, dove piccoli ritardi audio creano stacchi bruschi.\n\n"
        "Salita musica ammorbidisce ogni ingresso musicale: Inizio % è una quota di "
        "Bg, quindi parte da quella frazione del Bg attivo, resta per Attesa (s), "
        "poi sale al 100% del Bg attivo per il tempo Salita (s) "
        "(2 s predefinito, 0,1–8 s). Questo attenua quei bordi così la voce resta "
        "chiara mentre la musica si assesta sotto. Si applica dal prossimo ingresso "
        "musicale.\n\n"
        "Disattivato quando è selezionato HarmoChrono (il suo letto continuo a bassa latenza usa "
        "dissolvenze incrociate dirette di 0,5 s e non richiede la salita); disponibile solo con Demucs."
    ),
    "pt": (
        "Saltar direto para o volume Bg total quando a música volta pode fazer o "
        "fundo abafar a voz da dublagem — sobretudo nas trocas de camada, onde "
        "pequenos atrasos de áudio criam cortes bruscos.\n\n"
        "Subir música suaviza cada entrada musical: Início % é uma fração de Bg, "
        "então começa nessa fração do Bg ao vivo, mantém por Espera (s) e depois "
        "sobe até 100% do Bg ao vivo durante o tempo Subida (s) "
        "(2 s padrão, 0,1–8 s). Isso suaviza essas bordas para que a voz continue "
        "clara enquanto a música se acomoda por baixo. Aplica-se a partir da próxima "
        "entrada musical.\n\n"
        "Desativado quando HarmoChrono está selecionado (seu leito contínuo de baixa latência usa "
        "crossfades diretos de 0,5 s e não precisa da subida); disponível apenas com Demucs."
    ),
    "ru": (
        "Если музыка сразу возвращается на полную громкость Bg, фон может "
        "перекрыть голос дубляжа — особенно на стыках слоёв, где небольшие "
        "задержки звука создают резкие переходы.\n\n"
        "Нарастание музыки смягчает каждое появление музыки: Старт % — доля Bg, "
        "поэтому старт идёт с этой доли текущего Bg, удержание Удержание (с), "
        "затем подъём до 100% текущего Bg за время Подъём (с) "
        "(по умолчанию 2 с, 0,1–8 с). Это сглаживает края, чтобы голос оставался "
        "чётким, пока музыка плавно уходит под него. Применяется со следующего "
        "появления музыки.\n\n"
        "Отключается при выборе HarmoChrono (непрерывная подложка с малой задержкой использует "
        "прямые 0,5-с кроссфейды и не нуждается в нарастании); доступно только с Demucs."
    ),
    "ja": (
        "音楽が戻るときにいきなり Bg のフル音量まで上がると、特にレイヤー切替時の"
        "わずかな音声遅延による急な切り替わりで、背景がダブ音声を圧倒することが"
        "あります。\n\n"
        "音楽をランプアップは各音楽入口を滑らかにします。開始 % は Bg に対する割合で、その分のライブ Bg から始まり、"
        "保持 (秒) の間そのまま維持し、ランプ (秒) の時間（既定 2 秒、0.1～8 秒）"
        "でライブ Bg の 100% まで上がります。これにより切り替わりの角が和らぎ、音楽が下で"
        "落ち着く間も声がはっきり保たれます。次の音楽入口から適用されます。\n\n"
        "HarmoChrono 選択時は無効になります（低遅延の連続ベッドが直接 0.5 秒クロスフェードを"
        "使うためランプ不要）。Demucs でのみ利用可能です。"
    ),
    "ko": (
        "음악이 돌아올 때 곧바로 Bg 전체 볼륨으로 치솟으면 배경음이 더빙 목소리를 "
        "덮을 수 있습니다. 특히 레이어 전환 시 약간의 오디오 지연이 강한 경계를 "
        "만들 때 그렇습니다.\n\n"
        "음악 램프 업은 각 음악 진입을 완만하게 만듭니다. 시작 %는 Bg 대비 비율이며, "
        "그 비율의 현재 Bg에서 시작해 유지 (초) 동안 머문 뒤 램프 (초) 시간(기본 2초, 0.1–8초) 동안 현재 Bg의 100%까지 "
        "올라갑니다. 이렇게 경계를 부드럽게 해 목소리는 선명하게 유지되고 음악은 "
        "그 아래로 자연스럽게 깔립니다. 다음 음악 진입부터 적용됩니다.\n\n"
        "HarmoChrono 선택 시 비활성화됩니다(저지연 연속 베드가 직접 0.5초 크로스페이드를 사용하므로 "
        "램프가 필요 없음). Demucs에서만 사용 가능합니다."
    ),
    "zh": (
        "音乐回来时直接跳到完整 Bg 音量，可能让背景盖过配音人声——尤其在音频层"
        "切换时，轻微延迟会造成生硬的边缘。\n\n"
        "音乐渐强会让每次音乐进入更平滑：起始 % 是 Bg 的比例，因此从该比例的实时 Bg 开始，保持 保持 (秒)，再用 "
        "渐强 (秒) 的时间（默认 2 秒，0.1–8 秒）升到实时 Bg 的 100%。这样能柔化这些边缘，"
        "让人声保持清晰，同时音乐在下方自然铺开。从下一次音乐进入开始生效。\n\n"
        "选择 HarmoChrono 时禁用（其低延迟连续底声直接使用 0.5 秒交叉淡化，不需要渐强）；"
        "仅 Demucs 后端可用。"
    ),
    "ar": (
        "القفز مباشرةً إلى مستوى Bg الكامل عند عودة الموسيقى قد يجعل الخلفية تطغى "
        "على صوت الدبلجة — خصوصًا عند انتقال الطبقات حيث تُنشئ تأخيرات الصوت "
        "الطفيفة حواف حادة.\n\n"
        "تصعيد الموسيقى يلطّف كل دخول للموسيقى: البداية % نسبة من Bg، لذا يبدأ من تلك النسبة من Bg المباشر، ويثبت لمدة "
        "الثبات (ث)، ثم يرتفع إلى 100% من Bg المباشر خلال زمن التصعيد (ث) (الافتراضي 2 ث، "
        "0.1–8 ث). هذا يلطّف تلك الحواف ليبقى الصوت واضحًا بينما تستقر الموسيقى في "
        "الخلفية. يُطبّق بدءًا من دخول الموسيقى التالي.\n\n"
        "يُعطّل عند اختيار HarmoChrono (فطبقة الخلفية المستمرة منخفضة التأخير تستخدم تلاشيًا "
        "متقاطعًا مباشرًا 0.5 ث ولا تحتاج إلى التصعيد)؛ متاح فقط مع Demucs."
    ),
}
for _lang, _body in _MUSIC_RAMP_INFO_T.items():
    UI_STRINGS.setdefault(_lang, {})[_MUSIC_RAMP_INFO_EN] = _body

_HARMOCRONO_LABEL = "HarmoChrono splitter"
_HARMOCRONO_INFO_EN = (
    "Experimental App-mode test (optional local package). Replaces the Demucs bed with the tiny "
    "HarmoChrono sep_base_48k splitter: the accompaniment stem plays under the continuous dub at "
    "Bg and ducks to 25% while the dub speaks; original app audio still plays for music-only "
    "passthrough. CPU/GPU; Demucs is paused while on. Weights are CC-BY-NC-SA-4.0 (non-commercial). "
    "Applies live."
)
_HARMOCRONO_T = {
    "es": ("Separador HarmoChrono",
           "Prueba experimental en modo App (paquete local opcional). Sustituye el lecho Demucs por el pequeño separador HarmoChrono sep_base_48k: la pista de acompañamiento suena bajo el doblaje continuo a Bg y baja al 25% mientras habla el doblaje; el audio original de la app sigue para el paso solo de música. CPU/GPU; Demucs se pausa mientras está activo. Pesos CC-BY-NC-SA-4.0 (no comercial). Se aplica en vivo."),
    "fr": ("Séparateur HarmoChrono",
           "Test expérimental en mode App (paquet local optionnel). Remplace le lit Demucs par le petit séparateur HarmoChrono sep_base_48k : la piste d'accompagnement joue sous le doublage continu à Bg et baisse à 25 % quand le doublage parle ; l'audio d'origine de l'app reste pour le passage musique seule. CPU/GPU ; Demucs est mis en pause. Poids CC-BY-NC-SA-4.0 (non commercial). S'applique en direct."),
    "de": ("HarmoChrono-Trenner",
           "Experimenteller App-Modus-Test (optionales lokales Paket). Ersetzt das Demucs-Bett durch den kleinen HarmoChrono-Trenner sep_base_48k: die Begleitungs-Spur läuft unter dem durchgehenden Dub mit Bg und wird auf 25 % gedämpft, während der Dub spricht; Original-App-Audio bleibt für reine Musik-Durchleitung. CPU/GPU; Demucs pausiert bei Aktivierung. Gewichte CC-BY-NC-SA-4.0 (nicht kommerziell). Wirkt live."),
    "it": ("Separatore HarmoChrono",
           "Test sperimentale in modalità App (pacchetto locale opzionale). Sostituisce il letto Demucs con il piccolo separatore HarmoChrono sep_base_48k: la traccia di accompagnamento suona sotto il doppiaggio continuo a Bg e scende al 25% mentre il doppiaggio parla; l'audio originale dell'app resta per il passaggio solo musica. CPU/GPU; Demucs in pausa quando attivo. Pesi CC-BY-NC-SA-4.0 (non commerciale). Si applica dal vivo."),
    "pt": ("Separador HarmoChrono",
           "Teste experimental no modo App (pacote local opcional). Substitui o leito Demucs pelo pequeno separador HarmoChrono sep_base_48k: a faixa de acompanhamento toca sob a dublagem contínua em Bg e abaixa para 25% enquanto a dublagem fala; o áudio original do app continua para passagem só de música. CPU/GPU; Demucs fica pausado enquanto ativo. Pesos CC-BY-NC-SA-4.0 (não comercial). Aplica ao vivo."),
    "ru": ("Разделитель HarmoChrono",
           "Экспериментальный тест в режиме App (необязательный локальный пакет). Заменяет подложку Demucs маленьким разделителем HarmoChrono sep_base_48k: дорожка аккомпанемента играет под непрерывным дубляжем на Bg и приглушается до 25%, пока говорит дубляж; исходное аудио приложения остаётся для пропуска одной музыки. CPU/GPU; Demucs на паузе. Веса CC-BY-NC-SA-4.0 (некоммерческие). Применяется сразу."),
    "ja": ("HarmoChrono スプリッター",
           "App モード限定の実験的テスト（任意のローカルパッケージ）。Demucs ベッドを小型の HarmoChrono sep_base_48k に置き換えます：伴奏ステムが連続ダブの下で Bg の音量で流れ、ダブ発話中は 25% にダッキング。音楽のみのパススルーには元のアプリ音声を使用。CPU/GPU、有効中 Demucs は一時停止。重みは CC-BY-NC-SA-4.0（非商用）。ライブ適用。"),
    "ko": ("HarmoChrono 분리기",
           "App 모드 전용 실험 테스트(선택적 로컬 패키지). Demucs 베드를 소형 HarmoChrono sep_base_48k로 교체합니다: 반주 스템이 연속 더빙 아래에서 Bg로 재생되고 더빙이 말하는 동안 25%로 덕킹됩니다. 음악만 통과할 때는 앱 원본 오디오를 유지합니다. CPU/GPU, 켜져 있는 동안 Demucs 일시 정지. 가중치 CC-BY-NC-SA-4.0(비상업). 실시간 적용."),
    "zh": ("HarmoChrono 分离器",
           "App 模式实验性测试（可选本地包）。用小型 HarmoChrono sep_base_48k 分离器替代 Demucs 底声：伴奏分轨在连续配音下以 Bg 音量播放，配音说话时压低到 25%；仅音乐直通时仍播放应用原始音频。CPU/GPU；开启时暂停 Demucs。权重 CC-BY-NC-SA-4.0（非商业）。实时生效。"),
    "ar": ("فاصل HarmoChrono",
           "اختبار تجريبي في وضع App (حزمة محلية اختيارية). يستبدل طبقة Demucs بفاصل HarmoChrono sep_base_48k الصغير: تعمل طبقة المرافقة تحت الدبلجة المستمرة بمستوى Bg وتخفض إلى 25% أثناء كلام الدبلجة؛ ويبقى صوت التطبيق الأصلي لتمرير الموسيقى فقط. CPU/GPU؛ يتوقف Demucs مؤقتًا عند التفعيل. الأوزان CC-BY-NC-SA-4.0 (غير تجارية). يُطبّق مباشرةً."),
}
for _lang, (_lbl, _body) in _HARMOCRONO_T.items():
    UI_STRINGS.setdefault(_lang, {}).update({_HARMOCRONO_LABEL: _lbl, _HARMOCRONO_INFO_EN: _body})

_BG_HARMOCRONO_LABEL = "Keep background music/noise (HarmoChrono removes voices — App mode)"
_BG_BACKEND_INFO_EN = (
    "App mode only. Choose the background bed backend in Setup / Models → Background voice remover "
    "(default HarmoChrono) and turn it on/off with this Keep background music/noise checkbox.\n\n"
    "HarmoChrono: near-real-time 48 kHz stereo splitter (10 ms hops, ~53 ms algorithmic delay + normal "
    "buffering). Plays the accompaniment stem at Bg (ducked 25% while TTS speaks); original app audio "
    "still handles Pass through music; Demucs is paused. Prefers GPU FP16 + CUDA Graph, CPU INT8 "
    "fallback. Install downloads the package + ~46 MB weights; weights CC-BY-NC-SA-4.0 (non-commercial).\n\n"
    "Demucs (HT-Demucs): first bed after ~9–15 s. CPU uses no VRAM but ~5 GB system RAM (private up to "
    "~9.3 GiB; low-RAM 8 GB PCs may struggle); optional GPU uses ~8.4 GB free VRAM — tick Use GPU in "
    "Setup / Models to auto-install onnxruntime-gpu (+ CUDA/cuDNN wheels if needed). Both backends: each "
    "removes ALL vocals — including sung vocals/lyrics in songs — leaving instrumental music/noise under the dub."
)
_BG_BACKEND_INFO_T = {
    "es": ("Mantener música/ruido de fondo (HarmoChrono quita las voces — modo App)",
           "Solo modo App. Elige el motor del lecho en Configuración / Modelos → Eliminador de voz de fondo "
           "(por defecto HarmoChrono) y actívalo/desactívalo con esta casilla.\n\n"
           "HarmoChrono: separador estéreo 48 kHz casi en tiempo real (saltos de 10 ms, ~53 ms de retardo "
           "algorítmico + búfer normal). Reproduce la pista de acompañamiento a Bg (atenuada al 25% mientras "
           "habla TTS); el audio original sigue para Pass through music; Demucs queda pausado. Prefiere GPU "
           "FP16 + CUDA Graph, con reserva CPU INT8. Instalar descarga el paquete + ~46 MB de pesos; pesos "
           "CC-BY-NC-SA-4.0 (no comercial).\n\n"
           "Demucs (HT-Demucs): primer lecho tras ~9–15 s. CPU no usa VRAM pero ~5 GB de RAM (privada hasta "
           "~9.3 GiB; PCs low-RAM de 8 GB pueden sufrir); GPU opcional usa ~8.4 GB de VRAM libre — marca Use GPU "
           "en Configuración / Modelos para instalar onnxruntime-gpu (+ ruedas CUDA/cuDNN si faltan). Ambos "
           "quitan TODAS las voces, incluidas voces cantadas/letras, dejando música/noise instrumental bajo el doblaje."),
    "fr": ("Garder musique/bruit de fond (HarmoChrono supprime les voix — mode App)",
           "Mode App uniquement. Choisissez le moteur du lit dans Configuration / Modèles → Suppresseur de voix "
           "de fond (HarmoChrono par défaut) et activez/désactivez avec cette case.\n\n"
           "HarmoChrono : séparateur stéréo 48 kHz quasi temps réel (pas de 10 ms, ~53 ms de délai algorithmique "
           "+ tampon normal). Joue la piste d'accompagnement à Bg (atténuée à 25 % quand le TTS parle) ; l'audio "
           "d'origine reste pour Pass through music ; Demucs est en pause. Préfère GPU FP16 + CUDA Graph, repli "
           "CPU INT8. Installer télécharge le paquet + ~46 MB de poids ; poids CC-BY-NC-SA-4.0 (non commercial).\n\n"
           "Demucs (HT-Demucs) : premier lit après ~9–15 s. CPU n'utilise pas de VRAM mais ~5 GB de RAM (privée "
           "jusqu'à ~9.3 GiB ; PC low-RAM 8 GB peuvent peiner) ; GPU optionnel utilise ~8.4 GB de VRAM libre — "
           "cochez Use GPU dans Configuration / Modèles pour installer onnxruntime-gpu (+ roues CUDA/cuDNN si "
           "nécessaire). Les deux suppriment TOUTES les voix, y compris chant/paroles, laissant la musique/noise "
           "instrumentale sous le doublage."),
    "de": ("Hintergrundmusik/-geräusche behalten (HarmoChrono entfernt Stimmen — App-Modus)",
           "Nur App-Modus. Wähle die Bett-Engine in Einstellungen / Modelle → Hintergrund-Stimmenentferner "
           "(Standard HarmoChrono) und schalte sie mit diesem Kästchen ein/aus.\n\n"
           "HarmoChrono: nahezu echtzeitfähiger 48-kHz-Stereo-Splitter (10-ms-Schritte, ~53 ms algorithmische "
           "Verzögerung + normale Pufferung). Spielt die Begleitungs-Spur mit Bg (auf 25 % gedämpft, während TTS "
           "spricht); Original-App-Audio bleibt für Pass through music; Demucs pausiert. Bevorzugt GPU FP16 + "
           "CUDA Graph, CPU-INT8-Fallback. Install lädt Paket + ~46 MB Gewichte; Gewichte CC-BY-NC-SA-4.0 "
           "(nicht kommerziell).\n\n"
           "Demucs (HT-Demucs): erstes Bett nach ~9–15 s. CPU nutzt keinen VRAM, aber ~5 GB RAM (privat bis "
           "~9.3 GiB; Low-RAM-PCs mit 8 GB können kämpfen); optionale GPU nutzt ~8.4 GB freien VRAM — Use GPU in "
           "Einstellungen / Modelle aktivieren, um onnxruntime-gpu (+ CUDA/cuDNN-Wheels bei Bedarf) zu installieren. "
           "Beide entfernen ALLE Stimmen, inkl. Gesang/Lyrics, und lassen instrumentelle Musik/Noise unter dem Dub."),
    "it": ("Mantieni musica/rumore di sottofondo (HarmoChrono rimuove le voci — modalità App)",
           "Solo modalità App. Scegli il motore del letto in Impostazioni / Modelli → Rimozione voce di sfondo "
           "(predefinito HarmoChrono) e attivalo/disattivalo con questa casella.\n\n"
           "HarmoChrono: separatore stereo 48 kHz quasi in tempo reale (passi da 10 ms, ~53 ms di ritardo "
           "algoritmico + buffer normale). Riproduce la traccia di accompagnamento a Bg (abbassata al 25% mentre "
           "parla il TTS); l'audio originale resta per Pass through music; Demucs è in pausa. Preferisce GPU FP16 "
           "+ CUDA Graph, fallback CPU INT8. Installa scarica pacchetto + ~46 MB pesi; pesi CC-BY-NC-SA-4.0 (non "
           "commerciale).\n\n"
           "Demucs (HT-Demucs): primo letto dopo ~9–15 s. CPU non usa VRAM ma ~5 GB RAM (privata fino a ~9.3 GiB; "
           "PC low-RAM 8 GB possono soffrire); GPU opzionale usa ~8.4 GB VRAM liberi — spunta Use GPU in "
           "Impostazioni / Modelli per installare onnxruntime-gpu (+ ruote CUDA/cuDNN se mancano). Entrambi "
           "rimuovono TUTTE le voci, incluse voci cantate/testi, lasciando musica/noise strumentale sotto il doppiaggio."),
    "pt": ("Manter música/ruído de fundo (HarmoChrono remove as vozes — modo App)",
           "Somente modo App. Escolha o motor do leito em Configurações / Modelos → Removedor de voz de fundo "
           "(padrão HarmoChrono) e ligue/desligue nesta caixa.\n\n"
           "HarmoChrono: separador estéreo 48 kHz quase em tempo real (passos de 10 ms, ~53 ms de atraso "
           "algorítmico + buffer normal). Toca a faixa de acompanhamento em Bg (abaixada para 25% enquanto o TTS "
           "fala); o áudio original continua para Pass through music; Demucs fica pausado. Prefere GPU FP16 + "
           "CUDA Graph, fallback CPU INT8. Instalar baixa pacote + ~46 MB de pesos; pesos CC-BY-NC-SA-4.0 (não "
           "comercial).\n\n"
           "Demucs (HT-Demucs): primeiro leito após ~9–15 s. CPU não usa VRAM mas ~5 GB de RAM (privada até "
           "~9.3 GiB; PCs low-RAM de 8 GB podem sofrer); GPU opcional usa ~8.4 GB de VRAM livre — marque Use GPU "
           "em Configurações / Modelos para instalar onnxruntime-gpu (+ pacotes CUDA/cuDNN se faltarem). Ambos "
           "removem TODAS as vozes, incluindo vocais cantados/letras, deixando música/ruído instrumental sob a dublagem."),
    "ru": ("Оставлять фоновую музыку/шум (HarmoChrono удаляет голоса — режим App)",
           "Только режим App. Выберите движок подложки в Настройки / Модели → Удаление фонового голоса "
           "(по умолчанию HarmoChrono) и включайте/выключайте этот флажок.\n\n"
           "HarmoChrono: почти реального времени стерео-разделитель 48 кГц (шаг 10 мс, ~53 мс алгоритмической "
           "задержки + обычная буферизация). Играет дорожку аккомпанемента на Bg (приглушается до 25%, пока "
           "говорит TTS); исходное аудио остаётся для Pass through music; Demucs на паузе. Предпочитает GPU FP16 "
           "+ CUDA Graph, запасной CPU INT8. Установка скачивает пакет + ~46 МБ весов; веса CC-BY-NC-SA-4.0 "
           "(некоммерческие).\n\n"
           "Demucs (HT-Demucs): первая подложка через ~9–15 с. CPU не использует VRAM, но ~5 ГБ RAM (private до "
           "~9.3 ГиБ; на 8-ГБ low-RAM ПК может не хватить); опциональный GPU использует ~8.4 ГБ свободной VRAM — "
           "включите Use GPU в Настройки / Модели, чтобы поставить onnxruntime-gpu (+ пакеты CUDA/cuDNN при "
           "необходимости). Оба удаляют ВСЕ голоса, включая вокал/текст песен, оставляя инструментал/шум под дубляжем."),
    "ja": ("背景音楽/ノイズを残す (HarmoChrono が声を除去 — App モード)",
           "App モード限定。Setup / Models → Background voice remover でバックエンドを選び（既定 HarmoChrono）、"
           "このチェックボックスでオン/オフします。\n\n"
           "HarmoChrono：ほぼリアルタイムの 48 kHz ステレオ分離（10 ms ホップ、約 53 ms のアルゴリズム遅延＋"
           "通常のバッファリング）。伴奏ステムを Bg で再生（TTS 発話中は 25% にダッキング）。元のアプリ音声は "
           "Pass through music を担当し、Demucs は一時停止。GPU FP16 + CUDA Graph 優先、CPU INT8 フォールバック。"
           "Install でパッケージ + 約 46 MB の重みを取得。重みは CC-BY-NC-SA-4.0（非商用）。\n\n"
           "Demucs (HT-Demucs)：最初のベッドは約 9～15 秒後。CPU は VRAM を使わず約 5 GB の RAM（プライベートは"
           "約 9.3 GiB まで、8 GB の低 RAM PC では厳しい場合あり）。GPU は約 8.4 GB の空き VRAM を使用 — "
           "Setup / Models で Use GPU をチェックすると onnxruntime-gpu（必要なら CUDA/cuDNN ホイール）を自動導入。"
           "両者とも歌詞付き歌唱を含むすべての声を除去し、インストゥルメンタルの音楽/ノイズをダブの下に残します。"),
    "ko": ("배경 음악/소음 유지 (HarmoChrono가 목소리 제거 — App 모드)",
           "App 모드 전용. Setup / Models → Background voice remover에서 백엔드를 선택하고(기본 HarmoChrono), "
           "이 체크박스로 켜고 끕니다.\n\n"
           "HarmoChrono: 거의 실시간 48 kHz 스테레오 분리기(10 ms 홉, ~53 ms 알고리즘 지연 + 일반 버퍼링). "
           "반주 스템을 Bg로 재생(TTS가 말하는 동안 25%로 덕킹); 원본 앱 오디오는 Pass through music을 담당하고 "
           "Demucs는 일시 정지됩니다. GPU FP16 + CUDA Graph 우선, CPU INT8 폴백. Install은 패키지 + 약 46 MB "
           "가중치를 받습니다. 가중치 CC-BY-NC-SA-4.0(비상업).\n\n"
           "Demucs(HT-Demucs): 첫 베드는 약 9–15초 후. CPU는 VRAM을 쓰지 않지만 RAM 약 5 GB(프라이빗 최대 약 "
           "9.3 GiB; 8 GB 저RAM PC는 어려울 수 있음); 선택적 GPU는 빈 VRAM 약 8.4 GB 사용 — Setup / Models에서 "
           "Use GPU를 선택하면 onnxruntime-gpu(+ 필요 시 CUDA/cuDNN 휠)를 자동 설치합니다. 두 백엔드 모두 노래 "
           "보컬/가사까지 모든 목소리를 제거하고 더빙 아래에 기악 음악/소음을 남깁니다."),
    "zh": ("保留背景音乐/噪声 (HarmoChrono 去除人声 — App 模式)",
           "仅 App 模式。在 Setup / Models → Background voice remover 选择后台引擎（默认 HarmoChrono），用此"
           "复选框开启/关闭。\n\n"
           "HarmoChrono：近实时 48 kHz 立体声分离（10 ms 步进，约 53 ms 算法延迟 + 常规缓冲）。以 Bg 播放伴奏"
           "分轨（TTS 说话时压低至 25%）；原始应用音频仍负责 Pass through music；Demucs 暂停。优先 GPU FP16 + "
           "CUDA Graph，回退 CPU INT8。Install 下载包 + 约 46 MB 权重；权重 CC-BY-NC-SA-4.0（非商业）。\n\n"
           "Demucs (HT-Demucs)：约 9–15 秒后出第一段底声。CPU 不占显存但占约 5 GB 内存（私有内存最高约 9.3 GiB；"
           "8 GB 低内存电脑可能吃力）；可选 GPU 占用约 8.4 GB 空闲显存——在 Setup / Models 勾选 Use GPU 可自动"
           "安装 onnxruntime-gpu（必要时加 CUDA/cuDNN 组件）。两者都会去除所有人声（包括歌曲人声/歌词），只在"
           "配音下保留器乐/噪声。"),
    "ar": ("الإبقاء على موسيقى/ضجيج الخلفية (HarmoChrono يزيل الأصوات — وضع App)",
           "وضع App فقط. اختر محرّك طبقة الخلفية من Setup / Models → Background voice remover (الافتراضي "
           "HarmoChrono) وشغّله/أوقفه بهذا المربع.\n\n"
           "HarmoChrono: فاصل ستيريو 48 kHz شبه فوري (خطوات 10 ms، تأخير خوارزمي ~53 ms + تخزين مؤقت عادي). "
           "يشغّل مسار المرافقة بمستوى Bg (يُخفض إلى 25% أثناء كلام TTS)؛ يبقى صوت التطبيق الأصلي لـ Pass "
           "through music؛ ويتوقف Demucs مؤقتًا. يفضّل GPU FP16 + CUDA Graph مع CPU INT8 احتياطيًا. يقوم Install "
           "بتنزيل الحزمة + نحو 46 MB أوزان؛ الأوزان CC-BY-NC-SA-4.0 (غير تجارية).\n\n"
           "Demucs (HT-Demucs): أول طبقة بعد ~9–15 ث. CPU لا يستخدم VRAM لكنه يحتاج ~5 GB RAM (خاص حتى ~9.3 GiB؛ "
           "أجهزة 8 GB قد تتعثر)؛ GPU الاختياري يستخدم ~8.4 GB VRAM حرة — فعّل Use GPU في Setup / Models لتثبيت "
           "onnxruntime-gpu (+ حزم CUDA/cuDNN عند الحاجة). كلاهما يزيل كل الأصوات، بما فيها الغناء/الكلمات، ويترك "
           "الموسيقى/الضجيج الآلي تحت الدبلجة."),
}
for _lang, (_lbl, _body) in _BG_BACKEND_INFO_T.items():
    UI_STRINGS.setdefault(_lang, {}).update({_BG_HARMOCRONO_LABEL: _lbl, _BG_BACKEND_INFO_EN: _body})

# ---------- canonical click-only (i) info-card text ----------
# Single source for app `INFO_TIPS` (title, body); English strings are translation keys in UI_STRINGS.
INFO_TIPS = {
    "wmodel": (_INFO_EN[0], _INFO_EN[3]),
    "srclang": ("Source language:", _INFO_EN[4]),
    "lock": (_INFO_EN[1], _INFO_EN[5]),
    "maxseg": ("Max chunk (s):", _INFO_EN[6]),
    "rampup": ("Ramp up", _RAMPUP_EN),
    "aftermusic": ("Post Silence", _AFTER_MUSIC_EN),
    "overlap": ("Overlap (s):", _OVERLAP_EN),
    "vad": ("VAD floor:", _INFO_EN[7]),
    "silence": ("Silence gap (s):", _INFO_EN[8]),
    "target": ("Target language:", _INFO_EN[9]),
    "englishmt": (_ENGLISH_MT_LABEL, _ENGLISH_MT_EN),
    "samebypass": (_SAME_BYPASS_LABEL, _SAME_BYPASS_EN),
    "rawbypass": (_RAW_BYPASS_LABEL, _RAW_BYPASS_INFO_EN),
    "musicpass": (_MUSIC_GATE_LABEL, _MUSIC_GATE_INFO_EN),
    "musicramp": ("Ramp up music", _MUSIC_RAMP_INFO_EN),
    "recordmode": ("Record output", _RECORD_MODE_INFO_EN),
    "warmup": ("Warm up Whisper", _WARMUP_EN),
    "collapse": ("Collapse repeated text (Whisper loop guard)", _INFO_EN[10]),
    "capture": ("Capture mode:", _INFO_EN[41]),
    "micdev": (_INFO_EN[37], _INFO_EN[38]),
    "micguard": (_INFO_EN[39], _INFO_EN[40]),
    "loopdev": ("Loopback device:", _INFO_EN[12]),
    "appcap": ("App to capture:", _INFO_EN[13]),
    "dubout": ("Play dub to:", _INFO_EN[14]),
    "bg": ("Keep background music/noise (Demucs removes voices — App mode)", _BG_BACKEND_INFO_EN),
    "bg_harmochrono": ("Keep background music/noise (HarmoChrono removes voices — App mode)", _BG_BACKEND_INFO_EN),
    "voice": ("Voice:", _TIPS_FULL_EN["voice"]),
    "gender": ("Match voice to speaker gender", _TIPS_FULL_EN["gender"]),
    "diar": ("Different voice per speaker (diarization)", _TIPS_FULL_EN["diar"]),
    "clearvoices": ("Clear voices", _CLEAR_VOICES_EN),
    "autoreset": ("Auto-reset voices every", _AUTO_RESET_EN),
    "autoresetgraceful": ("Graceful reset", _GRACEFUL_RESET_EN),
    "customref": (_INFO_EN[2], _INFO_EN[19]),
    "vol": ("Vol", _INFO_EN[20]),
    "bgvol": ("Bg", _INFO_EN[21]),
    "speed": ("Speed", _SPEED_EN),
    "uilang": ("UI:", _INFO_EN[22]),
    "autostart": ("auto-start server", _INFO_EN[23]),
    "dark": ("Dark mode", _INFO_EN[24]),
    "logfile": ("Log to file", _LOGFILE_EN),
    "updates": (_INFO_EN[25], _UPDATES_TIP_EN),
}
