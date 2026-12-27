"""Local, on-demand Windows game recognition independent of search and chat."""
from dataclasses import dataclass
import json
import os
from pathlib import Path
import re
import sys
from threading import Lock
import time
from typing import Literal


# Exact game binaries only. Never treat a generic launcher or Java runtime as a title.
_GAMES = {
    "eldenring.exe": "Elden Ring",
    "hollow_knight.exe": "Hollow Knight",
    "hollow knight.exe": "Hollow Knight",
    "hollow knight silksong.exe": "Hollow Knight Silksong",
    "stardew valley.exe": "Stardew Valley",
    "skyrimse.exe": "Skyrim", "tesv.exe": "Skyrim",
    "terraria.exe": "Terraria", "hades.exe": "Hades",
    "minecraft.windows.exe": "Minecraft",
    "ac3sp.exe": "Assassin's Creed III", "aciii.exe": "Assassin's Creed III",
    "cs2.exe": "Counter-Strike 2",
    "valorant-win64-shipping.exe": "Valorant",
    "league of legends.exe": "League of Legends",
    "rocketleague.exe": "Rocket League",
    "fortniteclient-win64-shipping.exe": "Fortnite",
    "r5apex.exe": "Apex Legends", "r5apex_dx12.exe": "Apex Legends",
    "overwatch.exe": "Overwatch 2", "wow.exe": "World of Warcraft",
    "dota2.exe": "Dota 2", "tslgame.exe": "PUBG Battlegrounds",
    "rainbowsix.exe": "Rainbow Six Siege",
    "robloxplayerbeta.exe": "Roblox",
    "genshinimpact.exe": "Genshin Impact", "starrail.exe": "Honkai Star Rail",
    "gta5.exe": "Grand Theft Auto V", "gta5_enhanced.exe": "Grand Theft Auto V",
    "gta-vc.exe": "GTA Vice City", "rdr2.exe": "Red Dead Redemption 2",
    "cyberpunk2077.exe": "Cyberpunk 2077", "witcher3.exe": "The Witcher 3",
    "bg3.exe": "Baldur's Gate 3", "bg3_dx11.exe": "Baldur's Gate 3",
    "sekiro.exe": "Sekiro", "darksoulsiii.exe": "Dark Souls III",
    "fallout4.exe": "Fallout 4", "warframe.x64.exe": "Warframe",
    "destiny2.exe": "Destiny 2", "palworld-win64-shipping.exe": "Palworld",
}
_HELPER = re.compile(r"launcher|crash|anticheat|anti.cheat|helper|updater|unins|setup|overlay|"
                     r"dedicatedserver|redist|bootstrap|webview|wallpaper(32|64)|^steam\.exe", re.I)
_FIELD = re.compile(r'^\s*"(name|installdir)"\s+"([^"\r\n]+)"', re.I | re.M)


def _title(value):
    if isinstance(value, str):
        cleaned = " ".join(re.sub("[®™]", "", value).split())
        if 0 < len(cleaned) <= 160 and not re.search(r"[/\\\x00]", cleaned):
            return cleaned
    return None


def _manifests(root, pattern):
    if not root.is_dir():
        return
    for path in root.glob(pattern):
        try:
            if path.stat().st_size <= 2_000_000:
                yield path.read_text(encoding="utf-8-sig")
        except (OSError, UnicodeError):
            continue


def _steam_titles(steamapps):
    games = {}
    for text in _manifests(steamapps, "appmanifest_*.acf"):
        fields = {k.lower(): v for k, v in _FIELD.findall(text)}
        title = _title(fields.get("name"))
        if title and fields.get("installdir"):
            games[fields["installdir"].casefold()] = title
    return games


def _epic_titles(directory):
    games = {}
    for text in _manifests(directory, "*.item"):
        try:
            data = json.loads(text)
        except (ValueError, RecursionError):
            continue
        if (not isinstance(data, dict) or data.get("bIsIncompleteInstall")
                or not data.get("bIsApplication", True) or not data.get("LaunchExecutable")):
            continue
        title, location = _title(data.get("DisplayName")), data.get("InstallLocation")
        if title and isinstance(location, str):
            folder = Path(location)
            if folder.is_absolute() and folder != folder.parent:
                games[folder] = title
    return games


class GameCatalog:
    """Look up only launched apps. Steam libraries can be on any drive."""

    def __init__(self, *, epic_directory=None):
        self.epic_directory = epic_directory or (
            Path(os.getenv("PROGRAMDATA", r"C:\ProgramData")) / "Epic/EpicGamesLauncher/Data/Manifests")
        self.names = _GAMES.copy()
        custom = json.loads(os.getenv("LORE_X_GAME_EXECUTABLES", "{}"))
        if not isinstance(custom, dict):
            raise ValueError("Expected executable names mapped to game titles")
        for name, title in custom.items():
            if not re.fullmatch(r"[^\\/:]+\.exe", name, re.I) or not _title(title):
                raise ValueError("Invalid executable name or title")
            self.names[name.casefold()] = _title(title)
        self.refresh_at = 0
        self.steam = {}

    def match(self, image: Path) -> str | None:
        exe = image.name.casefold()
        if not exe.endswith(".exe") or _HELPER.search(exe):
            return None
        if exe in self.names:
            return self.names[exe]
        if time.monotonic() >= self.refresh_at:
            self.epic = _epic_titles(self.epic_directory)
            self.steam.clear()
            self.refresh_at = time.monotonic() + 60
        for folder in image.parents:
            if folder in self.epic:
                return self.epic[folder]
            if folder.parent.name.casefold() == "common" and folder.parent.parent.name.casefold() == "steamapps":
                library = folder.parent.parent
                if library not in self.steam:
                    self.steam[library] = _steam_titles(library)
                return self.steam[library].get(folder.name.casefold())
        return None


@dataclass(frozen=True)
class GameState:
    status: Literal["idle", "detected", "ambiguous", "unsupported", "disabled", "unavailable"]
    game_name: str | None
    revision: int


class GameDetector:
    """Share a bounded scan across local tabs. Keep only the selected title between scans."""

    def __init__(self, *, scan=None, catalog=None, interval=0.8):
        self.scan = scan
        self.catalog = catalog
        self.interval = interval
        self.next_scan = 0
        self.lock = Lock()
        self.state = GameState("idle", None, 0)
        self.enabled = os.getenv("LORE_X_GAME_DETECTION", "1") == "1"

    def _select(self):
        if not self.enabled:
            return "disabled", None
        if self.scan is None:
            if sys.platform != "win32":
                return "unsupported", None
            from rpgagents.windows_games import visible_windows
            self.scan = visible_windows
        if self.catalog is None:
            self.catalog = GameCatalog()
        games = set()
        for image, focused in self.scan():
            game = self.catalog.match(image)
            if game and focused:
                return "detected", game
            if game:
                games.add(game)
        if self.state.game_name in games:
            return "detected", self.state.game_name
        if len(games) == 1:
            return "detected", games.pop()
        return ("ambiguous" if games else "idle"), None

    def current(self) -> GameState:
        with self.lock:
            if time.monotonic() < self.next_scan:
                return self.state
            try:
                status, name = self._select()
            except (OSError, ValueError, ImportError):
                status, name = "unavailable", None
            if (status, name) != (self.state.status, self.state.game_name):
                self.state = GameState(status, name, self.state.revision + 1)
            self.next_scan = time.monotonic() + self.interval
            return self.state
