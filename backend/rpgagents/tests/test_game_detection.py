"""Offline launch, focus and exit scenarios. No game installation required."""
import importlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch


class GameDetectionTests(unittest.TestCase):
    def setUp(self):
        self.assertIsNotNone(importlib.util.find_spec("rpgagents.game_detection"), "Missing game detector")
        self.module = importlib.import_module("rpgagents.game_detection")
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.epic = self.root / "EpicManifests"
        self.epic.mkdir()
        self.catalog = self.module.GameCatalog(epic_directory=self.epic)

    def test_executables_match_exactly_and_helpers_never_select_a_game(self):
        for exe, game in (("ELDENRING.EXE", "Elden Ring"), ("Hollow Knight.exe", "Hollow Knight"),
                          ("Stardew Valley.exe", "Stardew Valley"), ("SkyrimSE.exe", "Skyrim"),
                          ("VALORANT-Win64-Shipping.exe", "Valorant"), ("RocketLeague.exe", "Rocket League"),
                          ("AC3SP.exe", "Assassin's Creed III"), ("cs2.exe", "Counter-Strike 2")):
            self.assertEqual(self.catalog.match(self.root / exe), game)
        for helper in ("EldenRing.exe.bak", "Chrome.exe", "RiotClientServices.exe", "javaw.exe",
                       "steam.exe", "Launcher.exe", "EpicGamesLauncher.exe", "EldenRingHelper.exe"):
            self.assertIsNone(self.catalog.match(self.root / helper))

    def test_steam_uses_the_executable_library_and_manifest_not_the_folder_name(self):
        apps = self.root / "alternate library" / "steamapps"
        folder = apps / "common" / "game42" / "bin"
        folder.mkdir(parents=True)
        (apps / "appmanifest_42.acf").write_text(
            '"AppState"\n{\n"name" "Amazing Quest™"\n"installdir" "game42"\n}', encoding="utf-8")
        self.assertEqual(self.catalog.match(folder / "AQ64.exe"), "Amazing Quest")
        self.assertIsNone(self.catalog.match(folder / "CrashReportClient.exe"))
        self.assertIsNone(self.catalog.match(apps / "common" / "game420" / "AQ64.exe"))
        self.assertIsNone(self.catalog.match(self.root / "game42" / "AQ64.exe"))

    def test_epic_matches_installed_title_and_ignores_incomplete_manifests_and_launchers(self):
        install = self.root / "Epic" / "ProjectA"
        manifest = {"DisplayName": "Island Quest®", "InstallLocation": str(install),
                    "LaunchExecutable": "Launcher.exe", "bIsApplication": True}
        (self.epic / "a.item").write_text("{", encoding="utf-8")
        (self.epic / "b.item").write_text(json.dumps(manifest), encoding="utf-8")
        (self.epic / "c.item").write_text(json.dumps(dict(manifest, bIsIncompleteInstall=True,
            InstallLocation=str(self.root / "Incomplete"))), encoding="utf-8")
        self.assertIsNone(self.catalog.match(install / "Launcher.exe"))
        self.assertEqual(self.catalog.match(install / "Binaries" / "Win64" / "IQ-Win64-Shipping.exe"), "Island Quest")
        self.assertIsNone(self.catalog.match(self.root / "Incomplete" / "IQ.exe"))
        self.assertIsNone(self.catalog.match(self.root / "ProjectA" / "IQ.exe"))

    def test_explicit_custom_executable_and_disabled_mode(self):
        with patch.dict(os.environ, {"LORE_X_GAME_EXECUTABLES": '{"OtherGame.exe":"Other Game"}'}):
            self.assertEqual(self.module.GameCatalog(epic_directory=self.epic).match(self.root / "OTHERGAME.EXE"), "Other Game")
        with patch.dict(os.environ, {"LORE_X_GAME_DETECTION": "0"}):
            detector = self.module.GameDetector(scan=lambda: self.fail("disabled detector read desktop"))
            self.assertEqual(detector.current().status, "disabled")

    def test_foreground_wins_alt_tab_retains_it_exit_clears_and_unknown_windows_stay_private(self):
        windows = []
        detector = self.module.GameDetector(scan=lambda: windows, catalog=self.catalog, interval=0)
        windows.append((self.root / "private.exe", True))
        self.assertEqual(detector.current().status, "idle")
        windows.extend([(self.root / "eldenring.exe", False), (self.root / "cs2.exe", False)])
        self.assertEqual(detector.current().status, "ambiguous")
        windows[:] = [(self.root / "eldenring.exe", False), (self.root / "cs2.exe", True)]
        first = detector.current()
        self.assertEqual((first.status, first.game_name), ("detected", "Counter-Strike 2"))
        windows[:] = [(self.root / "chrome.exe", True), (self.root / "eldenring.exe", False),
                      (self.root / "cs2.exe", False)]
        self.assertEqual(detector.current(), first)
        windows.pop()
        second = detector.current()
        self.assertEqual(second.game_name, "Elden Ring")
        self.assertGreater(second.revision, first.revision)
        windows.clear()
        self.assertIsNone(detector.current().game_name)
        self.assertEqual(detector.current().status, "idle")

    def test_failed_scan_cannot_claim_a_game_is_still_running(self):
        def fail():
            raise OSError("private path")
        detector = self.module.GameDetector(scan=fail, catalog=self.catalog)
        state = detector.current()
        self.assertEqual(state.status, "unavailable")
        self.assertIsNone(state.game_name)
        self.assertNotIn("private", repr(state))

    @unittest.skipUnless(sys.platform == "win32", "Windows desktop only")
    def test_win32_can_resolve_the_current_image_and_enumerate_windows(self):
        from rpgagents.windows_games import process_image, visible_windows
        self.assertEqual(process_image(os.getpid()).name.lower(), Path(sys.executable).name.lower())
        self.assertIsInstance(visible_windows(), list)
