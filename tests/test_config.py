import os
import tempfile
import unittest
from contextlib import chdir
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

from tonepath import config
from tonepath.doctor import run_doctor
from tonepath.tui_theme import PALETTE_BY_KEY, PALETTES, normalize_theme


class ConfigTest(unittest.TestCase):
    def test_init_config_writes_default_config(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            with patch.dict(os.environ, {"TONEPATH_HOME": tmp}):
                path = config.init_config()
                self.assertEqual(path, Path(tmp) / "config.toml")
                self.assertTrue(path.exists())
                settings = config.load_config()
                self.assertEqual(settings.music_dirs, ("~/Music",))
                self.assertEqual(settings.player, "mpv")
                self.assertEqual(settings.network_mode, "offline")
                self.assertFalse(settings.privacy.send_to_llm)
                self.assertTrue(settings.privacy.store_play_history)
                self.assertEqual(settings.models.mode, "balanced")
                self.assertFalse(settings.models.allow_setup)
                self.assertFalse(settings.models.allow_online)
                self.assertEqual(settings.models.preferred_tagger, "essentia-tf")
                self.assertEqual(settings.models.separator_fallback, "off")
                self.assertEqual(settings.experience.mode, "private")
                self.assertEqual(settings.llm.provider, "deepseek")
                self.assertEqual(settings.ui.theme, "warmline")

    def test_default_home_is_workspace_local_when_not_overridden(self) -> None:
        with patch.dict(os.environ, {}, clear=True):
            self.assertEqual(config.app_home(), config.repo_root().parent / ".tonepath")

    def test_legacy_music_directory_has_a_stable_base_without_rewriting_config(self) -> None:
        root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        home = root / "home"
        self.enterContext(patch.dict(os.environ, {"TONEPATH_HOME": str(home)}))
        path = config.write_config(replace(config.default_config(), music_dirs=("~/Music", "songs")))
        original = path.read_bytes()

        with chdir(root):
            self.assertEqual(config.load_config().expanded_music_dirs(), (Path.home() / "Music", config.repo_root() / "songs"))
            with patch.object(config, "repo_root", return_value=root / "installed"):
                self.assertEqual(config.load_config().expanded_music_dirs(), (Path.home() / "Music", home / "songs"))
        self.assertEqual(path.read_bytes(), original)

    def test_add_music_dir_persists_expanded_path(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            with patch.dict(os.environ, {"TONEPATH_HOME": str(Path(tmp) / "home")}):
                music_dir = Path(tmp) / "音乐"
                music_dir.mkdir()
                config.init_config()
                settings = config.add_music_dir(music_dir)
                self.assertIn(str(music_dir), settings.music_dirs)
                self.assertIn(str(music_dir), config.load_config().music_dirs)

    def test_adding_default_music_dir_still_creates_a_config(self) -> None:
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, {"TONEPATH_HOME": tmp}):
            config.add_music_dir(Path("~/Music"))
            self.assertTrue(config.config_path().is_file())
            self.assertEqual(config.load_config().expanded_music_dirs(), (Path.home() / "Music",))

    def test_doctor_reports_missing_music_dirs_without_crashing(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tonepath_home = Path(tmp) / "home"
            missing = Path(tmp) / "missing"
            with patch.dict(os.environ, {"TONEPATH_HOME": str(tonepath_home)}):
                settings = config.TonepathConfig(
                    music_dirs=(str(missing),),
                    data_dir=str(tonepath_home),
                    player="mpv",
                    network_mode="offline",
                    privacy=config.PrivacyConfig(),
                    models=config.ModelConfig(),
                    experience=config.ExperienceConfig(),
                )
                config.write_config(settings)
                report = run_doctor()
                self.assertIn(f"{missing}: missing", report)
                self.assertIn(f"Config path: {tonepath_home / 'config.toml'}", report)
                self.assertIn("Player: mpv", report)
                self.assertIn("Network mode: offline", report)

    def test_preset_config_private_is_local_first(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            with patch.dict(os.environ, {"TONEPATH_HOME": str(Path(tmp) / "home")}):
                music_dir = Path(tmp) / "music"
                settings = config.preset_config("private", music_dir=music_dir)

                self.assertEqual(settings.experience.mode, "private")
                self.assertEqual(settings.music_dirs, (str(music_dir),))
                self.assertEqual(settings.network_mode, "offline")
                self.assertFalse(settings.privacy.send_to_llm)
                self.assertEqual(settings.models.mode, "balanced")
                self.assertFalse(settings.models.allow_online)

    def test_preset_config_music_dir_preserves_existing_dirs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp) / "home"
            first = Path(tmp) / "first"
            second = Path(tmp) / "second"
            with patch.dict(os.environ, {"TONEPATH_HOME": str(home)}):
                config.write_config(replace(config.default_config(), music_dirs=(str(first), str(second))))
                settings = config.preset_config("private", music_dir=first)

                self.assertEqual(settings.music_dirs, (str(first), str(second)))

    def test_preset_config_smart_is_opt_in_intelligent(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            with patch.dict(os.environ, {"TONEPATH_HOME": str(Path(tmp) / "home")}):
                settings = config.preset_config("smart")

                self.assertEqual(settings.experience.mode, "smart")
                self.assertEqual(settings.network_mode, "online-opt-in")
                self.assertFalse(settings.privacy.send_to_llm)
                self.assertEqual(settings.models.mode, "full")
                self.assertTrue(settings.models.allow_online)
                self.assertFalse(settings.models.allow_setup)

    def test_llm_provider_round_trips_without_storing_a_key(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp) / "home"
            with patch.dict(os.environ, {"TONEPATH_HOME": str(home)}):
                settings = replace(
                    config.default_config(),
                    llm=config.LlmConfig(provider="qwen"),
                )
                config.write_config(settings)

                loaded = config.load_config()

                self.assertEqual(loaded.llm.provider, "qwen")
                rendered = (home / "config.toml").read_text(encoding="utf-8")
                self.assertIn('[llm]\nprovider = "qwen"', rendered)
                self.assertNotIn("API_KEY", rendered)

    def test_ui_theme_loads_and_invalid_theme_falls_back(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            with patch.dict(os.environ, {"TONEPATH_HOME": str(Path(tmp) / "home")}):
                settings = config.write_config(replace(config.default_config(), ui=config.UiConfig(theme="midnight")))
                self.assertTrue(settings.exists())
                self.assertEqual(config.load_config().ui.theme, "midnight")

                (Path(tmp) / "home" / "config.toml").write_text(
                    "\n".join(
                        [
                            'music_dirs = ["~/Music"]',
                            'data_dir = "x"',
                            'player = "mpv"',
                            'network_mode = "offline"',
                            "",
                            "[ui]",
                            'theme = "unknown"',
                        ]
                    ),
                    encoding="utf-8",
                )
                self.assertEqual(config.load_config().ui.theme, "warmline")

    def test_builtin_tui_theme_pack_is_stable(self) -> None:
        keys = [palette.key for palette in PALETTES]

        self.assertEqual(len(PALETTES), 9)
        self.assertEqual(len(keys), len(set(keys)))
        self.assertEqual(keys[:3], ["warmline", "midnight", "high-contrast"])
        self.assertEqual(normalize_theme("solarized-light"), "solarized-light")
        self.assertEqual(normalize_theme("catppuccin-mocha"), "catppuccin-mocha")
        self.assertEqual(normalize_theme("unknown"), "warmline")
        self.assertFalse(PALETTE_BY_KEY["solarized-light"].dark)
        self.assertFalse(PALETTE_BY_KEY["catppuccin-latte"].dark)
        self.assertTrue(PALETTE_BY_KEY["dracula"].dark)
        self.assertTrue(PALETTE_BY_KEY["jukebox"].dark)


if __name__ == "__main__":
    unittest.main()
