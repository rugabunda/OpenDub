import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import sync_installed  # noqa: E402
import updater  # noqa: E402


def git(repo, *args):
    r = subprocess.run(
        ["git", "-C", str(repo), "-c", "user.name=Test", "-c", "user.email=test@example.com", *args],
        capture_output=True, text=True, timeout=20)
    if r.returncode != 0:
        raise RuntimeError(r.stderr or r.stdout)
    return r.stdout.strip()


class UpdaterFilterTests(unittest.TestCase):
    def test_runtime_file_classification(self):
        for rel in ("opendub.pyw", "VERSION", "scripts/updater.py", "scripts/ui_i18n.py",
                    "assets/voices/female_03.wav"):
            self.assertTrue(sync_installed.is_runtime_file(rel), rel)
        for rel in (".gitignore", "README.md", "docs/UPDATER.md", "scripts/test-whisper-ar.py",
                    "scripts/release_manifest.py", "scripts/dub-file.py", "scripts/live-dub.py"):
            self.assertFalse(sync_installed.is_runtime_file(rel), rel)

    def test_docs_only_commit_is_not_an_update(self):
        with tempfile.TemporaryDirectory(prefix="opendub-updtest-") as td:
            root = Path(td)
            src, tgt = root / "src", root / "tgt"
            src.mkdir()
            (src / "docs").mkdir()
            (src / "opendub.pyw").write_text("print('v1')\n", encoding="utf-8")
            (src / "README.md").write_text("readme v1\n", encoding="utf-8")
            (src / ".gitignore").write_text("*.log\n", encoding="utf-8")
            (src / "docs" / "NOTES.md").write_text("notes v1\n", encoding="utf-8")
            git(src, "init", "-q")
            git(src, "add", "-A")
            git(src, "commit", "-qm", "base")
            shutil.copytree(src, tgt)

            (src / "README.md").write_text("readme v2\n", encoding="utf-8")
            (src / ".gitignore").write_text("*.log\n*.tmp\n", encoding="utf-8")
            git(src, "add", "README.md", ".gitignore")
            git(src, "commit", "-qm", "docs only")

            info = updater._git_check(tgt, src)
            self.assertTrue(info["ok"], info)
            self.assertFalse(info["available"], info)
            self.assertEqual(info["file_count"], 0)
            self.assertEqual(info["files"], [])
            self.assertIn("README.md", info["non_runtime_files"])

            (src / "opendub.pyw").write_text("print('v2')\n", encoding="utf-8")
            git(src, "add", "opendub.pyw")
            git(src, "commit", "-qm", "app change")
            info2 = updater._git_check(tgt, src)
            self.assertTrue(info2["available"], info2)
            self.assertEqual(info2["files"], ["opendub.pyw"])
            self.assertEqual(info2["file_count"], 1)


if __name__ == "__main__":
    unittest.main()
