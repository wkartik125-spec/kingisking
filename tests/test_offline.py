import socket
import unittest
from pathlib import Path

from core import offline_guard
from core.offline_verify import (check_local_config, check_requirements, check_runtime_guard, check_static_code,
                                 run_all)
from core.video_processor import RunParams
from tests.fixtures import make_services, make_test_video, temp_dir

ROOT = Path(__file__).resolve().parent.parent


class OfflineGuardTests(unittest.TestCase):
    def tearDown(self):
        offline_guard.disable()

    def test_external_connection_and_dns_are_blocked(self):
        offline_guard.enable()
        s = socket.socket()
        s.settimeout(1)
        with self.assertRaises(offline_guard.OfflineModeError):
            s.connect(("8.8.8.8", 53))
        s.close()
        with self.assertRaises(offline_guard.OfflineModeError):
            socket.getaddrinfo("example.com", 443)

    def test_loopback_still_works(self):
        offline_guard.enable()
        srv = socket.socket(); srv.bind(("127.0.0.1", 0)); srv.listen(1)
        cli = socket.socket()
        cli.connect(("127.0.0.1", srv.getsockname()[1]))
        cli.close(); srv.close()

    def test_disable_restores_original_behaviour(self):
        orig = socket.socket.connect
        offline_guard.enable()
        self.assertTrue(offline_guard.is_enabled())
        self.assertIsNot(socket.socket.connect, orig)
        offline_guard.disable()
        self.assertFalse(offline_guard.is_enabled())
        self.assertIs(socket.socket.connect, orig)


class OfflineVerificationTests(unittest.TestCase):
    def test_project_source_has_no_network_or_api_dependency(self):
        res = check_static_code(ROOT)
        self.assertTrue(res["passed"], res["detail"])
        self.assertGreater(res["files_scanned"], 20)

    def test_requirements_have_no_cloud_clients(self):
        res = check_requirements(ROOT)
        self.assertTrue(res["passed"], res["detail"])

    def test_local_config_has_no_telemetry_and_is_localhost(self):
        res = check_local_config(ROOT)
        self.assertTrue(res["passed"], res["detail"])

    def test_runtime_guard_check(self):
        res = check_runtime_guard()
        self.assertTrue(res["passed"], res["detail"])
        self.assertFalse(offline_guard.is_enabled())          # restored afterwards

    def test_scanner_detects_violations(self):
        with temp_dir() as tmp:
            t = Path(tmp)
            (t / "bad.py").write_text("import requests\nURL='https://api.example.com/v1'\nKEY='OPENAI_API_KEY'\n")
            (t / "requirements.txt").write_text("requests>=2\nnumpy\n")
            r = check_static_code(t)
            self.assertFalse(r["passed"])
            self.assertTrue(r["detail"]["banned_imports"] and r["detail"]["web_url_literals"] and r["detail"]["api_key_names"])
            self.assertFalse(check_requirements(t)["passed"])

    def test_report_is_written(self):
        with temp_dir() as tmp:
            rep = run_all(ROOT, Path(tmp) / "r.json")
            self.assertTrue(rep["all_passed"], rep)
            self.assertTrue((Path(tmp) / "r.json").exists())

    def test_whole_pipeline_runs_with_guard_enabled(self):
        with temp_dir() as tmp:
            sv = make_services(Path(tmp))
            self.assertTrue(sv.settings.offline_mode)
            sv.apply_offline_policy()
            self.assertTrue(offline_guard.is_enabled())
            video = make_test_video(Path(tmp) / "c.mp4", 10)
            s = sv.video_processor.run(video, RunParams(export_video=True))
            self.assertEqual(s.status, "finished")
            self.assertEqual(sv.logger.export_csv(Path(tmp) / "e.csv"), s.total_detections)
            offline_guard.disable()

    def test_services_enable_guard_from_settings(self):
        with temp_dir() as tmp:
            sv = make_services(Path(tmp), load_model=False)
            offline_guard.disable()
            sv.apply_offline_policy()
            self.assertTrue(offline_guard.is_enabled())
            new = sv.settings.__class__.from_dict({**sv.settings.to_dict(), "offline_mode": False})
            sv.update_settings(new)
            self.assertFalse(offline_guard.is_enabled())


if __name__ == "__main__":
    unittest.main()
