import os
import socket
import unittest

import tray_app


@unittest.skipUnless(os.name == "nt", "Windows named mutex")
class TraySingleInstanceTests(unittest.TestCase):
    """Regression: the tray must not treat a busy TCP port as a live instance.

    The old port-based lock reported "already running" whenever an unrelated
    outbound connection happened to use 127.0.0.1:8766 (this host's dynamic
    port range starts at 1024), even though no tray process existed.
    """

    @classmethod
    def setUpClass(cls) -> None:
        cls._original_mutex = tray_app.SINGLE_INSTANCE_MUTEX
        # Isolate from a real tray that may be running on this machine.
        tray_app.SINGLE_INSTANCE_MUTEX = (
            rf"Local\Trae2api-cn-tray-test-{os.getpid()}"
        )

    @classmethod
    def tearDownClass(cls) -> None:
        tray_app.SINGLE_INSTANCE_MUTEX = cls._original_mutex

    def test_second_instance_is_rejected_and_lock_can_be_released(self) -> None:
        first = tray_app.acquire_single_instance()
        self.assertIsNotNone(first)
        try:
            self.assertIsNone(tray_app.acquire_single_instance())
        finally:
            first.release()

        again = tray_app.acquire_single_instance()
        self.assertIsNotNone(again)
        again.release()

    def test_lock_ignores_busy_control_port(self) -> None:
        probe = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
        probe.close()

        blocker = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        original_port = tray_app.CONTROL_PORT
        try:
            blocker.bind(("127.0.0.1", port))
            blocker.listen(1)
            tray_app.CONTROL_PORT = port

            lock = tray_app.acquire_single_instance()
            self.assertIsNotNone(
                lock,
                "a busy control port must not be mistaken for a live tray",
            )
            lock.release()
        finally:
            tray_app.CONTROL_PORT = original_port
            blocker.close()


if __name__ == "__main__":
    unittest.main()
