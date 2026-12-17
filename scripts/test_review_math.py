import importlib.util
import pathlib
import socket
import subprocess
import sys
import tempfile
import time
import unittest

spec = importlib.util.spec_from_file_location("worker", pathlib.Path(__file__).with_name("review_math.py"))
worker = importlib.util.module_from_spec(spec)
spec.loader.exec_module(worker)


class MathTest(unittest.TestCase):
    def test_script(self):
        self.assertEqual(worker.calculate(b"n=24\nprint(n/6, median([1,4,2]),sqrt(n+1),round(pi,2))"),
                         b"[4.0,2.0,5.0,3.14]")

    @unittest.skipUnless(sys.platform in ("darwin", "linux"), "Unix socket worker")
    def test_socket_rejects_invalid_input_then_serves_next_request(self):
        with tempfile.TemporaryDirectory(dir="/tmp") as folder:
            path = str(pathlib.Path(folder) / "review.sock")
            process = subprocess.Popen([sys.executable, "-IS", worker.__file__, "--socket", path],
                                       stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL)
            try:
                deadline = time.monotonic() + 15
                while not pathlib.Path(path).is_socket():
                    self.assertIsNone(process.poll())
                    self.assertLess(time.monotonic(), deadline)
                    time.sleep(0.05)
                for script, expected in [(b"print(1/0)", b"ERR\n"), (b"print(mean([7,11]))", b"OK\n[9.0]")]:
                    with socket.socket(socket.AF_UNIX) as client:
                        client.settimeout(5)
                        client.connect(path)
                        client.sendall(script)
                        client.shutdown(socket.SHUT_WR)
                        with client.makefile("rb") as response:
                            self.assertEqual(response.read(), expected)
            finally:
                if process.poll() is None:
                    process.terminate()
                process.wait(timeout=15)

    def test_dense_script_within_statement_and_byte_limits(self):
        # A short expression can have many parser nodes, including repeated
        # operator and name context markers. They do not represent more work.
        script = b"x=1\n" + b"x=x+2-1+4-3+6-5+8-7\n" * 46 + b"print(x,x/4)"
        self.assertEqual(worker.calculate(script.ljust(1500)), b"[185.0,46.25]")
        with self.assertRaises(ValueError):
            worker.calculate(b"x=1\n" + script)

    def test_reject_non_numeric_and_resource_expansion(self):
        for program in [b"", b"x=1", b"print()", b"print(1/0)", b"print(1e300**2)",
                        b"print(True)", b"import math\nprint(5)", b"print(x.y)",
                        b"print([2]*9999999)", b"print(2**9999999999)", b"print('text')",
                        b"print([x for x in [1]])", b"x=1\n"*50+b"print(x)", b" " * 1501]:
            with self.subTest(script=program[:24]), self.assertRaises(Exception):
                worker.calculate(program)


if __name__ == "__main__":
    unittest.main()
