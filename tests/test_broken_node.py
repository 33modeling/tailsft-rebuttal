"""고장 난 노드 하나가 큐를 멈추지 않는지: 실제 worker 반복문과 lease, 작업 실행만 가짜 (해당 버그: V9-006, SDRL-004)."""
import os
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from tailsft_rebuttal import __main__ as M  # noqa: E402
from tailsft_rebuttal import children  # noqa: E402
from tailsft_rebuttal.lease import Leases  # noqa: E402


def tasks_of(kinds, n=12):
    return [{"id": f"{kinds[i % len(kinds)]}/{i:02d}", "kind": kinds[i % len(kinds)], "after": []} for i in range(n)]


class BrokenNode(unittest.TestCase):
    def run_nodes(self, tasks, nodes, fails=lambda host, t: host.startswith("bad")):
        """nodes: worker 이름. (끝난 id, STOPPED id, {worker: 시작한 id}, {worker: 종료 코드})"""
        me, starts, codes = threading.local(), {n: [] for n in nodes}, {}
        done = set()

        def run(runs, t, code):
            starts[me.name].append(t["id"])
            if fails(me.name, t):
                time.sleep(0.01)
                raise RuntimeError("CUDA error")
            time.sleep(0.1)
            done.add(t["id"])
        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch.object(M.T, "run", run), mock.patch.object(M.T, "is_done", lambda runs, t: t["id"] in done), \
                mock.patch.object(M.T, "blocked", lambda runs, t, by_id: False), \
                mock.patch.object(M, "node_fault", lambda error: None), \
                mock.patch.dict(os.environ, {f"{M.PREFIX}_WAIT_SECONDS": "0.05"}):
            def work(name):
                me.name = name
                codes[name] = M.worker(Path(tmp), {"tasks": tasks}, Leases(tmp, code="c", worker=name), True)
            threads = [threading.Thread(target=work, args=(n,), daemon=True) for n in nodes]
            for x in threads:
                x.start()
            for x in threads:
                x.join(30)
            self.assertFalse(any(x.is_alive() for x in threads))
            stopped = [t["id"] for t in tasks if Leases(tmp, code="c").stopped(t["id"])]
            self.assertEqual(list((Path(tmp) / ".workers").glob("*.json")), [])
        return done, stopped, starts, codes

    def test_good_node_finishes_everything(self):
        for bad in (["bad:gpu0:pid1"], ["bad:gpu0:pid1", "bad:gpu1:pid2"]):
            with self.subTest(bad=bad):
                done, stopped, starts, codes = self.run_nodes(tasks_of(["sft", "eval"]), [*bad, "good:gpu0:pid3"])
                self.assertEqual((len(done), stopped), (12, []))
                for n in bad:
                    self.assertLessEqual(len(starts[n]), 3)

    def test_lone_bad_node_stops_after_three_tasks(self):
        done, stopped, starts, codes = self.run_nodes(tasks_of(["sft"]), ["bad:gpu0:pid1"])
        self.assertEqual((len(starts["bad:gpu0:pid1"]), stopped, codes["bad:gpu0:pid1"]), (3, [], 1))

    def test_error_in_one_kind_does_not_stop_a_good_node(self):
        done, stopped, starts, codes = self.run_nodes(tasks_of(["sft", "eval"], 8), ["n1:gpu0:pid1"],
                                                      fails=lambda host, t: t["kind"] == "sft")
        self.assertEqual(len([x for x in done if x.startswith("eval")]), 4)


class HungChild(unittest.TestCase):
    """A child stuck in a GPU call is ended as a failure; one that still prints or saves goes on."""

    def run_child(self, code, stall):
        with tempfile.TemporaryDirectory() as tmp:
            return children.run([("gen-0", [sys.executable, "-uc", code, tmp], dict(os.environ))], tmp, poll=0.1, stall=stall,
                                on_poll=lambda: (Path(tmp) / "progress.json").write_text("{}"))

    def test_silent_child_is_ended_and_fails(self):
        for head in ("", "import signal; signal.signal(signal.SIGTERM, signal.SIG_IGN)\n"):
            began, procs, real = time.monotonic(), [], children.subprocess.Popen
            with mock.patch.object(children.subprocess, "Popen", lambda *a, **k: procs.append(real(*a, **k)) or procs[-1]), \
                    self.assertRaisesRegex(children.Stalled, "loading weights"):
                self.run_child(head + "import time; print('loading weights'); time.sleep(60)", 1.5)
            self.assertLess(time.monotonic() - began, 20)
            self.assertIsNotNone(procs[0].poll())

    def test_ranks_in_their_own_session_end_too(self):
        """torchrun starts every rank in a new session: they outlived the kill of torchrun and kept the GPU memory."""
        rank = "import signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); time.sleep(60)"
        code = ("import subprocess, sys, time\n"
                f"ps = [subprocess.Popen([sys.executable, '-c', {rank!r}], start_new_session=True) for _ in range(2)]\n"
                "print('ranks', *[p.pid for p in ps], 'end'); time.sleep(60)")
        with self.assertRaises(children.Stalled) as caught:
            self.run_child(code, 1.5)
        pids = [int(x) for x in str(caught.exception).split("ranks ")[1].split(" end")[0].split()]
        self.assertEqual(len(pids), 2)
        self.assertEqual([p for p in pids if p in children.process_table()], [])

    def test_printing_or_saving_child_goes_on(self):
        for act in ("print(i)", "open(sys.argv[1] + '/steps.jsonl', 'a').write('x')"):
            code = f"import sys, time\nfor i in range(12):\n    {act}\n    time.sleep(0.3)"
            self.assertEqual(self.run_child(code, 1.5), {"gen-0": 0})

    def test_zero_turns_it_off(self):
        self.assertEqual(self.run_child("import time; time.sleep(1.5)", 0), {"gen-0": 0})


if __name__ == "__main__":
    unittest.main()
